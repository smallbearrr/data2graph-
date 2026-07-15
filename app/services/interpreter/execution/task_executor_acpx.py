from __future__ import annotations

import json
import logging
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, TypeVar

from pydantic import BaseModel

from app.services.crewai_flow.config_loader import CrewAIConfigMixin
from app.services.interpreter.execution.acpx_tools import (
    ACPXBoundNodeExecutionTool,
    ACPXInvocationResult,
    ACPXRunPromptTool,
    extract_last_json_object,
)
from app.services.interpreter.execution.task_executor_crewai_models import (
    CrewAICodeTaskPayload,
    VisualizationCritiquePayload,
    VisualizationPlanPayload,
)
from app.services.interpreter.execution.task_executor_types import (
    ExecutionErrorCategory,
    NodeTaskOutput,
    RetryAction,
    TaskExecutionResult,
    TaskType,
)

logger = logging.getLogger(__name__)

_MODEL_T = TypeVar("_MODEL_T", bound=BaseModel)


class TaskExecutorACPXMixin:
    _ACPX_AGENT_ALIASES: Dict[str, str] = {
        "acpx": "codex",
        "acpx_agent": "codex",
        "codex": "codex",
        "codex_agent": "codex",
        "opencode": "opencode",
        "opencode_agent": "opencode",
        "qwen": "qwen",
        "qwen_agent": "qwen",
        "qwencoder": "qwen",
        "qwencoder_agent": "qwen",
        "qoder": "qoder",
        "qoder_agent": "qoder",
        "claude": "claude",
        "claude_agent": "claude",
        "gemini": "gemini",
        "gemini_agent": "gemini",
        "cursor": "cursor",
        "cursor_agent": "cursor",
        "copilot": "copilot",
        "copilot_agent": "copilot",
        "kimi": "kimi",
        "kimi_agent": "kimi",
        "openclaw": "openclaw",
        "openclaw_agent": "openclaw",
    }

    def _resolve_code_executor_backend(self) -> str:
        raw = str(
            os.getenv("ANALYSIS_EXECUTOR_BACKEND")
            or os.getenv("CODE_EXECUTOR_BACKEND")
            or "acpx"
        ).strip().lower()
        self.acpx_agent_name = None
        if raw.startswith("acpx:"):
            agent = str(raw.split(":", 1)[1] or "").strip().lower()
            self.acpx_agent_name = self._ACPX_AGENT_ALIASES.get(agent, agent or "codex")
            return "acpx"
        agent_hint = str(os.getenv("ACPX_AGENT") or "").strip().lower()
        if raw == "acpx":
            self.acpx_agent_name = self._ACPX_AGENT_ALIASES.get(agent_hint, agent_hint or "codex")
            return "acpx"
        normalized = self._ACPX_AGENT_ALIASES.get(raw)
        if normalized:
            self.acpx_agent_name = normalized
            return "acpx"
        raise ValueError(
            "Unsupported code executor backend on this branch. Expected acpx or an ACPX agent alias "
            f"(for example codex_agent/opencode_agent/qwen_agent). Got: {raw!r}"
        )

    def _acpx_timeout_sec(self, fallback: int) -> int:
        env_value = self._parse_positive_int_env("ACPX_TIMEOUT_SEC")
        return max(1, env_value or int(fallback))

    def _acpx_node_timeout_sec(
        self,
        *,
        profile_timeout: Optional[int],
        fallback: int,
        minimum: int = 60,
    ) -> int:
        if profile_timeout is not None:
            return max(int(minimum), int(profile_timeout))
        return max(int(minimum), self._acpx_timeout_sec(fallback))

    def _acpx_fast_visualization_enabled(self) -> bool:
        return self._read_bool_env("ACPX_FAST_VISUALIZATION", default=False)

    def _acpx_max_turns(self) -> int:
        return max(1, self._parse_positive_int_env("ACPX_MAX_TURNS") or 24)

    def _acpx_model(self) -> Optional[str]:
        raw = str(os.getenv("ACPX_MODEL", "") or "").strip()
        return raw or None

    def _acpx_allowed_tools(self) -> Optional[str]:
        raw = os.getenv("ACPX_ALLOWED_TOOLS")
        if raw is None:
            return None
        return str(raw).strip()

    def _acpx_cwd(self) -> str:
        return self._code_workspace_directory()

    def _acpx_run_tool(self) -> ACPXRunPromptTool:
        return ACPXRunPromptTool()

    def _visualization_skills(self) -> List[Any]:
        try:
            resolved = CrewAIConfigMixin._resolve_skill_paths(
                [
                    "skills/visualization-skills",
                ]
            )
        except Exception:
            resolved = []
        return list(resolved or [])

    def _invoke_acpx(
        self,
        *,
        prompt: str,
        timeout_sec: int,
        task_title: str,
        stage: str,
    ) -> ACPXInvocationResult:
        agent = str(getattr(self, "acpx_agent_name", None) or os.getenv("ACPX_AGENT") or "codex").strip().lower()
        agent = self._ACPX_AGENT_ALIASES.get(agent, agent or "codex")
        payload = self._acpx_run_tool()._run(
            prompt=prompt,
            timeout_sec=int(timeout_sec),
            task_title=task_title,
            stage=stage,
            cwd=self._acpx_cwd(),
            agent=agent,
            model=self._acpx_model(),
            allowed_tools=self._acpx_allowed_tools(),
            max_turns=self._acpx_max_turns(),
        )
        return ACPXInvocationResult(
            text=str(payload.get("text") or "").strip(),
            agent=str(payload.get("agent") or agent).strip(),
            command=[str(item) for item in list(payload.get("command") or [])],
            exit_code=int(payload.get("exit_code") or 0),
            stdout=str(payload.get("stdout") or ""),
            stderr=str(payload.get("stderr") or ""),
            stop_reason=str(payload.get("stop_reason") or "").strip() or None,
            session_id=str(payload.get("session_id") or "").strip() or None,
            event_count=int(payload.get("event_count") or 0),
        )

    def _coerce_acpx_output_model(self, raw_text: str, model_cls: Type[_MODEL_T]) -> _MODEL_T:
        payload = None
        try:
            direct = json.loads(raw_text)
            if isinstance(direct, dict):
                payload = direct
        except Exception:
            payload = None
        if not isinstance(payload, dict):
            payload = self._extract_json_object(raw_text)
        if not isinstance(payload, dict):
            payload = extract_last_json_object(raw_text)
        if not isinstance(payload, dict):
            raise RuntimeError(
                f"ACPX output for {getattr(model_cls, '__name__', 'unknown model')} did not contain a JSON object"
            )
        payload = self._normalize_acpx_payload_nulls(payload)
        return model_cls.model_validate(payload)

    @staticmethod
    def _normalize_acpx_payload_nulls(payload: Dict[str, Any]) -> Dict[str, Any]:
        normalized = dict(payload)
        for key in (
            "status",
            "summary",
            "methods",
            "error",
            "plot_family",
            "visual_goal",
            "visualization_role",
            "revised_plot_spec",
        ):
            if normalized.get(key) is None:
                normalized[key] = ""
        for key in (
            "artifacts",
            "key_results",
            "warnings",
            "figure_plans",
            "implementation_notes",
            "artifact_requirements",
            "quality_checks",
            "critic_issues",
            "approved_artifacts",
        ):
            if normalized.get(key) is None:
                normalized[key] = []
        if normalized.get("retry_recommended") is None:
            normalized["retry_recommended"] = False
        return normalized

    def _coerce_acpx_output_from_invocation(
        self,
        invocation: ACPXInvocationResult,
        model_cls: Type[_MODEL_T],
    ) -> _MODEL_T:
        last_error: Optional[Exception] = None
        for candidate in [invocation.text, invocation.stdout]:
            candidate_text = str(candidate or "").strip()
            if not candidate_text:
                continue
            try:
                return self._coerce_acpx_output_model(candidate_text, model_cls)
            except Exception as exc:
                last_error = exc
                continue
        if last_error is not None:
            raise last_error
        raise RuntimeError(
            f"ACPX output for {getattr(model_cls, '__name__', 'unknown model')} was empty"
        )

    def _extract_required_figure_paths(self, planner_payload: Dict[str, Any]) -> List[str]:
        pattern = re.compile(
            r"(?:^|[\s`'\"])((?:results|output)/[A-Za-z0-9_./-]+\.(?:png|jpg|jpeg|svg|pdf))(?:$|[\s`'\",.:;])",
            re.IGNORECASE,
        )
        required: List[str] = []
        for item in list(planner_payload.get("artifact_requirements") or []):
            text = str(item or "").strip()
            if not text:
                continue
            match = pattern.search(text)
            if not match:
                continue
            normalized = self._normalize_path_text(match.group(1))
            if not normalized:
                continue
            if normalized.startswith("output/"):
                normalized = "results/" + normalized[len("output/"):].lstrip("/")
            if self._is_figure_like_path(normalized):
                required.append(normalized)
        for figure_plan in list(planner_payload.get("figure_plans") or []):
            if not isinstance(figure_plan, dict):
                continue
            artifact_name = self._normalize_path_text(str(figure_plan.get("artifact_name") or ""))
            if not artifact_name:
                continue
            if artifact_name.startswith("output/"):
                artifact_name = "results/" + artifact_name[len("output/"):].lstrip("/")
            if self._is_figure_like_path(artifact_name):
                required.append(artifact_name)
        return self._uniq_str_list(required)

    @staticmethod
    def _figure_alias_tokens(path_text: str) -> set[str]:
        stem = Path(str(path_text or "")).stem.lower()
        raw_tokens = [token for token in re.split(r"[^a-z0-9]+", stem) if token]
        stop_tokens = {
            "chart",
            "figure",
            "fig",
            "image",
            "plot",
            "visual",
            "visualization",
        }
        tokens: set[str] = set()
        for token in raw_tokens:
            if token in stop_tokens:
                continue
            tokens.add(token)
            if len(token) > 3 and token.endswith("s"):
                tokens.add(token[:-1])

        alias_groups = [
            {"composition", "distribution", "breakdown", "profile"},
            {"confidence", "review", "status", "count"},
            {"type", "types", "category", "categories", "class", "classes"},
            {"association", "associations", "effect", "signal", "strength"},
            {"comparison", "comparative", "contrast", "versus", "vs"},
        ]
        for group in alias_groups:
            if tokens & group:
                tokens.update(group)
        return tokens

    def _find_required_figure_alias(
        self,
        required_norm: str,
        figure_artifacts: List[str],
        used_sources: set[str],
    ) -> Optional[str]:
        required_tokens = self._figure_alias_tokens(required_norm)
        if not required_tokens:
            return None

        best_source: Optional[str] = None
        best_score = 0
        for source_rel in figure_artifacts:
            if source_rel in used_sources:
                continue
            source_abs = (Path(self.output_dir) / source_rel).resolve()
            if not source_abs.exists() or not source_abs.is_file():
                continue
            source_tokens = self._figure_alias_tokens(source_rel)
            overlap = required_tokens & source_tokens
            if len(overlap) < 2:
                continue
            score = len(overlap) * 2
            required_stem = Path(required_norm).stem.lower()
            source_stem = Path(source_rel).stem.lower()
            if required_stem in source_stem or source_stem in required_stem:
                score += 4
            if "comparison" in required_tokens and "comparison" in source_tokens:
                score += 2
            if score > best_score:
                best_score = score
                best_source = source_rel

        return best_source if best_score >= 4 else None

    def _ensure_required_visualization_artifacts(
        self,
        *,
        planner_payload: Dict[str, Any],
        persisted_artifacts: List[str],
        synced_artifacts: List[str],
    ) -> Dict[str, List[str]]:
        required_paths = self._extract_required_figure_paths(planner_payload)
        if not required_paths:
            return {
                "persisted_artifacts": self._uniq_str_list(persisted_artifacts),
                "synced_artifacts": self._uniq_str_list(synced_artifacts),
                "missing_required_paths": [],
            }

        persisted = self._uniq_str_list(list(persisted_artifacts))
        synced = self._uniq_str_list(list(synced_artifacts))
        figure_artifacts = [p for p in persisted if self._is_figure_like_path(p)]
        missing_required: List[str] = []
        used_alias_sources: set[str] = set()

        for required in required_paths:
            required_norm = self._normalize_path_text(required)
            if not required_norm:
                continue
            if required_norm in persisted:
                continue
            required_abs = (Path(self.output_dir) / required_norm).resolve()
            if required_abs.exists() and required_abs.is_file():
                persisted.append(required_norm)
                continue
            source_rel: Optional[str]
            if len(figure_artifacts) == 1:
                source_rel = figure_artifacts[0]
            else:
                source_rel = self._find_required_figure_alias(
                    required_norm,
                    figure_artifacts,
                    used_alias_sources,
                )
            if not source_rel:
                missing_required.append(required_norm)
                continue
            source_abs = (Path(self.output_dir) / source_rel).resolve()
            if not source_abs.exists() or not source_abs.is_file():
                missing_required.append(required_norm)
                continue
            try:
                required_abs.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_abs, required_abs)
                used_alias_sources.add(source_rel)
                persisted.append(required_norm)
                synced.append(required_norm)
                figure_artifacts.append(required_norm)
            except Exception:
                missing_required.append(required_norm)

        return {
            "persisted_artifacts": self._uniq_str_list(persisted),
            "synced_artifacts": self._uniq_str_list(synced),
            "missing_required_paths": self._uniq_str_list(missing_required),
        }

    @staticmethod
    def _visual_repair_slug(text: str, *, default: str = "visual_task") -> str:
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(text or "").strip().lower()).strip("._-")
        return slug[:96] or default

    def _visual_repair_history_dir(self, task_title: str) -> Path:
        return Path(self.output_dir) / "visual_audit_repair_history" / self._visual_repair_slug(task_title)

    def _snapshot_visual_repair_artifacts(
        self,
        *,
        task_title: str,
        attempt: int,
        phase: str,
        artifacts: List[str],
        critique_summary: Dict[str, Any],
    ) -> Dict[str, Any]:
        output_root = Path(self.output_dir).resolve()
        history_dir = self._visual_repair_history_dir(task_title)
        snapshot_dir = history_dir / f"attempt_{int(attempt):02d}_{self._visual_repair_slug(phase, default='snapshot')}"
        copied: List[Dict[str, str]] = []
        copied_source_code: List[Dict[str, str]] = []
        seen_sources: set[str] = set()
        try:
            snapshot_dir.mkdir(parents=True, exist_ok=True)
            for artifact in artifacts:
                artifact_text = self._normalize_path_text(str(artifact or ""))
                if not artifact_text or not self._is_figure_like_path(artifact_text):
                    continue
                source = Path(artifact_text)
                if not source.is_absolute():
                    source = output_root / artifact_text
                try:
                    source = source.resolve()
                except Exception as exc:
                    logger.warning("_snapshot_visual_repair_artifacts: suppressed error: %s", exc)
                source_key = str(source)
                if source_key in seen_sources or not source.is_file():
                    continue
                seen_sources.add(source_key)
                flattened = self._visual_repair_slug(Path(artifact_text).with_suffix("").as_posix())
                destination = snapshot_dir / f"{flattened}{source.suffix.lower()}"
                suffix_index = 2
                while destination.exists():
                    destination = snapshot_dir / f"{flattened}_{suffix_index}{source.suffix.lower()}"
                    suffix_index += 1
                shutil.copy2(source, destination)
                try:
                    snapshot_rel = destination.relative_to(output_root).as_posix()
                except ValueError:
                    snapshot_rel = str(destination)
                copied.append(
                    {
                        "artifact": artifact_text,
                        "source_path": str(source),
                        "snapshot_path": snapshot_rel,
                    }
                )

            source_snapshot_dir = snapshot_dir / "source_code"
            seen_code_sources: set[str] = set()
            for code_item in self._collect_visual_repair_code_context(
                artifacts,
                max_files=8,
                max_chars_per_file=0,
                total_max_chars=0,
            ):
                source_text = str(code_item.get("path") or "").strip()
                if not source_text:
                    continue
                source = Path(source_text)
                try:
                    source = source.resolve()
                except Exception as exc:
                    logger.warning("_snapshot_visual_repair_artifacts: suppressed error: %s", exc)
                source_key = str(source)
                if source_key in seen_code_sources or not source.is_file():
                    continue
                seen_code_sources.add(source_key)
                source_snapshot_dir.mkdir(parents=True, exist_ok=True)
                flattened = self._visual_repair_slug(
                    Path(str(code_item.get("artifact") or source.name)).with_suffix("").as_posix(),
                    default=source.stem or "plot_source",
                )
                destination = source_snapshot_dir / f"{flattened}{source.suffix.lower() or '.py'}"
                suffix_index = 2
                while destination.exists():
                    destination = source_snapshot_dir / f"{flattened}_{suffix_index}{source.suffix.lower() or '.py'}"
                    suffix_index += 1
                shutil.copy2(source, destination)
                try:
                    snapshot_rel = destination.relative_to(output_root).as_posix()
                except ValueError:
                    snapshot_rel = str(destination)
                copied_source_code.append(
                    {
                        "artifact": str(code_item.get("artifact") or ""),
                        "source_path": str(source),
                        "snapshot_path": snapshot_rel,
                    }
                )
        except Exception as exc:
            logger.warning("Failed to snapshot visual repair artifacts for %s: %s", task_title, exc)

        event = {
            "task_title": task_title,
            "attempt": int(attempt),
            "phase": phase,
            "recorded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "snapshot_dir": (
                snapshot_dir.relative_to(output_root).as_posix()
                if str(snapshot_dir).startswith(str(output_root))
                else str(snapshot_dir)
            ),
            "copied_figures": copied,
            "copied_source_code": copied_source_code,
            "critic_issues": list(critique_summary.get("critic_issues") or []),
            "issue_flags": list(critique_summary.get("issue_flags") or []),
            "visual_audits": list(critique_summary.get("visual_audits") or []),
            "retry_recommended": bool(critique_summary.get("retry_recommended")),
        }
        return event

    def _write_visual_repair_history_manifest(
        self,
        *,
        task_title: str,
        events: List[Dict[str, Any]],
    ) -> Optional[str]:
        if not events:
            return None
        output_root = Path(self.output_dir).resolve()
        history_dir = self._visual_repair_history_dir(task_title)
        manifest_path = history_dir / "repair_history.json"
        payload = {
            "task_title": task_title,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "policy": (
                "Records visual audit repair attempts by copying figure artifacts before a critic-requested "
                "redraw and after the eventual accepted redraw. This is audit-only and does not modify the "
                "agent-generated plotting code or canonical result images."
            ),
            "events": events,
        }
        try:
            history_dir.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return manifest_path.relative_to(output_root).as_posix()
        except Exception as exc:
            logger.warning("Failed to write visual repair history manifest for %s: %s", task_title, exc)
            return None

    @staticmethod
    def _critic_feedback_is_path_only(summary: str, issues: List[str]) -> bool:
        texts = [str(summary or "").strip(), *[str(item or "").strip() for item in issues]]
        texts = [text for text in texts if text]
        if not texts:
            return False
        path_markers = [
            "missing",
            "path",
            "file",
            "artifact",
            "filename",
            "saved to",
            "canonical",
            "directory",
        ]
        non_path_markers = [
            "single category",
            "uninformative",
            "plot family",
            "ordering",
            "benchmark",
            "legend",
            "axis",
            "threshold",
            "label",
            "distribution",
            "comparison",
        ]
        for text in texts:
            lower = text.lower()
            if any(token in lower for token in non_path_markers):
                return False
            if not any(token in lower for token in path_markers):
                return False
        return True

    def _critic_feedback_is_false_missing_artifact_claim(
        self,
        *,
        summary: str,
        issues: List[str],
        planner_payload: Dict[str, Any],
        persisted_artifacts: List[str],
    ) -> bool:
        """Downgrade critic path-visibility hallucinations after local artifact checks pass."""
        texts = [str(summary or "").strip(), *[str(item or "").strip() for item in issues]]
        texts = [text for text in texts if text]
        if not texts:
            return False

        persisted = set(self._uniq_str_list([self._normalize_path_text(path) for path in persisted_artifacts]))
        required = self._extract_required_figure_paths(planner_payload)
        if required and not all(path in persisted for path in required):
            return False
        if not required and not any(self._is_figure_like_path(path) for path in persisted):
            return False

        joined = " ".join(text.lower() for text in texts)
        missing_claim_markers = [
            "missing",
            "not found",
            "non-existent",
            "does not exist",
            "cannot verify",
            "source data",
            "source files",
            "artifact",
            "path",
            "file",
            "directory",
        ]
        if not any(marker in joined for marker in missing_claim_markers):
            return False

        # These indicate a substantive visual/data problem rather than path visibility.
        fatal_visual_markers = [
            "blank",
            "corrupt",
            "data fabrication",
            "fabricated",
            "wrong metric",
            "wrong dataset",
            "wrong plot",
            "does not address",
            "does not visualize",
            "unreadable",
            "illegible",
        ]
        return not any(marker in joined for marker in fatal_visual_markers)

    @staticmethod
    def _critic_feedback_is_single_category_distribution_only(summary: str, issues: List[str]) -> bool:
        texts = [str(summary or "").strip(), *[str(item or "").strip() for item in issues]]
        texts = [text for text in texts if text]
        if not texts:
            return False
        joined = " ".join(t.lower() for t in texts)
        required_marker_groups = [
            ("single category",),
            ("single-bar", "100%"),
            ("homogeneous data",),
            ("multiple categories",),
            ("relative proportions",),
            ("distribution shape",),
            ("spread and outliers",),
            ("conflict prevalence",),
            ("upstream data extraction issues",),
        ]
        disallowed_markers = [
            "missing",
            "path",
            "file",
            "artifact",
            "legend",
            "axis",
            "threshold",
            "label",
            "cropped",
            "resolution",
            "overlap",
            "color",
        ]
        saw_single_category = False
        for text in texts:
            lower = text.lower()
            if any(token in lower for token in ("single category", "single-bar", "homogeneous data")):
                saw_single_category = True
            if any(token in lower for token in disallowed_markers):
                return False
        if not saw_single_category:
            return False
        return any(all(token in joined for token in group) for group in required_marker_groups)

    @staticmethod
    def _critic_feedback_is_nonfatal_visual_revision(summary: str, issues: List[str]) -> bool:
        issue_texts = [str(item or "").strip() for item in issues if str(item or "").strip()]
        texts = issue_texts or [str(summary or "").strip()]
        texts = [text for text in texts if text]
        if not texts:
            return False

        fatal_markers = [
            "blank",
            "corrupt",
            "data fabrication",
            "does not address",
            "does not visualize",
            "empty",
            "fabricated",
            "failed to generate",
            "incorrect data",
            "missing required",
            "no artifact",
            "no figure",
            "not found",
            "not readable",
            "runtime error",
            "traceback",
            "unreadable",
            "wrong plot family",
        ]
        nonfatal_markers = [
            "aesthetic",
            "alphabetically",
            "annotation",
            "artifact",
            "axis",
            "caption",
            "canonical",
            "color",
            "confidence proxy",
            "context",
            "data source",
            "directory",
            "duplicate",
            "file",
            "filename",
            "format",
            "inconsistency",
            "label",
            "legend",
            "minor",
            "not specified",
            "order",
            "ordering",
            "path",
            "recommend",
            "reference",
            "references",
            "requires verification",
            "results/",
            "saved under",
            "saved to",
            "signal",
            "summary comparison",
            "sort",
            "specified",
            "threshold",
            "title",
            "unsorted",
            "wording",
        ]
        for text in texts:
            lower = text.lower()
            if any(token in lower for token in fatal_markers):
                return False
            if not any(token in lower for token in nonfatal_markers):
                return False
        return True

    def _results_indicate_single_category_distribution(self) -> bool:
        results_dir = Path(self.output_dir) / "results"
        if not results_dir.exists():
            return False
        candidate_paths = sorted(results_dir.glob("*.json"))
        for path in candidate_paths:
            name = path.name.lower()
            if not any(token in name for token in ("distribution", "count", "classification", "interpretation")):
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.debug("_results_indicate_single_category_distribution: suppressed error: %s", exc)
                continue
            stack = [payload]
            while stack:
                current = stack.pop()
                if isinstance(current, dict):
                    if current and all(
                        isinstance(k, str) and isinstance(v, (int, float)) for k, v in current.items()
                    ):
                        return len(current) == 1
                    stack.extend(current.values())
                elif isinstance(current, list):
                    stack.extend(current)
        return False

    def _build_acpx_execution_prompt(
        self,
        *,
        task_title: str,
        task_description: str,
        subtask_results: str,
        gathered_info: str,
        skill_context: str,
        is_visualization: bool = False,
        reuse_plan: Optional[Any] = None,
        figure_reference_block: str = "",
        figure_planner_spec: str = "",
    ) -> str:
        prompt = self._build_crewai_code_execution_prompt(
            task_title=task_title,
            task_description=task_description,
            subtask_results=subtask_results,
            gathered_info=gathered_info,
            skill_context=skill_context,
            is_visualization=is_visualization,
            reuse_plan=reuse_plan,
            figure_reference_block=figure_reference_block,
            figure_planner_spec=figure_planner_spec,
        )
        prompt = prompt.replace(
            "You are an autonomous CrewAI coding agent using a Python CodeInterpreter runtime.",
            "You are an autonomous coding agent operating through ACPX inside the local repository workspace.",
        )
        workspace_dir = self._code_workspace_directory()
        prompt = prompt.replace(
            "- Current working directory inside code runtime: /workspace",
            f"- Current working directory inside code runtime: {workspace_dir}",
        )
        prompt = prompt.replace(
            "You MUST invoke the `Code Interpreter` tool for real computation, parsing, plotting, and file-producing steps.\n"
            "Do not answer from reasoning alone when execution is required.",
            "You MUST perform real computation, file inspection, editing, and execution using your available workspace tools.\n"
            "Do not answer from reasoning alone when execution is required.",
        )
        prompt = prompt.replace(
            "Do not answer from reasoning alone when execution is required.",
            "Do not answer from reasoning alone when execution is required.\n"
            "For ACPX/opencode, you must use your terminal and/or file editing tools before the final JSON: "
            "inspect inputs, create output directories, write any scripts/artifacts with tools, execute the code, "
            "and verify artifact files exist on disk. A final JSON response without prior tool-based execution is invalid.",
            1,
        )
        prompt = prompt.replace(
            "Host absolute Windows paths are references only. Use workspace-relative paths for actual runtime file I/O.",
            "Host absolute paths are valid fallbacks for ACPX execution. Prefer workspace-relative paths, "
            "but if a workspace-relative input path appears missing, immediately verify the corresponding "
            "host absolute path listed above before declaring the input missing. You may read host absolute "
            "input paths and write host absolute output/results/scripts paths when needed; still report "
            "artifact paths as canonical `results/...` or `scripts/...` paths in the final JSON.",
        )
        prompt = prompt.replace(
            "12. Python-only runtime: do NOT call host-native binaries, `*.exe`, PowerShell, shell commands, or other external CLIs.\n"
            "13. If the task fundamentally requires a non-Python host CLI, return `status=failed` and explain that the CrewAI Python-only runtime cannot execute it.\n",
            "12. Prefer Python for analysis and plotting. Shell commands are allowed when needed to inspect files, invoke Python, or manage artifacts.\n"
            "13. Do not rely on unavailable proprietary tools unless you have explicitly verified that they exist in the current workspace environment.\n",
        )
        prompt = prompt.replace(
            "3. When executing code, prefer workspace-relative paths such as",
            "3. When executing code, prefer workspace-relative paths first, but use the listed host absolute paths as a fallback if needed; examples include",
        )
        prompt = prompt.replace(
            "6. Do NOT assume arbitrary paths. Use verified workspace-relative paths under",
            "6. Do NOT assume arbitrary paths. Use verified workspace-relative paths or their listed host absolute equivalents under",
        )
        prompt = prompt.replace(
            "8. Avoid host absolute paths. Use relative paths from the workspace root.",
            "8. For ACPX, host absolute paths under the listed data/output directories are allowed when workspace-relative paths are unavailable or ambiguous.",
        )
        prompt += (
            "\n\n## ACPX Output Discipline\n"
            "Work silently. Do not emit progress updates, plans, status notes, or intermediate commentary.\n"
            "Your final response must be exactly one JSON object matching the schema above, with no markdown fences or extra commentary.\n"
            "In that JSON, every artifact path must be a workspace-relative canonical path under `results/` or `scripts/`.\n"
            "Do not prefix artifact paths with the output directory name or any absolute host path."
        )
        return prompt

    def _validate_acpx_analysis_artifact_content(
        self,
        *,
        task_title: str,
        task_description: str,
        persisted_artifacts: List[str],
    ) -> List[str]:
        task_text = f"{task_title}\n{task_description}".lower()
        if not any(token in task_text for token in ("cna", "copy-number", "copy number", "copy_number", "seg.mean")):
            return []

        try:
            import pandas as pd
        except Exception as exc:
            logger.warning("_validate_acpx_analysis_artifact_content: suppressed error: %s", exc)
            return []

        output_dir = Path(self.output_dir)
        issues: List[str] = []
        coordinate_tokens = {
            "chrom",
            "chromosome",
            "chr",
            "start",
            "end",
            "bin_start",
            "bin_end",
            "loc.start",
            "loc.end",
            "num.mark",
            "num_mark",
            "position",
            "pos",
        }
        preferred_value_tokens = (
            "cna",
            "copy",
            "seg.mean",
            "seg_mean",
            "segment_mean",
            "average",
            "mean",
            "gain",
            "loss",
            "frac",
            "fraction",
            "frequency",
        )
        coordinate_only_numeric_tokens = coordinate_tokens | {
            "bin",
            "bin_idx",
            "bin_index",
            "bin_id",
            "idx",
            "index",
        }
        saw_cna_artifact = False
        saw_signal_table = False

        for artifact in persisted_artifacts:
            normalized = self._normalize_path_text(str(artifact))
            path = output_dir / normalized
            basename = path.name.lower()
            if path.suffix.lower() not in {".tsv", ".csv"}:
                continue
            if not any(token in basename for token in ("cna", "copy", "seg")):
                continue
            if not path.is_file():
                continue
            saw_cna_artifact = True

            try:
                frame = pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",")
            except Exception as exc:
                issues.append(f"{normalized} could not be parsed for CNA content validation: {exc}")
                continue
            if frame.empty:
                issues.append(f"{normalized} is empty but was reported as a CNA/copy-number result.")
                continue

            value_columns = [
                column
                for column in frame.columns
                if any(token in str(column).lower() for token in preferred_value_tokens)
            ]
            if not value_columns:
                value_columns = [
                    column
                    for column in frame.select_dtypes(include="number").columns
                    if str(column).lower() not in coordinate_only_numeric_tokens
                ]
            if not value_columns:
                numeric_columns = list(frame.select_dtypes(include="number").columns)
                if numeric_columns and all(
                    str(column).lower() in coordinate_only_numeric_tokens
                    for column in numeric_columns
                ):
                    # Files such as cna_genomic_bins_1mb.tsv are coordinate scaffolds
                    # consumed by later signal tables. They are valid artifacts, but
                    # should not be treated as aggregate copy-number signal tables.
                    continue
                issues.append(f"{normalized} has no detectable numeric CNA/copy-number signal column.")
                continue

            saw_signal_table = True
            non_missing = 0
            for column in value_columns:
                series = pd.to_numeric(frame[column], errors="coerce")
                non_missing += int(series.notna().sum())
            if non_missing == 0:
                issues.append(
                    f"{normalized} has CNA/copy-number signal columns {value_columns} but all values are missing/NaN."
                )

        if saw_cna_artifact and not saw_signal_table:
            issues.append(
                "No reported CNA/copy-number artifact had a detectable non-coordinate signal column."
            )

        return self._uniq_str_list(issues)

    def _existing_task_declared_artifacts(
        self,
        *,
        task_title: str,
        task_description: str,
    ) -> List[str]:
        text = "\n".join([str(task_title or ""), str(task_description or "")])
        if not text:
            return []
        pattern = re.compile(
            r"(?<![\w./-])((?:results|scripts)/[A-Za-z0-9][A-Za-z0-9_./()+-]*"
            r"\.(?:png|jpg|jpeg|svg|pdf|csv|tsv|json|txt|bed|bedpe|gz|py))"
        )
        discovered: List[str] = []
        output_dir = Path(self.output_dir)
        for match in pattern.finditer(text):
            normalized = self._normalize_path_text(match.group(1))
            if not normalized:
                continue
            path = output_dir / normalized
            if path.exists() and path.is_file():
                discovered.append(normalized)
        return self._uniq_str_list(discovered)

    def _acpx_backend_trace(
        self,
        *,
        invocation: ACPXInvocationResult,
        stage: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        command_preview = list(invocation.command[:-1]) + ["<prompt>"]
        payload: Dict[str, Any] = {
            "backend": "acpx",
            "executor_agent": invocation.agent,
            "stage": stage,
            "command": command_preview,
            "exit_code": invocation.exit_code,
            "stop_reason": invocation.stop_reason,
            "session_id": invocation.session_id,
            "event_count": invocation.event_count,
            "workspace_dir": self._code_workspace_directory(),
            "output_dir": str(Path(self.output_dir).resolve()),
            "stderr": self._hard_truncate_text(invocation.stderr, max_chars=16000) if invocation.stderr else "",
        }
        if extra:
            payload.update(extra)
        return payload

    def _build_acpx_retry_guidance(
        self,
        *,
        category: ExecutionErrorCategory,
        error_text: str,
        timeout_sec: int,
    ) -> str:
        guidance = self._build_code_execution_retry_guidance(
            category=category,
            error_text=error_text,
            timeout_sec=timeout_sec,
        )
        extra: List[str] = [
            "## ACPX Execution Guardrail",
            "- Use the repository workspace and available tools to inspect files, edit scripts, and execute commands.",
            "- Keep execution reproducible and repository-local.",
            "- If a dependency or command is unavailable, verify that explicitly and report the concrete missing requirement.",
        ]
        error_lower = str(error_text or "").lower()
        if "artifact persistence validation failed" in error_lower:
            extra.extend(
                [
                    "## Artifact Persistence Recovery",
                    "- Create parent directories explicitly before writing files.",
                    "- Write reusable scripts under the required scripts directory and result files under the required results directory.",
                    "- In the final JSON, report artifact paths only as `scripts/...` or `results/...`; never include the output directory name or an absolute path.",
                    "- Before returning JSON, verify every artifact path exists and points to a file.",
                ]
        )
        return f"{guidance}\n\n" + "\n".join(extra)

    def _guardrail_model_output(
        self,
        task_output: Any,
        model_cls: Type[_MODEL_T],
    ) -> _MODEL_T:
        structured = getattr(task_output, "pydantic", None)
        if isinstance(structured, model_cls):
            return structured
        if isinstance(structured, BaseModel):
            return model_cls.model_validate(structured.model_dump(mode="python"))
        json_dict = getattr(task_output, "json_dict", None)
        if isinstance(json_dict, dict):
            return model_cls.model_validate(json_dict)
        raw = str(getattr(task_output, "raw", "") or "")
        return self._coerce_acpx_output_model(raw, model_cls)

    def _guardrail_analysis_task_output(self, task_output: Any):
        try:
            payload = self._guardrail_model_output(task_output, NodeTaskOutput)
        except Exception as exc:
            return False, f"Analysis task output is not valid JSON for NodeTaskOutput: {exc}"
        status = str(payload.status or "").strip().lower()
        if status not in {"success", "failed"}:
            return False, "Analysis task output must set status to success or failed."
        payload.artifacts = self._uniq_str_list(
            [self._normalize_path_text(str(item)) for item in list(payload.artifacts or [])]
        )
        payload.key_results = self._uniq_str_list(list(payload.key_results or []))
        payload.warnings = self._uniq_str_list(list(payload.warnings or []))
        if status == "success" and not (str(payload.summary or "").strip() or str(payload.methods or "").strip()):
            return False, "Successful analysis task output must include summary or methods."
        if status == "failed" and not str(payload.error or "").strip():
            return False, "Failed analysis task output must include a concrete error message."
        return True, payload.model_dump_json()

    def _guardrail_visualization_plan_output(self, task_output: Any):
        try:
            payload = self._guardrail_model_output(task_output, VisualizationPlanPayload)
        except Exception as exc:
            return False, f"Visualization planner output is not valid JSON: {exc}"
        payload.plot_family = str(payload.plot_family or "").strip().lower()
        payload.visual_goal = str(payload.visual_goal or "").strip()
        payload.visualization_role = str(payload.visualization_role or "").strip().lower()
        payload.figure_budget = self._normalize_figure_budget(payload.figure_budget, default=1)
        payload.complex_visual_type = self._normalize_complex_visual_type(payload.complex_visual_type)
        if isinstance(payload.complex_visual_required, str):
            payload.complex_visual_required = payload.complex_visual_required.strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
        elif payload.complex_visual_required is None:
            payload.complex_visual_required = bool(payload.complex_visual_type)
        else:
            payload.complex_visual_required = bool(payload.complex_visual_required)
        payload.complex_visual_rationale = str(payload.complex_visual_rationale or "").strip()
        if payload.complex_visual_type and payload.plot_family not in self._COMPLEX_VISUAL_PLOT_FAMILIES:
            payload.plot_family = self._plot_family_for_complex_visual_type(payload.complex_visual_type) or "composite"
        for figure_plan in list(payload.figure_plans or []):
            figure_plan.plot_family = str(figure_plan.plot_family or payload.plot_family or "").strip().lower()
            figure_plan.visualization_role = str(
                figure_plan.visualization_role or payload.visualization_role or ""
            ).strip().lower()
            figure_plan.visual_goal = str(figure_plan.visual_goal or "").strip()
            figure_plan.complex_visual_type = self._normalize_complex_visual_type(
                figure_plan.complex_visual_type or payload.complex_visual_type
            )
            if isinstance(figure_plan.complex_visual_required, str):
                figure_plan.complex_visual_required = figure_plan.complex_visual_required.strip().lower() in {
                    "1",
                    "true",
                    "yes",
                    "on",
                }
            elif figure_plan.complex_visual_required is None:
                figure_plan.complex_visual_required = bool(figure_plan.complex_visual_type)
            else:
                figure_plan.complex_visual_required = bool(figure_plan.complex_visual_required)
            figure_plan.complex_visual_rationale = str(
                figure_plan.complex_visual_rationale or payload.complex_visual_rationale or ""
            ).strip()
            if figure_plan.complex_visual_type and figure_plan.plot_family not in self._COMPLEX_VISUAL_PLOT_FAMILIES:
                figure_plan.plot_family = self._plot_family_for_complex_visual_type(
                    figure_plan.complex_visual_type
                ) or "composite"
            figure_plan.artifact_name = self._normalize_path_text(str(figure_plan.artifact_name or ""))
            figure_plan.implementation_notes = self._uniq_str_list(list(figure_plan.implementation_notes or []))
            figure_plan.artifact_requirements = self._uniq_str_list(list(figure_plan.artifact_requirements or []))
            figure_plan.quality_checks = self._uniq_str_list(list(figure_plan.quality_checks or []))
        payload.implementation_notes = self._uniq_str_list(list(payload.implementation_notes or []))
        payload.artifact_requirements = self._uniq_str_list(list(payload.artifact_requirements or []))
        payload.quality_checks = self._uniq_str_list(list(payload.quality_checks or []))
        if not payload.plot_family:
            return False, "Visualization planner output must include plot_family."
        if not (payload.visual_goal or payload.implementation_notes):
            if payload.artifact_requirements or payload.quality_checks:
                payload.visual_goal = f"Produce a publication-ready {payload.plot_family} figure."
            else:
                return False, "Visualization planner output must include visual_goal or implementation_notes."
        return True, payload.model_dump_json()

    def _guardrail_visualization_execution_output(self, task_output: Any):
        try:
            payload = self._guardrail_model_output(task_output, CrewAICodeTaskPayload)
        except Exception as exc:
            return False, f"Visualization executor output is not valid JSON: {exc}"
        status = str(payload.status or "").strip().lower()
        if status not in {"success", "failed"}:
            return False, "Visualization executor output must set status to success or failed."
        payload.artifacts = self._uniq_str_list(
            [self._normalize_path_text(str(item)) for item in list(payload.artifacts or [])]
        )
        payload.key_results = self._uniq_str_list(list(payload.key_results or []))
        payload.warnings = self._uniq_str_list(list(payload.warnings or []))
        if status == "success" and not payload.artifacts:
            return False, "Successful visualization executor output must include at least one artifact."
        if status == "failed" and not str(payload.error or "").strip():
            return False, "Failed visualization executor output must include a concrete error message."
        return True, payload.model_dump_json()

    def _guardrail_visualization_critique_output(self, task_output: Any):
        try:
            payload = self._guardrail_model_output(task_output, VisualizationCritiquePayload)
        except Exception as exc:
            return False, f"Visualization critic output is not valid JSON: {exc}"
        payload.summary = str(payload.summary or "").strip()
        payload.critic_issues = self._uniq_str_list(list(payload.critic_issues or []))
        payload.approved_artifacts = self._uniq_str_list(list(payload.approved_artifacts or []))
        payload.warnings = self._uniq_str_list(list(payload.warnings or []))
        if payload.retry_recommended and not (payload.critic_issues or str(payload.revised_plot_spec or "").strip()):
            return False, "Visualization critic must explain why a retry is recommended."
        if not payload.summary and not payload.critic_issues:
            return False, "Visualization critic output must include a summary or critic issues."
        return True, payload.model_dump_json()

    def _kickoff_acpx_analysis_crew(
        self,
        *,
        task_title: str,
        task_description: str,
        expected_output: str,
        prompt: str,
        timeout_sec: int,
    ) -> Dict[str, Any]:
        from crewai import Agent, Crew, LLM, Process, Task

        llm = self._build_crewai_llm(LLM)
        invocation_holder: Dict[str, ACPXInvocationResult] = {}
        bound_tool = ACPXBoundNodeExecutionTool(
            name=f"acpx_execute_node_{hash(task_title) & 0xffff:x}",
            description=(
                "Run the preconfigured ACPX analysis request for this node and return its final JSON result. "
                "Use this tool exactly once, then return only the resulting JSON."
            ),
            runner=lambda feedback="": self._run_bound_acpx_execution(
                invocation_holder=invocation_holder,
                prompt=prompt if not feedback else f"{prompt}\n\n## Additional Feedback\n{feedback}",
                timeout_sec=timeout_sec,
                task_title=task_title,
                stage="analysis_executor",
                payload_holder={},
                model_cls=NodeTaskOutput,
            ),
        )
        agent = Agent(
            role="Analysis Execution Coordinator",
            goal="Run the provided ACPX execution tool exactly once and return the resulting structured JSON object without commentary.",
            backstory="A deterministic execution coordinator that never improvises outside the provided task contract.",
            llm=llm,
            function_calling_llm=llm,
            allow_delegation=False,
            max_iter=2,
            max_retry_limit=0,
            max_execution_time=max(60, int(timeout_sec) + 30),
            verbose=False,
            reasoning=False,
            tools=[bound_tool],
        )
        task = Task(
            description=(
                f"You are executing analysis node: {task_title}\n\n"
                f"Task description:\n{task_description}\n\n"
                f"Expected output:\n{expected_output}\n\n"
                f"Use the `{bound_tool.name}` tool exactly once. "
                "After the tool returns, return exactly one JSON object matching the expected schema."
            ),
            expected_output=(
                "One JSON object with fields status, summary, methods, artifacts, key_results, warnings, and error."
            ),
            agent=agent,
            markdown=False,
            guardrail=self._guardrail_analysis_task_output,
            guardrail_max_retries=1,
            tools=[bound_tool],
        )
        crew = Crew(
            agents=[agent],
            tasks=[task],
            process=Process.sequential,
            verbose=False,
        )
        try:
            result = crew.kickoff()
        except Exception as exc:
            invocation = invocation_holder.get("invocation")
            if invocation is not None:
                try:
                    payload = self._coerce_acpx_output_from_invocation(invocation, NodeTaskOutput)
                    return {
                        "payload": payload.model_dump(mode="python"),
                        "task_output": None,
                        "crew_output_text": str(invocation.text or invocation.stdout or "").strip(),
                        "invocation": invocation,
                        "coerced_from_invocation_after_guardrail_error": True,
                        "guardrail_error": str(exc),
                    }
                except Exception as exc:
                    logger.debug("_kickoff_acpx_analysis_crew: suppressed error: %s", exc)
                try:
                    setattr(exc, "acpx_invocation", invocation)
                except Exception as exc:
                    logger.debug("_kickoff_acpx_analysis_crew: suppressed error: %s", exc)
            raise
        tasks_output = list(getattr(result, "tasks_output", None) or [])
        if not tasks_output:
            raise RuntimeError("ACPX analysis crew did not return any task output")
        payload = self._coerce_crewai_task_output_model(tasks_output[0], NodeTaskOutput)
        invocation = invocation_holder.get("invocation")
        if invocation is None:
            raise RuntimeError(
                "ACPX analysis crew did not invoke the bound ACPX execution tool. "
                f"Crew output: {self._hard_truncate_text(self._extract_crewai_output_text(result), max_chars=4000)}"
            )
        return {
            "payload": payload.model_dump(mode="python"),
            "task_output": tasks_output[0],
            "crew_output_text": self._extract_crewai_output_text(result),
            "invocation": invocation,
        }

    def _run_bound_acpx_execution(
        self,
        *,
        invocation_holder: Dict[str, ACPXInvocationResult],
        prompt: str,
        timeout_sec: int,
        task_title: str,
        stage: str,
        payload_holder: Optional[Dict[str, Dict[str, Any]]] = None,
        model_cls: Optional[Type[_MODEL_T]] = None,
    ) -> str:
        if payload_holder is not None and isinstance(payload_holder.get("payload"), dict):
            return json.dumps(payload_holder["payload"], ensure_ascii=False)

        invocation = self._invoke_acpx(
            prompt=prompt,
            timeout_sec=timeout_sec,
            task_title=task_title,
            stage=stage,
        )
        invocation_holder["invocation"] = invocation
        if payload_holder is not None and model_cls is not None:
            parsed = self._coerce_acpx_output_from_invocation(invocation, model_cls)
            payload_holder["payload"] = parsed.model_dump(mode="python")
            return parsed.model_dump_json()
        return str(invocation.text or invocation.stdout or "")

    def _kickoff_acpx_visualization_crew(
        self,
        *,
        task_title: str,
        task_description: str,
        planner_prompt: str,
        executor_prompt: str,
        critic_prompt: str,
        timeout_sec: int,
    ) -> Dict[str, Any]:
        from crewai import Agent, Crew, LLM, Process, Task

        llm = self._build_crewai_llm(LLM)
        planner_invocation_holder: Dict[str, ACPXInvocationResult] = {}
        executor_invocation_holder: Dict[str, ACPXInvocationResult] = {}
        critic_invocation_holder: Dict[str, ACPXInvocationResult] = {}
        planner_payload_holder: Dict[str, Dict[str, Any]] = {}
        executor_payload_holder: Dict[str, Dict[str, Any]] = {}
        critic_payload_holder: Dict[str, Dict[str, Any]] = {}
        visualization_skills = self._visualization_skills()

        planner_tool = ACPXBoundNodeExecutionTool(
            name=f"acpx_visual_plan_{hash(task_title) & 0xffff:x}",
            description=(
                "Run the preconfigured ACPX visualization planner request and return its final JSON plan. "
                "Use this tool exactly once, then return only the resulting JSON."
            ),
            runner=lambda feedback="": self._run_bound_acpx_execution(
                invocation_holder=planner_invocation_holder,
                prompt=planner_prompt if not feedback else f"{planner_prompt}\n\n## Additional Feedback\n{feedback}",
                timeout_sec=max(60, int(timeout_sec)),
                task_title=task_title,
                stage="visualization_planner",
                payload_holder=planner_payload_holder,
                model_cls=VisualizationPlanPayload,
            ),
        )
        executor_tool = ACPXBoundNodeExecutionTool(
            name=f"acpx_visual_exec_{hash((task_title, 'exec')) & 0xffff:x}",
            description=(
                "Run the preconfigured ACPX visualization executor request and return its final JSON execution result. "
                "Use this tool exactly once, then return only the resulting JSON."
            ),
            runner=lambda feedback="": self._run_bound_acpx_execution(
                invocation_holder=executor_invocation_holder,
                prompt=(
                    f"{executor_prompt}\n\n"
                    "## Approved Planner Output\n"
                    f"{json.dumps(planner_payload_holder.get('payload') or {}, ensure_ascii=False, indent=2)}\n\n"
                    "Use the planner output as the authoritative visualization-pack brief before returning the final JSON execution object.\n"
                    "Treat planner `quality_checks` and `artifact_requirements` as acceptance criteria for every figure you actually emit.\n"
                    "If the planner specifies thresholds, decision boundaries, labels, annotations, legends, or axis semantics, implement them literally.\n"
                    "Before returning `status=success`, verify that at least one non-duplicate reportable figure is saved and explain skipped auxiliaries in warnings."
                    if not feedback
                    else (
                        f"{executor_prompt}\n\n"
                        "## Approved Planner Output\n"
                        f"{json.dumps(planner_payload_holder.get('payload') or {}, ensure_ascii=False, indent=2)}\n\n"
                        "Use the planner output as the authoritative visualization-pack brief before returning the final JSON execution object.\n"
                        "Treat planner `quality_checks` and `artifact_requirements` as acceptance criteria for every figure you actually emit.\n"
                        "If the planner specifies thresholds, decision boundaries, labels, annotations, legends, or axis semantics, implement them literally.\n"
                        "Before returning `status=success`, verify that at least one non-duplicate reportable figure is saved and explain skipped auxiliaries in warnings.\n\n"
                        "## Additional Feedback\n"
                        f"{feedback}"
                    )
                ),
                timeout_sec=max(60, int(timeout_sec)),
                task_title=task_title,
                stage="visualization_executor",
                payload_holder=executor_payload_holder,
                model_cls=CrewAICodeTaskPayload,
            ),
        )
        critic_tool = ACPXBoundNodeExecutionTool(
            name=f"acpx_visual_critic_{hash((task_title, 'critic')) & 0xffff:x}",
            description=(
                "Run the preconfigured ACPX visualization critic request and return its final JSON critique. "
                "Use this tool exactly once, then return only the resulting JSON."
            ),
            runner=lambda feedback="": self._run_bound_acpx_execution(
                invocation_holder=critic_invocation_holder,
                prompt=(
                    f"{critic_prompt}\n\n"
                    "## Planner Output\n"
                    f"{json.dumps(planner_payload_holder.get('payload') or {}, ensure_ascii=False, indent=2)}\n\n"
                    "## Executor Output\n"
                    f"{json.dumps(executor_payload_holder.get('payload') or {}, ensure_ascii=False, indent=2)}"
                    if not feedback
                    else (
                        f"{critic_prompt}\n\n"
                        "## Planner Output\n"
                        f"{json.dumps(planner_payload_holder.get('payload') or {}, ensure_ascii=False, indent=2)}\n\n"
                        "## Executor Output\n"
                        f"{json.dumps(executor_payload_holder.get('payload') or {}, ensure_ascii=False, indent=2)}\n\n"
                        "## Additional Feedback\n"
                        f"{feedback}"
                    )
                ),
                timeout_sec=max(60, int(timeout_sec // 2)),
                task_title=task_title,
                stage="visualization_critic",
                payload_holder=critic_payload_holder,
                model_cls=VisualizationCritiquePayload,
            ),
        )

        planner_agent = Agent(
            role="Visualization Planner",
            goal="Run the visualization planning tool exactly once and return the resulting structured JSON plan without commentary.",
            backstory="A deterministic planner that turns analysis requirements into a precise figure-pack brief.",
            llm=llm,
            function_calling_llm=llm,
            allow_delegation=False,
            max_iter=2,
            max_retry_limit=0,
            max_execution_time=max(60, int(timeout_sec)),
            verbose=False,
            reasoning=False,
            tools=[planner_tool],
            skills=visualization_skills,
        )
        executor_agent = Agent(
            role="Visualization Executor",
            goal="Run the visualization execution tool exactly once and return the resulting structured JSON execution output without commentary.",
            backstory="A deterministic visualization executor that follows the approved figure-pack brief exactly.",
            llm=llm,
            function_calling_llm=llm,
            allow_delegation=False,
            max_iter=2,
            max_retry_limit=0,
            max_execution_time=max(60, int(timeout_sec)),
            verbose=False,
            reasoning=False,
            tools=[executor_tool],
            skills=visualization_skills,
        )
        critic_agent = Agent(
            role="Visualization Critic",
            goal="Run the visualization critic tool exactly once and return the resulting structured JSON critique without commentary.",
            backstory="A strict scientific figure reviewer who accepts compact, publication-quality, non-duplicate figure packs.",
            llm=llm,
            function_calling_llm=llm,
            allow_delegation=False,
            max_iter=2,
            max_retry_limit=0,
            max_execution_time=max(60, int(timeout_sec // 2)),
            verbose=False,
            reasoning=False,
            tools=[critic_tool],
            skills=visualization_skills,
        )

        planner_task = Task(
            description=(
                f"You are planning visualization node: {task_title}\n\n"
                f"Task description:\n{task_description}\n\n"
                f"Use the `{planner_tool.name}` tool exactly once. "
                "After the tool returns, return exactly one JSON object matching the expected schema."
            ),
            expected_output="One JSON visualization plan with plot_family, visual_goal, figure_budget, figure_plans, artifact_requirements, and quality_checks.",
            agent=planner_agent,
            markdown=False,
            guardrail=self._guardrail_visualization_plan_output,
            guardrail_max_retries=1,
            tools=[planner_tool],
        )
        executor_task = Task(
            description=(
                f"You are executing visualization node: {task_title}\n\n"
                "Use the planner task output as the authoritative visualization-pack brief.\n"
                "The planner's quality checks and artifact requirements are hard constraints for emitted figures.\n"
                "A partial pack may succeed when at least one high-quality, non-duplicate figure is implemented and skipped auxiliaries are listed in warnings.\n"
                f"Use the `{executor_tool.name}` tool exactly once. "
                "After the tool returns, return exactly one JSON object matching the expected schema."
            ),
            expected_output="One JSON execution object with status, summary, methods, artifacts, key_results, warnings, and error.",
            agent=executor_agent,
            markdown=False,
            guardrail=self._guardrail_visualization_execution_output,
            guardrail_max_retries=1,
            context=[planner_task],
            tools=[executor_tool],
        )
        critic_task = Task(
            description=(
                f"You are reviewing visualization node: {task_title}\n\n"
                "Use the planner and executor task outputs as the review context.\n"
                f"Use the `{critic_tool.name}` tool exactly once. "
                "After the tool returns, return exactly one JSON object matching the expected schema."
            ),
            expected_output="One JSON critique with summary, retry_recommended, critic_issues, revised_plot_spec, approved_artifacts, and warnings.",
            agent=critic_agent,
            markdown=False,
            guardrail=self._guardrail_visualization_critique_output,
            guardrail_max_retries=1,
            context=[planner_task, executor_task],
            tools=[critic_tool],
        )
        crew = Crew(
            agents=[planner_agent, executor_agent, critic_agent],
            tasks=[planner_task, executor_task, critic_task],
            process=Process.sequential,
            verbose=False,
        )
        try:
            result = crew.kickoff()
        except Exception as exc:
            try:
                setattr(
                    exc,
                    "acpx_invocations",
                    {
                        "planner": planner_invocation_holder.get("invocation"),
                        "executor": executor_invocation_holder.get("invocation"),
                        "critic": critic_invocation_holder.get("invocation"),
                    },
                )
            except Exception as exc:
                logger.debug("_kickoff_acpx_visualization_crew: suppressed error: %s", exc)
            raise
        tasks_output = list(getattr(result, "tasks_output", None) or [])
        if len(tasks_output) < 3:
            raise RuntimeError("ACPX visualization crew did not return planner/executor/critic outputs")
        planner_payload = self._coerce_crewai_task_output_model(tasks_output[0], VisualizationPlanPayload)
        executor_payload = self._coerce_crewai_task_output_model(tasks_output[1], CrewAICodeTaskPayload)
        critic_payload = self._coerce_crewai_task_output_model(tasks_output[2], VisualizationCritiquePayload)
        planner_invocation = planner_invocation_holder.get("invocation")
        executor_invocation = executor_invocation_holder.get("invocation")
        critic_invocation = critic_invocation_holder.get("invocation")
        if planner_invocation is None or executor_invocation is None or critic_invocation is None:
            raise RuntimeError("ACPX visualization crew did not invoke all planner/executor/critic tools")
        return {
            "planner_payload": planner_payload.model_dump(mode="python"),
            "executor_payload": executor_payload.model_dump(mode="python"),
            "critic_payload": critic_payload.model_dump(mode="python"),
            "planner_invocation": planner_invocation,
            "executor_invocation": executor_invocation,
            "critic_invocation": critic_invocation,
            "crew_output_text": self._extract_crewai_output_text(result),
        }

    def _execute_visualization_task_acpx(
        self,
        *,
        task_title: str,
        task_description: str,
        subtask_results: str,
        gathered_info: str,
        execution_profile: Dict[str, Any],
        analysis_contract: Dict[str, Any],
    ) -> TaskExecutionResult:
        profile = execution_profile if isinstance(execution_profile, dict) else {}
        timeout_decision = (
            dict(profile.get("timeout_decision"))
            if isinstance(profile.get("timeout_decision"), dict)
            else None
        )
        execution_mode = str(profile.get("execution_mode", "foreground")).strip().lower()
        if execution_mode not in {"foreground", "background"}:
            execution_mode = "foreground"

        max_attempts = self._crewai_code_max_attempts()
        retry_policy = self._build_crewai_code_retry_policy(max_attempts=max_attempts)
        max_attempts = retry_policy.max_attempts
        profile_timeout = self._parse_positive_int(
            str((timeout_decision or {}).get("approved_timeout_sec", ""))
        )
        default_timeout = self._acpx_node_timeout_sec(
            profile_timeout=profile_timeout,
            fallback=self._crewai_code_timeout_sec(),
            minimum=180,
        )
        max_timeout = self._parse_positive_int_env("CODE_EXEC_TIMEOUT_MAX_SEC") or max(default_timeout, 1200)
        if max_timeout < default_timeout:
            max_timeout = default_timeout
        timeout_ladder = self._build_timeout_ladder(
            default_timeout=default_timeout,
            max_timeout=max_timeout,
        )
        effective_timeout = timeout_ladder[0] if timeout_ladder else default_timeout

        retry_history: List[Dict[str, str]] = []
        retry_actions: List[str] = []
        attempt_debug: List[Dict[str, Any]] = []
        last_error = ""
        last_category = ExecutionErrorCategory.UNKNOWN
        critique_feedback = ""
        visual_repair_events: List[Dict[str, Any]] = []
        visual_repair_manifest_rel: Optional[str] = None

        selected_skill_ids, skill_injection, skill_trace = self._select_skill_injection(
            task_title=task_title,
            task_description=task_description,
            task_type=TaskType.ANALYSIS,
            is_visualization=True,
        )
        if selected_skill_ids:
            logger.info(
                "Applying skill injection for ACPX visualization node | task=%s | skills=%s",
                task_title,
                ", ".join(selected_skill_ids),
            )

        reuse_plan = self._select_structured_reuse_plan(
            task_title=task_title,
            task_description=task_description,
            subtask_results=subtask_results,
            is_visualization=True,
        )
        plot_family = str(analysis_contract.get("plot_family") or "").strip().lower()
        visual_goal = str(analysis_contract.get("visual_goal") or "").strip()
        visualization_role = str(analysis_contract.get("visualization_role") or "").strip().lower()
        figure_budget = self._normalize_figure_budget(analysis_contract.get("figure_budget"), default=1)
        figure_intent = str(analysis_contract.get("figure_intent") or "").strip()
        complex_visual_type = self._normalize_complex_visual_type(analysis_contract.get("complex_visual_type"))
        complex_visual_required = analysis_contract.get("complex_visual_required")
        if complex_visual_required is None:
            complex_visual_required = bool(complex_visual_type)
        complex_visual_rationale = str(analysis_contract.get("complex_visual_rationale") or "").strip()
        reference_context = self._prepare_figure_reference_context(
            task_title=task_title,
            task_description=task_description,
            subtask_results=subtask_results,
            plot_family=plot_family or "comparison",
            is_visualization=True,
        )
        base_executor_prompt = self._build_acpx_execution_prompt(
            task_title=task_title,
            task_description=task_description,
            subtask_results=subtask_results,
            gathered_info=gathered_info,
            skill_context=skill_injection,
            is_visualization=True,
            reuse_plan=reuse_plan,
            figure_reference_block=str(reference_context.get("reference_prompt_block") or ""),
            figure_planner_spec=str(reference_context.get("figure_planner_spec") or ""),
        )
        base_executor_prompt = (
            f"{base_executor_prompt}\n\n"
            "## Planner Contract\n"
            "Use the previous planner task output as the authoritative figure-pack brief. "
            "If the planner includes `figure_plans`, implement as many distinct reportable figures as the data support "
            f"within the 1-{figure_budget} figure budget. A partial pack is successful when at least one verified, "
            "non-duplicate figure is saved and missing auxiliaries are listed in warnings.\n"
            f"Figure style contract: {self._scientific_color_style_contract()}"
        )
        complex_contract_block = self._complex_visual_contract_block(
            complex_visual_type=complex_visual_type,
            complex_visual_required=complex_visual_required,
            complex_visual_rationale=complex_visual_rationale,
        )
        if complex_contract_block:
            base_executor_prompt = (
                f"{base_executor_prompt}\n\n"
                f"{complex_contract_block}\n"
                "When this contract is active, keep the existing analysis/code foundation and modify only "
                "the needed plotting logic to emit the requested structural complex figure."
            )

        for attempt in range(1, max_attempts + 1):
            current_stage = "planner"
            planner_prompt = self._build_visualization_planner_prompt(
                task_title=task_title,
                task_description=task_description,
                subtask_results=subtask_results,
                gathered_info=gathered_info,
                plot_family=plot_family or "comparison",
                visual_goal=visual_goal or "",
                visualization_role=visualization_role or "",
                figure_budget=figure_budget,
                figure_intent=figure_intent or "",
                complex_visual_type=complex_visual_type,
                complex_visual_required=complex_visual_required,
                complex_visual_rationale=complex_visual_rationale,
                reference_context=reference_context,
                critique_feedback=critique_feedback,
            )
            critic_prompt = self._build_visualization_critic_prompt(
                task_title=task_title,
                plot_family=plot_family or "comparison",
                visual_goal=visual_goal or "",
                visualization_role=visualization_role or "",
                figure_budget=figure_budget,
                complex_visual_type=complex_visual_type,
                complex_visual_required=complex_visual_required,
                complex_visual_rationale=complex_visual_rationale,
                reference_context=reference_context,
                deterministic_feedback=critique_feedback,
            )
            try:
                current_stage = "visualization_crew"
                crew_execution = self._kickoff_acpx_visualization_crew(
                    task_title=task_title,
                    task_description=task_description,
                    planner_prompt=planner_prompt,
                    executor_prompt=base_executor_prompt,
                    critic_prompt=critic_prompt,
                    timeout_sec=effective_timeout,
                )
                planner_payload = dict(crew_execution.get("planner_payload") or {})
                executor_payload = dict(crew_execution.get("executor_payload") or {})
                critic_payload = dict(crew_execution.get("critic_payload") or {})
                planner_invocation = crew_execution["planner_invocation"]
                executor_invocation = crew_execution["executor_invocation"]
                critic_invocation = crew_execution["critic_invocation"]

                status = str(executor_payload.get("status", "")).strip().lower()
                summary = str(executor_payload.get("summary", "")).strip()
                methods = str(executor_payload.get("methods", "")).strip()
                explicit_error = str(executor_payload.get("error", "")).strip()
                key_results = self._uniq_str_list(executor_payload.get("key_results") or [])
                raw_artifacts = executor_payload.get("artifacts") or []
                if isinstance(raw_artifacts, str):
                    raw_artifacts = [raw_artifacts]
                artifacts = self._uniq_str_list(raw_artifacts if isinstance(raw_artifacts, list) else [])
                artifact_sync = self._sync_crewai_artifacts_to_output(artifacts)
                task_declared_artifacts = self._existing_task_declared_artifacts(
                    task_title=task_title,
                    task_description=task_description,
                )
                persisted_artifacts = self._uniq_str_list(
                    list(artifact_sync.persisted_artifacts) + task_declared_artifacts
                )
                synced_artifacts = self._uniq_str_list(
                    list(artifact_sync.synced_artifacts) + task_declared_artifacts
                )
                persisted_artifact_set = set(persisted_artifacts)
                missing_artifacts = [
                    path for path in artifact_sync.missing_artifacts if path not in persisted_artifact_set
                ]
                ensured_artifacts = self._ensure_required_visualization_artifacts(
                    planner_payload=planner_payload,
                    persisted_artifacts=persisted_artifacts,
                    synced_artifacts=synced_artifacts,
                )
                persisted_artifacts = list(ensured_artifacts["persisted_artifacts"])
                synced_artifacts = list(ensured_artifacts["synced_artifacts"])
                missing_required_paths = list(ensured_artifacts["missing_required_paths"])
                persisted_figures = [
                    path for path in persisted_artifacts if self._is_figure_like_path(path)
                ]
                missing_figures = [
                    path for path in missing_artifacts if self._is_figure_like_path(path)
                ]
                artifact_warnings: List[str] = []

                deterministic_critic_summary: Dict[str, Any] = {}
                if persisted_artifacts:
                    critic_task_description = task_description
                    if complex_contract_block:
                        critic_task_description = f"{task_description}\n\n{complex_contract_block}"
                    try:
                        deterministic_critic_summary = self._get_figure_critic().critique(
                            plot_family=plot_family or "comparison",
                            task_title=task_title,
                            task_description=critic_task_description,
                            artifacts=persisted_artifacts,
                            structured_results_summary="\n".join(key_results) or methods or summary,
                            reference_summary=reference_context.get("reference_summary"),
                            figure_planner_spec=str(reference_context.get("figure_planner_spec") or ""),
                            output_dir=Path(self.output_dir),
                        ).as_dict()
                    except Exception as exc:
                        logger.warning("Deterministic figure critic skipped for ACPX visualization node: %s", exc)
                        deterministic_critic_summary = {
                            "critic_issues": [f"Figure critic unavailable: {exc}"],
                            "revised_plot_spec": "",
                            "retry_recommended": False,
                        }

                attempt_debug.append(
                    {
                        "attempt": attempt,
                        "planner_payload": planner_payload,
                        "executor_payload": executor_payload,
                        "critic_payload": critic_payload,
                        "crew_output_text": self._hard_truncate_text(
                            str(crew_execution.get("crew_output_text") or ""),
                            max_chars=50000,
                        ),
                        "planner_trace": self._acpx_backend_trace(
                            invocation=planner_invocation,
                            stage="visualization_planner",
                        ),
                        "executor_trace": self._acpx_backend_trace(
                            invocation=executor_invocation,
                            stage="visualization_executor",
                        ),
                        "critic_trace": self._acpx_backend_trace(
                            invocation=critic_invocation,
                            stage="visualization_critic",
                        ),
                        "deterministic_critic_summary": deterministic_critic_summary,
                        "persisted_artifacts": list(persisted_artifacts),
                        "synced_artifacts": list(synced_artifacts),
                        "missing_artifacts": list(missing_artifacts),
                        "task_declared_artifacts": list(task_declared_artifacts),
                        "missing_required_paths": list(missing_required_paths),
                    }
                )

                failed = status in {"failed", "fail", "error"}
                if explicit_error:
                    failed = True
                if not failed and not persisted_figures:
                    failed = True
                    explicit_error = "Visualization node did not persist any figure artifacts under the workspace output."
                if missing_artifacts:
                    if persisted_figures and not missing_figures:
                        artifact_warnings.append(
                            "Visualization node reported auxiliary artifacts that were not found on disk: "
                            + ", ".join(missing_artifacts[:8])
                        )
                    else:
                        failed = True
                        explicit_error = (
                            "Visualization node reported artifacts that were not found on disk: "
                            + ", ".join(missing_artifacts[:8])
                        )
                if missing_required_paths:
                    failed = True
                    explicit_error = (
                        "Visualization node did not provide required canonical figure outputs: "
                        + ", ".join(missing_required_paths[:8])
                    )

                merged_retry = bool(
                    critic_payload.get("retry_recommended")
                    or deterministic_critic_summary.get("retry_recommended")
                )
                deterministic_retry = bool(deterministic_critic_summary.get("retry_recommended"))
                critic_issues = self._uniq_str_list(list(critic_payload.get("critic_issues") or []))
                critic_summary = str(critic_payload.get("summary") or "").strip()
                deterministic_issues = self._uniq_str_list(
                    list(deterministic_critic_summary.get("critic_issues") or [])
                )
                deterministic_summary = str(deterministic_critic_summary.get("summary") or "").strip()
                if (
                    merged_retry
                    and not missing_required_paths
                    and not deterministic_retry
                    and self._critic_feedback_is_path_only(critic_summary, critic_issues)
                ):
                    merged_retry = False
                if (
                    merged_retry
                    and not failed
                    and persisted_figures
                    and not missing_required_paths
                    and self._critic_feedback_is_false_missing_artifact_claim(
                        summary="\n".join(
                            item for item in [critic_summary, deterministic_summary] if item
                        ),
                        issues=self._uniq_str_list(critic_issues + deterministic_issues),
                        planner_payload=planner_payload,
                        persisted_artifacts=persisted_artifacts,
                    )
                ):
                    merged_retry = False
                    deterministic_critic_summary["retry_recommended"] = False
                    warning_text = (
                        "Accepted visualization artifacts after local filesystem validation; "
                        "the LLM critic reported missing paths/source files that were already verified."
                    )
                    artifact_warnings.append(warning_text)
                    critic_payload["warnings"] = self._uniq_str_list(
                        list(critic_payload.get("warnings") or []) + [warning_text]
                    )
                    critic_payload["retry_recommended"] = False
                if (
                    merged_retry
                    and (plot_family or "").strip().lower() == "distribution"
                    and self._critic_feedback_is_single_category_distribution_only(
                        critic_summary,
                        critic_issues,
                    )
                    and self._results_indicate_single_category_distribution()
                ):
                    merged_retry = False
                    deterministic_critic_summary["retry_recommended"] = False
                    artifact_warnings.append(
                        "Accepted a single-category distribution figure because upstream results contain only one category."
                    )
                if (
                    merged_retry
                    and not failed
                    and persisted_figures
                    and not missing_required_paths
                    and not deterministic_retry
                    and self._critic_feedback_is_nonfatal_visual_revision(critic_summary, critic_issues)
                ):
                    merged_retry = False
                    deterministic_critic_summary["retry_recommended"] = False
                    downgraded_issues = self._uniq_str_list(
                        critic_issues
                        + list(deterministic_critic_summary.get("critic_issues") or [])
                    )
                    warning_text = (
                        "Accepted visualization figure pack with non-fatal reviewer suggestions: "
                        + "; ".join(downgraded_issues[:4] or [critic_summary])
                    )
                    artifact_warnings.append(warning_text)
                    critic_payload["warnings"] = self._uniq_str_list(
                        list(critic_payload.get("warnings") or []) + [warning_text]
                    )
                    critic_payload["retry_recommended"] = False
                if failed:
                    last_error = explicit_error or summary or "Visualization ACPX execution reported failure."
                    category = self._categorize_crewai_code_error(last_error)
                elif merged_retry:
                    category = ExecutionErrorCategory.RUNTIME
                    combined_issues = self._uniq_str_list(
                        critic_issues
                        + list(deterministic_critic_summary.get("critic_issues") or [])
                    )
                    revised_spec = str(critic_payload.get("revised_plot_spec") or "").strip()
                    deterministic_guidance = self._build_figure_critic_retry_guidance(
                        deterministic_critic_summary
                    )
                    last_error = (
                        "Visualization critique requested a redraw: "
                        + "; ".join(combined_issues[:4] or ["reviewer requested revision"])
                    )
                    repair_critique_summary = {
                        "critic_issues": combined_issues,
                        "issue_flags": self._uniq_str_list(
                            list(deterministic_critic_summary.get("issue_flags") or [])
                            + list(critic_payload.get("issue_flags") or [])
                        ),
                        "visual_audits": list(deterministic_critic_summary.get("visual_audits") or []),
                        "reviewed_figure_paths": self._uniq_str_list(
                            list(deterministic_critic_summary.get("reviewed_figure_paths") or [])
                            + list(critic_payload.get("approved_artifacts") or [])
                            + persisted_figures
                        ),
                        "retry_recommended": True,
                        "revised_plot_spec": "\n".join(
                            part
                            for part in [
                                revised_spec,
                                str(deterministic_critic_summary.get("revised_plot_spec") or "").strip(),
                            ]
                            if part
                        ),
                    }
                    base_critique_feedback = "\n".join(
                        part
                        for part in [
                            revised_spec,
                            deterministic_guidance,
                            "\n".join(f"- {item}" for item in combined_issues[:8]),
                        ]
                        if str(part or "").strip()
                    )
                    repair_event = self._snapshot_visual_repair_artifacts(
                        task_title=task_title,
                        attempt=attempt,
                        phase="before_redraw_request",
                        artifacts=persisted_artifacts,
                        critique_summary=repair_critique_summary,
                    )
                    visual_repair_events.append(repair_event)
                    repair_context = self._build_visual_repair_context_block(
                        task_title=task_title,
                        persisted_artifacts=persisted_artifacts,
                        critique_summary=repair_critique_summary,
                        repair_event=repair_event,
                    )
                    visual_repair_manifest_rel = self._write_visual_repair_history_manifest(
                        task_title=task_title,
                        events=visual_repair_events,
                    )
                    critique_feedback = "\n\n".join(
                        part for part in [base_critique_feedback, repair_context] if str(part or "").strip()
                    )
                else:
                    if visual_repair_events:
                        visual_repair_events.append(
                            self._snapshot_visual_repair_artifacts(
                                task_title=task_title,
                                attempt=attempt,
                                phase="after_success",
                                artifacts=persisted_artifacts,
                                critique_summary=deterministic_critic_summary or critic_payload or {},
                            )
                        )
                        visual_repair_manifest_rel = self._write_visual_repair_history_manifest(
                            task_title=task_title,
                            events=visual_repair_events,
                        )
                        if visual_repair_manifest_rel:
                            artifact_warnings.append(
                                f"Visual audit repair history recorded at {visual_repair_manifest_rel}"
                            )
                    backend_trace = self._acpx_backend_trace(
                        invocation=executor_invocation,
                        stage="visualization_executor",
                        extra={
                            "analysis_mode": "visualization",
                            "plot_family": plot_family or None,
                            "visual_goal": visual_goal or None,
                            "visualization_role": visualization_role or None,
                            "figure_budget": figure_budget,
                            "figure_intent": figure_intent or None,
                            "complex_visual_type": complex_visual_type or None,
                            "complex_visual_required": bool(complex_visual_required),
                            "complex_visual_rationale": complex_visual_rationale or None,
                            "planner_payload": planner_payload,
                            "figure_plans": list(planner_payload.get("figure_plans") or []),
                            "critic_payload": critic_payload,
                            "deterministic_critic_summary": deterministic_critic_summary or None,
                            "reported_artifacts": list(artifacts),
                            "persisted_artifacts": list(persisted_artifacts),
                            "synced_artifacts": list(synced_artifacts),
                            "missing_artifacts": list(missing_artifacts),
                            "missing_required_paths": list(missing_required_paths),
                            "artifact_warnings": list(artifact_warnings),
                            "visual_repair_history": visual_repair_manifest_rel,
                            "debug_trace": {"attempts": list(attempt_debug)},
                        },
                    )
                    result_lines = [
                        f"Summary: {summary}" if summary else "",
                        f"Methods: {methods}" if methods else "",
                        "Planner Notes:",
                        *[f"- {x}" for x in list(planner_payload.get("implementation_notes") or [])[:8]],
                    ]
                    if key_results:
                        result_lines.append("Key Results:")
                        result_lines.extend([f"- {x}" for x in key_results])
                    if persisted_artifacts:
                        result_lines.append("Artifacts:")
                        result_lines.extend([f"- {x}" for x in persisted_artifacts])
                    if artifact_warnings:
                        result_lines.append("Warnings:")
                        result_lines.extend([f"- {x}" for x in artifact_warnings])
                    if critic_payload.get("summary"):
                        result_lines.append(f"Critic Verdict: {critic_payload.get('summary')}")
                    return TaskExecutionResult(
                        task_type=TaskType.ANALYSIS,
                        success=True,
                        summary=summary or "Visualization node completed successfully.",
                        final_code=None,
                        code_description=methods or "Executed by ACPX visualization runner.",
                        code_output=self._hard_truncate_text("\n".join([x for x in result_lines if x]), max_chars=120000),
                        total_attempts=attempt,
                        has_visualization=True,
                        visualization_purpose=visual_goal or task_title,
                        visualization_analysis="\n".join(key_results) if key_results else None,
                        retry_error_categories=[item.get("category", ExecutionErrorCategory.UNKNOWN.value) for item in retry_history],
                        retry_actions=retry_actions,
                        retry_error_history=retry_history,
                        skill_selection=skill_trace,
                        code_backend="acpx",
                        backend_trace=backend_trace,
                        execution_mode=execution_mode,
                        timeout_seconds_effective=effective_timeout,
                        timeout_decision=timeout_decision,
                    )

                action = self._resolve_crewai_code_retry_action(
                    policy=retry_policy,
                    category=category,
                    attempt=attempt,
                )
                attempt_record = {
                    "attempt": str(attempt),
                    "category": category.value,
                    "error": self._hard_truncate_text(last_error, max_chars=5000),
                    "timeout_seconds": str(effective_timeout),
                    "action": action.value,
                }
                if category == ExecutionErrorCategory.TIMEOUT:
                    next_timeout = self._next_timeout_from_ladder(effective_timeout, timeout_ladder)
                    if next_timeout and next_timeout > effective_timeout:
                        attempt_record["timeout_escalated_to"] = str(next_timeout)
                        effective_timeout = next_timeout
                retry_history.append(attempt_record)
                retry_actions.append(action.value)
                last_category = category
                if action == RetryAction.STOP:
                    break
                if not critique_feedback:
                    critique_feedback = self._build_acpx_retry_guidance(
                        category=category,
                        error_text=last_error,
                        timeout_sec=effective_timeout,
                    )
            except Exception as exc:
                invocation_bundle = getattr(exc, "acpx_invocations", None)
                planner_invocation = None
                executor_invocation = None
                critic_invocation = None
                if isinstance(invocation_bundle, dict):
                    planner_invocation = invocation_bundle.get("planner")
                    executor_invocation = invocation_bundle.get("executor")
                    critic_invocation = invocation_bundle.get("critic")
                last_error = f"{current_stage}: {exc}"
                category = self._categorize_crewai_code_error(last_error)
                attempt_debug.append(
                    {
                        "attempt": attempt,
                        "stage": current_stage,
                        "exception": self._hard_truncate_text(last_error, max_chars=8000),
                        "timeout_seconds": int(effective_timeout),
                        "planner_raw_response": (
                            self._hard_truncate_text(
                                str(
                                    getattr(planner_invocation, "text", "")
                                    or getattr(planner_invocation, "stdout", "")
                                    or ""
                                ),
                                max_chars=50000,
                            )
                            if planner_invocation is not None
                            else ""
                        ),
                        "executor_raw_response": (
                            self._hard_truncate_text(
                                str(
                                    getattr(executor_invocation, "text", "")
                                    or getattr(executor_invocation, "stdout", "")
                                    or ""
                                ),
                                max_chars=50000,
                            )
                            if executor_invocation is not None
                            else ""
                        ),
                        "critic_raw_response": (
                            self._hard_truncate_text(
                                str(
                                    getattr(critic_invocation, "text", "")
                                    or getattr(critic_invocation, "stdout", "")
                                    or ""
                                ),
                                max_chars=50000,
                            )
                            if critic_invocation is not None
                            else ""
                        ),
                        "planner_trace": (
                            self._acpx_backend_trace(
                                invocation=planner_invocation,
                                stage="visualization_planner",
                            )
                            if planner_invocation is not None
                            else None
                        ),
                        "executor_trace": (
                            self._acpx_backend_trace(
                                invocation=executor_invocation,
                                stage="visualization_executor",
                            )
                            if executor_invocation is not None
                            else None
                        ),
                        "critic_trace": (
                            self._acpx_backend_trace(
                                invocation=critic_invocation,
                                stage="visualization_critic",
                            )
                            if critic_invocation is not None
                            else None
                        ),
                    }
                )
                action = self._resolve_crewai_code_retry_action(
                    policy=retry_policy,
                    category=category,
                    attempt=attempt,
                )
                attempt_record = {
                    "attempt": str(attempt),
                    "category": category.value,
                    "error": self._hard_truncate_text(last_error, max_chars=5000),
                    "timeout_seconds": str(effective_timeout),
                    "action": action.value,
                    "stage": current_stage,
                }
                if category == ExecutionErrorCategory.TIMEOUT:
                    next_timeout = self._next_timeout_from_ladder(effective_timeout, timeout_ladder)
                    if next_timeout and next_timeout > effective_timeout:
                        attempt_record["timeout_escalated_to"] = str(next_timeout)
                        effective_timeout = next_timeout
                retry_history.append(attempt_record)
                retry_actions.append(action.value)
                last_category = category
                if action == RetryAction.STOP:
                    break
                critique_feedback = self._build_acpx_retry_guidance(
                    category=category,
                    error_text=last_error,
                    timeout_sec=effective_timeout,
                )
                continue

        backend_trace = {
            "backend": "acpx",
            "executor_agent": str(getattr(self, "acpx_agent_name", None) or os.getenv("ACPX_AGENT") or "codex"),
            "stage": "visualization_executor",
            "analysis_mode": "visualization",
            "plot_family": plot_family or None,
            "visual_goal": visual_goal or None,
            "visualization_role": visualization_role or None,
            "figure_budget": figure_budget,
            "figure_intent": figure_intent or None,
            "complex_visual_type": complex_visual_type or None,
            "complex_visual_required": bool(complex_visual_required),
            "complex_visual_rationale": complex_visual_rationale or None,
            "workspace_dir": self._code_workspace_directory(),
            "output_dir": str(Path(self.output_dir).resolve()),
            "retry_history": list(retry_history),
            "debug_trace": {"attempts": list(attempt_debug)},
        }
        stop_reason = (
            f"Visualization node failed after {len(retry_history)} attempt(s): "
            f"{self._hard_truncate_text(last_error, max_chars=2000)}"
        )
        return TaskExecutionResult(
            task_type=TaskType.ANALYSIS,
            success=False,
            summary="Visualization node failed.",
            final_code=None,
            code_description="ACPX visualization execution failed.",
            code_error=self._hard_truncate_text(last_error, max_chars=8000),
            total_attempts=len(retry_history),
            has_visualization=False,
            error_message=stop_reason,
            error_category=last_category.value,
            recommended_retry_action=retry_actions[-1] if retry_actions else RetryAction.STOP.value,
            retry_error_categories=[item.get("category", ExecutionErrorCategory.UNKNOWN.value) for item in retry_history],
            retry_actions=retry_actions,
            retry_stop_reason=stop_reason,
            retry_error_history=retry_history,
            skill_selection=skill_trace,
            code_backend="acpx",
            backend_trace=backend_trace,
            execution_mode=execution_mode,
            timeout_seconds_effective=effective_timeout,
            timeout_decision=timeout_decision,
        )

    def _execute_code_task_acpx(
        self,
        task_title: str,
        task_description: str,
        subtask_results: str = "",
        gathered_info: str = "",
        is_visualization: bool = False,
        execution_profile: Optional[Dict[str, Any]] = None,
    ) -> TaskExecutionResult:
        profile = execution_profile if isinstance(execution_profile, dict) else {}
        analysis_contract = self._resolve_analysis_contract(
            task_title=task_title,
            task_description=task_description,
            is_visualization=is_visualization,
            execution_profile=profile,
        )
        analysis_mode = str(analysis_contract.get("analysis_mode") or "").strip().lower()
        fast_visualization_mode = (
            analysis_mode == "visualization"
            and self._acpx_fast_visualization_enabled()
        )
        if analysis_mode == "visualization" and not fast_visualization_mode:
            return self._execute_visualization_task_acpx(
                task_title=task_title,
                task_description=task_description,
                subtask_results=subtask_results,
                gathered_info=gathered_info,
                execution_profile=profile,
                analysis_contract=analysis_contract,
            )
        is_visualization = bool(analysis_mode == "visualization")

        timeout_decision = (
            dict(profile.get("timeout_decision"))
            if isinstance(profile.get("timeout_decision"), dict)
            else None
        )
        execution_mode = str(profile.get("execution_mode", "foreground")).strip().lower()
        if execution_mode not in {"foreground", "background"}:
            execution_mode = "foreground"

        max_attempts = self._crewai_code_max_attempts()
        retry_policy = self._build_crewai_code_retry_policy(max_attempts=max_attempts)
        max_attempts = retry_policy.max_attempts
        results_dir = self._crewai_results_path()
        scripts_dir = Path(self.output_dir) / "scripts"
        try:
            results_dir.mkdir(parents=True, exist_ok=True)
            scripts_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            logger.warning(
                "Failed to prepare ACPX artifact directories (%s, %s): %s",
                results_dir,
                scripts_dir,
                exc,
            )

        profile_timeout = self._parse_positive_int(
            str((timeout_decision or {}).get("approved_timeout_sec", ""))
        )
        default_timeout = self._acpx_node_timeout_sec(
            profile_timeout=profile_timeout,
            fallback=self._crewai_code_timeout_sec(),
            minimum=60,
        )
        max_timeout = self._parse_positive_int_env("CODE_EXEC_TIMEOUT_MAX_SEC") or default_timeout
        if max_timeout < default_timeout:
            max_timeout = default_timeout
        timeout_ladder = self._build_timeout_ladder(
            default_timeout=default_timeout,
            max_timeout=max_timeout,
        )
        effective_timeout = timeout_ladder[0] if timeout_ladder else default_timeout

        retry_history: List[Dict[str, str]] = []
        retry_actions: List[str] = []
        attempt_debug: List[Dict[str, Any]] = []
        last_error = ""
        last_raw = ""
        last_category = ExecutionErrorCategory.UNKNOWN
        retry_guidance = ""
        critic_retry_count = 0
        critic_retry_limit = self._parse_positive_int_env("FIGURE_CRITIC_MAX_REPAIRS")
        if critic_retry_limit is None:
            critic_retry_limit = max(1, max_attempts - 1)
        critic_retry_limit = max(1, min(int(critic_retry_limit), max(1, max_attempts - 1)))
        visual_repair_events: List[Dict[str, Any]] = []
        visual_repair_manifest_rel: Optional[str] = None

        selected_skill_ids, skill_injection, skill_trace = self._select_skill_injection(
            task_title=task_title,
            task_description=task_description,
            task_type=TaskType.ANALYSIS,
            is_visualization=is_visualization,
        )
        if selected_skill_ids:
            logger.info(
                "Applying skill injection for ACPX analysis task | task=%s | skills=%s",
                task_title,
                ", ".join(selected_skill_ids),
            )

        reuse_plan = self._select_structured_reuse_plan(
            task_title=task_title,
            task_description=task_description,
            subtask_results=subtask_results,
            is_visualization=is_visualization,
        )
        plotting_requested = bool(
            self._is_plotting_task(
                task_title=task_title,
                task_description=task_description,
                is_visualization=is_visualization,
            )
        )
        contract_plot_family = str(
            analysis_contract.get("plot_family") or profile.get("plot_family") or ""
        ).strip().lower()
        complex_visual_type = self._normalize_complex_visual_type(
            analysis_contract.get("complex_visual_type") or profile.get("complex_visual_type")
        )
        complex_visual_required = analysis_contract.get(
            "complex_visual_required",
            profile.get("complex_visual_required"),
        )
        if complex_visual_required is None:
            complex_visual_required = bool(complex_visual_type)
        elif isinstance(complex_visual_required, str):
            complex_visual_required = complex_visual_required.strip().lower() in {"1", "true", "yes", "on"}
        else:
            complex_visual_required = bool(complex_visual_required)
        complex_visual_rationale = str(
            analysis_contract.get("complex_visual_rationale")
            or profile.get("complex_visual_rationale")
            or ""
        ).strip()
        plot_family = (
            contract_plot_family
            or self._infer_plot_family(
                task_title=task_title,
                task_description=task_description,
                subtask_results=subtask_results,
            )
            if plotting_requested
            else ""
        )
        if plotting_requested and complex_visual_type:
            complex_family = self._plot_family_for_complex_visual_type(complex_visual_type)
            if complex_family and plot_family not in self._COMPLEX_VISUAL_PLOT_FAMILIES:
                plot_family = complex_family
        reference_context = self._prepare_figure_reference_context(
            task_title=task_title,
            task_description=task_description,
            subtask_results=subtask_results,
            plot_family=plot_family,
            is_visualization=plotting_requested,
        )
        base_prompt = self._build_acpx_execution_prompt(
            task_title=task_title,
            task_description=task_description,
            subtask_results=subtask_results,
            gathered_info=gathered_info,
            skill_context=skill_injection,
            is_visualization=plotting_requested,
            reuse_plan=reuse_plan,
            figure_reference_block=str(reference_context.get("reference_prompt_block") or ""),
            figure_planner_spec=str(reference_context.get("figure_planner_spec") or ""),
        )
        if plotting_requested:
            base_prompt = (
                f"{base_prompt}\n\n"
                f"## Figure Style Contract\n{self._scientific_color_style_contract()}"
            )
            complex_contract_block = self._complex_visual_contract_block(
                complex_visual_type=complex_visual_type,
                complex_visual_required=complex_visual_required,
                complex_visual_rationale=complex_visual_rationale,
            )
            if complex_contract_block:
                base_prompt = (
                    f"{base_prompt}\n\n{complex_contract_block}\n"
                    "Keep the existing analysis/code foundation and modify only the needed plotting logic. "
                    "Do not satisfy this with a generic grouped comparison chart."
                )

        for attempt in range(1, max_attempts + 1):
            prompt = base_prompt
            if last_error and attempt > 1:
                prompt += "\n\n## Previous Attempt Failed\n"
                prompt += f"- Category: {last_category.value}\n"
                prompt += (
                    f"- Error: {self._hard_truncate_text(last_error, max_chars=3000)}\n"
                    "- Retry with a corrected approach. Keep output JSON-only."
                )
                if retry_guidance:
                    prompt += f"\n\n{retry_guidance}"

            invocation: Optional[ACPXInvocationResult] = None
            raw_response = ""
            try:
                crew_execution = self._kickoff_acpx_analysis_crew(
                    prompt=prompt,
                    timeout_sec=effective_timeout,
                    task_title=task_title,
                    task_description=task_description,
                    expected_output=(
                        "Return one JSON object with fields status, summary, methods, artifacts, "
                        "key_results, warnings, and error."
                    ),
                )
                invocation = crew_execution["invocation"]
                raw_response = str(crew_execution.get("crew_output_text") or invocation.text or "").strip()
                last_raw = raw_response
                parsed = dict(crew_execution.get("payload") or {})

                status = str(parsed.get("status", "")).strip().lower()
                summary = str(parsed.get("summary", "")).strip()
                methods = str(parsed.get("methods", "")).strip()
                explicit_error = str(parsed.get("error", "")).strip()
                key_results = self._uniq_str_list(parsed.get("key_results") or [])
                warnings = self._uniq_str_list(parsed.get("warnings") or [])

                raw_artifacts = parsed.get("artifacts") or []
                if isinstance(raw_artifacts, str):
                    raw_artifacts = [raw_artifacts]
                artifacts: List[str] = []
                if isinstance(raw_artifacts, list):
                    for item in raw_artifacts:
                        normalized = self._normalize_path_text(str(item))
                        if normalized:
                            artifacts.append(normalized)
                artifacts = self._uniq_str_list(artifacts)
                artifact_sync = self._sync_crewai_artifacts_to_output(artifacts)
                task_declared_artifacts = self._existing_task_declared_artifacts(
                    task_title=task_title,
                    task_description=task_description,
                )
                persisted_artifacts = self._uniq_str_list(
                    list(artifact_sync.persisted_artifacts) + task_declared_artifacts
                )
                synced_artifacts = self._uniq_str_list(
                    list(artifact_sync.synced_artifacts) + task_declared_artifacts
                )
                persisted_artifact_set = set(persisted_artifacts)
                missing_artifacts = [
                    path for path in artifact_sync.missing_artifacts if path not in persisted_artifact_set
                ]
                artifact_warnings: List[str] = []
                content_validation_issues = self._validate_acpx_analysis_artifact_content(
                    task_title=task_title,
                    task_description=task_description,
                    persisted_artifacts=persisted_artifacts,
                )
                attempt_debug.append(
                    {
                        "attempt": attempt,
                        "prompt": prompt,
                        "raw_response": raw_response,
                        "acpx_raw_response": self._hard_truncate_text(invocation.text, max_chars=50000),
                        "parsed_response": parsed,
                        "reported_artifacts": list(artifacts),
                        "persisted_artifacts": list(persisted_artifacts),
                        "synced_artifacts": list(synced_artifacts),
                        "missing_artifacts": list(missing_artifacts),
                        "task_declared_artifacts": list(task_declared_artifacts),
                        "content_validation_issues": list(content_validation_issues),
                        "summary": summary,
                        "methods": methods,
                        "warnings": list(warnings),
                        "key_results": list(key_results),
                        "acpx_trace": self._acpx_backend_trace(
                            invocation=invocation,
                            stage="analysis_executor",
                        ),
                    }
                )

                failed = status in {"failed", "fail", "error"}
                if explicit_error:
                    failed = True
                if not failed and not persisted_artifacts:
                    failed = True
                    explicit_error = (
                        "ACPX artifact persistence validation failed. No files were persisted "
                        "under the workspace output/results or output/scripts directories."
                    )
                if not failed and content_validation_issues:
                    failed = True
                    explicit_error = (
                        "ACPX artifact content validation failed: "
                        + "; ".join(content_validation_issues[:4])
                        + " Check parsing, chromosome naming, joins/overlaps, and aggregation before reporting success."
                    )
                if missing_artifacts:
                    if persisted_artifacts:
                        artifact_warnings.append(
                            "ACPX reported additional artifacts that were not found on disk: "
                            + ", ".join(missing_artifacts[:8])
                        )
                    else:
                        failed = True
                        explicit_error = (
                            "ACPX artifact persistence validation failed. Reported files were "
                            f"not found on disk: {', '.join(missing_artifacts[:8])}"
                        )
                warnings = self._uniq_str_list(warnings + artifact_warnings)
                if (
                    fast_visualization_mode
                    and not failed
                    and not any(self._is_figure_like_path(path) for path in persisted_artifacts)
                ):
                    failed = True
                    explicit_error = (
                        "Fast visualization mode requires at least one verified figure artifact."
                    )

                if failed:
                    last_error = explicit_error or summary or "ACPX analysis agent reported failure."
                    category = self._categorize_crewai_code_error(last_error)
                    action = self._resolve_crewai_code_retry_action(
                        policy=retry_policy,
                        category=category,
                        attempt=attempt,
                    )
                    attempt_record: Dict[str, str] = {
                        "attempt": str(attempt),
                        "category": category.value,
                        "error": self._hard_truncate_text(last_error, max_chars=5000),
                        "timeout_seconds": str(effective_timeout),
                        "action": action.value,
                    }
                    if category == ExecutionErrorCategory.TIMEOUT:
                        next_timeout = self._next_timeout_from_ladder(effective_timeout, timeout_ladder)
                        if next_timeout and next_timeout > effective_timeout:
                            attempt_record["timeout_escalated_to"] = str(next_timeout)
                            effective_timeout = next_timeout
                    retry_history.append(attempt_record)
                    retry_actions.append(action.value)
                    last_category = category
                    if action == RetryAction.STOP:
                        break
                    retry_guidance = self._build_acpx_retry_guidance(
                        category=category,
                        error_text=last_error,
                        timeout_sec=effective_timeout,
                    )
                    continue

                figure_critic_summary: Dict[str, Any] = {}
                if bool(
                    is_visualization
                    or any(self._is_figure_like_path(path) for path in persisted_artifacts)
                ):
                    critic_task_description = task_description
                    if plotting_requested:
                        complex_contract_block_for_critic = self._complex_visual_contract_block(
                            complex_visual_type=complex_visual_type,
                            complex_visual_required=complex_visual_required,
                            complex_visual_rationale=complex_visual_rationale,
                        )
                        if complex_contract_block_for_critic:
                            critic_task_description = f"{task_description}\n\n{complex_contract_block_for_critic}"
                    try:
                        figure_critic_summary = self._get_figure_critic().critique(
                            plot_family=plot_family,
                            task_title=task_title,
                            task_description=critic_task_description,
                            artifacts=persisted_artifacts,
                            structured_results_summary="\n".join(key_results) or methods or summary,
                            reference_summary=reference_context.get("reference_summary"),
                            figure_planner_spec=str(reference_context.get("figure_planner_spec") or ""),
                            output_dir=Path(self.output_dir),
                        ).as_dict()
                    except Exception as exc:
                        logger.warning("Figure critic skipped after successful ACPX plot generation: %s", exc)
                        figure_critic_summary = {
                            "critic_issues": [f"Figure critic unavailable: {exc}"],
                            "revised_plot_spec": "",
                            "retry_recommended": False,
                        }

                if figure_critic_summary.get("retry_recommended"):
                    last_error = (
                        "Figure critique requested a redraw: "
                        + "; ".join(list(figure_critic_summary.get("critic_issues") or [])[:4])
                    )
                    category = ExecutionErrorCategory.RUNTIME
                    repair_event = self._snapshot_visual_repair_artifacts(
                        task_title=task_title,
                        attempt=attempt,
                        phase="before_redraw_request",
                        artifacts=persisted_artifacts,
                        critique_summary=figure_critic_summary,
                    )
                    visual_repair_events.append(repair_event)
                    if critic_retry_count >= critic_retry_limit or attempt >= max_attempts:
                        visual_repair_manifest_rel = self._write_visual_repair_history_manifest(
                            task_title=task_title,
                            events=visual_repair_events,
                        )
                        attempt_record = {
                            "attempt": str(attempt),
                            "category": category.value,
                            "error": self._hard_truncate_text(last_error, max_chars=5000),
                            "timeout_seconds": str(effective_timeout),
                            "action": RetryAction.STOP.value,
                            "source": "figure_critic",
                        }
                        if visual_repair_manifest_rel:
                            attempt_record["visual_repair_history"] = visual_repair_manifest_rel
                        retry_history.append(attempt_record)
                        retry_actions.append(RetryAction.STOP.value)
                        last_category = category
                        break

                    critic_retry_count += 1
                    attempt_record = {
                        "attempt": str(attempt),
                        "category": category.value,
                        "error": self._hard_truncate_text(last_error, max_chars=5000),
                        "timeout_seconds": str(effective_timeout),
                        "action": RetryAction.RETHINK.value,
                        "source": "figure_critic",
                    }
                    retry_guidance = self._build_acpx_retry_guidance(
                        category=category,
                        error_text=last_error,
                        timeout_sec=effective_timeout,
                    )
                    critic_guidance = self._build_figure_critic_retry_guidance(figure_critic_summary)
                    repair_context = self._build_visual_repair_context_block(
                        task_title=task_title,
                        persisted_artifacts=persisted_artifacts,
                        critique_summary=figure_critic_summary,
                        repair_event=repair_event,
                    )
                    visual_repair_manifest_rel = self._write_visual_repair_history_manifest(
                        task_title=task_title,
                        events=visual_repair_events,
                    )
                    if visual_repair_manifest_rel:
                        attempt_record["visual_repair_history"] = visual_repair_manifest_rel
                    retry_history.append(attempt_record)
                    retry_actions.append(RetryAction.RETHINK.value)
                    last_category = category
                    if critic_guidance:
                        retry_guidance = f"{retry_guidance}\n\n{critic_guidance}" if retry_guidance else critic_guidance
                    if repair_context:
                        retry_guidance = f"{retry_guidance}\n\n{repair_context}" if retry_guidance else repair_context
                    continue

                if visual_repair_events:
                    visual_repair_events.append(
                        self._snapshot_visual_repair_artifacts(
                            task_title=task_title,
                            attempt=attempt,
                            phase="after_success",
                            artifacts=persisted_artifacts,
                            critique_summary=figure_critic_summary or {},
                        )
                    )
                    visual_repair_manifest_rel = self._write_visual_repair_history_manifest(
                        task_title=task_title,
                        events=visual_repair_events,
                    )
                    if visual_repair_manifest_rel:
                        warnings = self._uniq_str_list(
                            warnings
                            + [f"Visual audit repair history recorded at {visual_repair_manifest_rel}"]
                        )

                backend_trace = self._acpx_backend_trace(
                    invocation=invocation,
                    stage="analysis_executor",
                    extra={
                        "analysis_mode": "visualization_fast" if fast_visualization_mode else "general",
                        "fast_visualization_mode": bool(fast_visualization_mode),
                        "max_attempts": max_attempts,
                        "attempt_used": attempt,
                        "timeout_ladder": [int(x) for x in timeout_ladder],
                        "structured_reuse_mode": reuse_plan.mode,
                        "structured_reuse_paths": list(reuse_plan.upstream_structured_paths[:12]),
                        "plot_prompt_requested": bool(plotting_requested),
                        "plot_family": plot_family or None,
                        "complex_visual_type": complex_visual_type or None,
                        "complex_visual_required": bool(complex_visual_required),
                        "complex_visual_rationale": complex_visual_rationale or None,
                        "reference_ids": list(reference_context.get("reference_ids") or []),
                        "reference_summary": list(reference_context.get("reference_summary") or []),
                        "figure_critic_summary": figure_critic_summary or None,
                        "reported_artifacts": list(artifacts),
                        "persisted_artifacts": list(persisted_artifacts),
                        "synced_artifacts": list(synced_artifacts),
                        "missing_artifacts": list(missing_artifacts),
                        "visual_repair_history": visual_repair_manifest_rel,
                        "debug_trace": {
                            "base_prompt": base_prompt,
                            "attempts": list(attempt_debug),
                        },
                    },
                )

                has_visualization = bool(
                    is_visualization
                    or any(self._is_figure_like_path(path) for path in persisted_artifacts)
                )
                result_lines: List[str] = []
                if summary:
                    result_lines.append(f"Summary: {summary}")
                if methods:
                    result_lines.append(f"Methods: {methods}")
                if key_results:
                    result_lines.append("Key Results:")
                    result_lines.extend([f"- {x}" for x in key_results])
                if persisted_artifacts:
                    result_lines.append("Artifacts:")
                    result_lines.extend([f"- {x}" for x in persisted_artifacts])
                if synced_artifacts:
                    result_lines.append("Synced Artifacts:")
                    result_lines.extend([f"- {x}" for x in synced_artifacts])
                if warnings:
                    result_lines.append("Warnings:")
                    result_lines.extend([f"- {x}" for x in warnings])
                if raw_response:
                    result_lines.append("Raw Response:")
                    result_lines.append(self._hard_truncate_text(raw_response, max_chars=50000))

                return TaskExecutionResult(
                    task_type=TaskType.ANALYSIS,
                    success=True,
                    summary=summary or "Analysis node completed successfully.",
                    final_code=None,
                    code_description=methods or "Executed by ACPX analysis agent.",
                    code_output=self._hard_truncate_text("\n".join(result_lines), max_chars=120000),
                    code_error=None,
                    total_attempts=attempt,
                    has_visualization=has_visualization,
                    visualization_purpose=(task_title if has_visualization else None),
                    visualization_analysis=(
                        "\n".join(key_results) if (has_visualization and key_results) else None
                    ),
                    retry_error_categories=[
                        item.get("category", ExecutionErrorCategory.UNKNOWN.value)
                        for item in retry_history
                    ],
                    retry_actions=retry_actions,
                    retry_error_history=retry_history,
                    skill_selection=skill_trace,
                    code_backend="acpx",
                    backend_trace=backend_trace,
                    execution_mode=execution_mode,
                    timeout_seconds_effective=effective_timeout,
                    timeout_decision=timeout_decision,
                )
            except Exception as exc:
                invocation = invocation or getattr(exc, "acpx_invocation", None)
                invocation_text = ""
                invocation_parsed: Dict[str, Any] = {}
                if invocation is not None:
                    invocation_text = str(invocation.text or invocation.stdout or "").strip()
                    try:
                        invocation_parsed_model = self._coerce_acpx_output_from_invocation(invocation, NodeTaskOutput)
                        invocation_parsed = invocation_parsed_model.model_dump(mode="python")
                    except Exception:
                        invocation_parsed = {}
                last_error = str(exc)
                category = self._categorize_crewai_code_error(last_error)
                attempt_debug.append(
                    {
                        "attempt": attempt,
                        "timeout_seconds": int(effective_timeout),
                        "prompt": prompt,
                        "raw_response": self._hard_truncate_text(
                            raw_response or invocation_text,
                            max_chars=50000,
                        )
                        if (raw_response or invocation_text)
                        else "",
                        "parsed_response": invocation_parsed,
                        "reported_artifacts": [],
                        "persisted_artifacts": [],
                        "synced_artifacts": [],
                        "missing_artifacts": [],
                        "summary": "",
                        "methods": "",
                        "warnings": [],
                        "key_results": [],
                        "exception": self._hard_truncate_text(last_error, max_chars=8000),
                        "acpx_trace": (
                            self._acpx_backend_trace(
                                invocation=invocation,
                                stage="analysis_executor",
                            )
                            if invocation is not None
                            else None
                        ),
                    }
                )
                action = self._resolve_crewai_code_retry_action(
                    policy=retry_policy,
                    category=category,
                    attempt=attempt,
                )
                attempt_record = {
                    "attempt": str(attempt),
                    "category": category.value,
                    "error": self._hard_truncate_text(last_error, max_chars=5000),
                    "timeout_seconds": str(effective_timeout),
                    "action": action.value,
                }
                if category == ExecutionErrorCategory.TIMEOUT:
                    next_timeout = self._next_timeout_from_ladder(effective_timeout, timeout_ladder)
                    if next_timeout and next_timeout > effective_timeout:
                        attempt_record["timeout_escalated_to"] = str(next_timeout)
                        effective_timeout = next_timeout
                retry_history.append(attempt_record)
                retry_actions.append(action.value)
                last_category = category
                if action == RetryAction.STOP:
                    break
                retry_guidance = self._build_acpx_retry_guidance(
                    category=category,
                    error_text=last_error,
                    timeout_sec=effective_timeout,
                )
                continue

        backend_trace = {
            "backend": "acpx",
            "executor_agent": str(getattr(self, "acpx_agent_name", None) or os.getenv("ACPX_AGENT") or "codex"),
            "stage": "analysis_executor",
            "max_attempts": max_attempts,
            "attempt_used": len(retry_history),
            "timeout_ladder": [int(x) for x in timeout_ladder],
            "workspace_dir": self._code_workspace_directory(),
            "output_dir": str(Path(self.output_dir).resolve()),
            "debug_trace": {
                "base_prompt": base_prompt,
                "attempts": list(attempt_debug),
            },
        }
        last_action = retry_actions[-1] if retry_actions else RetryAction.STOP.value
        last_category_value = (
            retry_history[-1].get("category", ExecutionErrorCategory.UNKNOWN.value)
            if retry_history
            else ExecutionErrorCategory.UNKNOWN.value
        )
        stop_reason = (
            f"ACPX analysis agent failed after {len(retry_history)} attempt(s): "
            f"last_category={last_category_value}, last_action={last_action}. "
            f"{self._hard_truncate_text(last_error, max_chars=2000)}"
        )
        return TaskExecutionResult(
            task_type=TaskType.ANALYSIS,
            success=False,
            summary="Analysis node failed.",
            final_code=None,
            code_description="ACPX analysis execution failed.",
            code_output=self._hard_truncate_text(last_raw, max_chars=40000) if last_raw else None,
            code_error=self._hard_truncate_text(last_error, max_chars=8000),
            total_attempts=len(retry_history),
            has_visualization=False,
            visualization_purpose=None,
            visualization_analysis=None,
            error_message=stop_reason,
            error_category=last_category_value,
            recommended_retry_action=last_action,
            retry_error_categories=[
                item.get("category", ExecutionErrorCategory.UNKNOWN.value)
                for item in retry_history
            ],
            retry_actions=retry_actions,
            retry_stop_reason=stop_reason,
            retry_error_history=retry_history,
            skill_selection=skill_trace,
            code_backend="acpx",
            backend_trace=backend_trace,
            execution_mode=execution_mode,
            timeout_seconds_effective=effective_timeout,
            timeout_decision=timeout_decision,
        )
