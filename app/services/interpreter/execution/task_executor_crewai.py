from __future__ import annotations

import json
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel

from app.services.interpreter.execution.task_executor_core import TaskExecutorCoreMixin
from app.services.interpreter.execution.task_executor_types import (
    ExecutionErrorCategory,
    RetryAction,
    StructuredReusePlan,
    TaskExecutionPolicy,
)
from app.services.interpreter.execution.task_executor_crewai_models import (
    CrewAIArtifactSyncResult,
)

logger = logging.getLogger(__name__)


class TaskExecutorCrewAICodingMixin(TaskExecutorCoreMixin):
    """CrewAI CodeInterpreter backend for TaskExecutor code tasks."""

    _CREWAI_ENDPOINT_SUFFIXES = (
        "/chat/completions",
        "/v1/chat/completions",
        "/responses",
    )

    # NOTE: backend resolution lives in TaskExecutorACPXMixin
    # (_resolve_code_executor_backend); this mixin must not shadow it.

    def _default_code_workspace_directory(self) -> str:
        try:
            data_path = str(Path(self.data_dir).resolve())
            output_path = str(Path(self.output_dir).resolve())
            common = os.path.commonpath([data_path, output_path])
            if common:
                return self._normalize_local_path_text(common)
        except Exception as exc:
            logger.debug("_default_code_workspace_directory: suppressed error: %s", exc)
        try:
            return self._normalize_local_path_text(str(Path(self.output_dir).resolve().parent))
        except Exception as exc:
            logger.debug("_default_code_workspace_directory: suppressed error: %s", exc)
            return self._normalize_local_path_text(str(self.output_dir))

    def _code_workspace_directory(self) -> str:
        raw = str(
            os.getenv(
                "CREWAI_CODE_WORKSPACE_DIRECTORY",
                self._default_code_workspace_directory(),
            )
            or self._default_code_workspace_directory()
        ).strip()
        return self._normalize_local_path_text(raw)

    def _crewai_code_timeout_sec(self) -> int:
        return self._parse_positive_int_env("CREWAI_CODE_TIMEOUT") or 90

    def _crewai_code_max_attempts(self) -> int:
        value = self._parse_positive_int_env("CREWAI_CODE_MAX_ATTEMPTS") or 2
        return max(1, value)

    def _crewai_workspace_path(self) -> Path:
        return Path(self._code_workspace_directory()).resolve()

    @staticmethod
    def _crewai_container_workspace_root() -> str:
        return "/workspace"

    def _crewai_output_path(self) -> Path:
        return Path(self.output_dir).resolve()

    def _crewai_results_path(self) -> Path:
        return (self._crewai_output_path() / "results").resolve()

    def _crewai_scripts_path(self) -> Path:
        return (self._crewai_output_path() / "scripts").resolve()

    def _crewai_path_within_workspace(self, path: Path) -> bool:
        try:
            path.resolve().relative_to(self._crewai_workspace_path())
            return True
        except Exception as exc:
            logger.debug("_crewai_path_within_workspace: suppressed error: %s", exc)
            return False

    def _crewai_host_to_container_path(self, path: Path) -> str:
        resolved = path.resolve()
        workspace_root = self._crewai_workspace_path()
        try:
            rel = resolved.relative_to(workspace_root)
            rel_text = rel.as_posix().lstrip("/")
            if not rel_text:
                return self._crewai_container_workspace_root()
            return f"{self._crewai_container_workspace_root()}/{rel_text}"
        except Exception as exc:
            logger.debug("_crewai_host_to_container_path: suppressed error: %s", exc)
            return self._normalize_local_path_text(str(resolved))

    def _crewai_container_to_host_path(self, raw_path: str) -> Optional[Path]:
        normalized = self._normalize_path_text(raw_path)
        if not normalized:
            return None
        prefix = f"{self._crewai_container_workspace_root()}/"
        if normalized == self._crewai_container_workspace_root():
            return self._crewai_workspace_path()
        if normalized.startswith(prefix):
            rel_text = normalized[len(prefix):].strip("/")
            return (self._crewai_workspace_path() / Path(rel_text)).resolve()
        return None

    def _crewai_host_to_workspace_relative_path(self, path: Path) -> str:
        try:
            rel = path.resolve().relative_to(self._crewai_workspace_path())
            text = rel.as_posix().lstrip("/")
            return text or "."
        except Exception as exc:
            logger.debug("_crewai_host_to_workspace_relative_path: suppressed error: %s", exc)
            return self._normalize_local_path_text(str(path))

    def _sanitize_crewai_prompt_text(self, text: str) -> str:
        raw = str(text or "")
        if not raw:
            return ""
        replacements: List[tuple[str, str]] = []
        workspace = self._crewai_workspace_path()
        for source in [
            self._crewai_results_path(),
            self._crewai_scripts_path(),
            self._crewai_output_path(),
            Path(self.data_dir).resolve(),
            workspace,
        ]:
            try:
                source_text = self._normalize_local_path_text(str(source.resolve()))
            except Exception:
                source_text = self._normalize_local_path_text(str(source))
            target_text = self._crewai_host_to_workspace_relative_path(Path(source_text))
            if source_text and target_text:
                replacements.append((source_text, target_text))
        replacements = sorted(set(replacements), key=lambda item: len(item[0]), reverse=True)
        sanitized = raw
        for source_text, target_text in replacements:
            sanitized = sanitized.replace(source_text, target_text)
        return sanitized

    def _crewai_output_relative_path(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self._crewai_output_path()).as_posix()
        except Exception as exc:
            logger.debug("_crewai_output_relative_path: suppressed error: %s", exc)
            return self._normalize_local_path_text(str(path))

    def _resolve_crewai_artifact_source(self, artifact_path: str) -> Optional[Path]:
        normalized = self._normalize_path_text(artifact_path)
        if not normalized:
            return None

        container_path = self._crewai_container_to_host_path(normalized)
        if container_path is not None:
            return container_path

        candidate = Path(normalized)
        if candidate.is_absolute():
            return candidate.resolve()

        workspace_root = self._crewai_workspace_path()
        output_root = self._crewai_output_path()
        stripped = normalized.lstrip("./")
        candidates = []
        output_name = output_root.name.strip()

        def _append_workspace_suffix_candidates(raw_text: str) -> None:
            for marker in ("results/", "scripts/"):
                index = raw_text.find(marker)
                if index < 0:
                    continue
                suffix = raw_text[index:]
                candidates.append((workspace_root / Path(suffix)).resolve())
                candidates.append((output_root / Path(suffix)).resolve())

        if stripped.startswith("results/") or stripped.startswith("scripts/"):
            candidates.append((output_root / Path(stripped)).resolve())
            candidates.append((workspace_root / Path(stripped)).resolve())
        if output_name and (
            stripped.startswith(f"{output_name}/results/")
            or stripped.startswith(f"{output_name}/scripts/")
        ):
            suffix = stripped[len(output_name) + 1 :]
            candidates.append((output_root / Path(suffix)).resolve())
            candidates.append((workspace_root / Path(suffix)).resolve())
        _append_workspace_suffix_candidates(stripped)
        if stripped.startswith("output/"):
            candidates.append((workspace_root / Path(stripped)).resolve())
        candidates.append((workspace_root / Path(stripped)).resolve())
        candidates.append((output_root / Path(stripped)).resolve())

        seen: set[str] = set()
        fallback: Optional[Path] = None
        for item in candidates:
            key = str(item).lower()
            if key in seen:
                continue
            seen.add(key)
            if fallback is None:
                fallback = item
            try:
                if item.exists() and item.is_file():
                    return item
            except Exception as exc:
                logger.debug("_append_workspace_suffix_candidates: suppressed error: %s", exc)
                continue
        return fallback

    def _sync_crewai_artifacts_to_output(self, artifacts: List[str]) -> CrewAIArtifactSyncResult:
        results_dir = self._crewai_results_path()
        scripts_dir = self._crewai_scripts_path()
        results_dir.mkdir(parents=True, exist_ok=True)
        scripts_dir.mkdir(parents=True, exist_ok=True)

        persisted: List[str] = []
        synced: List[str] = []
        missing: List[str] = []
        seen_targets: set[str] = set()
        for raw_artifact in artifacts:
            source_path = self._resolve_crewai_artifact_source(raw_artifact)
            if source_path is None or not source_path.exists() or not source_path.is_file():
                missing.append(self._normalize_path_text(raw_artifact))
                continue

            try:
                source_resolved = source_path.resolve()
            except Exception:
                source_resolved = source_path

            target_path = source_resolved
            if not self._crewai_path_within_workspace(source_resolved):
                target_path = (
                    scripts_dir / source_resolved.name
                    if source_resolved.suffix.lower() == ".py"
                    else results_dir / source_resolved.name
                )
            else:
                try:
                    rel_to_output = source_resolved.relative_to(self._crewai_output_path())
                    rel_parts = rel_to_output.parts
                    if not rel_parts or rel_parts[0] not in {"results", "scripts"}:
                        target_path = (
                            scripts_dir / source_resolved.name
                            if source_resolved.suffix.lower() == ".py"
                            else results_dir / source_resolved.name
                        )
                except Exception:
                    target_path = (
                        scripts_dir / source_resolved.name
                        if source_resolved.suffix.lower() == ".py"
                        else results_dir / source_resolved.name
                    )

            if source_resolved != target_path:
                target_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_resolved, target_path)
                synced.append(self._crewai_output_relative_path(target_path))

            target_key = str(target_path.resolve()).lower()
            if target_key in seen_targets:
                continue
            seen_targets.add(target_key)
            persisted.append(self._crewai_output_relative_path(target_path))

        return CrewAIArtifactSyncResult(
            persisted_artifacts=self._uniq_str_list(persisted),
            synced_artifacts=self._uniq_str_list(synced),
            missing_artifacts=self._uniq_str_list(missing),
        )

    def _build_crewai_llm(self, llm_cls: Any) -> Any:
        model = str(self.code_model or self.non_code_model or self.llm_gateway.model or "").strip()
        if not model:
            raise RuntimeError("CrewAI code backend cannot resolve a code model.")
        api_key = str(getattr(self.llm_gateway, "api_key", "") or "").strip() or None
        base_url = self._normalize_crewai_llm_base_url(
            str(getattr(self.llm_gateway, "url", "") or "").strip() or None
        )
        timeout = getattr(self.llm_gateway, "timeout", None)
        return llm_cls(
            model=model,
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
        )

    def _normalize_crewai_llm_base_url(self, raw_url: Optional[str]) -> Optional[str]:
        if not raw_url:
            return None
        normalized = raw_url.strip().rstrip("/")
        lowered = normalized.lower()
        for suffix in self._CREWAI_ENDPOINT_SUFFIXES:
            if lowered.endswith(suffix):
                trimmed = normalized[: -len(suffix)].rstrip("/")
                return trimmed or normalized
        return normalized

    def _build_crewai_code_retry_policy(self, max_attempts: int) -> TaskExecutionPolicy:
        return self._build_code_execution_retry_policy(max_attempts=max_attempts)

    def _resolve_crewai_code_retry_action(
        self,
        *,
        policy: TaskExecutionPolicy,
        category: ExecutionErrorCategory,
        attempt: int,
    ) -> RetryAction:
        return self._resolve_code_execution_retry_action(
            policy=policy,
            category=category,
            attempt=attempt,
        )

    def _categorize_crewai_code_error(self, error_text: str) -> ExecutionErrorCategory:
        return self._categorize_code_execution_error(error_text)

    def _build_crewai_code_retry_guidance(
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
        extra = [
            "## CrewAI Python-Only Guardrail",
            "- Use only Python execution inside the mounted workspace.",
            "- Do not rely on host-native binaries, shell commands, or `*.exe` tooling.",
            "- If the task fundamentally requires a host CLI, return failed with a clear explanation.",
        ]
        error_lower = str(error_text or "").lower()
        if "artifact persistence validation failed" in error_lower:
            extra.extend(
                [
                    "## Artifact Persistence Recovery",
                    "- The previous attempt reported artifact paths that did not exist on disk.",
                    "- In the next attempt, create parent directories explicitly with `Path(...).parent.mkdir(parents=True, exist_ok=True)` before writing files.",
                    "- Write every declared result file under the mounted `/workspace/output/.../results/` directory and every reusable script under `/workspace/output/.../scripts/`.",
                    "- Do not describe a script or result file without actually writing it.",
                    "- Before returning JSON, verify every artifact with `Path(path).exists()` and `Path(path).is_file()` and only report paths that pass both checks.",
                    "- If verification fails, return `status=failed` with the concrete path that could not be persisted.",
                ]
            )
        return f"{guidance}\n\n" + "\n".join(extra)

    def _extract_crewai_output_text(self, result: Any) -> str:
        if result is None:
            return ""
        if isinstance(result, str):
            return result.strip()
        json_dict = getattr(result, "json_dict", None)
        if isinstance(json_dict, dict) and json_dict:
            return json.dumps(json_dict, ensure_ascii=False)
        raw = getattr(result, "raw", None)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        to_dict = getattr(result, "to_dict", None)
        if callable(to_dict):
            try:
                payload = to_dict()
            except Exception:
                payload = None
            if isinstance(payload, dict) and payload:
                return json.dumps(payload, ensure_ascii=False)
        return str(result).strip()

    @staticmethod
    def _coerce_crewai_task_output_model(task_output: Any, model_cls: Any) -> BaseModel:
        if task_output is None:
            raise RuntimeError(f"Missing task output for {getattr(model_cls, '__name__', 'unknown model')}")
        structured = getattr(task_output, "pydantic", None)
        if isinstance(structured, model_cls):
            return structured
        if isinstance(structured, BaseModel):
            return model_cls.model_validate(structured.model_dump(mode="python"))
        payload = None
        json_dict = getattr(task_output, "json_dict", None)
        if isinstance(json_dict, dict):
            payload = json_dict
        if not isinstance(payload, dict):
            raw = str(getattr(task_output, "raw", "") or "")
            try:
                payload = json.loads(raw)
            except Exception:
                payload = None
        if not isinstance(payload, dict):
            raise RuntimeError(
                f"Task output for {getattr(model_cls, '__name__', 'unknown model')} did not contain a JSON object"
            )
        return model_cls.model_validate(payload)

    @staticmethod
    def _looks_like_visual_quality_audit_task_text(task_text: str) -> bool:
        text = str(task_text or "").lower()
        audit_signal = any(
            token in text
            for token in (
                "quality check",
                "quality audit",
                "qc report",
                "visual audit",
                "inspect",
                "verify",
                "validate",
                "review",
            )
        )
        existing_artifact_signal = any(
            token in text
            for token in (
                "final png",
                "final pngs",
                "saved png",
                "saved pngs",
                "existing png",
                "existing pngs",
                "all png",
                "all pngs",
                "final image",
                "final images",
                "saved image",
                "saved images",
                "artifact",
                "artifacts",
            )
        )
        report_signal = any(token in text for token in ("json", "structured summary", "structured report", "report"))
        creation_signal = any(
            re.search(pattern, text)
            for pattern in (
                r"\b(?:generate|create|make|draw|plot|render)\b(?:\W+\w+){0,8}\W+(?:figure|plot|chart|heatmap|visuali[sz]ation|graph|png)",
                r"\bvisuali[sz]e\b",
            )
        )
        return bool(audit_signal and report_signal and (existing_artifact_signal or not creation_signal) and not creation_signal)

    def _resolve_analysis_contract(
        self,
        *,
        task_title: str,
        task_description: str,
        is_visualization: bool,
        execution_profile: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        profile = execution_profile if isinstance(execution_profile, dict) else {}
        raw_mode = str(profile.get("analysis_mode") or "").strip().lower()
        analysis_mode = (
            "visualization"
            if raw_mode == "visualization" or is_visualization
            else "general"
        )
        task_text = f"{task_title}\n{task_description}".lower()
        if self._looks_like_visual_quality_audit_task_text(task_text):
            analysis_mode = "general"
        plot_family = str(profile.get("plot_family") or "").strip().lower()
        if analysis_mode == "visualization" and not plot_family:
            plot_family = self._infer_plot_family(
                task_title=task_title,
                task_description=task_description,
            )
        if analysis_mode == "visualization":
            if "volcano" in task_text:
                plot_family = "volcano"
            elif any(token in task_text for token in ["pca", "principal component", "umap", "tsne"]):
                plot_family = "embedding"
            elif "bland-altman" in task_text:
                plot_family = "comparison"
        complex_visual_type = self._normalize_complex_visual_type(profile.get("complex_visual_type"))
        if analysis_mode == "visualization" and not complex_visual_type:
            complex_visual_type = self._infer_complex_visual_type(task_title, task_description)
        raw_complex_required = profile.get("complex_visual_required")
        if isinstance(raw_complex_required, str):
            complex_visual_required = raw_complex_required.strip().lower() in {"1", "true", "yes", "on"}
        elif raw_complex_required is None:
            complex_visual_required = bool(complex_visual_type)
        else:
            complex_visual_required = bool(raw_complex_required)
        complex_visual_rationale = str(profile.get("complex_visual_rationale") or "").strip()
        if analysis_mode == "visualization" and complex_visual_type:
            complex_family = self._plot_family_for_complex_visual_type(complex_visual_type)
            if complex_family and plot_family not in self._COMPLEX_VISUAL_PLOT_FAMILIES:
                plot_family = complex_family
        visual_goal = str(profile.get("visual_goal") or "").strip()
        if analysis_mode == "visualization" and not visual_goal:
            visual_goal = self._infer_plot_goal(
                plot_family=plot_family or "comparison",
                task_title=task_title,
                task_description=task_description,
            )
        if analysis_mode == "visualization" and complex_visual_type:
            visual_goal_lower = visual_goal.lower()
            if not visual_goal or any(token in visual_goal_lower for token in ("bar chart", "grouped comparison")):
                visual_goal = self._complex_visual_goal(complex_visual_type)
        if analysis_mode == "visualization":
            visual_goal_lower = visual_goal.lower()
            confidence_first_goal = (
                "Show how prediction confidence relates to correctness or error patterns using available outputs."
            )
            if (
                "confidence" in task_text
                and ("correct" in task_text or "error" in task_text)
                and (
                    not visual_goal
                    or (
                        "confidence" not in visual_goal_lower
                        and any(
                            token in visual_goal_lower
                            for token in [
                                "length",
                                "sequence propert",
                                "genome length",
                                "phage length",
                            ]
                        )
                    )
                )
                ):
                visual_goal = confidence_first_goal
        visualization_role = str(profile.get("visualization_role") or "").strip().lower()
        if analysis_mode == "visualization" and not visualization_role:
            visualization_role = self._infer_visualization_role(
                task_title=task_title,
                task_description=task_description,
                plot_family=plot_family or "comparison",
            )
        figure_budget = None
        if analysis_mode == "visualization":
            figure_budget = self._infer_figure_budget(
                task_title=task_title,
                task_description=task_description,
                plot_family=plot_family or "comparison",
                visualization_role=visualization_role or "supporting-evidence",
                configured_budget=profile.get("figure_budget"),
            )
            if complex_visual_type and profile.get("figure_budget") is None:
                figure_budget = 3
        figure_intent = str(profile.get("figure_intent") or "").strip()
        if analysis_mode == "visualization" and not figure_intent:
            figure_intent = visual_goal or "Provide report-ready visual evidence for the analysis result."
        uses_structured = profile.get("uses_upstream_structured_artifacts")
        if uses_structured is None:
            uses_structured = True if analysis_mode == "visualization" else None
        return {
            "analysis_mode": analysis_mode,
            "plot_family": plot_family or None,
            "visual_goal": visual_goal or None,
            "visualization_role": visualization_role or None,
            "figure_budget": figure_budget,
            "figure_intent": figure_intent or None,
            "complex_visual_type": complex_visual_type or None,
            "complex_visual_required": complex_visual_required if analysis_mode == "visualization" else None,
            "complex_visual_rationale": complex_visual_rationale or (
                self._complex_visual_goal(complex_visual_type) if complex_visual_type else None
            ),
            "uses_upstream_structured_artifacts": uses_structured,
        }

    def _build_visualization_planner_prompt(
        self,
        *,
        task_title: str,
        task_description: str,
        subtask_results: str,
        gathered_info: str,
        plot_family: str,
        visual_goal: str,
        visualization_role: str = "",
        figure_budget: int = 1,
        figure_intent: str = "",
        complex_visual_type: Optional[str] = None,
        complex_visual_required: Optional[bool] = None,
        complex_visual_rationale: str = "",
        reference_context: Dict[str, Any],
        critique_feedback: str = "",
    ) -> str:
        dep_context = self._hard_truncate_text(
            self._sanitize_crewai_prompt_text(subtask_results),
            max_chars=24000,
        )
        gathered = self._hard_truncate_text(
            self._sanitize_crewai_prompt_text(gathered_info),
            max_chars=12000,
        )
        reference_summary = "\n".join(
            f"- {item}"
            for item in list(reference_context.get("reference_summary") or [])[:4]
        ) or "(none)"
        feedback_block = (
            f"\n\n## Critique Feedback To Incorporate\n{critique_feedback}"
            if critique_feedback
            else ""
        )
        budget = max(1, min(3, int(figure_budget or 1)))
        normalized_complex_type = self._normalize_complex_visual_type(complex_visual_type)
        complex_block = self._complex_visual_contract_block(
            complex_visual_type=normalized_complex_type,
            complex_visual_required=complex_visual_required,
            complex_visual_rationale=complex_visual_rationale,
        )
        if complex_block:
            complex_block = f"\n{complex_block}\n"
        complex_rationale_json = (complex_visual_rationale or "").replace('"', "'")
        complex_required_json = (
            bool(normalized_complex_type)
            if complex_visual_required is None
            else bool(complex_visual_required)
        )
        return f"""You are the visualization portfolio planner for one scientific analysis node.

## Task
- Title: {task_title}
- Description:
{task_description}
- Required plot family: {plot_family or "comparison"}
- Visual goal: {visual_goal or "Produce a publication-ready figure grounded in the computed results."}
- Visualization role: {visualization_role or "supporting-evidence"}
- Figure budget: produce 1-{budget} final reportable figure(s)
- Figure intent: {figure_intent or "Provide visual evidence for downstream report claims."}
{complex_block}

When the task description offers multiple visualization options, prefer the first option whose required signals are actually present in the upstream context.
Do not replace a confidence-based plot with a length-based plot unless the confidence-based route is impossible from the available data.
Treat `results/` as the only canonical reportable artifact directory.
If the task text mentions `output/`, `output/figures/`, repository-root copies, or mirrored duplicates, normalize the final artifact requirement back to `results/<descriptive_name>.<ext>`.
Do not require duplicate copies of the same figure under both `results/` and `output/`.
If the task explicitly asks for a volcano plot, treat it as a significance scatter plot with threshold lines, not as a PCA/UMAP-style embedding view.
Plan a compact figure pack, not a gallery dump. Each planned figure must support a distinct report claim.
If the data only support one honest figure, plan one figure and explain that via implementation notes.
Figure style: {self._scientific_color_style_contract()}
Every planned figure must include implementation notes and quality checks for readability, layout, label placement, and data-grounded visual encoding.

## Upstream Context
{dep_context or "(none)"}

## Additional Gathered Information
{gathered or "(none)"}

## Figure Reference Summary
{reference_summary}
{feedback_block}

Return only one JSON object:
{{
  "plot_family": "scatter|volcano|embedding|comparison|ranked-comparison|line|heatmap|confusion-matrix|distribution|calibration|effect-size|pathway-network|composition|missingness|coverage|quality-control|network|circos|composite",
  "visual_goal": "one concise sentence",
  "visualization_role": "data-overview|core-result|quality-control|ranking|uncertainty|mechanism|supporting-evidence",
  "figure_budget": {budget},
  "complex_visual_type": "{normalized_complex_type or ''}",
  "complex_visual_required": {str(complex_required_json).lower()},
  "complex_visual_rationale": "{complex_rationale_json}",
  "figure_plans": [
    {{
      "title": "short figure title",
      "plot_family": "one plot family from the allowed list",
      "visualization_role": "role for this figure",
      "visual_goal": "the claim this figure should support",
      "complex_visual_type": "optional complex visual type if this figure carries the structural complex requirement",
      "complex_visual_required": false,
      "complex_visual_rationale": "optional data-grounded rationale",
      "artifact_name": "results/descriptive_filename.png",
      "implementation_notes": ["how this figure should be constructed"],
      "artifact_requirements": ["what files should be saved for this figure"],
      "quality_checks": ["what the executor and critic must verify for this figure"]
    }}
  ],
  "implementation_notes": ["cross-figure implementation notes"],
  "artifact_requirements": ["all required output files"],
  "quality_checks": ["pack-level quality checks"]
}}
"""

    def _build_visualization_critic_prompt(
        self,
        *,
        task_title: str,
        plot_family: str,
        visual_goal: str,
        visualization_role: str = "",
        figure_budget: int = 1,
        complex_visual_type: Optional[str] = None,
        complex_visual_required: Optional[bool] = None,
        complex_visual_rationale: str = "",
        reference_context: Dict[str, Any],
        deterministic_feedback: str = "",
    ) -> str:
        reference_summary = "\n".join(
            f"- {item}"
            for item in list(reference_context.get("reference_summary") or [])[:4]
        ) or "(none)"
        deterministic_block = (
            f"\n\n## Deterministic Validation Signals\n{deterministic_feedback}"
            if deterministic_feedback
            else ""
        )
        budget = max(1, min(3, int(figure_budget or 1)))
        normalized_complex_type = self._normalize_complex_visual_type(complex_visual_type)
        complex_block = self._complex_visual_contract_block(
            complex_visual_type=normalized_complex_type,
            complex_visual_required=complex_visual_required,
            complex_visual_rationale=complex_visual_rationale,
        )
        if complex_block:
            complex_block = f"\n{complex_block}\n"
        return f"""You are the visualization critic for one scientific analysis node.

The prior tasks already produced:
- a visualization plan
- an execution result with artifacts and methods

## Review Objective
- Task title: {task_title}
- Expected plot family: {plot_family or "comparison"}
- Visual goal: {visual_goal or "Produce a publication-ready figure grounded in the computed results."}
- Visualization role: {visualization_role or "supporting-evidence"}
- Expected figure budget: 1-{budget} final reportable figure(s)
{complex_block}
Treat `results/` as the canonical artifact directory.
Do not recommend a redraw solely because a figure is missing from `output/` or the repository root if the same figure exists under `results/`.
Do not require duplicate copies of the same figure in multiple directories.
If the task explicitly asks for a volcano plot, judge it as a significance scatter plot with threshold lines. Do not require PCA/UMAP/embedding-style semantics for volcano outputs.
Approve partial packs when at least one high-quality, non-duplicate figure was produced and missing auxiliaries are not essential.
Recommend redraw when the output has severe label overlap, clipped text, unreadable axes, misleading chart geometry, inconsistent group/method encoding across panels, or a palette that prevents the intended comparison from being read.
Also recommend redraw for rainbow/jet/neon/highly saturated/decorative palettes unless the task explicitly requires them; expected style is: {self._scientific_color_style_contract()}
If a complex visualization is required, recommend redraw when the figure is only an ordinary grouped comparison, bar chart, line chart, boxplot, scatterplot, violin plot, lollipop plot, or simple small multiple.

## Figure Reference Summary
{reference_summary}
{deterministic_block}

Return only one JSON object:
{{
  "summary": "brief verdict",
  "retry_recommended": true,
  "critic_issues": ["what is wrong, if anything"],
  "revised_plot_spec": "specific redraw guidance or empty string",
  "approved_artifacts": ["artifact path if acceptable"],
  "warnings": ["optional warnings"]
}}
"""

    def _build_crewai_code_execution_prompt(
        self,
        *,
        task_title: str,
        task_description: str,
        subtask_results: str,
        gathered_info: str,
        skill_context: str,
        is_visualization: bool = False,
        reuse_plan: Optional[StructuredReusePlan] = None,
        figure_reference_block: str = "",
        figure_planner_spec: str = "",
    ) -> str:
        workspace_path = self._crewai_workspace_path()
        data_dir_path = Path(self.data_dir).resolve()
        output_dir_path = self._crewai_output_path()
        results_dir_path = self._crewai_results_path()
        scripts_dir_path = self._crewai_scripts_path()
        workspace_dir = "."
        data_dir_rel = self._crewai_host_to_workspace_relative_path(data_dir_path)
        output_dir_rel = self._crewai_host_to_workspace_relative_path(output_dir_path)
        results_dir_rel = self._crewai_host_to_workspace_relative_path(results_dir_path)
        scripts_dir_rel = self._crewai_host_to_workspace_relative_path(scripts_dir_path)
        workspace_dir_container = self._crewai_container_workspace_root()
        data_dir_container = data_dir_rel
        output_dir_container = output_dir_rel
        results_dir_container = results_dir_rel
        scripts_dir_container = scripts_dir_rel
        data_dir_host = data_dir_path.as_posix()
        output_dir_host = output_dir_path.as_posix()
        results_dir_host = results_dir_path.as_posix()
        scripts_dir_host = scripts_dir_path.as_posix()
        dep_context = self._hard_truncate_text(
            self._sanitize_crewai_prompt_text(subtask_results), max_chars=24000
        )
        gathered = self._hard_truncate_text(
            self._sanitize_crewai_prompt_text(gathered_info), max_chars=12000
        )
        skill_block = self._hard_truncate_text(skill_context, max_chars=16000)
        dataset_summary = self._hard_truncate_text(
            self._sanitize_crewai_prompt_text(self._format_datasets_summary()), max_chars=12000
        )
        discovered_inputs: List[str] = []
        discovered_absolute_inputs: List[str] = []
        metadata_items = list(getattr(self, "metadata_list", []) or [])
        for metadata in metadata_items[:24]:
            file_path = getattr(metadata, "file_path", None)
            if not file_path:
                continue
            absolute_path = self._normalize_local_path_text(str(file_path))
            if absolute_path:
                discovered_absolute_inputs.append(f"- {absolute_path}")
            try:
                normalized_path = self._crewai_host_to_workspace_relative_path(Path(file_path).resolve())
            except Exception:
                normalized_path = self._normalize_local_path_text(str(file_path))
            if normalized_path:
                discovered_inputs.append(f"- {normalized_path}")
        discovered_inputs_block = "\n".join(discovered_inputs) if discovered_inputs else "(none)"
        discovered_absolute_inputs_block = (
            "\n".join(discovered_absolute_inputs) if discovered_absolute_inputs else "(none)"
        )
        reuse_strategy = reuse_plan if isinstance(reuse_plan, StructuredReusePlan) else StructuredReusePlan()
        plot_design_block = self._build_plot_design_brief(
            task_title=task_title,
            task_description=task_description,
            subtask_results=subtask_results,
            reuse_plan=reuse_strategy,
            is_visualization=is_visualization,
        )
        plotting_block = self._build_plotting_guardrail_block(
            task_title=task_title,
            task_description=task_description,
            subtask_results=subtask_results,
            reuse_plan=reuse_strategy,
            is_visualization=is_visualization,
        )
        plot_blocks = [
            block
            for block in [
                plot_design_block,
                figure_reference_block,
                figure_planner_spec,
                plotting_block,
            ]
            if block
        ]
        plot_context_block = "\n\n".join(plot_blocks)
        plot_context_prompt = f"{plot_context_block}\n\n" if plot_context_block else ""

        return f"""You are an autonomous CrewAI coding agent using a Python CodeInterpreter runtime.

You must execute the task end-to-end by reading local files and writing Python-generated artifacts.
You MUST invoke the `Code Interpreter` tool for real computation, parsing, plotting, and file-producing steps.
Do not answer from reasoning alone when execution is required.

## Workspace
- Current working directory inside code runtime: {workspace_dir_container}
- Workspace-relative root for file I/O: {workspace_dir}
- Data directory (relative): {data_dir_container}
- Output directory (relative): {output_dir_container}
- Results directory (relative, write artifacts here): {results_dir_container}
- Scripts directory (relative, save reusable Python scripts here): {scripts_dir_container}
- Host absolute data directory (reference only): {data_dir_host}
- Host absolute output directory (reference only): {output_dir_host}
- Host absolute results directory (reference only): {results_dir_host}
- Host absolute scripts directory (reference only): {scripts_dir_host}

Host absolute Windows paths are references only. Use workspace-relative paths for actual runtime file I/O.

## Discovered Input Files (Workspace-Relative Paths)
{discovered_inputs_block}

## Discovered Input Files (Absolute Paths)
{discovered_absolute_inputs_block}

## Dataset Summary
{dataset_summary or "(none)"}

## Hard Requirements
1. Actually execute the analysis. Do NOT return pseudo/demo/mock/fallback values.
2. Keep preprocessing, metric definitions, and method parameters consistent with upstream context when applicable.
3. When executing code, prefer workspace-relative paths such as `{data_dir_container}` or `{results_dir_container}`.
4. Write generated artifacts under `{results_dir_container}` (or its subdirectories). These files sync back to the host output directory.
5. Save reusable Python scripts under `{scripts_dir_container}`. These files sync back to the host scripts directory.
6. Do NOT assume arbitrary paths. Use verified workspace-relative paths under `{data_dir_container}` or confirm existence first.
7. Do NOT assume a relative `data/` path.
8. Avoid host absolute paths. Use relative paths from the workspace root.
9. Do NOT report an artifact path unless the file exists on disk when execution finishes.
10. If required inputs are missing, return explicit failure with concrete file/path reason.
11. Prefer reproducible scripts and deterministic behavior where possible.
12. Python-only runtime: do NOT call host-native binaries, `*.exe`, PowerShell, shell commands, or other external CLIs.
13. If the task fundamentally requires a non-Python host CLI, return `status=failed` and explain that the CrewAI Python-only runtime cannot execute it.
14. For every successful run, explicitly create the parent directories for each artifact before writing files.
15. If you mention a `.py`, `.csv`, `.json`, `.png`, or similar artifact in the JSON response, you must actually write that file to disk first.
16. Before returning the final JSON, verify each artifact path with `Path(path).exists()` and `Path(path).is_file()` and exclude any path that fails verification.
17. For analysis tasks, prefer to persist both:
    - at least one reusable Python script under `{scripts_dir_container}`
    - at least one concrete result artifact under `{results_dir_container}`
18. If file presence, file paths, or schema are uncertain, use the available file/directory tools first before concluding that a file is missing or a column does not exist.
19. Do not claim that an input file is missing until you have explicitly inspected the mounted data directory and, when relevant, read the file content.
20. For visualization tasks, implement the planner's figure pack: write 1-3 distinct reportable figures when supported by data, and do not save near-duplicate variants of the same image.
21. If one auxiliary figure fails but at least one high-quality planned figure is written, return `status=success` with the successful artifacts and put the skipped/failed auxiliary in `warnings`.
22. For genomic coordinates, normalize chromosome naming before joins or overlaps, for example map `1` and `chr1` to the same chromosome naming convention.
23. For aggregated numeric result tables, verify the claimed signal columns are not entirely missing/NaN before returning `status=success`; if they are all missing, fix parsing, joins, coordinate normalization, or aggregation first.
24. For visualization tasks, use this figure style contract unless the task explicitly requires another domain palette: {self._scientific_color_style_contract()}
25. For visualization tasks, keep the same group/method encoding across every emitted panel and figure.
26. For visualization tasks, if the planner or task contract requires a complex visualization, implement the requested structural form. Ordinary grouped comparisons, bar charts, line charts, boxplots, scatterplots, violin plots, lollipop plots, and simple small multiples do not satisfy a complex visualization requirement.
27. For visualization tasks, mention key visual encoding choices in `methods` when they affect interpretation.

## Task
- Title: {task_title}
- Description:
{task_description}

{plot_context_prompt}## Upstream Context
{dep_context or "(none)"}

## Additional Gathered Information
{gathered or "(none)"}

## Skill Context
{skill_block or "(none)"}

Return ONLY one JSON object with this schema:
{{
  "status": "success|failed",
  "summary": "short factual summary",
  "methods": "what was executed and with which key parameters",
  "artifacts": ["relative/or/absolute/path1", "path2"],
  "key_results": ["result sentence 1", "result sentence 2"],
  "warnings": ["optional warning"],
  "error": "non-empty when failed"
}}
"""

