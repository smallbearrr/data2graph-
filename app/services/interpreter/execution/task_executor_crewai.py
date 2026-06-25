from __future__ import annotations

import json
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.services.interpreter.execution.task_executor_core import TaskExecutorCoreMixin
from app.services.interpreter.execution.task_executor_types import (
    ExecutionErrorCategory,
    RetryAction,
    StructuredReusePlan,
    TaskExecutionPolicy,
    TaskExecutionResult,
    TaskType,
)
from app.services.interpreter.execution.task_executor_crewai_models import (
    CrewAICodeTaskPayload,
    CrewAIArtifactSyncResult,
    VisualizationCritiquePayload,
    VisualizationPlanPayload,
)

logger = logging.getLogger(__name__)


class TaskExecutorCrewAICodingMixin(TaskExecutorCoreMixin):
    """CrewAI CodeInterpreter backend for TaskExecutor code tasks."""

    _CREWAI_IMAGE_TAG_DEFAULT = "result-interpreter-code:v2"
    _CREWAI_ENDPOINT_SUFFIXES = (
        "/chat/completions",
        "/v1/chat/completions",
        "/responses",
    )
    _PYTHON_ONLY_PATTERNS = (
        ".exe",
        "powershell",
        "cmd.exe",
        "bash -c",
        "os.system(",
        "subprocess.run(",
        "subprocess.popen(",
        "subprocess.call(",
        "shell command",
    )

    def _resolve_code_executor_backend(self) -> str:
        raw = str(
            os.getenv("CODE_EXECUTOR_BACKEND", "crewai_code") or "crewai_code"
        ).strip().lower()
        if raw in {"crewai", "crewai_code"}:
            return "crewai_code"
        raise ValueError(
            "Only CODE_EXECUTOR_BACKEND=crewai_code is supported. "
            f"Got: {raw!r}"
        )

    def _default_code_workspace_directory(self) -> str:
        try:
            data_path = str(Path(self.data_dir).resolve())
            output_path = str(Path(self.output_dir).resolve())
            common = os.path.commonpath([data_path, output_path])
            if common:
                return self._normalize_local_path_text(common)
        except Exception:
            pass
        try:
            return self._normalize_local_path_text(str(Path(self.output_dir).resolve().parent))
        except Exception:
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

    def _crewai_code_dockerfile_path(self) -> str:
        raw = str(os.getenv("CREWAI_CODE_DOCKERFILE_PATH", "") or "").strip()
        if raw:
            resolved = Path(raw).expanduser().resolve()
            if resolved.is_dir():
                dockerfile = resolved / "Dockerfile"
                return str(dockerfile.resolve()) if dockerfile.exists() else str(resolved)
            return str(resolved)
        return str((Path(__file__).resolve().parent / "docker" / "Dockerfile").resolve())

    def _crewai_code_docker_build_context_path(self) -> str:
        dockerfile_path = Path(self._crewai_code_dockerfile_path())
        if dockerfile_path.is_dir():
            return str(dockerfile_path.resolve())
        return str(dockerfile_path.parent.resolve())

    def _crewai_code_default_image_tag(self) -> str:
        return str(
            os.getenv("CREWAI_CODE_IMAGE_TAG", self._CREWAI_IMAGE_TAG_DEFAULT)
            or self._CREWAI_IMAGE_TAG_DEFAULT
        ).strip()

    def _crewai_code_docker_base_url(self) -> Optional[str]:
        raw = str(os.getenv("CREWAI_CODE_DOCKER_BASE_URL", "") or "").strip()
        return raw or None

    def _crewai_code_unsafe_mode(self) -> bool:
        raw = str(os.getenv("CREWAI_CODE_UNSAFE_MODE", "1") or "1").strip().lower()
        return raw in {"1", "true", "yes", "on", "y"}

    def _crewai_storage_dir(self) -> str:
        raw = str(os.getenv("CREWAI_STORAGE_DIR", "") or "").strip()
        if raw:
            return str(Path(raw).expanduser().resolve())
        workspace = Path(self._code_workspace_directory())
        return str((workspace / ".runtime" / "crewai").resolve())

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
        except Exception:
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
        except Exception:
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
        except Exception:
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
        except Exception:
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
            except Exception:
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

    def _windows_docker_cli_candidates(self) -> List[Path]:
        raw_candidates = [
            Path(str(os.getenv("ProgramFiles", r"C:\Program Files"))),
            Path(str(os.getenv("ProgramW6432", r"C:\Program Files"))),
            Path(str(os.getenv("ProgramFiles(x86)", r"C:\Program Files (x86)"))),
        ]
        candidates: List[Path] = []
        seen: set[str] = set()
        for root in raw_candidates:
            candidate = root / "Docker" / "Docker" / "resources" / "bin"
            normalized = str(candidate).lower()
            if normalized in seen:
                continue
            seen.add(normalized)
            candidates.append(candidate)
        return candidates

    def _ensure_docker_cli_on_path(self) -> Optional[str]:
        docker_cli = shutil.which("docker")
        if docker_cli:
            return docker_cli
        if os.name != "nt":
            return None

        current_path = str(os.environ.get("PATH", "") or "")
        path_entries = [entry for entry in current_path.split(os.pathsep) if entry]
        normalized_entries = {entry.lower() for entry in path_entries}
        for candidate in self._windows_docker_cli_candidates():
            if not candidate.is_dir():
                continue
            candidate_text = str(candidate)
            if candidate_text.lower() not in normalized_entries:
                path_entries.insert(0, candidate_text)
                normalized_entries.add(candidate_text.lower())
            os.environ["PATH"] = os.pathsep.join(path_entries)
            docker_cli = shutil.which("docker")
            if docker_cli:
                logger.info(
                    "CrewAI runtime added Docker CLI directory to PATH: %s",
                    candidate_text,
                )
                return docker_cli
        return None

    def _ensure_crewai_runtime_environment(self) -> None:
        storage_dir = Path(self._crewai_storage_dir())
        storage_dir.mkdir(parents=True, exist_ok=True)
        os.environ["CREWAI_STORAGE_DIR"] = str(storage_dir)
        self._ensure_docker_cli_on_path()

    def _import_crewai_code_dependencies(self) -> tuple[Any, Any, Any, Any, Any, Any]:
        self._ensure_crewai_runtime_environment()
        try:
            from crewai import Agent, Crew, Process, Task
            from crewai.llm import LLM
        except Exception as e:
            raise RuntimeError(f"CrewAI runtime is unavailable: {e}") from e
        try:
            from crewai_tools import CodeInterpreterTool
        except Exception as e:
            raise RuntimeError(
                "CrewAI code execution requires `crewai_tools` to provide "
                "`CodeInterpreterTool`. Install the optional CrewAI tools package."
            ) from e
        return Agent, Crew, Task, Process, LLM, CodeInterpreterTool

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

    def _extract_required_figure_paths(self, planner_payload: Dict[str, Any]) -> List[str]:
        required: List[str] = []
        for item in list(planner_payload.get("artifact_requirements") or []):
            text = self._normalize_path_text(str(item or ""))
            if text.startswith("output/"):
                text = "results/" + text[len("output/"):].lstrip("/")
            if self._is_figure_like_path(text):
                required.append(text)
        for figure_plan in list(planner_payload.get("figure_plans") or []):
            if not isinstance(figure_plan, dict):
                continue
            artifact_name = self._normalize_path_text(str(figure_plan.get("artifact_name") or ""))
            if artifact_name.startswith("output/"):
                artifact_name = "results/" + artifact_name[len("output/"):].lstrip("/")
            if self._is_figure_like_path(artifact_name):
                required.append(artifact_name)
        return self._uniq_str_list(required)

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

    def _kickoff_visualization_crewai_execution(
        self,
        *,
        task_title: str,
        task_description: str,
        gathered_info: str,
        planner_prompt: str,
        executor_prompt: str,
        critic_prompt: str,
        timeout_sec: int,
    ) -> Dict[str, Any]:
        AgentBase, CrewBase, TaskBase, ProcessBase, LLMBase, CodeInterpreterToolBase = (
            self._import_crewai_code_dependencies()
        )
        llm = self._build_crewai_llm(LLMBase)
        unsafe_mode = self._crewai_code_unsafe_mode()
        workspace_dir = self._code_workspace_directory()
        tool_call_trace: List[Dict[str, Any]] = []

        def _record_tool_call(
            tool_name: str,
            *,
            kwargs: Dict[str, Any],
            outcome: str,
            response: str = "",
            error: str = "",
        ) -> None:
            payload = {
                "tool": tool_name,
                "outcome": outcome,
                "kwargs": {
                    str(k): self._hard_truncate_text(str(v), max_chars=4000)
                    for k, v in dict(kwargs or {}).items()
                },
            }
            if response:
                payload["response"] = self._hard_truncate_text(str(response), max_chars=12000)
            if error:
                payload["error"] = self._hard_truncate_text(str(error), max_chars=8000)
            tool_call_trace.append(payload)

        tool_kwargs: Dict[str, Any] = {"unsafe_mode": unsafe_mode}

        class _TracedCodeInterpreterTool(CodeInterpreterToolBase):
            def _run(self, **kwargs: Any) -> Any:
                try:
                    result = super()._run(**kwargs)
                    _record_tool_call(
                        "CodeInterpreterTool",
                        kwargs=kwargs,
                        outcome="success",
                        response=str(result),
                    )
                    return result
                except Exception as e:
                    _record_tool_call(
                        "CodeInterpreterTool",
                        kwargs=kwargs,
                        outcome="error",
                        error=str(e),
                    )
                    raise

        code_tool = _TracedCodeInterpreterTool(**tool_kwargs)
        auxiliary_tools: List[Any] = []
        try:
            from crewai_tools import DirectoryReadTool, FileReadTool  # type: ignore

            class _TracedDirectoryReadTool(DirectoryReadTool):
                def _run(self, **kwargs: Any) -> Any:
                    try:
                        result = super()._run(**kwargs)
                        _record_tool_call(
                            "DirectoryReadTool",
                            kwargs=kwargs,
                            outcome="success",
                            response=str(result),
                        )
                        return result
                    except Exception as e:
                        _record_tool_call(
                            "DirectoryReadTool",
                            kwargs=kwargs,
                            outcome="error",
                            error=str(e),
                        )
                        raise

            class _TracedFileReadTool(FileReadTool):
                def _run(self, **kwargs: Any) -> Any:
                    try:
                        result = super()._run(**kwargs)
                        _record_tool_call(
                            "FileReadTool",
                            kwargs=kwargs,
                            outcome="success",
                            response=str(result),
                        )
                        return result
                    except Exception as e:
                        _record_tool_call(
                            "FileReadTool",
                            kwargs=kwargs,
                            outcome="error",
                            error=str(e),
                        )
                        raise

            auxiliary_tools = [
                _TracedDirectoryReadTool(directory=str(Path(self.data_dir).resolve())),
                _TracedFileReadTool(),
            ]
        except Exception as e:
            logger.warning("CrewAI file/document tools unavailable; continuing without them: %s", e)
            auxiliary_tools = []

        planner_agent = AgentBase(
            role="Visualization Planner",
            goal="Design a compact, non-duplicate scientific figure pack before code execution.",
            backstory="A plotting strategist who translates analysis intent into precise, publication-oriented figure-pack briefs.",
            llm=llm,
            function_calling_llm=llm,
            reasoning=True,
            max_reasoning_attempts=2,
            max_execution_time=max(60, int(timeout_sec // 2)),
            max_retry_limit=0,
            verbose=False,
            allow_delegation=False,
        )
        executor_agent = AgentBase(
            role="Plot Executor",
            goal="Implement the approved figure pack and persist real artifacts inside the workspace.",
            backstory="A deterministic plotting specialist that explicitly uses the provided Code Interpreter tool and only returns after writing verified artifacts.",
            llm=llm,
            function_calling_llm=llm,
            allow_code_execution=False,
            reasoning=True,
            max_reasoning_attempts=3,
            max_execution_time=int(timeout_sec),
            max_retry_limit=0,
            verbose=False,
            allow_delegation=False,
            tools=[code_tool, *auxiliary_tools],
        )
        critic_agent = AgentBase(
            role="Figure Critic",
            goal="Judge whether the produced figure pack satisfies the requested role, plot family, and reporting quality bar.",
            backstory="A strict scientific figure reviewer who rejects unclear, off-family, duplicated, or weakly justified plots.",
            llm=llm,
            function_calling_llm=llm,
            reasoning=True,
            max_reasoning_attempts=2,
            max_execution_time=max(60, int(timeout_sec // 2)),
            max_retry_limit=0,
            verbose=False,
            allow_delegation=False,
        )

        planner_task = TaskBase(
            description=planner_prompt,
            expected_output="Return a JSON visualization plan with plot family, visual goal, figure budget, figure_plans, artifact requirements, and quality checks.",
            agent=planner_agent,
            markdown=False,
            output_pydantic=VisualizationPlanPayload,
        )
        executor_task = TaskBase(
            description=executor_prompt,
            expected_output="Return one JSON execution object only after real plotting code has run and figure-pack artifacts have been written.",
            agent=executor_agent,
            markdown=False,
            output_pydantic=CrewAICodeTaskPayload,
            context=[planner_task],
        )
        critic_task = TaskBase(
            description=critic_prompt,
            expected_output="Return a JSON critique with retry flag, issues, revised plot spec, and approved figure-pack artifacts.",
            agent=critic_agent,
            markdown=False,
            output_pydantic=VisualizationCritiquePayload,
            context=[planner_task, executor_task],
        )
        crew = CrewBase(
            agents=[planner_agent, executor_agent, critic_agent],
            tasks=[planner_task, executor_task, critic_task],
            process=ProcessBase.sequential,
            verbose=False,
        )

        previous_cwd = Path.cwd()
        workspace_path = Path(workspace_dir)
        workspace_path.mkdir(parents=True, exist_ok=True)
        self._crewai_last_trace = {
            "backend": "crewai_code",
            "execution_strategy": "visualization_node_crew",
            "crew_mode": "visualization",
            "unsafe_mode": unsafe_mode,
            "workspace_dir": workspace_dir,
            "storage_dir": self._crewai_storage_dir(),
            "timeout_sec": int(timeout_sec),
            "task_title": task_title,
            "tool_calls": tool_call_trace,
        }
        try:
            os.chdir(workspace_path)
            result = crew.kickoff()
        finally:
            os.chdir(previous_cwd)

        tasks_output = list(getattr(result, "tasks_output", None) or [])
        if len(tasks_output) < 3:
            raise RuntimeError("Visualization crew did not return planner/executor/critic outputs")

        planner_payload = self._coerce_crewai_task_output_model(
            tasks_output[0], VisualizationPlanPayload
        )
        executor_payload = self._coerce_crewai_task_output_model(
            tasks_output[1], CrewAICodeTaskPayload
        )
        critic_payload = self._coerce_crewai_task_output_model(
            tasks_output[2], VisualizationCritiquePayload
        )
        self._crewai_last_trace = {
            "backend": "crewai_code",
            "execution_strategy": "visualization_node_crew",
            "crew_mode": "visualization",
            "workspace_dir": workspace_dir,
            "storage_dir": self._crewai_storage_dir(),
            "timeout_sec": int(timeout_sec),
            "task_title": task_title,
            "tool_calls": list(tool_call_trace),
            "planner_payload": planner_payload.model_dump(mode="python"),
            "critic_payload": critic_payload.model_dump(mode="python"),
        }
        return {
            "planner_payload": planner_payload.model_dump(mode="python"),
            "executor_payload": executor_payload.model_dump(mode="python"),
            "critic_payload": critic_payload.model_dump(mode="python"),
            "crew_output_text": self._extract_crewai_output_text(result),
        }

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

    def _kickoff_crewai_code_execution(
        self,
        *,
        prompt: str,
        timeout_sec: int,
        task_title: str,
    ) -> str:
        AgentBase, CrewBase, TaskBase, ProcessBase, LLMBase, CodeInterpreterToolBase = (
            self._import_crewai_code_dependencies()
        )
        llm = self._build_crewai_llm(LLMBase)
        unsafe_mode = self._crewai_code_unsafe_mode()
        dockerfile_path = None
        docker_build_context = None
        default_image_tag = None
        docker_base_url = None
        if not unsafe_mode:
            dockerfile_path = self._crewai_code_dockerfile_path()
            docker_build_context = self._crewai_code_docker_build_context_path()
            default_image_tag = self._crewai_code_default_image_tag()
            docker_base_url = self._crewai_code_docker_base_url()
        workspace_dir = self._code_workspace_directory()
        tool_call_trace: List[Dict[str, Any]] = []

        def _record_tool_call(
            tool_name: str,
            *,
            kwargs: Dict[str, Any],
            outcome: str,
            response: str = "",
            error: str = "",
        ) -> None:
            payload = {
                "tool": tool_name,
                "outcome": outcome,
                "kwargs": {
                    str(k): self._hard_truncate_text(str(v), max_chars=4000)
                    for k, v in dict(kwargs or {}).items()
                },
            }
            if response:
                payload["response"] = self._hard_truncate_text(str(response), max_chars=12000)
            if error:
                payload["error"] = self._hard_truncate_text(str(error), max_chars=8000)
            tool_call_trace.append(payload)

        tool_kwargs: Dict[str, Any] = {
            "unsafe_mode": unsafe_mode,
        }
        if not unsafe_mode and docker_build_context:
            tool_kwargs["user_dockerfile_path"] = docker_build_context
        if not unsafe_mode and default_image_tag:
            tool_kwargs["default_image_tag"] = default_image_tag
        if not unsafe_mode and docker_base_url:
            tool_kwargs["user_docker_base_url"] = docker_base_url

        class _TracedCodeInterpreterTool(CodeInterpreterToolBase):
            def _run(self, **kwargs: Any) -> Any:
                try:
                    result = super()._run(**kwargs)
                    _record_tool_call(
                        "CodeInterpreterTool",
                        kwargs=kwargs,
                        outcome="success",
                        response=str(result),
                    )
                    return result
                except Exception as e:
                    _record_tool_call(
                        "CodeInterpreterTool",
                        kwargs=kwargs,
                        outcome="error",
                        error=str(e),
                    )
                    raise

        tool = _TracedCodeInterpreterTool(**tool_kwargs)
        auxiliary_tools: List[Any] = []
        try:
            from crewai_tools import DirectoryReadTool, FileReadTool  # type: ignore

            class _TracedDirectoryReadTool(DirectoryReadTool):
                def _run(self, **kwargs: Any) -> Any:
                    try:
                        result = super()._run(**kwargs)
                        _record_tool_call(
                            "DirectoryReadTool",
                            kwargs=kwargs,
                            outcome="success",
                            response=str(result),
                        )
                        return result
                    except Exception as e:
                        _record_tool_call(
                            "DirectoryReadTool",
                            kwargs=kwargs,
                            outcome="error",
                            error=str(e),
                        )
                        raise

            class _TracedFileReadTool(FileReadTool):
                def _run(self, **kwargs: Any) -> Any:
                    try:
                        result = super()._run(**kwargs)
                        _record_tool_call(
                            "FileReadTool",
                            kwargs=kwargs,
                            outcome="success",
                            response=str(result),
                        )
                        return result
                    except Exception as e:
                        _record_tool_call(
                            "FileReadTool",
                            kwargs=kwargs,
                            outcome="error",
                            error=str(e),
                        )
                        raise

            auxiliary_tools = [
                _TracedDirectoryReadTool(directory=str(Path(self.data_dir).resolve())),
                _TracedFileReadTool(),
            ]
        except Exception as e:
            logger.warning("CrewAI file/document tools unavailable; continuing without them: %s", e)
            auxiliary_tools = []

        agent = AgentBase(
            role="Python Execution Specialist",
            goal="Execute one code task inside the mounted Python workspace and return only verified artifacts.",
            backstory="A deterministic coding specialist that explicitly uses the provided Code Interpreter tool instead of CrewAI's built-in code execution mode.",
            llm=llm,
            function_calling_llm=llm,
            allow_code_execution=False,
            reasoning=True,
            max_reasoning_attempts=3,
            max_execution_time=int(timeout_sec),
            max_retry_limit=0,
            verbose=False,
            allow_delegation=False,
            tools=[tool, *auxiliary_tools],
        )
        task = TaskBase(
            description=prompt,
            expected_output="Return one JSON object only after real execution. Do not answer until execution is complete.",
            agent=agent,
            markdown=False,
        )
        crew = CrewBase(
            agents=[agent],
            tasks=[task],
            process=ProcessBase.sequential,
            verbose=False,
        )

        previous_cwd = Path.cwd()
        workspace_path = Path(workspace_dir)
        workspace_path.mkdir(parents=True, exist_ok=True)
        self._crewai_last_trace = {
            "backend": "crewai_code",
            "tool": "CodeInterpreterTool",
            "execution_strategy": "crewai_codeinterpreter",
            "crew_mode": "general",
            "unsafe_mode": bool(tool_kwargs.get("unsafe_mode")),
            "auxiliary_tools": [getattr(t, "name", type(t).__name__) for t in auxiliary_tools],
            "dockerfile_path": dockerfile_path,
            "docker_build_context": docker_build_context,
            "image_tag": default_image_tag,
            "workspace_dir": workspace_dir,
            "storage_dir": self._crewai_storage_dir(),
            "timeout_sec": int(timeout_sec),
            "task_title": task_title,
            "tool_calls": tool_call_trace,
        }
        try:
            os.chdir(workspace_path)
            result = crew.kickoff()
        finally:
            os.chdir(previous_cwd)

        text = self._extract_crewai_output_text(result)
        self._crewai_last_trace = {
            "backend": "crewai_code",
            "tool": "CodeInterpreterTool",
            "execution_strategy": "crewai_codeinterpreter",
            "crew_mode": "general",
            "auxiliary_tools": [getattr(t, "name", type(t).__name__) for t in auxiliary_tools],
            "dockerfile_path": dockerfile_path,
            "docker_build_context": docker_build_context,
            "image_tag": default_image_tag,
            "workspace_dir": workspace_dir,
            "storage_dir": self._crewai_storage_dir(),
            "timeout_sec": int(timeout_sec),
            "task_title": task_title,
            "tool_calls": list(tool_call_trace),
        }
        return text

    def _detect_python_only_violation(self, *parts: str) -> Optional[str]:
        merged = "\n".join(str(part or "") for part in parts if str(part or "").strip())
        lowered = merged.lower()
        for marker in self._PYTHON_ONLY_PATTERNS:
            if marker in lowered:
                return (
                    "CrewAI Python-only runtime rejected a host CLI or shell-based execution "
                    f"pattern: {marker}"
                )
        return None

    @staticmethod
    def _is_crewai_non_retryable_error(error_text: str) -> bool:
        lowered = str(error_text or "").strip().lower()
        if not lowered:
            return False
        markers = (
            "crewai_tools",
            "codeinterpretertool",
            "crewai runtime is unavailable",
            "python-only runtime rejected",
        )
        return any(marker in lowered for marker in markers)

    def _execute_visualization_task_crewai_code(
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
        default_timeout = max(self._crewai_code_timeout_sec(), 180)
        if profile_timeout is not None:
            default_timeout = max(default_timeout, profile_timeout)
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
        last_category = ExecutionErrorCategory.UNKNOWN
        critique_feedback = ""

        selected_skill_ids, skill_injection, skill_trace = self._select_skill_injection(
            task_title=task_title,
            task_description=task_description,
            task_type=TaskType.ANALYSIS,
            is_visualization=True,
        )
        if selected_skill_ids:
            logger.info(
                "Applying skill injection for visualization node | task=%s | skills=%s",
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
        base_executor_prompt = self._build_crewai_code_execution_prompt(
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
            "Use the previous planner task output as the authoritative figure brief. "
            "Implement that brief faithfully before returning the final JSON execution object. "
            "If the planner includes `figure_plans`, treat every `artifact_name` inside them as a required canonical figure path. "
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
                "When this contract is active, modify the existing plotting code only where needed to produce "
                "the required structural complex figure; do not replace it with a generic comparison chart."
            )

        for attempt in range(1, max_attempts + 1):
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
                crew_payload = self._kickoff_visualization_crewai_execution(
                    task_title=task_title,
                    task_description=task_description,
                    gathered_info=gathered_info,
                    planner_prompt=planner_prompt,
                    executor_prompt=base_executor_prompt,
                    critic_prompt=critic_prompt,
                    timeout_sec=effective_timeout,
                )
                planner_payload = dict(crew_payload.get("planner_payload") or {})
                executor_payload = dict(crew_payload.get("executor_payload") or {})
                critic_payload = dict(crew_payload.get("critic_payload") or {})

                status = str(executor_payload.get("status", "")).strip().lower()
                summary = str(executor_payload.get("summary", "")).strip()
                methods = str(executor_payload.get("methods", "")).strip()
                explicit_error = str(executor_payload.get("error", "")).strip()
                key_results = self._uniq_str_list(executor_payload.get("key_results") or [])
                warnings = self._uniq_str_list(executor_payload.get("warnings") or [])
                python_only_violation = self._detect_python_only_violation(
                    methods,
                    summary,
                    explicit_error,
                    crew_payload.get("crew_output_text", ""),
                    "\n".join(warnings),
                )
                if python_only_violation:
                    explicit_error = python_only_violation

                raw_artifacts = executor_payload.get("artifacts") or []
                if isinstance(raw_artifacts, str):
                    raw_artifacts = [raw_artifacts]
                artifacts = self._uniq_str_list(raw_artifacts if isinstance(raw_artifacts, list) else [])
                artifact_sync = self._sync_crewai_artifacts_to_output(artifacts)
                persisted_artifacts = list(artifact_sync.persisted_artifacts)
                required_artifacts = self._extract_required_figure_paths(planner_payload)
                missing_required_paths = [
                    path for path in required_artifacts if path not in persisted_artifacts
                ]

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
                        logger.warning("Deterministic figure critic skipped for visualization crew: %s", exc)
                        deterministic_critic_summary = {
                            "critic_issues": [f"Figure critic unavailable: {exc}"],
                            "revised_plot_spec": "",
                            "retry_recommended": False,
                            "issue_flags": ["critic_unavailable"],
                            "reviewed_figure_paths": [
                                str(path)
                                for path in persisted_artifacts
                                if self._is_figure_like_path(path)
                            ],
                        }

                attempt_debug.append(
                    {
                        "attempt": attempt,
                        "planner_payload": planner_payload,
                        "executor_payload": executor_payload,
                        "critic_payload": critic_payload,
                        "deterministic_critic_summary": deterministic_critic_summary,
                        "persisted_artifacts": list(persisted_artifacts),
                        "synced_artifacts": list(artifact_sync.synced_artifacts),
                        "missing_artifacts": list(artifact_sync.missing_artifacts),
                        "missing_required_paths": list(missing_required_paths),
                    }
                )

                failed = status in {"failed", "fail", "error"}
                if explicit_error:
                    failed = True
                if not failed and not persisted_artifacts:
                    failed = True
                    explicit_error = (
                        "Visualization node did not persist any figure artifacts under the workspace output."
                    )
                if missing_required_paths:
                    failed = True
                    explicit_error = (
                        "Visualization node did not provide required canonical figure outputs: "
                        + ", ".join(missing_required_paths[:8])
                    )
                if artifact_sync.missing_artifacts:
                    failed = True
                    explicit_error = (
                        "Visualization node reported artifacts that were not found on disk: "
                        + ", ".join(artifact_sync.missing_artifacts[:8])
                    )

                merged_retry = bool(
                    critic_payload.get("retry_recommended")
                    or deterministic_critic_summary.get("retry_recommended")
                )
                if failed:
                    last_error = explicit_error or summary or "Visualization crew reported failure."
                    category = self._categorize_crewai_code_error(last_error)
                elif merged_retry:
                    category = ExecutionErrorCategory.RUNTIME
                    agent_issues = self._uniq_str_list(critic_payload.get("critic_issues") or [])
                    deterministic_issues = self._uniq_str_list(
                        deterministic_critic_summary.get("critic_issues") or []
                    )
                    combined_issues = self._uniq_str_list(agent_issues + deterministic_issues)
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
                        "issue_flags": list(deterministic_critic_summary.get("issue_flags") or []),
                        "visual_audits": list(deterministic_critic_summary.get("visual_audits") or []),
                        "reviewed_figure_paths": self._uniq_str_list(
                            list(deterministic_critic_summary.get("reviewed_figure_paths") or [])
                            + list(critic_payload.get("approved_artifacts") or [])
                            + [
                                str(path)
                                for path in persisted_artifacts
                                if self._is_figure_like_path(str(path))
                            ]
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
                    repair_context = self._build_visual_repair_context_block(
                        task_title=task_title,
                        persisted_artifacts=persisted_artifacts,
                        critique_summary=repair_critique_summary,
                    )
                    critique_feedback = "\n\n".join(
                        part for part in [base_critique_feedback, repair_context] if str(part or "").strip()
                    )
                else:
                    backend_trace = (
                        dict(self._crewai_last_trace)
                        if isinstance(getattr(self, "_crewai_last_trace", None), dict)
                        else {}
                    )
                    backend_trace.update(
                        {
                            "backend": "crewai_code",
                            "execution_strategy": "visualization_node_crew",
                            "crew_mode": "visualization",
                            "analysis_mode": "visualization",
                            "plot_family": plot_family or None,
                            "visual_goal": visual_goal or None,
                            "visualization_role": visualization_role or None,
                            "figure_budget": figure_budget,
                            "figure_intent": figure_intent or None,
                            "complex_visual_type": complex_visual_type or None,
                            "complex_visual_required": bool(complex_visual_required),
                            "complex_visual_rationale": complex_visual_rationale or None,
                            "max_attempts": max_attempts,
                            "attempt_used": attempt,
                            "workspace_dir": self._code_workspace_directory(),
                            "output_dir": str(Path(self.output_dir).resolve()),
                            "reference_ids": list(reference_context.get("reference_ids") or []),
                            "reference_summary": list(reference_context.get("reference_summary") or []),
                            "planner_payload": planner_payload,
                            "figure_plans": list(planner_payload.get("figure_plans") or []),
                            "critic_payload": critic_payload,
                            "deterministic_critic_summary": deterministic_critic_summary or None,
                            "reported_artifacts": list(artifacts),
                            "persisted_artifacts": list(persisted_artifacts),
                            "synced_artifacts": list(artifact_sync.synced_artifacts),
                            "missing_artifacts": list(artifact_sync.missing_artifacts),
                            "debug_trace": {"attempts": list(attempt_debug)},
                        }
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
                    if critic_payload.get("summary"):
                        result_lines.append(f"Critic Verdict: {critic_payload.get('summary')}")
                    return TaskExecutionResult(
                        task_type=TaskType.ANALYSIS,
                        success=True,
                        summary=summary or "Visualization node completed successfully.",
                        final_code=None,
                        code_description=methods or "Executed by visualization node crew.",
                        code_output=self._hard_truncate_text("\n".join([x for x in result_lines if x]), max_chars=120000),
                        total_attempts=attempt,
                        has_visualization=True,
                        visualization_purpose=visual_goal or task_title,
                        visualization_analysis="\n".join(key_results) if key_results else None,
                        retry_error_categories=[item.get("category", ExecutionErrorCategory.UNKNOWN.value) for item in retry_history],
                        retry_actions=retry_actions,
                        retry_error_history=retry_history,
                        skill_selection=skill_trace,
                        code_backend="crewai_code",
                        backend_trace=backend_trace,
                        execution_mode=execution_mode,
                        timeout_seconds_effective=effective_timeout,
                        timeout_decision=timeout_decision,
                    )

                action = (
                    RetryAction.STOP
                    if self._is_crewai_non_retryable_error(last_error)
                    else self._resolve_crewai_code_retry_action(
                        policy=retry_policy,
                        category=category,
                        attempt=attempt,
                    )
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
                    critique_feedback = self._build_crewai_code_retry_guidance(
                        category=category,
                        error_text=last_error,
                        timeout_sec=effective_timeout,
                    )
                continue
            except Exception as exc:
                last_error = str(exc)
                category = self._categorize_crewai_code_error(last_error)
                retry_history.append(
                    {
                        "attempt": str(attempt),
                        "category": category.value,
                        "error": self._hard_truncate_text(last_error, max_chars=5000),
                        "timeout_seconds": str(effective_timeout),
                        "action": RetryAction.STOP.value,
                    }
                )
                retry_actions.append(RetryAction.STOP.value)
                last_category = category
                break

        backend_trace = (
            dict(self._crewai_last_trace)
            if isinstance(getattr(self, "_crewai_last_trace", None), dict)
            else {}
        )
        backend_trace.update(
            {
                "backend": "crewai_code",
                "execution_strategy": "visualization_node_crew",
                "crew_mode": "visualization",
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
        )
        stop_reason = (
            f"Visualization node failed after {len(retry_history)} attempt(s): "
            f"{self._hard_truncate_text(last_error, max_chars=2000)}"
        )
        return TaskExecutionResult(
            task_type=TaskType.ANALYSIS,
            success=False,
            summary="Visualization node failed.",
            final_code=None,
            code_description="Visualization crew execution failed.",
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
            code_backend="crewai_code",
            backend_trace=backend_trace,
            execution_mode=execution_mode,
            timeout_seconds_effective=effective_timeout,
            timeout_decision=timeout_decision,
        )

    def _execute_code_task_crewai_code(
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
        if analysis_mode == "visualization":
            return self._execute_visualization_task_crewai_code(
                task_title=task_title,
                task_description=task_description,
                subtask_results=subtask_results,
                gathered_info=gathered_info,
                execution_profile=profile,
                analysis_contract=analysis_contract,
            )
        is_visualization = False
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
        except Exception as e:
            logger.warning(
                "Failed to prepare CrewAI artifact directories (%s, %s): %s",
                results_dir,
                scripts_dir,
                e,
            )

        profile_timeout = self._parse_positive_int(
            str((timeout_decision or {}).get("approved_timeout_sec", ""))
        )
        default_timeout = max(self._crewai_code_timeout_sec(), 180)
        if profile_timeout is not None:
            default_timeout = max(default_timeout, profile_timeout)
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

        selected_skill_ids, skill_injection, skill_trace = self._select_skill_injection(
            task_title=task_title,
            task_description=task_description,
            task_type=TaskType.CODE,
            is_visualization=is_visualization,
        )
        if selected_skill_ids:
            logger.info(
                "Applying skill injection for crewai-code task | task=%s | skills=%s",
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
        plot_family = (
            self._infer_plot_family(
                task_title=task_title,
                task_description=task_description,
                subtask_results=subtask_results,
            )
            if plotting_requested
            else ""
        )
        reference_context = self._prepare_figure_reference_context(
            task_title=task_title,
            task_description=task_description,
            subtask_results=subtask_results,
            plot_family=plot_family,
            is_visualization=plotting_requested,
        )
        critic_retry_used = False

        base_prompt = self._build_crewai_code_execution_prompt(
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

            logger.info(
                "[%s] CrewAI code execution attempt %s/%s | timeout_sec=%s",
                task_title,
                attempt,
                max_attempts,
                effective_timeout,
            )
            try:
                raw_response = self._kickoff_crewai_code_execution(
                    prompt=prompt,
                    timeout_sec=effective_timeout,
                    task_title=task_title,
                )
                last_raw = raw_response
                parsed = self._extract_json_object(raw_response) or {}

                status = str(parsed.get("status", "")).strip().lower()
                summary = str(parsed.get("summary", "")).strip()
                methods = str(parsed.get("methods", "")).strip()
                explicit_error = str(parsed.get("error", "")).strip()
                key_results = self._uniq_str_list(parsed.get("key_results") or [])
                warnings = self._uniq_str_list(parsed.get("warnings") or [])
                python_only_violation = self._detect_python_only_violation(
                    methods,
                    summary,
                    explicit_error,
                    raw_response,
                    "\n".join(warnings),
                )
                if python_only_violation:
                    explicit_error = python_only_violation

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
                persisted_artifacts = list(artifact_sync.persisted_artifacts)
                attempt_debug.append(
                    {
                        "attempt": attempt,
                        "timeout_seconds": int(effective_timeout),
                        "prompt": prompt,
                        "raw_response": raw_response,
                        "parsed_response": parsed,
                        "reported_artifacts": list(artifacts),
                        "persisted_artifacts": list(persisted_artifacts),
                        "synced_artifacts": list(artifact_sync.synced_artifacts),
                        "missing_artifacts": list(artifact_sync.missing_artifacts),
                        "summary": summary,
                        "methods": methods,
                        "warnings": list(warnings),
                        "key_results": list(key_results),
                    }
                )

                failed = status in {"failed", "fail", "error"}
                if explicit_error:
                    failed = True
                if not failed and not persisted_artifacts:
                    failed = True
                    explicit_error = (
                        "CrewAI artifact persistence validation failed. No files were persisted "
                        "under the mounted workspace output/results or output/scripts directories."
                    )
                if artifact_sync.missing_artifacts:
                    failed = True
                    explicit_error = (
                        "CrewAI artifact persistence validation failed. Reported files were "
                        f"not found on the mounted workspace: {', '.join(artifact_sync.missing_artifacts[:8])}"
                    )

                if failed:
                    last_error = explicit_error or summary or "CrewAI code agent reported failure."
                    category = self._categorize_crewai_code_error(last_error)
                    action = (
                        RetryAction.STOP
                        if self._is_crewai_non_retryable_error(last_error)
                        else self._resolve_crewai_code_retry_action(
                            policy=retry_policy,
                            category=category,
                            attempt=attempt,
                        )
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
                    retry_guidance = self._build_crewai_code_retry_guidance(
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
                    try:
                        figure_critic_summary = self._get_figure_critic().critique(
                            plot_family=plot_family,
                            task_title=task_title,
                            task_description=task_description,
                            artifacts=persisted_artifacts,
                            structured_results_summary="\n".join(key_results) or methods or summary,
                            reference_summary=reference_context.get("reference_summary"),
                            figure_planner_spec=str(reference_context.get("figure_planner_spec") or ""),
                            output_dir=Path(self.output_dir),
                        ).as_dict()
                    except Exception as e:
                        logger.warning("Figure critic skipped after successful plot generation: %s", e)
                        figure_critic_summary = {
                            "critic_issues": [f"Figure critic unavailable: {e}"],
                            "revised_plot_spec": "",
                            "retry_recommended": False,
                            "issue_flags": ["critic_unavailable"],
                            "reviewed_figure_paths": [
                                str(path)
                                for path in persisted_artifacts
                                if self._is_figure_like_path(path)
                            ],
                        }

                if (
                    figure_critic_summary.get("retry_recommended")
                    and not critic_retry_used
                    and attempt < max_attempts
                ):
                    critic_retry_used = True
                    last_error = (
                        "Figure critique requested a redraw: "
                        + "; ".join(list(figure_critic_summary.get("critic_issues") or [])[:4])
                    )
                    category = ExecutionErrorCategory.RUNTIME
                    action = RetryAction.RETHINK
                    attempt_record = {
                        "attempt": str(attempt),
                        "category": category.value,
                        "error": self._hard_truncate_text(last_error, max_chars=5000),
                        "timeout_seconds": str(effective_timeout),
                        "action": action.value,
                        "source": "figure_critic",
                    }
                    retry_history.append(attempt_record)
                    retry_actions.append(action.value)
                    last_category = category
                    retry_guidance = self._build_crewai_code_retry_guidance(
                        category=category,
                        error_text=last_error,
                        timeout_sec=effective_timeout,
                    )
                    critic_guidance = self._build_figure_critic_retry_guidance(figure_critic_summary)
                    repair_context = self._build_visual_repair_context_block(
                        task_title=task_title,
                        persisted_artifacts=persisted_artifacts,
                        critique_summary=figure_critic_summary,
                    )
                    if critic_guidance:
                        retry_guidance = f"{retry_guidance}\n\n{critic_guidance}" if retry_guidance else critic_guidance
                    if repair_context:
                        retry_guidance = f"{retry_guidance}\n\n{repair_context}" if retry_guidance else repair_context
                    continue
                if figure_critic_summary.get("retry_recommended"):
                    last_error = (
                        "Figure critique requested a redraw: "
                        + "; ".join(list(figure_critic_summary.get("critic_issues") or [])[:4])
                    )
                    category = ExecutionErrorCategory.RUNTIME
                    retry_history.append(
                        {
                            "attempt": str(attempt),
                            "category": category.value,
                            "error": self._hard_truncate_text(last_error, max_chars=5000),
                            "timeout_seconds": str(effective_timeout),
                            "action": RetryAction.STOP.value,
                            "source": "figure_critic",
                        }
                    )
                    retry_actions.append(RetryAction.STOP.value)
                    last_category = category
                    break

                backend_trace = (
                    dict(self._crewai_last_trace)
                    if isinstance(getattr(self, "_crewai_last_trace", None), dict)
                    else {}
                )
                backend_trace.update(
                    {
                        "backend": "crewai_code",
                        "max_attempts": max_attempts,
                        "attempt_used": attempt,
                        "retry_policy_max_attempts": retry_policy.max_attempts,
                        "timeout_ladder": [int(x) for x in timeout_ladder],
                        "workspace_dir": self._code_workspace_directory(),
                        "output_dir": str(Path(self.output_dir).resolve()),
                        "visualization_requested": bool(is_visualization),
                        "plot_prompt_requested": bool(plotting_requested),
                        "structured_reuse_mode": reuse_plan.mode,
                        "structured_reuse_paths": list(reuse_plan.upstream_structured_paths[:12]),
                        "plot_family": plot_family or None,
                        "reference_ids": list(reference_context.get("reference_ids") or []),
                        "reference_summary": list(reference_context.get("reference_summary") or []),
                        "reference_style_cues": list(reference_context.get("style_cues") or []),
                        "reference_visual_patterns": list(reference_context.get("reference_visual_patterns") or []),
                        "figure_planner_spec": str(reference_context.get("figure_planner_spec") or ""),
                        "figure_critic_summary": figure_critic_summary or None,
                        "reported_artifacts": list(artifacts),
                        "persisted_artifacts": list(persisted_artifacts),
                        "synced_artifacts": list(artifact_sync.synced_artifacts),
                        "missing_artifacts": list(artifact_sync.missing_artifacts),
                        "debug_trace": {
                            "base_prompt": base_prompt,
                            "attempts": list(attempt_debug),
                        },
                    }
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
                if artifact_sync.synced_artifacts:
                    result_lines.append("Synced Artifacts:")
                    result_lines.extend([f"- {x}" for x in artifact_sync.synced_artifacts])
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
                    code_description=methods or "Executed by CrewAI CodeInterpreter.",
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
                    code_backend="crewai_code",
                    backend_trace=backend_trace,
                    execution_mode=execution_mode,
                    timeout_seconds_effective=effective_timeout,
                    timeout_decision=timeout_decision,
                )
            except Exception as e:
                last_error = str(e)
                category = self._categorize_crewai_code_error(last_error)
                attempt_debug.append(
                    {
                        "attempt": attempt,
                        "timeout_seconds": int(effective_timeout),
                        "prompt": prompt,
                        "raw_response": "",
                        "parsed_response": {},
                        "reported_artifacts": [],
                        "persisted_artifacts": [],
                        "synced_artifacts": [],
                        "missing_artifacts": [],
                        "summary": "",
                        "methods": "",
                        "warnings": [],
                        "key_results": [],
                        "exception": self._hard_truncate_text(last_error, max_chars=8000),
                    }
                )
                action = (
                    RetryAction.STOP
                    if self._is_crewai_non_retryable_error(last_error)
                    else self._resolve_crewai_code_retry_action(
                        policy=retry_policy,
                        category=category,
                        attempt=attempt,
                    )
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
                retry_guidance = self._build_crewai_code_retry_guidance(
                    category=category,
                    error_text=last_error,
                    timeout_sec=effective_timeout,
                )
                continue

        backend_trace = (
            dict(self._crewai_last_trace)
            if isinstance(getattr(self, "_crewai_last_trace", None), dict)
            else {}
        )
        backend_trace.update(
            {
                "backend": "crewai_code",
                "max_attempts": max_attempts,
                "attempt_used": len(retry_history),
                "retry_policy_max_attempts": retry_policy.max_attempts,
                "timeout_ladder": [int(x) for x in timeout_ladder],
                "workspace_dir": self._code_workspace_directory(),
                "output_dir": str(Path(self.output_dir).resolve()),
                "visualization_requested": bool(is_visualization),
                "plot_prompt_requested": bool(plotting_requested),
                "structured_reuse_mode": reuse_plan.mode,
                "structured_reuse_paths": list(reuse_plan.upstream_structured_paths[:12]),
                "plot_family": plot_family or None,
                "reference_ids": list(reference_context.get("reference_ids") or []),
                "reference_summary": list(reference_context.get("reference_summary") or []),
                "reference_style_cues": list(reference_context.get("style_cues") or []),
                "reference_visual_patterns": list(reference_context.get("reference_visual_patterns") or []),
                "figure_planner_spec": str(reference_context.get("figure_planner_spec") or ""),
                "debug_trace": {
                    "base_prompt": base_prompt,
                    "attempts": list(attempt_debug),
                },
            }
        )
        last_action = retry_actions[-1] if retry_actions else RetryAction.STOP.value
        last_category_value = (
            retry_history[-1].get("category", ExecutionErrorCategory.UNKNOWN.value)
            if retry_history
            else ExecutionErrorCategory.UNKNOWN.value
        )
        stop_reason = (
            f"CrewAI code agent failed after {len(retry_history)} attempt(s): "
            f"last_category={last_category_value}, last_action={last_action}. "
            f"{self._hard_truncate_text(last_error, max_chars=2000)}"
        )
        return TaskExecutionResult(
            task_type=TaskType.ANALYSIS,
            success=False,
            summary="Analysis node failed.",
            final_code=None,
            code_description="CrewAI code execution failed.",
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
            code_backend="crewai_code",
            backend_trace=backend_trace,
            execution_mode=execution_mode,
            timeout_seconds_effective=effective_timeout,
            timeout_decision=timeout_decision,
        )
