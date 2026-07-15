"""Task execution orchestration for analysis and report workflows."""

import logging
from dataclasses import dataclass
import os
import re
import json
import hashlib
import shutil
import subprocess
from typing import Optional, List, Dict, Callable, Any, Tuple, Set

from app.services.llm.llm_gateway import LLMGateway
from app.config.executor_config import get_executor_settings
from app.services.interpreter.execution.task_execution_services import (
    ExecutionContextBuilder,
    InfoGatheringService,
    NodeExecutionService,
    ReportExecutionService,
    initialize_execution_runtime,
)
from app.services.interpreter.metadata import FileMetadata
from app.services.interpreter.metadata.data_inventory import (
    build_lightweight_metadata,
    discover_data_file_paths,
    is_path_under,
)
from app.services.interpreter.report.report_judge import ReportJudgeService
from app.services.interpreter.report.report_json_contract import extract_json_object as extract_json_object_contract
from app.services.interpreter.execution.task_executor_acpx import TaskExecutorACPXMixin
from app.services.interpreter.execution.task_executor_crewai import TaskExecutorCrewAICodingMixin
from app.services.interpreter.report.task_executor_report import TaskExecutorReportMixin
from app.services.interpreter.execution.task_executor_types import (
    ExecutionErrorCategory,
    RetryAction,
    TaskExecutionResult,
    TaskType,
)
from app.services.interpreter.prompts.task_executer import (
    TASK_TYPE_SYSTEM_PROMPT,
    TASK_TYPE_USER_PROMPT_TEMPLATE,
    TEXT_TASK_PROMPT_TEMPLATE,
)
from app.services.interpreter.metadata.image_analyzer import ImageAnalyzer
from app.services.interpreter.shared.evidence_store import EvidenceStore
from app.utils.env_utils import read_bool_env
from app.utils.text_utils import truncate_text
from app.services.interpreter.research.deep_research_agent import DeepResearchAgent
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OpenCodeModelCandidate:
    provider_id: str
    model_id: str
    source: str = ""

    @property
    def key(self) -> str:
        provider = str(self.provider_id or "").strip()
        model = str(self.model_id or "").strip()
        return f"{provider}/{model}" if provider and model else model


class TaskExecutor(TaskExecutorReportMixin, TaskExecutorACPXMixin, TaskExecutorCrewAICodingMixin):
    """Task executor for analysis/report tasks; analysis tasks use ACPX on this branch."""
    @staticmethod
    def _is_path_under(path: Path, root: Path) -> bool:
        return is_path_under(path, root)

    def __init__(
        self,
        data_file_paths: Optional[List[str]] = None,
        data_dir: Optional[str] = None,
        llm_provider: str = "qwen",
        docker_image: str = "agent-plotter",
        docker_timeout: int = 60,
        output_dir: Optional[str] = None,
        interpreter_type: str = "acpx",
        venv_path: Optional[str] = None,
        readme_filenames: Optional[List[str]] = None
    ):
        """Initialize task executor."""
        context = ExecutionContextBuilder(
            data_file_paths=data_file_paths,
            data_dir=data_dir,
            llm_provider=llm_provider,
            output_dir=output_dir,
            readme_filenames=readme_filenames,
        ).build()
        runtime_services = initialize_execution_runtime(context)

        self.data_dir = context.data_dir
        self.data_file_paths = context.data_file_paths
        self.data_filenames = context.data_filenames
        self.output_dir = context.output_dir
        self.metadata_description = context.metadata_description
        self.readme_path_hints = context.readme_path_hints
        self.readme_file_path = context.readme_file_path
        self.metadata_list = context.metadata_list
        self.image_descriptions = context.image_descriptions
        self.non_code_model = context.non_code_model
        self.code_model = context.code_model
        self.llm_gateway = context.llm_gateway
        self.llm_service = runtime_services.llm_service
        self._text_summary_cache = context.text_summary_cache
        self.evidence_store = runtime_services.evidence_store
        self.deep_research_agent = runtime_services.deep_research_agent
        self.report_judge_service = runtime_services.report_judge_service

        logger.info(
            "TaskExecutor LLM config: provider=%s, non_code_model=%s, code_model=%s",
            self.llm_gateway.provider,
            self.non_code_model or self.llm_gateway.model,
            self.code_model or self.non_code_model or self.llm_gateway.model,
        )
        self._data_fingerprint = self._build_data_fingerprint()
        if self.metadata_description:
            self.readme_path_hints = self._extract_readme_path_hints_llm(self.metadata_description)
        self._bootstrap_readme_glossary_card()
        self._bootstrap_local_index_cards()
        self.code_generator = None
        self.code_executor_backend = self._resolve_code_executor_backend()
        self.acpx_agent_name = getattr(self, "acpx_agent_name", None)
        self._crewai_last_trace: Dict[str, Any] = {}
        self.info_gathering_service = InfoGatheringService(self)
        self.report_execution_service = ReportExecutionService(self)
        self.node_execution_service = NodeExecutionService(
            self,
            info_gathering_service=self.info_gathering_service,
            report_execution_service=self.report_execution_service,
        )
        logger.info(
            "Code executor backend resolved: %s%s",
            self.code_executor_backend,
            f" ({self.acpx_agent_name})" if self.code_executor_backend == "acpx" and self.acpx_agent_name else "",
        )
        self.interpreter_type = "acpx"
        del docker_image, docker_timeout, interpreter_type, venv_path
        logger.info(
            "TaskExecutor initialized | interpreter=%s | data_dir=%s | output_dir=%s",
            self.interpreter_type,
            self.data_dir,
            self.output_dir,
        )

    @staticmethod
    def _normalize_opencode_model_hint(value: Optional[str]) -> Optional[str]:
        raw = str(value or "").strip()
        if not raw:
            return None
        if "/" in raw:
            _, raw = raw.split("/", 1)
        normalized = raw.strip()
        return normalized or None

    def _preferred_opencode_model_hint(self, requested_model: Optional[str]) -> Optional[str]:
        for candidate in (
            requested_model,
            getattr(self, "code_model", None),
            getattr(self, "non_code_model", None),
            os.getenv("OPENCODE_MODEL"),
        ):
            normalized = self._normalize_opencode_model_hint(candidate)
            if normalized:
                return normalized
        return None

    @staticmethod
    def _build_opencode_candidate_list(
        *,
        providers_info: Optional[Dict[str, Any]],
        requested_model: Optional[str],
    ) -> List[OpenCodeModelCandidate]:
        info = providers_info if isinstance(providers_info, dict) else {}
        providers = info.get("providers") if isinstance(info.get("providers"), list) else []
        default_map = info.get("default") if isinstance(info.get("default"), dict) else {}
        requested_key = str(requested_model or "").strip()
        requested_model_id = requested_key.split("/", 1)[-1].strip() if requested_key else ""
        requested_provider_id = requested_key.split("/", 1)[0].strip() if "/" in requested_key else ""

        ordered: List[OpenCodeModelCandidate] = []
        seen: Set[str] = set()

        def _append(provider_id: str, model_id: str, *, source: str) -> None:
            provider_text = str(provider_id or "").strip()
            model_text = str(model_id or "").strip()
            if not provider_text or not model_text:
                return
            key = f"{provider_text}/{model_text}"
            if key in seen:
                return
            seen.add(key)
            ordered.append(
                OpenCodeModelCandidate(
                    provider_id=provider_text,
                    model_id=model_text,
                    source=source,
                )
            )

        provider_models: Dict[str, List[str]] = {}
        for provider in providers:
            if not isinstance(provider, dict):
                continue
            provider_id = str(provider.get("id") or "").strip()
            if not provider_id:
                continue
            models_obj = provider.get("models")
            models: List[str] = []
            if isinstance(models_obj, dict):
                for model_id, model_meta in models_obj.items():
                    if isinstance(model_meta, dict):
                        status = str(model_meta.get("status") or "active").strip().lower()
                        if status and status not in {"active", "available", "ready"}:
                            continue
                    model_text = str(model_id or "").strip()
                    if model_text:
                        models.append(model_text)
            elif isinstance(models_obj, list):
                for model_meta in models_obj:
                    if not isinstance(model_meta, dict):
                        continue
                    status = str(model_meta.get("status") or "active").strip().lower()
                    if status and status not in {"active", "available", "ready"}:
                        continue
                    model_text = str(
                        model_meta.get("id")
                        or model_meta.get("name")
                        or model_meta.get("model")
                        or ""
                    ).strip()
                    if model_text:
                        models.append(model_text)
            provider_models[provider_id] = models

        if requested_model_id:
            for provider_id, models in provider_models.items():
                if requested_provider_id and provider_id != requested_provider_id:
                    continue
                if requested_model_id in models:
                    _append(provider_id, requested_model_id, source="matched_hint")

        default_opencode_model = str(default_map.get("opencode") or "").strip()
        if default_opencode_model:
            _append("opencode", default_opencode_model, source="serve_default")

        for model_id in provider_models.get("opencode", []):
            _append("opencode", model_id, source="catalog")

        for provider_id, models in provider_models.items():
            if provider_id == "opencode":
                continue
            for model_id in models:
                _append(provider_id, model_id, source="catalog")

        return ordered

    def _resolve_opencode_provider_model_candidates(
        self,
        requested_model: Optional[str],
    ) -> List[OpenCodeModelCandidate]:
        providers_info = self._opencode_http(
            method="GET",
            path="/providers",
            timeout_sec=self._opencode_timeout_sec(),
        )
        return self._build_opencode_candidate_list(
            providers_info=providers_info if isinstance(providers_info, dict) else {},
            requested_model=self._preferred_opencode_model_hint(requested_model),
        )

    def _chat_via_opencode_serve(self, prompt: str, requested_model: Optional[str]) -> str:
        self._ensure_opencode_serve()
        timeout_sec = self._opencode_timeout_sec()
        requested_hint = self._preferred_opencode_model_hint(requested_model)
        candidates = list(self._resolve_opencode_provider_model_candidates(requested_hint))
        tried_keys: List[str] = []

        for candidate in candidates:
            tried_keys.append(candidate.key)
            session = self._opencode_http(
                method="POST",
                path="/session",
                payload={
                    "cwd": self._opencode_directory(),
                    "provider_id": candidate.provider_id,
                    "model_id": candidate.model_id,
                },
                timeout_sec=timeout_sec,
            )
            session_id = str((session or {}).get("id") or "").strip()
            if not session_id:
                continue
            response = self._opencode_http(
                method="POST",
                path=f"/session/{session_id}/message",
                payload={"role": "user", "content": prompt},
                timeout_sec=timeout_sec,
            )
            parts = response.get("parts") if isinstance(response, dict) else []
            for part in parts if isinstance(parts, list) else []:
                if not isinstance(part, dict):
                    continue
                if str(part.get("type") or "").strip().lower() != "text":
                    continue
                text = str(part.get("text") or "").strip()
                if not text:
                    continue
                self._opencode_last_trace = {
                    "provider_id": candidate.provider_id,
                    "model_id": candidate.model_id,
                    "requested_model": requested_hint,
                    "provider_candidates_tried": tried_keys,
                }
                return text

        self._opencode_last_trace = {
            "requested_model": requested_hint,
            "provider_candidates_tried": tried_keys,
        }
        raise RuntimeError("OpenCode serve did not return a text response from any candidate model.")

    def _format_datasets_summary(self) -> str:
        """Format a concise summary for all discovered datasets."""
        summaries = []
        for i, metadata in enumerate(self.metadata_list, 1):
            summary = f"""### Dataset {i}: {metadata.filename}\n- File path: {Path(metadata.file_path).as_posix()}\n- Format: {metadata.file_extension or 'N/A'}\n- File size: {metadata.file_size_bytes} bytes"""
            summaries.append(summary)
        return "\n\n".join(summaries)

    def _select_skill_injection(
        self,
        *,
        task_title: str,
        task_description: str,
        task_type: TaskType,
        is_visualization: bool = False,
    ) -> Tuple[List[str], str, Dict[str, Any]]:
        del task_title, task_description, task_type, is_visualization
        return [], "", {
            "selector": "crewai_skills_only",
            "selected_skill_ids": [],
            "injected_skill_ids": [],
            "injection_budget_chars": 0,
            "injection_actual_chars": 0,
            "errors": [],
        }

    def _summarize_text_to_limit(self, text: str, *, max_chars: int) -> Optional[str]:
        if self._read_bool_env("PLAN_EXECUTOR_SKIP_LLM_COMPRESSION", default=True):
            return None

        value_hash = hashlib.sha1(text.encode("utf-8")).hexdigest()
        cache_key = f"{value_hash}:{max_chars}"
        cached = self._text_summary_cache.get(cache_key)
        if cached is not None:
            return cached

        raw_cap = self._parse_positive_int_env("TRIM_LLM_MAX_INPUT_CHARS")
        cap = int(raw_cap) if raw_cap is not None else 180000
        max_input_chars = max(8000, min(cap, max_chars * 4))
        if len(text) > max_input_chars:
            half = max_input_chars // 2
            value_for_prompt = text[:half] + "\n...\n" + text[-half:]
        else:
            value_for_prompt = text

        prompt = (
            "Compress the following text while keeping critical facts.\n"
            f"Constraints:\n"
            f"1) Output plain text only.\n"
            f"2) Keep important numbers, file paths, and conclusions.\n"
            f"3) Final output must be <= {max_chars} characters.\n\n"
            "Text to compress:\n"
            f"{value_for_prompt}"
        )

        try:
            summarized = self.llm_service.chat(prompt=prompt, temperature=0.1)
        except Exception:
            return None

        if not summarized:
            return None

        result = str(summarized).strip()
        if len(result) > max_chars:
            result = result[: max_chars - 3] + "..." if max_chars > 3 else result[:max_chars]
        if result:
            if len(self._text_summary_cache) >= 256:
                self._text_summary_cache.pop(next(iter(self._text_summary_cache)))
            self._text_summary_cache[cache_key] = result
        return result

    def _trim_text(self, text: str, *, max_chars: int) -> str:
        if not text:
            return ""
        if len(text) <= max_chars:
            return text
        if not self._read_bool_env("PLAN_EXECUTOR_SKIP_LLM_COMPRESSION", default=True):
            summarized = self._summarize_text_to_limit(text, max_chars=max_chars)
            if summarized is not None:
                return summarized
        return truncate_text(text, max_chars)

    @staticmethod
    def _hard_truncate_text(text: Any, *, max_chars: int) -> str:
        raw = str(text or "")
        if len(raw) <= max_chars:
            return raw
        if max_chars <= 3:
            return raw[:max_chars]
        return raw[: max_chars - 3] + "..."

    def _extract_readme_path_hints_llm(self, content: str, max_lines: int = 20, max_chars: int = 1200) -> str:
        """Use LLM to extract lightweight path/file hints from README without full content."""
        if not content:
            return ""

        content = self._trim_text(content, max_chars=100000)

        system_prompt = (
            "You extract only file paths and directory hints from README text. "
            "Return at most 20 concise lines, no extra commentary."
        )
        user_prompt = (
            "Extract any file paths, directory locations, or file-name hints that help locate data files. "
            "If none, return an empty response.\n\nREADME:\n"
            f"{content}"
        )
        prompt = f"{system_prompt}\n\n{user_prompt}"

        try:
            response = self.llm_service.chat(prompt=prompt)
            text = response.strip()
            if not text:
                return ""
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            if len(lines) > max_lines:
                lines = lines[:max_lines]
            result = "\n".join(lines)
            if len(result) > max_chars:
                result = result[:max_chars].rstrip() + "..."
            return result
        except Exception as e:
            logger.warning(f"Failed to extract README path hints via LLM: {e}")
            return ""

    def _analyze_task_type(self, task_title: str, task_description: str) -> TaskType:
        """Default ordinary nodes to analysis; report remains explicitly forced."""
        datasets_summary = self._format_datasets_summary()
        user_prompt = TASK_TYPE_USER_PROMPT_TEMPLATE.format(
            datasets_info=datasets_summary,
            task_title=task_title,
            task_description=task_description
        )
        
        full_prompt = f"{TASK_TYPE_SYSTEM_PROMPT}\n\n{user_prompt}"
        
        try:
            response = self.llm_service.chat(prompt=full_prompt)
            response_text = response.strip()
            
            # Try parsing JSON directly from model output.
            import json
            
            # Strip markdown fences if present.
            if response_text.startswith("```"):
                lines = response_text.splitlines()
                if lines: lines.pop(0)
                if lines and lines[-1].strip() == "```":
                    lines.pop()
                response_text = "\n".join(lines).strip()
            
            # Locate JSON object boundaries.
            start = response_text.find("{")
            end = response_text.rfind("}")
            if start != -1 and end != -1:
                json_str = response_text[start:end+1]
                result = json.loads(json_str)
                task_type_str = str(result.get("task_type", "analysis")).strip().lower()

                if task_type_str == "report":
                    logger.info("Task type detection (LLM): REPORT")
                    return TaskType.REPORT
                logger.info("Task type detection (LLM): ANALYSIS")
                return TaskType.ANALYSIS

        except Exception as e:
            logger.warning("Task type detection via LLM failed (%s); defaulting to ANALYSIS.", e)

        logger.info("Task type detection: ANALYSIS (default)")
        return TaskType.ANALYSIS

    @staticmethod
    def _parse_positive_int(raw: str) -> Optional[int]:
        try:
            value = int(str(raw).strip())
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None

    def _parse_positive_int_env(self, env_name: str) -> Optional[int]:
        raw = os.getenv(env_name)
        if raw is None:
            return None
        value = self._parse_positive_int(raw)
        if value is None:
            logger.warning(
                f"Invalid integer value for {env_name}={raw!r}; ignoring override."
            )
        return value

    @staticmethod
    def _read_bool_env(name: str, default: bool = False) -> bool:
        raw = os.getenv(name)
        if raw is None:
            return default
        return str(raw).strip().lower() in {"1", "true", "yes", "on"}

    def _execute_text_task(

        self,
        task_title: str,
        task_description: str,
        subtask_results: str = "",
        gathered_info: str = ""
    ) -> TaskExecutionResult:
        """Execute a text-only task without running code."""
        metadata_desc = (
            self._trim_text(self.readme_path_hints, max_chars=8000)
            if self.readme_path_hints
            else "(No README path hints available)"
        )
        datasets_detail = (
            f"- Data directory: {Path(self.data_dir).as_posix()}\n"
            f"- Total discovered files: {len(self.metadata_list)}\n"
            "- File/path semantics should be inferred from gathered evidence cards."
        )

        prompt = TEXT_TASK_PROMPT_TEMPLATE.format(
            metadata_description=metadata_desc,
            datasets_info=datasets_detail,
            subtask_results=subtask_results if subtask_results else "(No sub-task results)",
            gathered_info=gathered_info if gathered_info else "(No additional information gathered)",
            task_title=task_title,
            task_description=task_description
        )

        _, skill_injection, skill_trace = self._select_skill_injection(
            task_title=task_title,
            task_description=task_description,
            task_type=TaskType.TEXT,
            is_visualization=False,
        )
        if skill_injection:
            prompt = f"{skill_injection}\n\n{prompt}"

        response = self.llm_service.chat(prompt=prompt)
        return TaskExecutionResult(
            task_type=TaskType.TEXT,
            success=True,
            text_response=response,
            gathered_info=gathered_info if gathered_info else None,
            skill_selection=skill_trace,
            execution_mode="foreground",
        )

    @staticmethod
    def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
        return extract_json_object_contract(text)

    @staticmethod
    def _uniq_str_list(values: List[Any]) -> List[str]:
        unique: List[str] = []
        seen: Set[str] = set()
        for item in values or []:
            text = str(item or "").strip()
            if not text or text in seen:
                continue
            seen.add(text)
            unique.append(text)
        return unique

    @staticmethod
    def _is_figure_like_path(path: str) -> bool:
        lower = str(path or "").strip().lower()
        if not lower:
            return False
        return lower.endswith((".png", ".jpg", ".jpeg", ".svg", ".pdf", ".webp"))

    @staticmethod
    def _normalize_path_text(path: str) -> str:
        text = str(path or "").strip().strip("`").strip().strip('"').strip("'")
        if not text:
            return ""
        if text.startswith("<") and text.endswith(">"):
            text = text[1:-1].strip()
        return text.replace("\\", "/")

    def execute(
        self,
        task_title: str,
        task_description: str,
        subtask_results: str = "",
        force_task_type: Optional[str] = None,
        skip_info_gathering: bool = False,
        is_visualization: bool = False,
        execution_profile: Optional[Dict[str, Any]] = None,
    ) -> TaskExecutionResult:
        """Compatibility facade delegating to the split execution services."""
        return self.node_execution_service.execute(
            task_title=task_title,
            task_description=task_description,
            subtask_results=subtask_results,
            force_task_type=force_task_type,
            skip_info_gathering=skip_info_gathering,
            is_visualization=is_visualization,
            execution_profile=execution_profile,
        )


# ============================================================

# Convenience helper
# ============================================================

def execute_task(
    data_file_paths: List[str],
    task_title: str,
    task_description: str,
    subtask_results: str = "",
    skip_info_gathering: bool = False,
    is_visualization: bool = False,
    **kwargs
) -> TaskExecutionResult:
    """Convenience wrapper for single-call task execution."""
    executor = TaskExecutor(data_file_paths=data_file_paths, **kwargs)
    return executor.execute(
        task_title=task_title, 
        task_description=task_description,
        subtask_results=subtask_results,
        skip_info_gathering=skip_info_gathering,
        is_visualization=is_visualization
    )
