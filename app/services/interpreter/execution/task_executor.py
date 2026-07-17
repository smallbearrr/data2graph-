"""Task execution orchestration for analysis and report workflows."""

import logging
import os
import json
import threading
from typing import Optional, List, Dict, Any, Tuple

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
from app.services.interpreter.execution.task_executor_core import TaskExecutorCoreMixin
from app.services.interpreter.execution.crewai_adapter import CrewAIAdapterMixin
from app.services.interpreter.execution.executor_workspace import TaskExecutorWorkspaceMixin
from app.services.interpreter.report.task_executor_report import TaskExecutorReportMixin
from app.services.interpreter.execution.task_executor_types import (
    ExecutionErrorCategory,
    RetryAction,
    TaskExecutionResult,
    TaskType,
)
from app.services.interpreter.prompts.task_executor import TEXT_TASK_PROMPT_TEMPLATE
from app.services.interpreter.metadata.image_analyzer import ImageAnalyzer
from app.services.interpreter.shared.evidence_store import EvidenceStore
from app.utils.env_utils import read_bool_env, read_positive_int_env
from app.utils.llm_text_compressor import LLMTextCompressor
from app.utils.text_utils import parse_positive_int, truncate_text, uniq_str_list
from app.services.interpreter.research.deep_research_agent import DeepResearchAgent
from pathlib import Path
from app.config import env_flags

logger = logging.getLogger(__name__)


class TaskExecutor(
    TaskExecutorReportMixin,
    TaskExecutorACPXMixin,
    TaskExecutorWorkspaceMixin,
    CrewAIAdapterMixin,
    TaskExecutorCoreMixin,
):
    """Task executor for analysis/report tasks; analysis tasks use ACPX on this branch.

    Base order matters: TaskExecutorACPXMixin must precede the others so its
    _resolve_code_executor_backend / _extract_required_figure_paths win. See
    tests/unit/test_task_executor_mro.py.
    """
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
        """Initialize task executor.

        Note: docker_image, docker_timeout, interpreter_type, and venv_path are
        deprecated no-ops kept for call-site compatibility; the analysis backend
        is fixed to ACPX on this branch.
        """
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
        self.readme_file_path = context.readme_file_path
        self.metadata_list = context.metadata_list
        self.image_descriptions = context.image_descriptions
        self.non_code_model = context.non_code_model
        self.code_model = context.code_model
        self.llm_gateway = context.llm_gateway
        self.llm_service = runtime_services.llm_service
        self._llm_text_compressor = LLMTextCompressor(
            self.llm_service,
            max_input_chars=env_flags.trim_llm_max_input_chars(),
        )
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
        # LLM-backed bootstrap work (README hint extraction, glossary/index
        # evidence cards) is deferred to prepare() / first property access so
        # constructing a TaskExecutor performs no network calls (P1-5).
        self._readme_path_hints_cache: Optional[str] = None
        self._prepared = False
        self._prepare_lock = threading.Lock()
        self.code_generator = None
        self.code_executor_backend = self._resolve_code_executor_backend()
        self.acpx_agent_name = getattr(self, "acpx_agent_name", None)
        self._code_exec_last_trace: Dict[str, Any] = {}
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
        logger.info(
            "TaskExecutor initialized | interpreter=%s | data_dir=%s | output_dir=%s",
            self.interpreter_type,
            self.data_dir,
            self.output_dir,
        )

    @property
    def readme_path_hints(self) -> str:
        """Path/file hints extracted from the README (lazy; first access may call the LLM)."""
        if self._readme_path_hints_cache is None:
            self._readme_path_hints_cache = (
                self._extract_readme_path_hints_llm(self.metadata_description)
                if self.metadata_description
                else ""
            )
        return self._readme_path_hints_cache

    def prepare(self) -> None:
        """Idempotent one-time bootstrap (may call the LLM); safe from worker threads."""
        if self._prepared:
            return
        with self._prepare_lock:
            if self._prepared:
                return
            self._bootstrap_readme_glossary_card()
            self._bootstrap_local_index_cards()
            self._prepared = True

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
        """Per-task skill injection is currently disabled; skills load via CrewAI only.

        Kept as an interface so callers and the skill_selection trace fields in
        TaskExecutionResult / node_output.json stay stable.
        """
        del task_title, task_description, task_type, is_visualization
        logger.debug("Per-task skill injection disabled (crewai_skills_only selector).")
        return [], "", {
            "selector": "crewai_skills_only",
            "selected_skill_ids": [],
            "injected_skill_ids": [],
            "injection_budget_chars": 0,
            "injection_actual_chars": 0,
            "errors": [],
        }

    def _summarize_text_to_limit(self, text: str, *, max_chars: int) -> Optional[str]:
        if env_flags.skip_llm_compression():
            return None
        return self._llm_text_compressor.compress(text, max_chars=max_chars)

    def _trim_text(self, text: str, *, max_chars: int) -> str:
        if not text:
            return ""
        if len(text) <= max_chars:
            return text
        if not env_flags.skip_llm_compression():
            summarized = self._summarize_text_to_limit(text, max_chars=max_chars)
            if summarized is not None:
                return summarized
        return truncate_text(text, max_chars)

    @staticmethod
    def _hard_truncate_text(text: Any, *, max_chars: int) -> str:
        return truncate_text(str(text or ""), max_chars)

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

    _REPORT_TASK_MARKERS = (
        "experimental results section",
        "final report",
        "write report",
        "report section",
    )

    def _analyze_task_type(self, task_title: str, task_description: str) -> TaskType:
        """Rule-based task-type detection.

        The plan executor always forces the task type per node metadata, so
        this only serves direct callers (e.g. the execute_task helper). The
        previous LLM round-trip added latency/cost for a decision that is
        deterministic in practice.
        """
        text = f"{task_title}\n{task_description}".lower()
        if any(marker in text for marker in self._REPORT_TASK_MARKERS):
            logger.info("Task type detection (rule): REPORT")
            return TaskType.REPORT
        logger.info("Task type detection (rule): ANALYSIS (default)")
        return TaskType.ANALYSIS

    _parse_positive_int = staticmethod(parse_positive_int)

    def _parse_positive_int_env(self, env_name: str) -> Optional[int]:
        raw = os.getenv(env_name)
        if raw is None:
            return None
        value = read_positive_int_env(env_name)
        if value is None:
            logger.warning(
                f"Invalid integer value for {env_name}={raw!r}; ignoring override."
            )
        return value

    _read_bool_env = staticmethod(read_bool_env)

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

    _uniq_str_list = staticmethod(uniq_str_list)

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
