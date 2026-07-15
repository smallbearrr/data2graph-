"""Structural interfaces for the helper services that hang off a host object.

Several interpreter services are constructed with an ``owner`` back-reference
(the PlanExecutorInterpreter or TaskExecutor that created them) and call into
it. These Protocols spell out exactly which members each service needs, so the
coupling is checkable and greppable instead of hiding behind ``Any``.

They are typing-only: nothing here is enforced at runtime, and the concrete
classes satisfy them structurally without importing this module. Keep each
Protocol to the members its service actually uses -- the lists double as the
dependency map for splitting the host classes apart.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol


class PlanNodeExecutionOwner(Protocol):
    """PlanExecutorInterpreter members used by PlanNodeExecutionService."""

    tree: Any
    task_executor: Any
    _all_generated_files: List[str]
    _node_status: Dict[int, Any]
    _node_records: Dict[int, Any]
    _execution_state_lock: Any
    _artifact_scan_lock: Any

    def _get_node_status(self, node_id: int) -> Any: ...

    @staticmethod
    def _calc_duration_seconds(started_at: Optional[str], completed_at: Optional[str]) -> Optional[float]: ...

    def _collect_dependency_context(self, node_id: int) -> str: ...

    def _build_report_binding_metadata(self, *, node_id: int, node: Any) -> Dict[str, Any]: ...

    def _derive_structured_visualizations(
        self, *, node: Any, result: Any, generated_files: List[str]
    ) -> List[str]: ...

    def _scan_generated_file_states(self) -> Dict[str, Any]: ...

    def _update_analysis_report_for_node(self, node_id: int, node: Any, record: Any) -> None: ...

    def _refresh_node_outputs_index(self) -> None: ...


class InfoGatheringOwner(Protocol):
    """TaskExecutor members used by InfoGatheringService."""

    evidence_store: Any
    readme_path_hints: str
    _data_fingerprint: str

    @staticmethod
    def _read_bool_env(name: str, default: bool = False) -> bool: ...

    def _parse_positive_int_env(self, env_name: str) -> Optional[int]: ...

    def _build_shared_info_context(self, *, query_text: str = "") -> str: ...

    def _rank_bundle_files_for_query(
        self,
        *,
        query_text: str,
        bundle_notes: List[Dict[str, Any]],
        notes_map: Dict[str, Any],
        top_k: int,
    ) -> List[Dict[str, Any]]: ...

    def _render_local_index_context(
        self,
        *,
        manifest_note: Optional[Dict[str, Any]],
        bundle_rows: List[Dict[str, Any]],
        selected_files: List[Dict[str, Any]],
    ) -> str: ...

    @staticmethod
    def _short_list_for_log(values: List[str], *, max_items: int = 6) -> str: ...

    def _summarize_note_candidates_for_log(self, rows: List[Dict[str, Any]], **kwargs: Any) -> str: ...


class ReportExecutionOwner(Protocol):
    """TaskExecutor members used by ReportExecutionService."""

    def _execute_report_task(
        self,
        task_title: str,
        task_description: str,
        *,
        subtask_results: str = "",
        gathered_info: str = "",
        execution_profile: Optional[Dict[str, Any]] = None,
    ) -> Any: ...


class NodeExecutionOwner(Protocol):
    """TaskExecutor members used by NodeExecutionService."""

    code_executor_backend: str

    def prepare(self) -> None: ...

    def _analyze_task_type(self, task_title: str, task_description: str) -> Any: ...

    def _execute_code_task_acpx(
        self,
        task_title: str,
        task_description: str,
        subtask_results: str = "",
        gathered_info: str = "",
        is_visualization: bool = False,
        execution_profile: Optional[Dict[str, Any]] = None,
    ) -> Any: ...


class ReportArtifactOwner(Protocol):
    """TaskExecutor members used by ReportArtifactService."""

    output_dir: Any
    report_judge_service: Any

    @staticmethod
    def _read_bool_env(name: str, default: bool = False) -> bool: ...

    def _infer_chapter_role(self, title: str) -> str: ...

    def _build_pipeline_timing_v1(self, *args: Any, **kwargs: Any) -> Dict[str, Any]: ...

    def _build_report_judge_summary(self, *args: Any, **kwargs: Any) -> Dict[str, Any]: ...

    def _render_report_judge_summary_markdown(self, *args: Any, **kwargs: Any) -> str: ...

    def _summarize_report_audits(self, *args: Any, **kwargs: Any) -> Dict[str, Any]: ...


class ReportFlowOwner(Protocol):
    """TaskExecutor members used by ReportFlowService."""

    llm_service: Any
    evidence_store: Any

    @staticmethod
    def _read_bool_env(name: str, default: bool = False) -> bool: ...

    @staticmethod
    def _parse_positive_int(raw: Any) -> Optional[int]: ...

    def _parse_positive_int_env(self, env_name: str) -> Optional[int]: ...

    @staticmethod
    def _uniq_str_list(values: List[Any]) -> List[str]: ...

    def _get_report_style_profile(self, *args: Any, **kwargs: Any) -> Dict[str, Any]: ...

    def _list_generated_result_figures(self, *args: Any, **kwargs: Any) -> List[str]: ...

    def _report_note_exclusion_reason(self, *args: Any, **kwargs: Any) -> Optional[str]: ...


class ReportRenderOwner(Protocol):
    """TaskExecutor members used by ReportRenderService."""

    @staticmethod
    def _uniq_str_list(values: List[Any]) -> List[str]: ...

    def _infer_chapter_role(self, title: str) -> str: ...

    def _extract_card_ids_from_text(self, text: str) -> List[str]: ...

    def _append_section_figure_gallery(self, content_markdown: str, figure_paths: List[str]) -> str: ...

    def _append_section_table_previews(self, content_markdown: str, table_paths: List[str]) -> str: ...


class ReportFlowServiceLike(Protocol):
    """ReportFlowService members used by ReportArtifactService."""

    def report_output_dir(self) -> Path: ...

    def read_json_file(self, path: Path) -> Optional[Dict[str, Any]]: ...

    def resolve_output_artifact_path(self, *args: Any, **kwargs: Any) -> Any: ...

    def normalize_report_binding_payload(self, *args: Any, **kwargs: Any) -> Dict[str, Any]: ...

    def report_global_judge_timeout_seconds(self) -> Optional[float]: ...


class ReportRenderServiceLike(Protocol):
    """ReportRenderService members used by ReportArtifactService."""

    def build_public_report_view(self, *args: Any, **kwargs: Any) -> Dict[str, Any]: ...

    def sanitize_public_report_markdown(self, *args: Any, **kwargs: Any) -> Dict[str, Any]: ...
