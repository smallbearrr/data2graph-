from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.config.executor_config import get_executor_settings
from app.services.llm.llm_gateway import LLMGateway
from app.services.interpreter.metadata.data_inventory import (
    build_lightweight_metadata,
    discover_data_file_paths,
)
from app.services.interpreter.research.deep_research_agent import DeepResearchAgent
from app.services.interpreter.shared.evidence_store import EvidenceStore
from app.services.interpreter.metadata import FileMetadata
from app.services.interpreter.report.report_judge import ReportJudgeService
from app.services.interpreter.execution.task_executor_types import TaskExecutionResult, TaskType
from app.services.interpreter.protocols import (
    InfoGatheringOwner,
    NodeExecutionOwner,
    ReportExecutionOwner,
)

logger = logging.getLogger(__name__)


@dataclass
class ExecutionContextState:
    data_dir: str
    data_file_paths: List[str]
    data_filenames: List[str]
    output_dir: str
    metadata_description: str
    readme_file_path: Optional[Path]
    metadata_list: List[FileMetadata]
    image_descriptions: Dict[str, str]
    non_code_model: Optional[str]
    code_model: Optional[str]
    llm_gateway: LLMGateway


@dataclass
class ExecutionRuntimeServices:
    llm_service: LLMGateway
    evidence_store: EvidenceStore
    deep_research_agent: DeepResearchAgent
    report_judge_service: ReportJudgeService


class ExecutionContextBuilder:
    def __init__(
        self,
        *,
        data_file_paths: Optional[List[str]] = None,
        data_dir: Optional[str] = None,
        llm_provider: str = 'qwen',
        output_dir: Optional[str] = None,
        readme_filenames: Optional[List[str]] = None,
    ) -> None:
        self.data_file_paths = data_file_paths
        self.data_dir = data_dir
        self.llm_provider = llm_provider
        self.output_dir = output_dir
        self.readme_filenames = readme_filenames

    def build(self) -> ExecutionContextState:
        data_file_paths = self.data_file_paths
        data_dir = self.data_dir
        if data_dir:
            data_dir_path = Path(data_dir).resolve()
            if not data_dir_path.exists():
                raise ValueError(f'Data directory does not exist: {data_dir}')
            resolved_data_dir = str(data_dir_path)
            data_file_paths = discover_data_file_paths(data_dir=data_dir_path, output_dir=self.output_dir)
            if not data_file_paths:
                logger.warning('No data files discovered in directory: %s', data_dir)
                data_file_paths = []
        elif data_file_paths:
            if isinstance(data_file_paths, str):
                data_file_paths = [data_file_paths]
            data_path = Path(data_file_paths[0]).resolve()
            resolved_data_dir = str(data_path.parent)
        else:
            raise ValueError('Either data_dir or data_file_paths must be provided.')

        resolved_paths = list(data_file_paths or [])
        data_filenames = [Path(fp).name for fp in resolved_paths]
        resolved_output_dir = str(Path(self.output_dir).resolve()) if self.output_dir else resolved_data_dir

        metadata_description = ''
        readme_file_path: Optional[Path] = None
        try:
            candidates = self.readme_filenames or ['README.md', 'README.txt', 'README.rst', 'README']
            for name in candidates:
                candidate = Path(resolved_data_dir) / name
                if candidate.exists():
                    metadata_description = candidate.read_text(encoding='utf-8')
                    readme_file_path = candidate.resolve()
                    break
        except Exception as exc:
            logger.warning('Failed to load README metadata: %s', exc)

        metadata_list = build_lightweight_metadata(resolved_paths)
        image_descriptions: Dict[str, str] = {}
        executor_settings = get_executor_settings()
        exec_provider = str(executor_settings.provider).strip() if executor_settings.provider else self.llm_provider
        non_code_model = str(executor_settings.non_code_model).strip() if executor_settings.non_code_model else None
        code_model = str(executor_settings.code_model).strip() if executor_settings.code_model else non_code_model
        client_kwargs: Dict[str, Any] = {'provider': exec_provider}
        if executor_settings.api_key:
            client_kwargs['api_key'] = executor_settings.api_key
        if executor_settings.api_url:
            client_kwargs['url'] = executor_settings.api_url
        if non_code_model:
            client_kwargs['model'] = non_code_model
        if executor_settings.timeout is not None:
            try:
                client_kwargs['timeout'] = max(1, int(float(executor_settings.timeout)))
            except (TypeError, ValueError):
                pass

        return ExecutionContextState(
            data_dir=resolved_data_dir,
            data_file_paths=resolved_paths,
            data_filenames=data_filenames,
            output_dir=resolved_output_dir,
            metadata_description=metadata_description,
            readme_file_path=readme_file_path,
            metadata_list=metadata_list,
            image_descriptions=image_descriptions,
            non_code_model=non_code_model,
            code_model=code_model,
            llm_gateway=LLMGateway(**client_kwargs),
        )


def initialize_output_dir(output_dir: str) -> str:
    resolved_output_dir = str(Path(output_dir).resolve())
    Path(resolved_output_dir).mkdir(parents=True, exist_ok=True)
    return resolved_output_dir


def initialize_execution_runtime(context: ExecutionContextState) -> ExecutionRuntimeServices:
    output_dir = initialize_output_dir(context.output_dir)
    llm_service = context.llm_gateway
    evidence_store = EvidenceStore(output_dir=Path(output_dir))
    deep_research_agent = DeepResearchAgent(
        output_dir=Path(output_dir),
        evidence_store=evidence_store,
        llm_service=llm_service,
    )
    report_judge_service = ReportJudgeService(
        llm_service=llm_service,
        dim_min=70,
        overall_min=75,
    )
    context.output_dir = output_dir
    return ExecutionRuntimeServices(
        llm_service=llm_service,
        evidence_store=evidence_store,
        deep_research_agent=deep_research_agent,
        report_judge_service=report_judge_service,
    )


class InfoGatheringService:
    def __init__(self, owner: InfoGatheringOwner) -> None:
        self.owner = owner

    def _semantic_query(self, *, task_title: str, task_description: str, subtask_results: str = '') -> str:
        return "\n".join(
            [
                task_title.strip(),
                task_description.strip(),
                subtask_results.strip(),
                self.owner.readme_path_hints.strip(),
            ]
        ).strip()

    def _has_reusable_cache(self, *, semantic_query: str) -> bool:
        file_tag = f'data_fp:{self.owner._data_fingerprint[:12]}'
        manifest_rows = self.owner.evidence_store.list_notes(
            tags=['card:local_manifest', file_tag],
            task_type='info_gathering',
        )
        bundle_rows = self.owner.evidence_store.search_similar_notes(
            semantic_query,
            top_k=1,
            min_similarity=0.65,
            tags=['card:local_bundle', file_tag],
            task_type='info_gathering',
        )
        if manifest_rows or bundle_rows:
            return True
        shared_context = self.owner._build_shared_info_context(query_text=semantic_query)
        return bool(shared_context.strip())

    def _has_sufficient_context(self, *, task_type: TaskType, subtask_results: str) -> bool:
        evidence_text = str(subtask_results or '').strip()
        if not evidence_text:
            return False
        min_chars = 900 if task_type == TaskType.REPORT else 1400
        if len(evidence_text) >= min_chars:
            return True
        card_refs = evidence_text.count('[Card ')
        return card_refs >= (2 if task_type == TaskType.REPORT else 3)

    def should_gather(
        self,
        *,
        task_type: TaskType,
        task_title: str,
        task_description: str,
        subtask_results: str = '',
    ) -> Tuple[bool, str]:
        if task_type not in {TaskType.ANALYSIS, TaskType.REPORT}:
            return False, 'task_type_not_supported'
        reuse_enabled = self.owner._read_bool_env('INFO_GATHER_REUSE_EVIDENCE', default=True)
        if not reuse_enabled:
            return False, 'reuse_disabled'
        if self._has_sufficient_context(task_type=task_type, subtask_results=subtask_results):
            return False, 'context_sufficient'
        semantic_query = self._semantic_query(
            task_title=task_title,
            task_description=task_description,
            subtask_results=subtask_results,
        )
        if self._has_reusable_cache(semantic_query=semantic_query):
            return False, 'reusable_cache_available'
        return True, 'context_insufficient'

    def gather(self, *, task_title: str, task_description: str, subtask_results: str = '') -> tuple[str, int]:
        reuse_enabled = self.owner._read_bool_env('INFO_GATHER_REUSE_EVIDENCE', default=True)
        if not reuse_enabled:
            logger.info('Info gathering skipped: INFO_GATHER_REUSE_EVIDENCE is disabled.')
            return '', 0

        reuse_top_k = self.owner._parse_positive_int_env('INFO_GATHER_REUSE_TOP_K') or 8
        max_files_from_bundles = self.owner._parse_positive_int_env('INFO_GATHER_MAX_FILES_FROM_BUNDLES') or 20
        try:
            reuse_min_similarity = float(os.getenv('INFO_GATHER_REUSE_MIN_SIMILARITY', '0.65'))
        except Exception:
            reuse_min_similarity = 0.65
        reuse_min_similarity = max(0.0, min(1.0, reuse_min_similarity))

        semantic_query = self._semantic_query(
            task_title=task_title,
            task_description=task_description,
            subtask_results=subtask_results,
        )
        file_tag = f'data_fp:{self.owner._data_fingerprint[:12]}'
        logger.info(
            'Info gathering (manifest+bundle) started | task=%s | query_chars=%s | top_k=%s | min_similarity=%.3f | max_files=%s',
            task_title,
            len(semantic_query),
            reuse_top_k,
            reuse_min_similarity,
            max_files_from_bundles,
        )

        manifest_rows = self.owner.evidence_store.list_notes(
            tags=['card:local_manifest', file_tag],
            task_type='info_gathering',
        )
        if not manifest_rows:
            manifest_rows = self.owner.evidence_store.list_notes(
                tags=['card:local_manifest'],
                task_type='info_gathering',
            )
        manifest_note_id = str(manifest_rows[0].get('note_id', '')).strip() if manifest_rows else ''
        logger.info('Info gathering: manifest card selected=%s', manifest_note_id or '(none)')

        bundle_rows = self.owner.evidence_store.search_similar_notes(
            semantic_query,
            top_k=reuse_top_k,
            min_similarity=reuse_min_similarity,
            tags=['card:local_bundle', file_tag],
            task_type='info_gathering',
        )
        logger.info(
            'Info gathering: bundle retrieval primary-scope hits=%s | candidates=%s',
            len(bundle_rows),
            self.owner._summarize_note_candidates_for_log(bundle_rows),
        )
        if not bundle_rows:
            bundle_rows = self.owner.evidence_store.search_similar_notes(
                semantic_query,
                top_k=reuse_top_k,
                min_similarity=reuse_min_similarity,
                tags=['card:local_bundle'],
                task_type='info_gathering',
            )
            logger.info(
                'Info gathering: bundle retrieval global-scope hits=%s | candidates=%s',
                len(bundle_rows),
                self.owner._summarize_note_candidates_for_log(bundle_rows),
            )

        notes_map = self.owner.evidence_store.load_notes_map()
        manifest_note = notes_map.get(manifest_note_id) if manifest_note_id else None
        selected_files = self.owner._rank_bundle_files_for_query(
            query_text=semantic_query,
            bundle_notes=bundle_rows,
            notes_map=notes_map,
            top_k=max_files_from_bundles,
        )
        logger.info(
            'Info gathering: selected files from bundles=%s | paths=%s',
            len(selected_files),
            self.owner._short_list_for_log(
                [str(row.get('relative_path', '')) for row in selected_files],
                max_items=12,
            ),
        )

        gathered = self.owner._render_local_index_context(
            manifest_note=manifest_note if isinstance(manifest_note, dict) else None,
            bundle_rows=bundle_rows,
            selected_files=selected_files,
        )
        if gathered:
            logger.info(
                'Info gathering (manifest+bundle) finished | manifest=%s | bundles=%s | files=%s',
                manifest_note_id or '(none)',
                len(bundle_rows),
                len(selected_files),
            )
            return gathered, 1

        fallback_context = self.owner._build_shared_info_context(query_text=semantic_query)
        if fallback_context:
            logger.info('Info gathering (manifest+bundle) finished via fallback shared context.')
            return fallback_context, 1

        logger.info('Info gathering (manifest+bundle) finished with no matched cards.')
        return '', 0


class ReportExecutionService:

    def __init__(self, owner: ReportExecutionOwner) -> None:
        self.owner = owner

    def execute(self, *, task_title: str, task_description: str, subtask_results: str = '', gathered_info: str = '', execution_profile: Optional[Dict[str, Any]] = None) -> TaskExecutionResult:
        return self.owner._execute_report_task(
            task_title,
            task_description,
            subtask_results=subtask_results,
            gathered_info=gathered_info,
            execution_profile=execution_profile,
        )


class NodeExecutionService:
    def __init__(self, owner: NodeExecutionOwner, *, info_gathering_service: InfoGatheringService, report_execution_service: ReportExecutionService) -> None:
        self.owner = owner
        self.info_gathering_service = info_gathering_service
        self.report_execution_service = report_execution_service

    def execute(self, *, task_title: str, task_description: str, subtask_results: str = '', force_task_type: Optional[str] = None, skip_info_gathering: bool = False, is_visualization: bool = False, execution_profile: Optional[Dict[str, Any]] = None) -> TaskExecutionResult:
        logger.info('Start task execution: %s', task_title)
        # One-time LLM/network bootstrap deferred out of TaskExecutor.__init__ (P1-5).
        self.owner.prepare()
        profile = execution_profile if isinstance(execution_profile, dict) else {}
        forced_task_type_enum: Optional[TaskType] = None
        if force_task_type:
            try:
                forced_task_type_enum = TaskType(force_task_type)
            except ValueError as exc:
                raise ValueError(
                    f'Unsupported task type: {force_task_type!r}. Expected one of: analysis, report.'
                ) from exc
        if forced_task_type_enum is not None:
            task_type = forced_task_type_enum
        else:
            task_type = self.owner._analyze_task_type(task_title, task_description)

        gathered_info = ''
        info_rounds = 0
        if not skip_info_gathering:
            should_gather, skip_reason = self.info_gathering_service.should_gather(
                task_type=task_type,
                task_title=task_title,
                task_description=task_description,
                subtask_results=subtask_results,
            )
            if should_gather:
                gathered_info, info_rounds = self.info_gathering_service.gather(
                    task_title=task_title,
                    task_description=task_description,
                    subtask_results=subtask_results,
                )
            else:
                logger.info('Info gathering skipped for task=%s | task_type=%s | reason=%s', task_title, task_type.value, skip_reason)

        if task_type == TaskType.REPORT:
            result = self.report_execution_service.execute(
                task_title=task_title,
                task_description=task_description,
                subtask_results=subtask_results,
                gathered_info=gathered_info,
                execution_profile=profile,
            )
        else:
            if self.owner.code_executor_backend != 'acpx':
                raise RuntimeError(
                    f'Unsupported analysis executor backend on this branch: {self.owner.code_executor_backend!r}'
                )
            result = self.owner._execute_code_task_acpx(
                task_title,
                task_description,
                subtask_results=subtask_results,
                gathered_info=gathered_info,
                is_visualization=is_visualization,
                execution_profile=profile,
            )

        result.gathered_info = gathered_info if gathered_info else None
        result.info_gathering_rounds = info_rounds
        if task_type != TaskType.REPORT and not result.code_backend:
            result.code_backend = self.owner.code_executor_backend
        if not result.execution_mode:
            result.execution_mode = str(profile.get('execution_mode', 'foreground') or 'foreground')
        if result.timeout_decision is None and isinstance(profile.get('timeout_decision'), dict):
            result.timeout_decision = dict(profile.get('timeout_decision'))
        logger.info('Task execution finished: success=%s', result.success)
        return result
