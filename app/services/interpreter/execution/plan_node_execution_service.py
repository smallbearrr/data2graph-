from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

from app.services.observability import bind_trace, cache_metrics, new_attempt_id, trace_context

from app.services.interpreter.protocols import PlanNodeExecutionOwner
from app.services.interpreter.execution.plan_execute_models import NodeExecutionRecord, NodeExecutionStatus
from app.services.interpreter.execution.task_executor_types import TaskExecutionResult

logger = logging.getLogger(__name__)


class PlanNodeExecutionService:
    def __init__(self, owner: PlanNodeExecutionOwner) -> None:
        self.owner = owner

    @staticmethod
    def _canonicalize_generated_file_path(path: str) -> str:
        text = str(path or '').strip()
        if not text:
            return ''
        text = text.replace('\\', '/')
        parts = [part for part in text.split('/') if part]
        for anchor in ('results', 'scripts', 'report', 'research'):
            if anchor in parts:
                return '/'.join(parts[parts.index(anchor):])
        return text

    @classmethod
    def _collect_backend_generated_files(cls, result: TaskExecutionResult) -> List[str]:
        trace = result.backend_trace if isinstance(result.backend_trace, dict) else {}
        ordered: List[str] = []
        seen = set()
        for key in ('persisted_artifacts', 'synced_artifacts', 'reported_artifacts', 'generated_files'):
            for item in list(trace.get(key) or []):
                text = cls._canonicalize_generated_file_path(str(item or '').strip())
                if not text or text in seen:
                    continue
                seen.add(text)
                ordered.append(text)
        return ordered

    def execute_node(self, node_id: int, *, force_task_type_override: Optional[str] = None) -> NodeExecutionRecord:
        node = self.owner.tree.nodes[node_id]
        logger.info('开始执行节点 [%s] %s', node_id, node.name)

        child_ids = list(self.owner.tree.children_ids(node_id))
        if child_ids:
            failed_children = [cid for cid in child_ids if self.owner._get_node_status(cid) == NodeExecutionStatus.FAILED]
            if failed_children:
                failed_names = [self.owner.tree.nodes[cid].name for cid in failed_children if cid in self.owner.tree.nodes]
                logger.warning('节点 [%s] 有 %s 个子节点执行失败: %s，继续执行当前节点', node_id, len(failed_children), failed_names)

        attempt_id = new_attempt_id('node')
        with self.owner._execution_state_lock:
            self.owner._node_status[node_id] = NodeExecutionStatus.RUNNING
            record = NodeExecutionRecord(
                node_id=node_id,
                node_name=node.name,
                status=NodeExecutionStatus.RUNNING,
                started_at=datetime.now().isoformat(),
                trace_id=getattr(self.owner, 'trace_id', None),
                attempt_id=attempt_id,
            )
            self.owner._node_records[node_id] = record

        task_description = node.instruction or node.name
        dependency_context = self.owner._collect_dependency_context(node_id)

        force_task_type = str(force_task_type_override or '').strip() or None
        if not force_task_type and node.metadata and isinstance(node.metadata, dict):
            force_task_type = node.metadata.get('task_type')

        persisted_metadata = node.metadata if isinstance(node.metadata, dict) else {}
        context_metadata = (
            getattr(node, 'context_meta', None)
            if isinstance(getattr(node, 'context_meta', None), dict)
            else {}
        )
        node_metadata = {**context_metadata, **persisted_metadata}
        analysis_mode = str(
            getattr(node, 'analysis_mode', None)
            or node_metadata.get('analysis_mode')
            or ('visualization' if node_metadata.get('is_visualization') else 'general')
        ).strip().lower()
        if analysis_mode not in {'general', 'visualization'}:
            analysis_mode = 'general'
        plot_family = str(
            getattr(node, 'plot_family', None)
            or node_metadata.get('plot_family')
            or ''
        ).strip().lower() or None
        visual_goal = str(
            getattr(node, 'visual_goal', None)
            or node_metadata.get('visual_goal')
            or ''
        ).strip() or None
        visualization_role = str(node_metadata.get('visualization_role') or '').strip().lower() or None
        figure_intent = str(node_metadata.get('figure_intent') or '').strip() or None
        complex_visual_type = str(node_metadata.get('complex_visual_type') or '').strip().lower() or None
        complex_visual_rationale = str(node_metadata.get('complex_visual_rationale') or '').strip() or None
        raw_complex_required = node_metadata.get('complex_visual_required')
        if raw_complex_required is None:
            complex_visual_required = None
        elif isinstance(raw_complex_required, str):
            complex_visual_required = raw_complex_required.strip().lower() in {'1', 'true', 'yes', 'on'}
        else:
            complex_visual_required = bool(raw_complex_required)
        figure_budget = None
        raw_figure_budget = node_metadata.get('figure_budget')
        try:
            if raw_figure_budget is not None and str(raw_figure_budget).strip():
                figure_budget = max(1, min(3, int(raw_figure_budget)))
        except (TypeError, ValueError):
            figure_budget = None
        uses_structured = getattr(node, 'uses_upstream_structured_artifacts', None)
        if uses_structured is None:
            raw_structured = node_metadata.get('uses_upstream_structured_artifacts')
            uses_structured = bool(raw_structured) if raw_structured is not None else None
        is_visualization = bool(analysis_mode == 'visualization')
        execution_profile: Dict[str, Any] = {
            'task_type': force_task_type or 'analysis',
            'execution_mode': 'foreground',
            'timeout_decision': None,
            'analysis_mode': analysis_mode,
            'plot_family': plot_family,
            'visual_goal': visual_goal,
            'visualization_role': visualization_role,
            'figure_budget': figure_budget,
            'figure_intent': figure_intent,
            'complex_visual_type': complex_visual_type,
            'complex_visual_required': complex_visual_required,
            'complex_visual_rationale': complex_visual_rationale,
            'uses_upstream_structured_artifacts': uses_structured,
        }
        try:
            suggested_profile = self.owner.task_executor.suggest_execution_profile(
                task_title=node.name,
                task_description=task_description,
                force_task_type=force_task_type,
                is_visualization=is_visualization,
            )
            if isinstance(suggested_profile, dict):
                execution_profile.update(suggested_profile)
        except Exception as exc:
            logger.warning('Execution profile suggestion failed for node [%s]; fallback to foreground defaults: %s', node_id, exc)

        # The persisted plan is the execution contract. The profile suggester can
        # choose timeout/execution-mode details, but it must not reclassify a
        # general QC/report node as a visualization just because its text mentions
        # PNGs, figures, or visual inspection.
        execution_profile['analysis_mode'] = analysis_mode
        execution_profile['plot_family'] = plot_family if analysis_mode == 'visualization' else None
        execution_profile['visual_goal'] = visual_goal if analysis_mode == 'visualization' else None
        execution_profile['visualization_role'] = visualization_role if analysis_mode == 'visualization' else None
        execution_profile['figure_budget'] = figure_budget if analysis_mode == 'visualization' else None
        execution_profile['figure_intent'] = figure_intent if analysis_mode == 'visualization' else None
        execution_profile['complex_visual_type'] = complex_visual_type if analysis_mode == 'visualization' else None
        execution_profile['complex_visual_required'] = complex_visual_required if analysis_mode == 'visualization' else None
        execution_profile['complex_visual_rationale'] = complex_visual_rationale if analysis_mode == 'visualization' else None
        execution_profile['uses_upstream_structured_artifacts'] = uses_structured
        task_type_for_binding = str(execution_profile.get('task_type') or force_task_type or '').strip().lower()
        if task_type_for_binding == 'report':
            execution_profile['report_binding'] = self.owner._build_report_binding_metadata(node_id=node_id, node=node)
        timeout_decision = execution_profile.get('timeout_decision')
        logger.info(
            'Execution profile | node=%s | task_type=%s | mode=%s | approved_timeout=%s',
            node_id,
            execution_profile.get('task_type'),
            execution_profile.get('execution_mode', 'foreground'),
            timeout_decision.get('approved_timeout_sec') if isinstance(timeout_decision, dict) else None,
        )

        with self.owner._artifact_scan_lock:
            files_before = self.owner._scan_generated_file_states()

        started = time.perf_counter()
        with trace_context(trace_id=getattr(self.owner, 'trace_id', None), attempt_id=attempt_id, span='node.execute', node_id=node_id):
            result: TaskExecutionResult = self.owner.task_executor.execute(
                task_title=node.name,
                task_description=task_description,
                subtask_results=dependency_context,
                force_task_type=force_task_type,
                skip_info_gathering=False,
                is_visualization=is_visualization,
                execution_profile=execution_profile,
            )

        new_files = self._collect_backend_generated_files(result)
        if not new_files:
            with self.owner._artifact_scan_lock:
                files_after = self.owner._scan_generated_file_states()
            for path, mtime_ns in files_after.items():
                before_mtime = files_before.get(path)
                if before_mtime is None or before_mtime != mtime_ns:
                    new_files.append(path)
            new_files.sort()

        derived_files: List[str] = []
        try:
            derived_files = self.owner._derive_structured_visualizations(node=node, result=result, generated_files=new_files)
        except Exception as exc:
            logger.warning('Structured visualization derivation skipped for node [%s]: %s', node_id, exc)
        if derived_files:
            new_files = sorted({*new_files, *derived_files})
            result.has_visualization = bool(result.has_visualization or derived_files)
            if not result.visualization_purpose:
                result.visualization_purpose = f'Derived structured visualization for {node.name}'
            if not result.visualization_analysis:
                result.visualization_analysis = 'Supplementary visualization derived automatically from structured analytical outputs.'
            trace_payload = dict(result.backend_trace) if isinstance(result.backend_trace, dict) else {}
            trace_payload['derived_visualizations'] = list(derived_files)
            result.backend_trace = trace_payload

        backend_trace = dict(result.backend_trace or {})
        token_usage = dict(backend_trace.get('token_usage') or {})
        cache_info = dict(backend_trace.get('cache') or {})
        metrics = bind_trace(
            {
                'duration_ms': round((time.perf_counter() - started) * 1000, 3),
                'token_usage': token_usage,
                'cache': cache_metrics(hit=bool(cache_info.get('hit')), key=cache_info.get('key')),
            },
            trace_id=getattr(self.owner, 'trace_id', None),
            attempt_id=attempt_id,
            node_id=node_id,
        )
        backend_trace['observability'] = dict(metrics)
        result.backend_trace = backend_trace
        result.trace_id = result.trace_id or getattr(self.owner, 'trace_id', None)
        result.attempt_id = result.attempt_id or attempt_id
        result.metrics = dict(result.metrics or {})
        result.metrics.update(metrics)

        with self.owner._execution_state_lock:
            record = self.owner._node_records.get(node_id) or record
            record.task_type = result.task_type
            record.completed_at = datetime.now().isoformat()
            record.duration_seconds = self.owner._calc_duration_seconds(record.started_at, record.completed_at)
            record.success = bool(result.success)
            record.summary = result.summary
            record.code_description = result.code_description
            record.code_output = result.code_output
            record.generated_files = list(new_files)
            record.text_response = result.text_response
            record.visualization_purpose = result.visualization_purpose
            record.visualization_analysis = result.visualization_analysis
            record.execution_mode = result.execution_mode
            record.timeout_decision = result.timeout_decision
            record.error_message = result.error_message
            record.recommended_retry_action = result.recommended_retry_action
            record.error_category = result.error_category
            record.info_gathering_rounds = result.info_gathering_rounds
            record.gathered_info = result.gathered_info
            record.has_visualization = result.has_visualization
            record.generated_files_count = len(new_files)
            record.evidence_note_ids = list(result.evidence_note_ids or [])
            record.trace_id = result.trace_id
            record.attempt_id = result.attempt_id
            record.metrics = dict(result.metrics or {})
            record.backend_trace = backend_trace

            self.owner._node_records[node_id] = record
            self.owner._node_status[node_id] = NodeExecutionStatus.COMPLETED if result.success else NodeExecutionStatus.FAILED
            record.status = self.owner._node_status[node_id]
            self.owner._all_generated_files.extend(new_files)

        with self.owner._artifact_scan_lock:
            self.owner._update_analysis_report_for_node(node_id, node, record)
            self.owner._refresh_node_outputs_index()
        return record
