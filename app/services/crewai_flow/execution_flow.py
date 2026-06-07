from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Dict, Optional

from app.services.interpreter.execution.plan_execute_models import (
    NodeExecutionStatus,
    PlanExecutionResult,
)
from app.config.executor_config import get_executor_settings
from app.services.interpreter.execution.task_executor_types import TaskType

from .compat import FlowBase
from .state import DagExecutionState

logger = logging.getLogger(__name__)


class ExecutionFlow(FlowBase):
    def __init__(self, interpreter: Any) -> None:
        self.interpreter = interpreter
        self.max_concurrency = max(1, int(get_executor_settings().dag_concurrency))
        super().__init__()
        self._state = self.interpreter._create_execution_state(
            use_database_status=False,
            use_artifact_state=False,
        )

    def kickoff(self) -> PlanExecutionResult:
        return self.run()

    def _bind_state(self) -> None:
        self.interpreter._bind_execution_state(self._state)

    def _run_node_via_service(self, node_id: int) -> None:
        node = self.interpreter.tree.nodes[int(node_id)]
        task_type = str(self.interpreter._get_node_task_type(node) or "").strip().lower()
        self.interpreter.node_execution_service.execute_node(
            int(node_id),
            force_task_type_override=task_type or None,
        )

    async def _run_ready_batch(self, ready_nodes: list[int]) -> Dict[int, bool]:
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def _run_one(node_id: int) -> tuple[int, bool]:
            async with semaphore:
                if self.state.node_status.get(node_id) != NodeExecutionStatus.PENDING:
                    return node_id, False
                try:
                    await asyncio.to_thread(self._run_node_via_service, node_id)
                    return node_id, True
                except Exception:
                    logger.exception(
                        "Execution flow node failed with unhandled exception: plan_id=%s node_id=%s",
                        self.interpreter.plan_id,
                        node_id,
                    )
                    try:
                        self.interpreter._mark_node_execution_failure(
                            int(node_id),
                            error_message="Unhandled exception during concurrent node execution.",
                        )
                    except Exception:
                        logger.exception(
                            "Failed to persist unhandled node failure state: plan_id=%s node_id=%s",
                            self.interpreter.plan_id,
                            node_id,
                        )
                    return node_id, True

        results = await asyncio.gather(*[_run_one(node_id) for node_id in ready_nodes])
        return {node_id: progress for node_id, progress in results}

    def _compute_ready_nodes(self) -> list[int]:
        self._bind_state()
        ready_nodes: list[int] = []
        for node_id in self.state.pending_node_ids():
            if self.interpreter._can_execute_node(node_id):
                ready_nodes.append(int(node_id))
        self.state.mark_ready_nodes(ready_nodes)
        return ready_nodes

    def _finalize_result(self, *, started_at: str) -> PlanExecutionResult:
        self._bind_state()
        self.interpreter._refresh_node_outputs_index()

        counts = self.state.status_counts()
        completed_at = datetime.now().isoformat()
        self.state.completed_at = completed_at
        self.state.flow_phase = "completed"
        plan_duration_seconds = self.interpreter._calc_duration_seconds(started_at, completed_at)
        self.interpreter._append_evidence_report_sections()
        self.interpreter._finalize_analysis_report(
            counts["completed"],
            counts["failed"],
            counts["skipped"],
            started_at,
            completed_at,
            plan_duration_seconds,
        )

        return PlanExecutionResult(
            plan_id=self.interpreter.plan_id,
            plan_title=self.interpreter.tree.title,
            success=(counts["failed"] == 0),
            total_nodes=len(self.interpreter.tree.nodes),
            completed_nodes=counts["completed"],
            failed_nodes=counts["failed"],
            skipped_nodes=counts["skipped"],
            node_records=dict(self.state.node_records),
            all_generated_files=self.state.unique_generated_files(),
            report_path=str(self.interpreter._analysis_report_path),
            started_at=started_at,
            completed_at=completed_at,
            duration_seconds=plan_duration_seconds,
        )

    def run(self) -> PlanExecutionResult:
        logger.info("Starting execution flow for plan_id=%s", self.interpreter.plan_id)
        started_at = datetime.now().isoformat()
        self.state.started_at = started_at
        self.state.flow_phase = "executing"
        self._bind_state()

        while True:
            ready_nodes = self._compute_ready_nodes()
            if not ready_nodes:
                break

            self.state.current_node_id = None
            batch_results = asyncio.run(self._run_ready_batch(ready_nodes))
            progress_made = any(batch_results.values())
            self._bind_state()

            if not progress_made:
                break

        remaining_pending = self.state.pending_node_ids()
        if remaining_pending:
            logger.warning(
                "Execution flow finished with unresolved pending nodes; marking skipped: %s",
                remaining_pending,
            )
            for node_id in remaining_pending:
                self.state.node_status[node_id] = NodeExecutionStatus.SKIPPED

        self.state.current_node_id = None
        self.state.clear_ready_nodes()
        return self._finalize_result(started_at=started_at)


class ReportOnlyFlow(FlowBase):
    def __init__(self, interpreter: Any) -> None:
        self.interpreter = interpreter
        super().__init__()
        self._state = self._build_initial_state()

    def _build_initial_state(self) -> DagExecutionState:
        artifact_state = self.interpreter._create_execution_state(
            use_database_status=False,
            use_artifact_state=True,
        )
        if getattr(artifact_state, "seeded_from_artifacts", False):
            return artifact_state

        logger.info(
            "Report-only flow falling back to database state seed for plan_id=%s",
            self.interpreter.plan_id,
        )
        return self.interpreter._create_execution_state(
            use_database_status=True,
            use_artifact_state=False,
        )

    def kickoff(
        self,
        *,
        report_node_id: Optional[int] = None,
        force_rerun: bool = True,
    ) -> PlanExecutionResult:
        return self.run(report_node_id=report_node_id, force_rerun=force_rerun)

    def _bind_state(self) -> None:
        self.interpreter._bind_execution_state(self._state)

    def _finalize_result(self, *, started_at: str) -> PlanExecutionResult:
        self._bind_state()
        self.interpreter._refresh_node_outputs_index()

        counts = self.state.status_counts()
        completed_at = datetime.now().isoformat()
        self.state.completed_at = completed_at
        self.state.flow_phase = "completed"
        plan_duration_seconds = self.interpreter._calc_duration_seconds(started_at, completed_at)
        self.interpreter._append_evidence_report_sections()
        self.interpreter._finalize_analysis_report(
            counts["completed"],
            counts["failed"],
            counts["skipped"],
            started_at,
            completed_at,
            plan_duration_seconds,
        )

        return PlanExecutionResult(
            plan_id=self.interpreter.plan_id,
            plan_title=self.interpreter.tree.title,
            success=(counts["failed"] == 0),
            total_nodes=len(self.interpreter.tree.nodes),
            completed_nodes=counts["completed"],
            failed_nodes=counts["failed"],
            skipped_nodes=counts["skipped"],
            node_records=dict(self.state.node_records),
            all_generated_files=self.state.unique_generated_files(),
            report_path=str(self.interpreter._analysis_report_path),
            started_at=started_at,
            completed_at=completed_at,
            duration_seconds=plan_duration_seconds,
        )

    def run(
        self,
        *,
        report_node_id: Optional[int] = None,
        force_rerun: bool = True,
    ) -> PlanExecutionResult:
        logger.info(
            "Starting report-only flow: plan_id=%s, report_node_id=%s, force_rerun=%s",
            self.interpreter.plan_id,
            report_node_id,
            force_rerun,
        )
        started_at = datetime.now().isoformat()
        self.state.started_at = started_at
        self.state.flow_phase = "report_only"
        self._bind_state()

        target_node_id = self.interpreter._resolve_report_node_id(report_node_id)
        target_node = self.interpreter.tree.nodes[target_node_id]
        original_status = self.state.node_status.get(target_node_id)

        if force_rerun:
            self.state.node_status[target_node_id] = NodeExecutionStatus.PENDING
            self.state.node_records.pop(target_node_id, None)
            logger.info(
                "Report-only rerun enabled: node [%s] %s | previous_status=%s",
                target_node_id,
                target_node.name,
                original_status.value if isinstance(original_status, NodeExecutionStatus) else "unknown",
            )

        current_status = self.state.node_status.get(target_node_id)
        if current_status == NodeExecutionStatus.PENDING:
            self._bind_state()
            if not self.interpreter._all_dependencies_done(target_node):
                pending_dependencies = [
                    dep_id
                    for dep_id in (target_node.dependencies or [])
                    if self.state.node_status.get(dep_id)
                    in {NodeExecutionStatus.PENDING, NodeExecutionStatus.RUNNING}
                ]
                raise RuntimeError(
                    "Report node cannot run because dependencies are still pending/running: "
                    f"node_id={target_node_id}, pending_dependencies={pending_dependencies}"
                )
            if not self.interpreter._can_execute_node(target_node_id):
                raise RuntimeError(
                    "Report node is not executable in current DAG state: "
                    f"node_id={target_node_id}, status={self.state.node_status.get(target_node_id)}"
                )
            self.state.current_node_id = int(target_node_id)
            self.interpreter.node_execution_service.execute_node(
                int(target_node_id),
                force_task_type_override=TaskType.REPORT.value,
            )

        self.state.current_node_id = None
        self.state.clear_ready_nodes()
        return self._finalize_result(started_at=started_at)
