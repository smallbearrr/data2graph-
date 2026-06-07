from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from pydantic import PrivateAttr

from crewai.flow.flow import Flow, listen, start

from app.services.crewai_flow.app_state import (
    AppFlowStageEvent,
    AppFlowState,
    build_flow_layer_state,
    build_flow_node_specs,
    summarize_node_records,
    update_layer_state_from_results,
)
from app.services.interpreter.execution.plan_execute import PlanExecutorInterpreter
from app.services.interpreter.execution.plan_execute_models import NodeExecutionStatus
from app.services.observability import new_attempt_id
from app.services.pipeline_setup import PreparedPlan, initialize_runtime, prepare_plan


class AppFlow(Flow[AppFlowState]):
    """Top-level production flow for plan preparation, analysis execution, and final report generation."""

    _skip_auto_memory = True
    _cfg: Any = PrivateAttr()
    _prepared_plan: Optional[PreparedPlan] = PrivateAttr(default=None)
    _plan_executor: Optional[PlanExecutorInterpreter] = PrivateAttr(default=None)

    def __init__(self, cfg: Any) -> None:
        super().__init__(initial_state=AppFlowState(), tracing=False, suppress_flow_events=True)
        self._cfg = cfg

    def _record_stage_event(
        self,
        *,
        stage: str,
        status: str,
        started_at: Optional[str] = None,
        completed_at: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.state.stage_events = [
            event for event in self.state.stage_events if event.stage != stage
        ]
        self.state.stage_events.append(
            AppFlowStageEvent(
                stage=stage,
                status=status,
                started_at=started_at,
                completed_at=completed_at,
                details=dict(details or {}),
            )
        )

    @staticmethod
    def _prepare_crewai_runtime_env(output_dir: Path) -> None:
        local_share = (output_dir / ".local" / "share").resolve()
        local_share.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("XDG_DATA_HOME", str(local_share))
        os.environ.setdefault("OTEL_SDK_DISABLED", "true")

    @start()
    def bootstrap_inputs(self, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        from dotenv import load_dotenv

        load_dotenv()
        stage_started = datetime.now().isoformat()
        output_dir = Path(self._cfg.output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        self._prepare_crewai_runtime_env(output_dir)
        if getattr(self._cfg, "image_max_count", None) is not None:
            os.environ["IMAGE_MAX_COUNT"] = str(self._cfg.image_max_count)
        initialize_runtime(output_dir=output_dir, reset_state=True)
        self.state.data_dir = str(Path(self._cfg.data_dir).resolve())
        self.state.output_dir = str(output_dir)
        self.state.started_at = datetime.now().isoformat()
        self.state.executor_backend = str(getattr(self._cfg, "interpreter_type", "acpx") or "acpx").strip().lower()
        self._record_stage_event(
            stage="bootstrap_inputs",
            status="completed",
            started_at=stage_started,
            completed_at=datetime.now().isoformat(),
            details={
                "data_dir": self.state.data_dir,
                "output_dir": self.state.output_dir,
                "executor_backend": self.state.executor_backend,
            },
        )
        return {
            "data_dir": self.state.data_dir,
            "output_dir": self.state.output_dir,
        }

    @listen(bootstrap_inputs)
    def prepare_analysis_plan(self, _: Dict[str, Any]) -> Dict[str, Any]:
        stage_started = datetime.now().isoformat()
        prepared = prepare_plan(
            plan_title=self._cfg.plan_title,
            data_dir=Path(self.state.data_dir),
            output_dir=Path(self.state.output_dir),
            llm_provider=self._cfg.llm_provider,
            readme_filenames=self._cfg.readme_filenames,
            max_depth=int(getattr(self._cfg, "max_depth", 2) or 2),
        )
        self._prepared_plan = prepared
        self.state.plan_id = prepared.plan_id
        self.state.plan_title = prepared.plan_tree.title
        self.state.outline = prepared.outline
        self.state.readme_summary = prepared.readme_content[:2000]
        self.state.preflight_summary = prepared.preflight_context[:4000]
        self.state.node_specs = build_flow_node_specs(prepared.plan_tree)
        self.state.analysis_layers = build_flow_layer_state(self.state.node_specs)
        self.state.prepared = True
        self._record_stage_event(
            stage="prepare_analysis_plan",
            status="completed",
            started_at=stage_started,
            completed_at=datetime.now().isoformat(),
            details={
                "plan_id": prepared.plan_id,
                "node_count": len(self.state.node_specs),
                "analysis_layer_count": len(self.state.analysis_layers),
            },
        )
        return {
            "plan_id": prepared.plan_id,
            "outline": prepared.outline,
        }

    @listen(prepare_analysis_plan)
    def run_analysis_layers(self, _: Dict[str, Any]) -> Dict[str, Any]:
        stage_started = datetime.now().isoformat()
        prepared = self._prepared_plan
        if prepared is None:
            raise RuntimeError("AppFlow prepare_analysis_plan did not produce a PreparedPlan.")
        executor = PlanExecutorInterpreter(
            plan_id=prepared.plan_id,
            data_dir=self.state.data_dir,
            output_dir=self.state.output_dir,
            interpreter_type=getattr(self._cfg, "interpreter_type", "crewai_code"),
            llm_provider=self._cfg.llm_provider,
            readme_filenames=self._cfg.readme_filenames,
            repo=prepared.repo,
        )
        self._plan_executor = executor
        self.state.executor_agent = str(getattr(executor.task_executor, "acpx_agent_name", "") or "").strip() or None
        result = executor.execute_analysis_layers(finalize=False)
        self.state.analysis_completed = True
        self.state.analysis_success = result.failed_nodes == 0
        self.state.node_results = summarize_node_records(executor._node_records)
        self.state.analysis_layers = update_layer_state_from_results(
            self.state.analysis_layers,
            self.state.node_results,
        )
        self.state.analysis_result = {
            "success": result.success,
            "completed_nodes": result.completed_nodes,
            "failed_nodes": result.failed_nodes,
            "skipped_nodes": result.skipped_nodes,
            "report_path": result.report_path,
        }
        self._record_stage_event(
            stage="run_analysis_layers",
            status="completed" if self.state.analysis_success else "failed",
            started_at=stage_started,
            completed_at=datetime.now().isoformat(),
            details={
                "completed_nodes": result.completed_nodes,
                "failed_nodes": result.failed_nodes,
                "skipped_nodes": result.skipped_nodes,
                "executor_backend": self.state.executor_backend,
                "executor_agent": self.state.executor_agent,
            },
        )
        return dict(self.state.analysis_result)

    @listen(run_analysis_layers)
    def run_final_report(self, _: Dict[str, Any]) -> Dict[str, Any]:
        stage_started = datetime.now().isoformat()
        executor = self._plan_executor
        if executor is None:
            raise RuntimeError("AppFlow run_analysis_layers did not create a PlanExecutorInterpreter.")
        self.state.report_attempted = True
        skip_report = str(os.getenv("APP_SKIP_FINAL_REPORT", "") or "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if skip_report:
            if executor._report_node_id is not None:
                executor._node_status[int(executor._report_node_id)] = NodeExecutionStatus.SKIPPED
            self.state.report_success = False
            self.state.report_result = {
                "skipped": True,
                "reason": "disabled_by_APP_SKIP_FINAL_REPORT",
            }
            self._record_stage_event(
                stage="run_final_report",
                status="skipped",
                started_at=stage_started,
                completed_at=datetime.now().isoformat(),
                details=dict(self.state.report_result),
            )
            return dict(self.state.report_result)
        if not self.state.analysis_success or executor._report_node_id is None:
            self.state.report_success = False
            self.state.report_result = {
                "skipped": True,
                "reason": "analysis_failed_or_report_missing",
            }
            self._record_stage_event(
                stage="run_final_report",
                status="skipped",
                started_at=stage_started,
                completed_at=datetime.now().isoformat(),
                details=dict(self.state.report_result),
            )
            return dict(self.state.report_result)

        result = executor.execute_report_only(
            report_node_id=executor._report_node_id,
            force_rerun=True,
            finalize=False,
        )
        report_status = executor._node_status.get(executor._report_node_id)
        self.state.report_success = bool(report_status and str(report_status.value) == "completed")
        self.state.report_result = {
            "skipped": False,
            "success": result.success,
            "completed_nodes": result.completed_nodes,
            "failed_nodes": result.failed_nodes,
            "skipped_nodes": result.skipped_nodes,
            "report_node_id": executor._report_node_id,
        }
        self._record_stage_event(
            stage="run_final_report",
            status="completed" if self.state.report_success else "failed",
            started_at=stage_started,
            completed_at=datetime.now().isoformat(),
            details=dict(self.state.report_result),
        )
        return dict(self.state.report_result)

    @listen(run_final_report)
    def finalize_outputs(self, _: Dict[str, Any]) -> Dict[str, Any]:
        stage_started = datetime.now().isoformat()
        executor = self._plan_executor
        if executor is None:
            raise RuntimeError("AppFlow cannot finalize without a plan executor.")
        attempt_id = new_attempt_id("app_flow_finalize")
        started_at = self.state.started_at or datetime.now().isoformat()
        result = executor._finalize_plan_execution_result(
            started_at=started_at,
            attempt_id=attempt_id,
        )
        self.state.final_result = {
            "success": result.success,
            "plan_id": result.plan_id,
            "plan_title": result.plan_title,
            "completed_nodes": result.completed_nodes,
            "failed_nodes": result.failed_nodes,
            "skipped_nodes": result.skipped_nodes,
            "report_path": result.report_path,
            "all_generated_files": list(result.all_generated_files or []),
        }
        self.state.node_results = summarize_node_records(executor._node_records)
        self.state.analysis_layers = update_layer_state_from_results(
            self.state.analysis_layers,
            self.state.node_results,
        )
        self._record_stage_event(
            stage="finalize_outputs",
            status="completed" if result.success else "failed",
            started_at=stage_started,
            completed_at=datetime.now().isoformat(),
            details=dict(self.state.final_result),
        )
        return dict(self.state.final_result)
