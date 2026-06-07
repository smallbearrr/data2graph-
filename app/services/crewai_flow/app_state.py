from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.services.interpreter.execution.plan_execute_models import NodeExecutionRecord
from app.services.plans.plan_models import PlanTree


class AppFlowStageEvent(BaseModel):
    stage: str
    status: str = "pending"
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    details: Dict[str, Any] = Field(default_factory=dict)


class AppFlowNodeSpec(BaseModel):
    node_id: int
    node_name: str
    task_type: str = "analysis"
    layer_index: int = 0
    status: str = "pending"
    instruction: str = ""
    expected_output: str = ""
    analysis_mode: str = "general"
    plot_family: Optional[str] = None
    visual_goal: Optional[str] = None
    visualization_role: Optional[str] = None
    figure_budget: Optional[int] = None
    figure_intent: Optional[str] = None
    dependencies: List[int] = Field(default_factory=list)


class AppFlowNodeResult(BaseModel):
    node_id: int
    node_name: str
    status: str
    task_type: str = "analysis"
    summary: Optional[str] = None
    node_output_path: Optional[str] = None
    generated_files: List[str] = Field(default_factory=list)
    error_message: Optional[str] = None
    code_backend: Optional[str] = None
    has_visualization: bool = False


class AppFlowLayerState(BaseModel):
    layer_index: int
    node_ids: List[int] = Field(default_factory=list)
    node_names: List[str] = Field(default_factory=list)
    status: str = "pending"
    completed_node_ids: List[int] = Field(default_factory=list)
    failed_node_ids: List[int] = Field(default_factory=list)
    skipped_node_ids: List[int] = Field(default_factory=list)


class AppFlowState(BaseModel):
    plan_id: Optional[int] = None
    plan_title: str = ""
    data_dir: str = ""
    output_dir: str = ""
    readme_summary: str = ""
    preflight_summary: str = ""
    outline: str = ""
    started_at: Optional[str] = None
    executor_backend: str = "acpx"
    executor_agent: Optional[str] = None
    prepared: bool = False
    analysis_completed: bool = False
    analysis_success: bool = False
    report_attempted: bool = False
    report_success: bool = False
    node_specs: List[AppFlowNodeSpec] = Field(default_factory=list)
    analysis_layers: List[AppFlowLayerState] = Field(default_factory=list)
    node_results: List[AppFlowNodeResult] = Field(default_factory=list)
    stage_events: List[AppFlowStageEvent] = Field(default_factory=list)
    analysis_result: Dict[str, Any] = Field(default_factory=dict)
    report_result: Dict[str, Any] = Field(default_factory=dict)
    final_result: Dict[str, Any] = Field(default_factory=dict)


def build_flow_node_specs(plan_tree: PlanTree) -> List[AppFlowNodeSpec]:
    specs: List[AppFlowNodeSpec] = []
    for node in plan_tree.ordered_nodes():
        task_type = str((node.metadata or {}).get("task_type") or "analysis").strip().lower() or "analysis"
        metadata = node.metadata if isinstance(node.metadata, dict) else {}
        figure_budget = None
        try:
            raw_budget = metadata.get("figure_budget")
            if raw_budget is not None and str(raw_budget).strip():
                figure_budget = max(1, min(3, int(raw_budget)))
        except (TypeError, ValueError):
            figure_budget = None
        specs.append(
            AppFlowNodeSpec(
                node_id=int(node.id),
                node_name=str(node.name or "").strip(),
                task_type="report" if task_type == "report" else "analysis",
                layer_index=int(getattr(node, "layer_index", 0) or 0),
                status=str(node.status or "pending").strip().lower() or "pending",
                instruction=str(node.instruction or "").strip(),
                expected_output=str(node.expected_output or "").strip(),
                analysis_mode=str(node.analysis_mode or "general").strip().lower() or "general",
                plot_family=str(node.plot_family).strip().lower() if node.plot_family else None,
                visual_goal=str(node.visual_goal or "").strip() or None,
                visualization_role=str(metadata.get("visualization_role") or "").strip().lower() or None,
                figure_budget=figure_budget,
                figure_intent=str(metadata.get("figure_intent") or "").strip() or None,
                dependencies=[int(dep_id) for dep_id in list(node.dependencies or [])],
            )
        )
    return specs


def build_flow_layer_state(node_specs: List[AppFlowNodeSpec]) -> List[AppFlowLayerState]:
    grouped: Dict[int, List[AppFlowNodeSpec]] = defaultdict(list)
    for spec in node_specs:
        if spec.task_type == "report":
            continue
        grouped[int(spec.layer_index)].append(spec)

    layers: List[AppFlowLayerState] = []
    for layer_index in sorted(grouped.keys()):
        ordered_specs = sorted(grouped[layer_index], key=lambda item: (item.node_id, item.node_name))
        layers.append(
            AppFlowLayerState(
                layer_index=int(layer_index),
                node_ids=[spec.node_id for spec in ordered_specs],
                node_names=[spec.node_name for spec in ordered_specs],
            )
        )
    return layers


def summarize_node_records(records: Dict[int, NodeExecutionRecord]) -> List[AppFlowNodeResult]:
    items: List[AppFlowNodeResult] = []
    for node_id in sorted(records.keys()):
        record = records[node_id]
        task_type = getattr(record.task_type, "value", record.task_type)
        status = getattr(record.status, "value", record.status)
        items.append(
            AppFlowNodeResult(
                node_id=int(record.node_id),
                node_name=str(record.node_name or "").strip(),
                status=str(status or "").strip().lower() or "unknown",
                task_type=str(task_type or "analysis").strip().lower() or "analysis",
                summary=str(record.summary or "").strip() or None,
                node_output_path=str(record.node_output_path or "").strip() or None,
                generated_files=list(record.generated_files or []),
                error_message=str(record.error_message or "").strip() or None,
                code_backend=str(record.code_backend or "").strip() or None,
                has_visualization=bool(record.has_visualization),
            )
        )
    return items


def update_layer_state_from_results(
    layers: List[AppFlowLayerState],
    node_results: List[AppFlowNodeResult],
) -> List[AppFlowLayerState]:
    status_by_node = {result.node_id: result.status for result in node_results}
    updated: List[AppFlowLayerState] = []
    for layer in layers:
        completed = [node_id for node_id in layer.node_ids if status_by_node.get(node_id) == "completed"]
        failed = [node_id for node_id in layer.node_ids if status_by_node.get(node_id) == "failed"]
        skipped = [node_id for node_id in layer.node_ids if status_by_node.get(node_id) == "skipped"]
        status = "completed"
        if failed:
            status = "failed"
        elif skipped and len(skipped) == len(layer.node_ids):
            status = "skipped"
        elif completed and len(completed) < len(layer.node_ids):
            status = "partial"
        elif not completed and not failed and not skipped:
            status = layer.status
        updated.append(
            AppFlowLayerState(
                layer_index=layer.layer_index,
                node_ids=list(layer.node_ids),
                node_names=list(layer.node_names),
                status=status,
                completed_node_ids=completed,
                failed_node_ids=failed,
                skipped_node_ids=skipped,
            )
        )
    return updated
