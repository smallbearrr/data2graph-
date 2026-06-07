from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TaskType(str, Enum):
    """Task execution mode."""

    ANALYSIS = "analysis"
    REPORT = "report"
    CODE = "analysis"
    TEXT = "analysis"

    @classmethod
    def _missing_(cls, value: object) -> "TaskType | None":
        text = str(value or "").strip().lower()
        if text in {"", "auto", "analysis", "code", "text"}:
            return cls.ANALYSIS
        if text == "report":
            return cls.REPORT
        return None


class ExecutionErrorCategory(str, Enum):
    """Execution failure categories used by retry policy."""

    SYNTAX = "syntax_error"
    MISSING_DEPENDENCY = "missing_dependency"
    DATA_PATH = "data_path_error"
    DATA_SHAPE = "data_shape_error"
    TIMEOUT = "timeout_error"
    PERMISSION = "permission_error"
    RUNTIME = "runtime_error"
    UNKNOWN = "unknown_error"


class RetryAction(str, Enum):
    FIX = "fix"
    RETHINK = "rethink"
    STOP = "stop"


@dataclass
class TaskExecutionPolicy:
    """Policy controlling retry behavior after code execution failures."""

    max_attempts: int = 8
    max_fix_attempts: int = 4
    category_attempt_limits: Dict[ExecutionErrorCategory, int] = field(
        default_factory=lambda: {
            ExecutionErrorCategory.SYNTAX: 6,
            ExecutionErrorCategory.MISSING_DEPENDENCY: 4,
            ExecutionErrorCategory.DATA_PATH: 6,
            ExecutionErrorCategory.DATA_SHAPE: 6,
            ExecutionErrorCategory.TIMEOUT: 4,
            ExecutionErrorCategory.PERMISSION: 1,
            ExecutionErrorCategory.RUNTIME: 6,
            ExecutionErrorCategory.UNKNOWN: 5,
        }
    )
    non_retryable_categories: set[ExecutionErrorCategory] = field(
        default_factory=lambda: {ExecutionErrorCategory.PERMISSION}
    )
    force_rethink_categories: set[ExecutionErrorCategory] = field(
        default_factory=lambda: {
            ExecutionErrorCategory.DATA_PATH,
            ExecutionErrorCategory.DATA_SHAPE,
            ExecutionErrorCategory.TIMEOUT,
        }
    )


@dataclass
class StructuredReusePlan:
    mode: str = "none"  # one of: none / reuse / bootstrap
    upstream_structured_paths: List[str] = field(default_factory=list)
    rationale: str = ""


class TaskExecutionResult(BaseModel):
    """Final task execution result."""

    task_type: TaskType = Field(..., description="Task type")
    success: bool = Field(..., description="Whether task execution succeeded")

    # Analysis-related (typically code-enabled)
    final_code: Optional[str] = Field(None, description="Final executed code")
    code_description: Optional[str] = Field(None, description="Code behavior summary")
    code_output: Optional[str] = Field(None, description="Code execution stdout/stderr summary")
    code_error: Optional[str] = Field(None, description="Code execution error details")
    total_attempts: int = Field(0, description="Total code execution attempts")

    # Visualization-related
    has_visualization: bool = Field(default=False, description="Whether visualization artifacts are present")
    visualization_purpose: Optional[str] = Field(None, description="Visualization purpose")
    visualization_analysis: Optional[str] = Field(None, description="Visualization findings")

    # Legacy text-only output path (kept for compatibility)
    text_response: Optional[str] = Field(None, description="Direct LLM text response")

    # Info gathering
    gathered_info: Optional[str] = Field(None, description="Additional gathered info")
    info_gathering_rounds: int = Field(0, description="Info gathering rounds")

    # Generic
    error_message: Optional[str] = Field(None, description="System-level error")
    retry_error_categories: List[str] = Field(
        default_factory=list, description="Per-attempt execution error categories"
    )
    retry_actions: List[str] = Field(
        default_factory=list, description="Per-attempt retry actions"
    )
    retry_stop_reason: Optional[str] = Field(
        None, description="Stop reason when retry loop terminates unsuccessfully"
    )
    retry_error_history: List[Dict[str, str]] = Field(
        default_factory=list, description="Detailed retry error history"
    )
    metric_plan: Optional[Dict[str, Any]] = Field(
        None, description="Structured metric-computation plan used by this task"
    )
    metric_plan_reuse: Optional[Dict[str, Any]] = Field(
        None, description="How metric plan reuse was applied for this task"
    )
    metric_plan_note_id: Optional[str] = Field(
        None, description="Evidence card note_id for persisted metric plan"
    )
    skill_selection: Optional[Dict[str, Any]] = Field(
        None, description="Skill selection trace for this task execution"
    )
    code_backend: Optional[str] = Field(
        None, description="Code execution backend identifier"
    )
    backend_trace: Optional[Dict[str, Any]] = Field(
        None, description="Backend routing and execution metadata"
    )
    execution_mode: Optional[str] = Field(
        None, description="Execution mode for this task: foreground/background"
    )
    timeout_seconds_effective: Optional[int] = Field(
        None, description="Effective timeout seconds used for code execution"
    )
    timeout_decision: Optional[Dict[str, Any]] = Field(
        None, description="Timeout/mode decision details used by scheduler/executor"
    )
    trace_id: Optional[str] = Field(None, description="Unified trace id for this task execution")
    attempt_id: Optional[str] = Field(None, description="Attempt id for this task execution")
    metrics: Optional[Dict[str, Any]] = Field(None, description="Latency/token/cache metrics for this task execution")
    summary: Optional[str] = Field(None, description="Short execution summary")
    recommended_retry_action: Optional[str] = Field(None, description="Recommended retry action after failure")
    error_category: Optional[str] = Field(None, description="Normalized error category")
    evidence_note_ids: List[str] = Field(default_factory=list, description="Persisted evidence note ids")


class NodeTaskOutput(BaseModel):
    """Structured node-level output contract for Flow state, Tasks, and future guardrails."""

    status: str = Field(..., description="success or failed")
    summary: str = Field(default="", description="Short factual summary of the node outcome")
    methods: str = Field(default="", description="Methods or execution procedure used by the node")
    artifacts: List[str] = Field(default_factory=list, description="Relative artifact paths produced by the node")
    key_results: List[str] = Field(default_factory=list, description="Key findings from the node")
    warnings: List[str] = Field(default_factory=list, description="Warnings that do not invalidate the run")
    error: str = Field(default="", description="Concrete error text when the node fails")
