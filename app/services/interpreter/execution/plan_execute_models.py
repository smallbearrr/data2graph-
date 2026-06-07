"""
计划执行器数据模型模块

该模块定义了计划执行过程中使用的数据模型和枚举类型。
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class NodeExecutionStatus(str, Enum):
    """节点执行状态"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class NodeExecutionRecord:
    """单个节点的执行记录"""
    node_id: int
    node_name: str
    status: NodeExecutionStatus
    task_type: Optional[Any] = None

    # 代码执行结果
    code: Optional[str] = None
    code_output: Optional[str] = None
    code_description: Optional[str] = None

    # 可视化相关
    has_visualization: bool = False
    visualization_purpose: Optional[str] = None
    visualization_analysis: Optional[str] = None

    # 文本响应
    text_response: Optional[str] = None
    summary: Optional[str] = None

    # 生成的文件
    generated_files: List[str] = field(default_factory=list)
    generated_files_count: int = 0

    # 错误信息
    error_message: Optional[str] = None
    error_category: Optional[str] = None
    recommended_retry_action: Optional[str] = None
    retry_error_categories: List[str] = field(default_factory=list)
    retry_actions: List[str] = field(default_factory=list)
    retry_stop_reason: Optional[str] = None
    retry_error_history: List[Dict[str, Any]] = field(default_factory=list)
    total_attempts: Optional[int] = None
    node_output_path: Optional[str] = None
    evidence_note_id: Optional[str] = None
    evidence_note_ids: List[str] = field(default_factory=list)
    metric_plan: Optional[Dict[str, Any]] = None
    metric_plan_reuse: Optional[Dict[str, Any]] = None
    metric_plan_note_id: Optional[str] = None
    skill_selection: Optional[Dict[str, Any]] = None
    code_backend: Optional[str] = None
    backend_trace: Optional[Dict[str, Any]] = None
    execution_mode: Optional[str] = None
    timeout_seconds_effective: Optional[int] = None
    timeout_decision: Optional[Dict[str, Any]] = None
    gathered_info: Optional[str] = None
    info_gathering_rounds: int = 0
    success: Optional[bool] = None
    trace_id: Optional[str] = None
    attempt_id: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)

    # 时间戳
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    duration_seconds: Optional[float] = None


@dataclass
class PlanExecutionResult:
    """计划执行的完整结果"""
    plan_id: int
    plan_title: str
    success: bool
    total_nodes: int
    completed_nodes: int
    failed_nodes: int
    skipped_nodes: int

    # 所有节点的执行记录
    node_records: Dict[int, "NodeExecutionRecord"] = field(default_factory=dict)

    # 生成的所有文件
    all_generated_files: List[str] = field(default_factory=list)

    # 最终报告路径
    report_path: Optional[str] = None

    # 执行时间
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    duration_seconds: Optional[float] = None
    trace_id: Optional[str] = None
    attempt_id: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
