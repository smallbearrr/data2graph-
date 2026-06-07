# Interpreter API 参考

本文档只描述当前仓库中真实存在的 `app.services.interpreter` 公共入口。

---

## 导出入口

`app.services.interpreter` 当前对外导出：

- `execute_plan`
- `execute_task`
- `PlanExecutorInterpreter`
- `TaskExecutor`
- `PlanExecutionResult`
- `TaskExecutionResult`
- `NodeExecutionRecord`
- `NodeExecutionStatus`
- `TaskType`

当前 **不存在** 以下历史入口：

- `run_analysis`
- `run_analysis_async`
- `app.services.interpreter.interpreter`
- `AnalysisResult`

---

## 快速开始

### 执行已存在计划

```python
from app.services.interpreter import execute_plan

result = execute_plan(
    plan_id=1,
    data_file_paths=["data/sales.csv", "data/products.csv"],
    output_dir="./results",
)

print(result.success)
print(result.completed_nodes, result.total_nodes)
print(result.report_path)
```

### 执行单个任务

```python
from app.services.interpreter import execute_task

result = execute_task(
    data_file_paths=["data/sales.csv"],
    task_title="绘制销售趋势图",
    task_description="按月份绘制销售额趋势折线图",
    is_visualization=True,
)

print(result.success)
print(result.code_output)
print(result.visualization_analysis)
```

---

## 核心接口

### `execute_plan`

执行已存在的计划树。

```python
def execute_plan(
    plan_id: int,
    data_file_paths: List[str],
    output_dir: str = "./results",
    **kwargs,
) -> PlanExecutionResult
```

关键参数：

- `plan_id`: 已存在计划的 ID
- `data_file_paths`: 数据文件路径列表
- `output_dir`: 输出目录
- `**kwargs`: 透传给 `PlanExecutorInterpreter`

返回值：

- `PlanExecutionResult`

### `execute_task`

执行单个任务，不经过完整计划树调度。

```python
def execute_task(
    data_file_paths: List[str],
    task_title: str,
    task_description: str,
    subtask_results: str = "",
    skip_info_gathering: bool = False,
    is_visualization: bool = False,
    **kwargs,
) -> TaskExecutionResult
```

关键参数：

- `data_file_paths`: 数据文件路径列表
- `task_title`: 任务标题
- `task_description`: 任务描述
- `subtask_results`: 上游上下文
- `skip_info_gathering`: 是否跳过信息收集
- `is_visualization`: 是否强制按可视化任务处理
- `**kwargs`: 透传给 `TaskExecutor`

返回值：

- `TaskExecutionResult`

### `PlanExecutorInterpreter`

计划执行器类。负责：

- 加载计划树
- 转成 DAG
- 按依赖顺序执行节点
- 聚合节点结果
- 生成最终分析报告

常见用法：

```python
from app.services.interpreter import PlanExecutorInterpreter

executor = PlanExecutorInterpreter(
    plan_id=1,
    data_file_paths=["data/sales.csv"],
    output_dir="./results",
)
result = executor.execute()
```

### `TaskExecutor`

单任务执行器类。负责：

- 信息收集
- 任务类型路由
- 代码/文本/report 执行
- 重试与错误分类

常见用法：

```python
from app.services.interpreter import TaskExecutor

executor = TaskExecutor(
    data_file_paths=["data/sales.csv"],
    output_dir="./results",
)
result = executor.execute(
    task_title="计算平均销售额",
    task_description="计算各月份平均销售额",
)
```

---

## 数据类型

### `PlanExecutionResult`

计划执行的最终结果。

核心字段：

- `plan_id`
- `plan_title`
- `success`
- `total_nodes`
- `completed_nodes`
- `failed_nodes`
- `skipped_nodes`
- `node_records`
- `all_generated_files`
- `report_path`
- `started_at`
- `completed_at`
- `duration_seconds`

### `TaskExecutionResult`

单任务执行结果。

核心字段：

- `task_type`
- `success`
- `final_code`
- `code_output`
- `code_error`
- `text_response`
- `has_visualization`
- `visualization_purpose`
- `visualization_analysis`
- `gathered_info`
- `error_message`
- `retry_error_categories`
- `retry_actions`
- `skill_selection`
- `backend_trace`

### `NodeExecutionRecord`

单个计划节点的执行记录。

核心字段：

- `node_id`
- `node_name`
- `status`
- `task_type`
- `code`
- `code_output`
- `text_response`
- `generated_files`
- `error_message`
- `started_at`
- `completed_at`
- `duration_seconds`

### `NodeExecutionStatus`

合法状态值：

- `pending`
- `running`
- `completed`
- `failed`
- `skipped`

### `TaskType`

合法任务类型：

- `code`
- `text`
- `report`

---

## 支持的数据格式

- `.csv`
- `.tsv`
- `.mat`
- `.npy`

---

## 说明

- `app.services.interpreter` 现在是包级 facade；真实实现位于 `execution/`、`report/`、`metadata/`、`shared/` 子包。
- report 生成主路径由 `crewai_flow.ReportFlow` 编排，不再通过历史 `_commit_report_*` 入口。
- 如果你在旧代码里还看到 `run_analysis*` 或 `app.services.interpreter.interpreter`，那是过时文档或历史调用方式，不应继续使用。
