# Interpreter 工作流

本文档描述当前 `app.services.interpreter` 的真实结构和执行路径。

---

## 模块结构

```text
interpreter/
├── __init__.py                  # 包级 facade
├── execution/                   # 计划执行与单任务执行主实现
│   ├── plan_execute.py
│   ├── plan_execute_models.py
│   ├── plan_node_execution_service.py
│   ├── task_executer.py
│   ├── task_execution_services.py
│   ├── task_executor_core.py
│   ├── task_executor_crewai.py
│   └── task_executor_types.py
├── report/                      # 报告相关业务实现
│   ├── task_executor_report.py
│   ├── task_executor_report_artifacts.py
│   ├── task_executor_report_outline.py
│   ├── task_executor_report_chapter.py
│   ├── report_json_contract.py
│   ├── report_judge.py
│   └── report_figure_composites.py
├── metadata/                    # 元数据抽取与轻量文件盘点
├── shared/                      # 共享对象，例如 EvidenceStore
├── research/                    # 检索与文本抽取辅助
└── prompts/                     # 提示词模板
```

顶层已经不再保留大批 `import *` wrapper。  
真实实现统一放在子包下，`app.services.interpreter` 只做少量公共导出。

---

## 当前公开入口

推荐只通过以下入口使用 interpreter：

- `from app.services.interpreter import execute_plan`
- `from app.services.interpreter import execute_task`
- `from app.services.interpreter import PlanExecutorInterpreter`
- `from app.services.interpreter import TaskExecutor`

当前不存在历史文档中提到的：

- `app.services.interpreter.interpreter`
- `run_analysis`
- `run_analysis_async`

---

## 计划执行主路径

```mermaid
flowchart TD
    A[execute_plan / PlanExecutorInterpreter.execute] --> B[加载 PlanTree]
    B --> C[TreeSimplifier 生成 DAG]
    C --> D[PlanNodeExecutionService 调度节点]
    D --> E[TaskExecutor 执行单节点]
    E --> F[写入节点记录 / artifact / evidence]
    F --> G[聚合最终分析报告]
```

关键职责：

- `PlanExecutorInterpreter`
  - 加载计划树
  - 决定 DAG 执行顺序
  - 维护执行状态
  - 汇总结果与分析报告
- `PlanNodeExecutionService`
  - 执行单个 DAG 节点
  - 处理依赖状态与节点级持久化
- `TaskExecutor`
  - 真正执行 code/text/report 三类任务

---

## 单任务执行主路径

```mermaid
flowchart TD
    A[execute_task / TaskExecutor.execute] --> B[构建执行上下文]
    B --> C[可选信息收集]
    C --> D[任务类型路由]
    D --> E{task type}
    E -->|code| F[代码生成 + 执行 + 重试]
    E -->|text| G[LLM 文本响应]
    E -->|report| H[报告执行路径]
```

关键职责：

- `task_execution_services.py`
  - 构建上下文
  - 初始化运行时服务
  - 信息收集与报告辅助服务
- `task_executor_core.py`
  - 代码任务核心执行逻辑
- `task_executor_crewai.py`
  - CrewAI code backend 相关逻辑
- `task_executor_types.py`
  - `TaskExecutionResult`、`TaskType` 等类型

---

## 报告执行主路径

report 业务实现位于 `interpreter/report/`，但真正的编排现在由 `app.services.crewai_flow.ReportFlow` 负责。

```mermaid
flowchart TD
    A[report task] --> B[ReportFlow]
    B --> C[research deterministic step]
    C --> D[outline agent stage]
    D --> E[outline review deterministic step]
    E --> F[chapter bundle / figure review / figure critique]
    F --> G[chapter draft agent stage]
    G --> H[chapter finalize deterministic step]
    H --> I[composite / render / artifacts]
```

当前原则：

- 结构化报告只有一条主路径：`ReportFlow`
- 旧 `_commit_report_outline()` / `_commit_report_chapter()` 已删除
- `task_executor_report_artifacts.py` 中旧 report 入口只保留为 Flow 薄包装

---

## 使用示例

### 执行已有计划

```python
from app.services.interpreter import execute_plan

result = execute_plan(
    plan_id=1,
    data_file_paths=["/path/to/data1.csv", "/path/to/data2.csv"],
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
    data_file_paths=["/path/to/data.csv"],
    task_title="绘制销售趋势图",
    task_description="按月份绘制销售额趋势折线图",
    is_visualization=True,
)

print(result.success)
print(result.code_output)
```

---

## 当前边界

- `interpreter` 现在负责执行，不再承担“一站式自动创建计划”的 facade。
- 计划创建 / 分解 / profile 逻辑在 `app/services/plans` 与 `run_app.py`。
- 报告编排在 `app/services/crewai_flow`，报告业务细节在 `app/services/interpreter/report`。
