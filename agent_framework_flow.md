# Agent Framework and Flow

本文档梳理当前仓库中 `data2graph` agent 的框架、模块分层和主执行流程。代码入口和主体实现集中在 `app/` 下，整体目标是把数据目录中的 README 和数据文件转成可执行分析计划，逐层执行分析/可视化节点，最后基于证据生成实验结果报告。

## 1. 总体定位

当前 agent 是一个数据分析与报告生成流水线，核心链路为：

```text
输入数据目录
  -> README / 文件预检
  -> LLM 任务分解
  -> 计划规范化与补全
  -> 分层执行分析与可视化节点
  -> 证据与产物持久化
  -> 最终报告生成
  -> 汇总输出
```

顶层入口在 `app/run_app.py`：

- `AppConfig`：运行配置，包括 `plan_title`、`data_dir`、`output_dir`、`llm_provider`、`interpreter_type`、`max_depth` 等。
- `run_app(cfg)`：完整运行，从计划生成到分析执行再到最终报告。
- `run_report_only(cfg, plan_id, ...)`：复用已有 plan，只重新执行 report 节点。

完整运行时，`run_app()` 创建 `AppFlow(cfg)` 并调用 `flow.kickoff()`。因此真正的生产级编排入口是 `app/services/crewai_flow/app_flow.py` 中的 `AppFlow`。

## 2. 核心模块分层

```text
app/
├── run_app.py                         # 顶层脚本入口
├── services/
│   ├── crewai_flow/                   # 顶层 Flow 与报告 Flow 编排
│   │   ├── app_flow.py                # AppFlow: 全流程状态机
│   │   ├── app_state.py               # AppFlow 状态模型
│   │   ├── report_flow.py             # ReportFlow: 结构化报告流水线
│   │   ├── report_agents.py           # outline/chapter 等报告 agent stage
│   │   └── skills/                    # 报告和可视化技能提示
│   ├── pipeline_setup.py              # 运行时初始化、README 读取、预检、计划准备
│   ├── plans/                         # 计划模型、LLM 分解、树/DAG 辅助
│   │   ├── plan_decomposer.py         # BFS 任务分解
│   │   ├── plan_models.py             # PlanTree / PlanNode
│   │   └── preflight_profiler.py      # 数据目录预检
│   ├── interpreter/                   # 计划执行、单节点执行、报告业务实现
│   │   ├── execution/
│   │   │   ├── plan_execute.py        # PlanExecutorInterpreter
│   │   │   ├── plan_node_execution_service.py
│   │   │   ├── task_executor.py       # TaskExecutor facade
│   │   │   ├── task_execution_services.py
│   │   │   ├── task_executor_acpx.py  # ACPX 代码执行 backend
│   │   │   └── task_executor_types.py
│   │   ├── report/                    # 报告 outline/chapter/artifact/judge 等实现
│   │   ├── research/                  # deep research / 检索辅助
│   │   ├── metadata/                  # 数据元信息抽取
│   │   └── shared/evidence_store.py   # 证据卡持久化
│   ├── llm/                           # LLMGateway
│   └── foundation/tools_impl/         # web search / graph rag / file/database 工具
├── repository/
│   ├── plan_repository.py             # PlanRepository
│   └── plan_storage.py                # 每个 plan 的 SQLite 文件
├── database.py                        # 主数据库初始化
└── config/                            # runtime / decomposer / executor / rag 等配置
```

职责可以概括为：

- `crewai_flow`：负责流程编排和状态推进。
- `pipeline_setup`：负责输入读取、运行时初始化、预检、计划准备和计划后处理。
- `plans`：负责计划数据结构与 LLM 分解。
- `interpreter.execution`：负责计划节点调度、单节点执行和执行记录。
- `interpreter.report` + `crewai_flow.report_flow`：负责最终报告生成、评审、渲染与报告产物。
- `repository` + `database`：负责主库与 plan 私有 SQLite 存储。

## 3. 顶层 AppFlow 生命周期

`AppFlow` 是当前完整 agent 的主状态机，定义在 `app/services/crewai_flow/app_flow.py`。它把一次运行拆成 5 个阶段：

```mermaid
flowchart TD
    A[bootstrap_inputs] --> B[prepare_analysis_plan]
    B --> C[run_analysis_layers]
    C --> D[run_final_report]
    D --> E[finalize_outputs]
```

### 3.1 bootstrap_inputs

主要动作：

- 加载 `.env`。
- 创建输出目录。
- 设置运行时环境变量，例如 `XDG_DATA_HOME`、`OTEL_SDK_DISABLED`、`IMAGE_MAX_COUNT`。
- 调用 `initialize_runtime(output_dir, reset_state=True)`。
- 写入 `AppFlowState` 中的 `data_dir`、`output_dir`、`executor_backend` 等基础状态。

`initialize_runtime()` 会初始化日志、清理运行时 DB、初始化主数据库，并处理 CrewAI skills 预热逻辑。

### 3.2 prepare_analysis_plan

调用 `prepare_plan()` 生成并保存可执行计划。关键步骤：

1. `read_readme()` 从数据目录读取 README。
2. `PreflightDataProfiler.build_context()` 扫描数据目录，生成文件清单、结构化预览和预检摘要。
3. `build_plan_description()` 把 README 和预检摘要拼成计划描述。
4. `PlanRepository.create_plan()` 在主库和 plan 私有 SQLite 中创建 plan。
5. `PlanDecomposer.run_plan()` 用 LLM 按 BFS 分解任务。
6. 若 LLM 没生成任务，则 `create_fallback_tasks_from_readme()` 根据 README mandatory tasks 补 fallback 节点。
7. 多轮确定性规范化：
   - `normalize_task_layers()`
   - `normalize_analysis_contracts()`
   - `ensure_visual_coverage_tasks()`
   - `normalize_task_dependencies()`
8. `ensure_final_experimental_results_task()` 强制注入最终 report 节点。

这个阶段结束后，`AppFlowState` 会记录：

- `plan_id`
- `plan_title`
- `outline`
- `readme_summary`
- `preflight_summary`
- `node_specs`
- `analysis_layers`

### 3.3 run_analysis_layers

调用 `PlanExecutorInterpreter.execute_analysis_layers(finalize=False)` 执行所有非 report 节点。

执行特点：

- 按 `layer_index` 分层执行分析节点。
- 每层内部可并发，但 ACPX backend 默认串行；可通过 `PLAN_EXECUTOR_ACPX_CONCURRENCY` 调整。
- 如果某层出现失败，后续 pending 分析节点会被标记为 skipped，report 节点也不会继续执行。
- 执行结果会同步回 `AppFlowState.node_results` 和 `analysis_layers`。

### 3.4 run_final_report

在分析成功且存在 report 节点时，调用：

```python
executor.execute_report_only(
    report_node_id=executor._report_node_id,
    force_rerun=True,
    finalize=False,
)
```

如果设置 `APP_SKIP_FINAL_REPORT=1/true/yes/on`，该阶段会跳过。

report 节点的执行仍然走 `PlanNodeExecutionService -> TaskExecutor`，但 task type 被强制为 `report`，最终进入 `ReportFlow`。

### 3.5 finalize_outputs

调用 `PlanExecutorInterpreter._finalize_plan_execution_result()` 收尾，生成 `PlanExecutionResult`，包括：

- 成功/失败/跳过节点数量。
- 所有节点执行记录。
- 生成文件列表。
- `report_path`。
- `trace_id` / `attempt_id`。

`run_app()` 最后会打印 plan id、节点统计、报告路径和输出目录中生成的 Markdown 文件。

## 4. 计划生成与规范化

计划相关数据结构定义在 `app/services/plans/plan_models.py`：

- `PlanTree`：一个 plan 的内存表示，包含 plan 元信息、节点字典和父子邻接表。
- `PlanNode`：单个任务节点，字段包括：
  - `id` / `plan_id` / `name` / `instruction`
  - `parent_id` / `depth` / `layer_index` / `path`
  - `dependencies`
  - `metadata`
  - `expected_output`
  - `analysis_mode`
  - `plot_family`
  - `visual_goal`
  - `uses_upstream_structured_artifacts`

### 4.1 LLM BFS 分解

`PlanDecomposer` 定义在 `app/services/plans/plan_decomposer.py`。它的分解方式是 BFS：

```text
虚拟根节点
  -> 调 LLM 生成第一层 children
  -> 将 children 写入 PlanRepository
  -> 对未到 max_depth 的节点继续入队
  -> 直到队列为空、达到深度限制或预算限制
```

`DecompositionPromptBuilder` 要求 LLM 只输出 JSON，并且每个 child 包含：

- `name`
- `instruction`
- `expected_output`
- `task_type`
- `analysis_mode`
- `plot_family`
- `visual_goal`
- `visualization_role`
- `figure_budget`
- `dependencies`
- `leaf`
- `context`

注意：LLM 只允许生成 `analysis` 类型任务；最终 `report` 任务由系统后置注入。

### 4.2 确定性后处理

LLM 分解后不是直接执行，而是经过多步规则化：

- `normalize_task_layers()`：把分析任务按 BFS/层级变成执行层。
- `normalize_analysis_contracts()`：根据任务文本判断 `analysis_mode=general|visualization`，补 `plot_family`、`visual_goal`、`figure_budget` 等。
- `ensure_visual_coverage_tasks()`：当视觉证据不足时，为合适的分析节点添加 companion visualization task。
- `normalize_task_dependencies()`：规范依赖关系，尤其是 visualization 节点会依赖更早的分析节点，report 节点依赖所有其他节点。
- `ensure_final_experimental_results_task()`：强制创建或修正 `Write Experimental Results Section` report 节点。

这个设计保证了：LLM 负责语义拆解，系统规则负责执行契约和 report-last 约束。

## 5. 计划与节点执行

计划执行主类是 `PlanExecutorInterpreter`，定义在 `app/services/interpreter/execution/plan_execute.py`。

### 5.1 初始化

构造 `PlanExecutorInterpreter` 时会：

1. 加载 `PlanTree`。
2. 用 `TreeSimplifier` 生成 DAG，保留给兼容和调试。
3. 如果存在 `dependencies`，优先按依赖图做拓扑排序。
4. 构造分析层 `_analysis_layers`。
5. 检测最终 report 节点 `_report_node_id`。
6. 初始化 `TaskExecutor`。
7. 初始化 LLMGateway、EvidenceStore、节点状态、产物索引等。

### 5.2 分层执行

`execute_analysis_layers()` 的逻辑：

```text
初始化所有节点状态为 pending
for layer in analysis_layers:
  取该层 pending 节点
  并发/串行执行该层节点
  如果该层有 failed:
    后续 pending 分析节点标记 skipped
    report 节点标记 skipped
    break
返回中间 PlanExecutionResult 或 finalize
```

### 5.3 单节点执行

单节点执行由 `PlanNodeExecutionService.execute_node()` 负责：

```text
读取 PlanNode
  -> 收集依赖上下文
  -> 根据节点 metadata 构造 execution_profile
  -> 扫描执行前产物
  -> 调 TaskExecutor.execute()
  -> 收集 backend 报告的产物或通过文件扫描补充
  -> 可选自动派生结构化可视化
  -> 写 NodeExecutionRecord
  -> 写 node_output.json
  -> 刷新 node_outputs_index.json
  -> 更新 analysis report
```

节点结果模型是 `NodeExecutionRecord`，核心字段包括：

- `status`
- `task_type`
- `success`
- `summary`
- `code_description`
- `code_output`
- `text_response`
- `generated_files`
- `has_visualization`
- `error_message`
- `retry_*`
- `backend_trace`
- `metrics`
- `trace_id` / `attempt_id`

### 5.4 TaskExecutor 路由

`TaskExecutor` 定义在 `app/services/interpreter/execution/task_executor.py`，实际执行由 `task_execution_services.py` 中的 `NodeExecutionService` 路由：

```mermaid
flowchart TD
    A[TaskExecutor.execute] --> B[NodeExecutionService.execute]
    B --> C[判断 task type]
    C -->|analysis| D[_execute_code_task_acpx]
    C -->|report| E[_execute_report_task]
```

当前分支中，分析任务只支持 ACPX backend：

```python
if self.owner.code_executor_backend != "acpx":
    raise RuntimeError(...)
result = self.owner._execute_code_task_acpx(...)
```

因此 `interpreter_type` 参数虽然保留，但 `TaskExecutor.__init__()` 最终会把 `self.interpreter_type` 固定为 `"acpx"`。

## 6. 报告生成流程

报告生成有两层：

- 节点路由层：`TaskExecutor._execute_report_task()`。
- 结构化报告编排层：`ReportFlow`，定义在 `app/services/crewai_flow/report_flow.py`。

`ReportFlowService.run_evidence_report_pipeline()` 会创建 `ReportFlow(self.owner)` 并 kickoff。

### 6.1 ReportFlow 主流程

```mermaid
flowchart TD
    A[report task] --> B[research]
    B --> C[collect evidence]
    C --> D[outline]
    D --> E[outline review]
    E --> F[parallel chapter pipelines]
    F --> G[evidence bundle]
    G --> H[figure review]
    H --> I[figure critique]
    I --> J[chapter draft]
    J --> K[judge and rewrite]
    K --> L[dedupe and composite figures]
    L --> M[assemble markdown]
    M --> N[finalize report artifacts]
```

关键阶段：

- `ResearchPrepStage`：可选 deep research，受 `REPORT_PAPER_RESEARCH_ENABLED` 控制。
- `OutlineStage`：基于证据卡生成报告 outline。
- `CoverageReviewStage`：确定性 review outline 覆盖度。
- `EvidenceCuratorStage`：为每章准备证据包。
- `FigureReviewStage` / `FigureCriticStage`：筛选和批判图表候选。
- `ChapterDraftStage`：生成章节草稿。
- `ChapterFinalizeStage`：评审、重写、生成最终章节。
- `CompositeFigureBuilder`：构造章节复合图。
- `_finalize_report_pipeline_outputs()`：写出报告 JSON、Markdown、pipeline meta 等产物。

### 6.2 Report Binding

执行 report 节点时，`PlanNodeExecutionService` 会在 `execution_profile` 中注入 `report_binding`：

- `plan_id`
- `plan_title`
- `report_node_id`
- `report_node_name`
- `task_title`
- `upstream_node_ids`
- `upstream_node_summaries`

这保证最终报告能绑定到当前 plan，并知道所有上游分析节点及其产物。

### 6.3 Continue Run

`ReportFlow` 支持按章节继续重写：

- 从 `REPORT_CONTINUE_CHAPTER_ID` 或 execution profile 中读取目标章节。
- 读取已有 `report_outline.json` 和章节输出。
- 只重跑目标章节 pipeline。
- 合并回原报告并重新渲染。

## 7. 数据、状态与存储

### 7.1 主数据库

`app/database.py` 初始化主数据库。主库保存跨 plan 元信息，例如：

- `plans`
- `chat_sessions`
- `chat_messages`
- `chat_action_runs`
- `plan_decomposition_job_index`

### 7.2 Plan 私有 SQLite

每个 plan 有独立 SQLite 文件，由 `app/repository/plan_storage.py` 管理，路径来自 `get_plan_db_path(plan_id)`，文件名形如：

```text
plan_<plan_id>.sqlite
```

主要表：

- `plan_meta`
- `tasks`
- `task_dependencies`
- `snapshots`
- decomposition/action log 相关表

`PlanRepository` 是读写这些表的统一入口。

### 7.3 输出目录

一次运行的 `output_dir` 中通常会产生：

```text
output_dir/
├── analysis_report.md
├── node_outputs_index.json
├── node_<id>/
│   ├── node_output.json
│   └── debug/
├── results/
│   └── ...                         # 分析节点生成的图表/表格/JSON
├── evidence/
│   └── ...                         # EvidenceStore 证据卡
├── research/
│   └── research_manifest.json
├── report/
│   ├── report.json
│   ├── report_outline.json
│   └── report_pipeline_meta.json
├── report.md                       # 对外 Markdown 报告
└── report_latex/
    └── ...                         # 可选 LaTeX/PDF 产物
```

实际产物取决于任务、环境变量和执行是否成功。

## 8. 关键配置与环境变量

配置入口在 `app/config/runtime.py`，并通过子模块暴露：

- `get_executor_settings()`
- `get_decomposer_settings()`
- `get_database_config()`
- `get_runtime_config()`

常见运行控制：

- `LLM_PROVIDER` / `QWEN_*` / `GLM_*` / `DEEPSEEK_*` 等：LLM provider 和模型配置。
- `DATABASE_URL` / `DB_ROOT`：数据库位置。
- `REPORT_PAPER_RESEARCH_ENABLED`：是否启用报告 deep research。
- `APP_SKIP_FINAL_REPORT`：是否跳过最终 report 节点。
- `IMAGE_MAX_COUNT`：图像相关上限。
- `PLAN_EXECUTOR_ACPX_CONCURRENCY`：ACPX 分析节点并发数。
- `REPORT_LLM_TIMEOUT_SECONDS` 及各 report stage timeout：报告 LLM 超时。
- `REPORT_CONTINUE_CHAPTER_ID` / `REPORT_CONTINUE_REWRITE_INSTRUCTION`：章节继续重写。
- `PLAN_AUTO_DERIVE_STRUCTURED_FIGURES`：是否从结构化 JSON 自动派生图。

## 9. 两种运行模式

### 9.1 完整运行

```python
from app.run_app import AppConfig, run_app

cfg = AppConfig(
    plan_title="Result Interpretation",
    data_dir="new_data_dir",
    output_dir="new_output_dir",
    llm_provider="qwen",
    interpreter_type="acpx",
    max_depth=2,
)

run_app(cfg)
```

完整运行会清理运行时 DB、重新建 plan、执行分析节点并生成最终报告。

### 9.2 只重跑报告

```python
from app.run_app import AppConfig, run_report_only

cfg = AppConfig(
    data_dir="new_data_dir",
    output_dir="new_output_dir",
    llm_provider="qwen",
    interpreter_type="acpx",
)

run_report_only(cfg, plan_id=1, force_rerun=True)
```

report-only 不会重建 plan，主要用于已有分析产物基础上的报告重写。

## 10. 当前实现要点

- agent 的顶层编排不是散落的脚本，而是 `AppFlow` 这个 Flow 状态机。
- LLM 分解只负责提出 analysis 节点；最终 report 节点由系统强制注入。
- 计划执行以 `layer_index` 为主，以 `dependencies` 作为拓扑和上下文约束。
- 单节点执行统一经过 `PlanNodeExecutionService`，所以状态、产物扫描、证据写入和 debug artifact 都集中在那里。
- 当前分析节点代码执行 backend 固定为 ACPX。
- 最终报告不是简单一次 LLM 调用，而是 `ReportFlow` 的多阶段流水线：research、outline、章节并行、评审重写、复合图、渲染。
- 所有节点都会尽量写出结构化 `node_output.json`，最终报告依赖这些上游结构化证据和生成文件。

## 11. 简化调用链

```text
run_app(cfg)
  -> AppFlow(cfg).kickoff()
    -> bootstrap_inputs()
      -> initialize_runtime()
    -> prepare_analysis_plan()
      -> prepare_plan()
        -> read_readme()
        -> PreflightDataProfiler.build_context()
        -> PlanRepository.create_plan()
        -> PlanDecomposer.run_plan()
        -> normalize_task_layers()
        -> normalize_analysis_contracts()
        -> ensure_visual_coverage_tasks()
        -> normalize_task_dependencies()
        -> ensure_final_experimental_results_task()
    -> run_analysis_layers()
      -> PlanExecutorInterpreter.execute_analysis_layers()
        -> _run_layer_nodes()
          -> PlanNodeExecutionService.execute_node()
            -> TaskExecutor.execute()
              -> NodeExecutionService.execute()
                -> _execute_code_task_acpx()
    -> run_final_report()
      -> PlanExecutorInterpreter.execute_report_only()
        -> PlanNodeExecutionService.execute_node()
          -> TaskExecutor.execute(force_task_type="report")
            -> _execute_report_task()
              -> ReportFlow.run()
    -> finalize_outputs()
      -> _finalize_plan_execution_result()
```
