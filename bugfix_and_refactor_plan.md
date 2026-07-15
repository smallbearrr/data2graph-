# Agent 代码修复与重构文档

本文档基于对 `app/` 下 agent 核心代码（约 4.6 万行，不含 skills）的整体审查，梳理当前存在的正确性 bug、可维护性问题和性能优化点，并给出可逐项落地的修复方案。目标有三个：

1. 消除已确认的正确性缺陷（P0）。
2. 提高代码优雅程度——去重、删死代码、收敛配置——让调试时"看到的代码就是在跑的代码"（P1）。
3. 为后续大重构（TaskExecutor 拆分等）铺好测试和结构基础（P2 + 路线图）。

每个条目统一格式：**位置 → 现象 → 根因 → 修复方案 → 验证方法 → 风险**。条目编号可直接作为 commit / PR 的引用标识（如 `fix(P0-1): ...`）。

## 0. 问题总览

| 编号 | 严重度 | 一句话描述 | 主要文件 | 预估工作量 |
|------|--------|-----------|----------|-----------|
| P0-1 | 高 | `_trim_text` 默认配置下完全不截断，`max_chars` 失效 | task_executer.py / plan_execute.py | 0.5h |
| P0-2 | 高 | OpenCode 残留代码调用不存在的方法，触发即 `AttributeError` | task_executer.py | 0.5h |
| P0-3 | 高 | 两个 mixin 定义同名方法且语义相反，行为依赖 MRO 顺序 | task_executor_acpx.py / task_executor_crewai.py | 1h |
| P0-4 | 中 | 并发状态读写加锁不一致；LLM trace 多线程互相覆盖 | plan_execute.py / llm_gateway.py | 2h |
| P0-5 | 中 | `asyncio.run()` 嵌套在同步方法中，async 宿主环境下必崩 | plan_execute.py / report_flow.py | 2h |
| P1-1 | 中 | 工具函数在 4+ 文件复制粘贴，且与 `app/utils` 现成实现重复 | 多文件 | 3h |
| P1-2 | 中 | `.env` 文件在热路径上被反复读盘解析 | plan_execute.py | 0.5h |
| P1-3 | 中 | ~2800 行死代码/不可达路径（CrewAI 执行链、skill stub、废弃参数） | 多文件 | 4h |
| P1-4 | 中 | 72 处 `except Exception` 静默吞错，排障盲区 | 多文件 | 3h |
| P1-5 | 中 | `TaskExecutor.__init__` 里做 LLM 网络调用，慢且不可测 | task_executer.py | 3h |
| P1-6 | 低 | 通用执行器里硬编码单一业务的图表逻辑（~160 行） | plan_execute.py | 2h |
| P2-1 | 中 | 一层失败导致全部后续节点 skip，浪费依赖无关分支 | plan_execute.py | 3h |
| P2-2 | 低 | LLMGateway 用 urllib，无连接复用、无流式 | llm_gateway.py | 4h |
| P2-3 | 低 | 调试快照在内存累积完整 prompt + 50k 原始响应 | task_executor_acpx.py | 2h |
| P2-4 | 低 | 拓扑排序 O(n²)、摘要缓存 FIFO 非 LRU 等小项 | plan_execute.py 等 | 1h |

---

## 1. P0 正确性修复

### P0-1 `_trim_text` 默认不截断，`max_chars` 形同虚设

**位置**：
- `app/services/interpreter/execution/task_executer.py:397-407`
- `app/services/interpreter/execution/plan_execute.py:683-694`

**现象**：所有运行入口都默认设置 `PLAN_EXECUTOR_SKIP_LLM_COMPRESSION=true`（`app/run_app.py:43`、`run_qwen_cli_benchmark.py:104`、`scripts/rerun_reports_parallel.py:189` 等）。在该配置下 `_trim_text` 对超长文本**原样返回**：

```python
# 当前实现（task_executer.py）
def _trim_text(self, text: str, *, max_chars: int) -> str:
    if not text:
        return ""
    if len(text) <= max_chars:
        return text
    if self._read_bool_env("PLAN_EXECUTOR_SKIP_LLM_COMPRESSION", default=True):
        return text          # <-- BUG：超长文本原样返回，max_chars 不生效
    summarized = self._summarize_text_to_limit(text, max_chars=max_chars)
    if summarized is not None:
        return summarized
    return text[:max_chars].rstrip() + "..."
```

**影响**：调用方约定的上限全部失效——`_execute_text_task` 的 README 提示限 8000 字符、上游节点 summary 限 320 字符、`_extract_readme_path_hints_llm` 输入限 100000 字符等都不生效。后果是 prompt 无上界膨胀：token 成本失控，极端情况触发上下文溢出报错。

**根因**：`PLAN_EXECUTOR_SKIP_LLM_COMPRESSION` 的语义被实现成了"跳过一切处理"，而它的本意应是"跳过 LLM 压缩这一步、退回廉价的硬截断"。

**修复方案**：跳过 LLM 压缩时回退到硬截断，复用已有的 `app/utils/text_utils.py:truncate_text`：

```python
# 修复后
def _trim_text(self, text: str, *, max_chars: int) -> str:
    if not text:
        return ""
    if len(text) <= max_chars:
        return text
    if not self._read_bool_env("PLAN_EXECUTOR_SKIP_LLM_COMPRESSION", default=True):
        summarized = self._summarize_text_to_limit(text, max_chars=max_chars)
        if summarized is not None:
            return summarized
    return truncate_text(text, max_chars)   # from app.utils.text_utils
```

两个文件的副本都要修（P1-1 完成收敛后自然只剩一处）。`plan_execute.py:689` 的同名方法同样处理。

**验证**：
```bash
python -c "
from app.services.interpreter.execution.plan_execute import PlanExecutorInterpreter
# 或对提取后的纯函数直接测：
from app.utils.text_utils import truncate_text
assert len(truncate_text('x' * 10000, 320)) <= 320
"
```
补一个单元测试：构造 10 万字符输入，断言 `PLAN_EXECUTOR_SKIP_LLM_COMPRESSION=true` 时输出 `<= max_chars`。

**风险**：低。行为变化是"截断了以前不截断的文本"，对 prompt 内容有影响但方向正确；建议修复后跑一次 `run_report_only` 冒烟确认报告质量无回退。

---

### P0-2 OpenCode 残留死代码，调用即 `AttributeError`

**位置**：`app/services/interpreter/execution/task_executer.py`
- `OpenCodeModelCandidate` dataclass（53-63 行）
- `_normalize_opencode_model_hint` / `_preferred_opencode_model_hint`（148-168 行）
- `_build_opencode_candidate_list`（170-258 行）
- `_resolve_opencode_provider_model_candidates`（260-272 行）
- `_chat_via_opencode_serve`（274-323 行）

**现象**：这些方法调用 `self._opencode_http`、`self._ensure_opencode_serve`、`self._opencode_timeout_sec`、`self._opencode_directory`——**全仓库不存在这些方法的定义**（已 grep 确认仅 `task_executer.py` 一个文件引用这些符号）。任何代码路径一旦走到 `_chat_via_opencode_serve` 就是 `AttributeError`。

**根因**：分支迁移到 ACPX 后端后（见 `agent_framework_flow.md` 第 5.4 节），OpenCode serve 的调用链被删了一半，孤儿方法残留。

**修复方案**：删除上述约 270 行（dataclass + 5 个方法），同时删除文件顶部因此闲置的 import（`shutil`、`subprocess` 若无其他使用处）。

**验证**：
```bash
grep -rn "opencode" app/ --include="*.py" | grep -v skills   # 应无结果
python -c "from app.services.interpreter.execution.task_executer import TaskExecutor"  # import 无错
python -m pytest tests/
```

**风险**：极低。代码本来就不可用。

---

### P0-3 Mixin 同名方法冲突，行为依赖 MRO 顺序

**位置**：
- `_resolve_code_executor_backend`：`task_executor_acpx.py:67`（默认返回 `"acpx"`）vs `task_executor_crewai.py:53`（backend 非 `crewai_code` 直接 raise）
- `_extract_required_figure_paths`：`task_executor_acpx.py:244` vs `task_executor_crewai.py:532`

**现象**：`TaskExecutor(TaskExecutorReportMixin, TaskExecutorACPXMixin, TaskExecutorCrewAICodingMixin)`（`task_executer.py:66`）依靠继承声明顺序让 ACPX 版本生效。两份实现语义相反：如果有人调整基类顺序（或在 CrewAI mixin 之前再插一个 mixin），系统要么切换执行后端、要么初始化直接抛 `ValueError("Only CODE_EXECUTOR_BACKEND=crewai_code is supported")`——且没有任何测试保护。

**根因**：两个后端 mixin 是不同时期的平行实现，从未合并各自的"入口协议"。

**修复方案**：
1. 删除 `task_executor_crewai.py` 中的 `_resolve_code_executor_backend`（53-62 行）与 `_extract_required_figure_paths`（532-550 行），只保留 ACPX mixin 中的版本作为唯一定义。
2. 增加一个 MRO 锁定测试，防止未来重构无声改变行为：

```python
def test_task_executor_backend_resolution_mro():
    from app.services.interpreter.execution.task_executer import TaskExecutor
    from app.services.interpreter.execution.task_executor_acpx import TaskExecutorACPXMixin
    resolver = TaskExecutor._resolve_code_executor_backend
    assert resolver is TaskExecutorACPXMixin._resolve_code_executor_backend
```

**验证**：上述测试通过；`grep -n "_resolve_code_executor_backend" app/` 确认只剩一处定义。

**风险**：低。需确认 CrewAI mixin 内部没有依赖自己那份实现的语义（当前 `_execute_code_task_crewai_code` 不可达，见 P1-3，删除后更无引用）。

---

### P0-4 并发状态竞态

**位置**：
- `app/services/interpreter/execution/plan_execute.py:2169-2197`（`_run_layer_nodes` 在 `asyncio.to_thread` 工作线程中执行节点）
- `plan_execute.py:353-369`（仅 `_mark_node_execution_failure` 使用 `_execution_state_lock`）
- `app/services/llm/llm_gateway.py:204`（`_last_call_trace` 实例属性）、`llm_gateway.py:293-297`（`get_default_gateway` 无锁单例）

**现象**：
1. `_node_status` / `_node_records` 被多个工作线程读写，但只有失败标记路径加锁；`_run_one` 里的 `self._node_status.get(node_id) != PENDING` 检查（2175 行）和 `PlanNodeExecutionService.execute_node` 内的状态写入都是裸访问。当前 ACPX 默认并发=1 所以未暴露，一旦调大 `PLAN_EXECUTOR_ACPX_CONCURRENCY` 即有丢状态风险。
2. `LLMGateway._last_call_trace` 每次请求覆写实例属性；`batch_invoke` 用线程池并发调用同一个 gateway 实例，trace 互相覆盖，`last_call_trace()` 返回的可能是别的请求的数据——调试时会被误导。
3. `get_default_gateway` 的懒初始化无锁，多线程首次并发调用可能创建两个实例（副作用小，但顺手修掉）。

**修复方案**：
1. 在 `PlanExecutorInterpreter` 上提供两个加锁 helper，所有状态访问统一走它们：

```python
def _get_node_status(self, node_id: int) -> NodeExecutionStatus:
    with self._execution_state_lock:
        return self._node_status.get(int(node_id), NodeExecutionStatus.PENDING)

def _set_node_state(self, node_id: int, *, status=None, record=None) -> None:
    with self._execution_state_lock:
        if status is not None:
            self._node_status[int(node_id)] = status
        if record is not None:
            self._node_records[int(node_id)] = record
```

   替换 `_run_layer_nodes`、`execute_analysis_layers`、`_seed_node_records_from_artifacts`、`PlanNodeExecutionService` 中的裸访问（可用 `grep -n "_node_status\[" app/` 和 `grep -n "_node_records\[" app/` 找全）。
2. `LLMGateway._last_call_trace` 改为 `threading.local()` 存储：

```python
self._trace_local = threading.local()
# _request_once 中：self._trace_local.value = bind_trace({...})
def last_call_trace(self) -> Dict[str, Any]:
    return dict(getattr(self._trace_local, "value", {}))
```
3. `get_default_gateway` 加模块级 `threading.Lock` 双重检查。

**验证**：新增并发单测——用 mock 的 `_execute_single_node` 把 `PLAN_EXECUTOR_ACPX_CONCURRENCY` 设为 8 跑一层 32 个节点，断言最终状态计数一致；`batch_invoke` 并发 10 个 prompt 后逐线程断言 trace 归属。

**风险**：低-中。锁粒度小（只包 dict 读写），不会引入死锁；注意 `_execution_state_lock` 已是 `RLock`，helper 内再嵌套调用安全。

---

### P0-5 `asyncio.run()` 嵌套在同步方法中

**位置**：
- `plan_execute.py:2275`（`execute_analysis_layers` 每层调一次 `asyncio.run(self._run_layer_nodes(...))`）
- `app/services/crewai_flow/report_flow.py:647`、`report_flow.py:905`

**现象**：`asyncio.run()` 在已有运行中事件循环的上下文（FastAPI/uvicorn、新版 Streamlit、Jupyter）里直接抛 `RuntimeError: asyncio.run() cannot be called from a running event loop`。此外每层新建/销毁一次事件循环也是纯开销。

**根因**：底层执行全是同步代码（`asyncio.to_thread` 包装），用 asyncio 只是为了拿 `Semaphore` 限流——这是用异步原语解决线程问题。

**修复方案**（推荐，去 asyncio 化）：`_run_layer_nodes` 改为 `ThreadPoolExecutor`：

```python
from concurrent.futures import ThreadPoolExecutor, as_completed

def _run_layer_nodes(self, node_ids: List[int]) -> Dict[int, bool]:
    max_workers = self._analysis_layer_concurrency()
    results: Dict[int, bool] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(self._run_one_node_safe, int(nid)): int(nid) for nid in node_ids}
        for future in as_completed(futures):
            node_id, progressed = future.result()
            results[node_id] = progressed
    return results
```

`_run_one_safe` 复用现有 `_run_one` 的 try/except 逻辑（含 `_mark_node_execution_failure` 兜底）。`report_flow.py` 的两处同理：章节流水线各 stage 已经是 `asyncio.to_thread(同步函数)`，等价改为线程池提交即可；若改动面太大，至少提供统一入口封装：

```python
def _run_coro_blocking(coro, *, operation: str):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    raise RuntimeError(f"{operation} cannot run inside an active event loop.")
```

（`llm_gateway.py:170-175` 的 `_run_coro_sync` 已是这个模式，可直接抽到 `app/utils` 共用。）

**验证**：在 `asyncio.run(main())` 包裹下调用 `execute_analysis_layers`（mock 掉节点执行），改造前抛 RuntimeError、改造后正常完成；并发行为用 P0-4 的并发测试一并覆盖。

**风险**：中。`report_flow.py` 的改动面较大，建议先改 `plan_execute.py`（收益最直接），report flow 可先用统一入口做防御、二期再去 asyncio 化。

---

## 2. P1 可维护性 / 可调试性

### P1-1 工具函数收敛到 `app/utils`

**现象**：以下函数在多个文件间复制粘贴，且 `app/utils` 下**已有**功能等价的标准实现闲置：

| 私有副本 | 出现位置 | 应收敛到 |
|----------|---------|----------|
| `_read_bool_env` | task_executer.py:517、plan_execute.py:371 等 | `app/utils/env_utils.py:read_bool_env`（已存在） |
| `_parse_positive_int_env` / `_read_int_env` | task_executer.py:506、plan_execute.py:254 | `env_utils.read_positive_int_env` / `read_int_env`（已存在） |
| `_truncate_text` / `_hard_truncate_text` | plan_execute.py:613、task_executer.py:409 | `app/utils/text_utils.py:truncate_text`（已存在） |
| `_uniq_str_list` | task_executer.py:576 等 | `text_utils.uniq_str_list`（已存在） |
| `_summarize_text_to_limit` + `_text_summary_cache`（含 256 条 FIFO 驱逐） | task_executer.py:351-395、plan_execute.py:629-681 **两份逐行相同** | 抽成新类 `app/utils/llm_text_compressor.py`（构造时注入 `llm_service`），或挂到 `app/services/foundation/cache.py` |
| `_extract_json_object` | 已委托 report_json_contract | 与 `text_utils.extract_json_object` 二选一，统一入口 |

**修复方案**：
1. 私有方法改为对 utils 的薄委托（保留方法签名，内部一行调用），一个 PR 内完成替换 + 删除私有实现体。
2. `_summarize_text_to_limit` 收敛后，P0-1 的修复自动只需维护一处。
3. 注意语义差异点：`env_utils.read_bool_env` 的真值集合含 `"y"`，各私有副本有的不含——统一后以 utils 版本为准（放宽方向，无风险）。

**验证**：`grep -rn "def _read_bool_env\|def _truncate_text\|def _summarize_text_to_limit" app/` 结果为零；`pytest tests/` 全绿。

### P1-2 `.env` 文件在热路径被反复解析

**位置**：`plan_execute.py:240-252` `_read_env_raw`

**现象**：环境变量未设置时，每次调用都执行 `find_dotenv(usecwd=True)` + `dotenv_values(...)` ——即每次读盘并完整解析 `.env` 文件。而它被 `_read_bool_env → _trim_text` 这种每节点每字段都触发的热路径调用（`PLAN_EXECUTOR_SKIP_LLM_COMPRESSION` 恰恰常常未设置在 os.environ 中）。

**修复方案**：`app/run_app.py` 与 `AppFlow.bootstrap_inputs` 已有 `.env` 加载点（`load_dotenv`），启动时加载一次进 `os.environ` 即可。`_read_env_raw` 删除 dotenv 分支，退化为 `os.getenv(name)`——之后直接用 `env_utils.read_env_raw` 替代（与 P1-1 合并处理）。若担心某些脚本入口没走 `run_app`，在 `app/config/runtime.py` 的模块初始化处做一次幂等 `load_dotenv()`。

**验证**：对 `_read_bool_env` 调用 10 万次计时，改造前后耗时对比（预期从秒级降到毫秒级）；功能上 `pytest tests/` 全绿。

### P1-3 死代码清理（约 2800 行）

**清单与处理建议**：

| 项 | 位置 | 状态 | 处理 |
|----|------|------|------|
| CrewAI 执行路径：`_execute_code_task_crewai_code`、`_execute_visualization_task_crewai_code`、`_kickoff_crewai_code_execution`、`_kickoff_visualization_crewai_execution` 及其专属 prompt builder | task_executor_crewai.py:899-2584 | 不可达——路由 `task_execution_services.py:405-408` 在 backend != acpx 时直接 raise | 删除执行路径；**保留**被 ACPX 复用的工具方法（见下方保留清单） |
| `_select_skill_injection` stub（恒返回空）及下游 skill_injection 拼接 | task_executer.py:333-349；task_executor_acpx.py:2378-2389 等调用点 | 永远注入空字符串 | 若短期内不恢复 per-task 技能注入：删 stub 与调用点；若要恢复：在文档中标注 TODO 并保留接口，但让 stub 打一条 debug 日志表明未启用 |
| `__init__` 废弃参数 `docker_image` / `docker_timeout` / `interpreter_type` / `venv_path`（接受后 `del`） | task_executer.py:72-83, 140 | 纯兼容占位 | 保留参数签名（外部调用方仍在传，如 plan_execute.py:157-167），但在 docstring 标注 deprecated；删掉 `del` 行改为 `_ = (docker_image, ...)` 或直接忽略。二期收紧签名 |
| `_analyze_task_type` LLM 分类 | task_executer.py:452-496 | 主链路始终传 `force_task_type_override`，仅便捷函数 `execute_task` 可能触发 | 改为纯规则判断（metadata 里已有 task_type），删除 LLM 调用；顺带删除函数内部的 `import json`（模块顶部已 import） |
| TreeSimplifier DAG 构建 | plan_execute.py:110-151 | 注释自述"保留给兼容和调试" | DAG 仅在无 dependencies 时提供回退排序。保留，但把构建移入 fallback 分支内（有 dependencies 时不再白算一遍） |

**CrewAI mixin 保留清单**（被 ACPX 路径实际调用，删除时勿动）：`_sync_crewai_artifacts_to_output`、`_resolve_crewai_artifact_source`、`_crewai_results_path`/`_crewai_scripts_path`/`_crewai_workspace_path` 系列、`_crewai_code_max_attempts`、`_crewai_code_timeout_sec`、`_build_crewai_code_retry_policy`、`_resolve_crewai_code_retry_action`、`_categorize_crewai_code_error`、`_resolve_analysis_contract`、`_sanitize_crewai_prompt_text`、`_extract_crewai_output_text`。删除前用 `grep -n "<method>" app/services/interpreter/execution/task_executor_acpx.py app/services/interpreter/report/` 逐个确认引用。长期方向：把保留方法改名去掉 `crewai` 前缀并挪入 core mixin。

**验证**：删除后 `python -c "from app.run_app import run_app"` 无 import 错误；`pytest tests/`；`vulture app/ --min-confidence 90`（可选）复查剩余死代码。

**风险**：中。删除量大，建议独立 PR、逐文件提交，方便回滚。

### P1-4 静默吞错治理

**现象**：72 处 `except Exception:` 后直接 `pass/continue/return`（分布见下），排障时完全无迹可循。重灾区：

- `task_executor_core.py`（8 处）、`task_executor_acpx.py`（7 处）、`task_executor_crewai.py`（7 处）
- `plan_execute.py:322-326`（`_seed_node_records_from_artifacts` 读 artifact JSON 失败静默跳过——报告续跑时上游节点"消失"却无任何日志）
- `report_*` 系列（约 20 处）

**修复方案**：按三类处理原则逐处补日志，不改变控制流：

1. **预期内的可选路径**（如探测文件是否存在、可选依赖 import）→ `logger.debug("...: %s", exc)`。
2. **影响输出质量的降级**（artifact 解析失败、JSON 坏档、图表生成失败）→ `logger.warning`，并在相邻的 record/trace 结构里计数（如 `record.metrics["seed_skipped"] += 1`）。
3. **不该发生的**（状态机内部错误）→ `logger.exception` 并考虑上抛。

配套：在 `app/services/foundation/logging_config.py` 确认 debug 级别可通过环境变量开启，写进本文档的调试指南。

**验证**：`grep -Pzo "except Exception:\s*\n\s*(pass|continue|return)" app/ -r | wc` 归零（允许保留极少数注明理由的 `# noqa: silent-ok` 例外）。

### P1-5 构造函数网络调用惰性化

**位置**：`task_executer.py:118-122`

**现象**：`TaskExecutor.__init__` 同步执行三个 LLM/IO 重操作：`_extract_readme_path_hints_llm(metadata_description)`（一次 LLM 调用）、`_bootstrap_readme_glossary_card()`、`_bootstrap_local_index_cards()`。后果：
- 构造即打网络请求，网络抖动 → 初始化失败；
- `PlanExecutorInterpreter.__init__`（plan_execute.py:157）连带变慢；
- 单测无法廉价实例化 `TaskExecutor`。

**修复方案**：三个操作改为惰性属性/显式准备：

```python
@property
def readme_path_hints(self) -> str:
    if self._readme_path_hints is None:
        self._readme_path_hints = (
            self._extract_readme_path_hints_llm(self.metadata_description)
            if self.metadata_description else ""
        )
    return self._readme_path_hints
```

glossary/index bootstrap 移到 `prepare()` 方法，由 `PlanExecutorInterpreter.execute_analysis_layers` 开头调用一次（幂等，内部置 `_prepared` 标志）。`ExecutionContextBuilder`（task_execution_services.py:49）不受影响——它本身无网络调用。

**验证**：mock 掉 `llm_service` 后 `TaskExecutor(data_dir=...)` 构造零网络请求（可用一个会 raise 的 fake gateway 断言）；完整流程冒烟跑通。

**风险**：中。注意 `readme_path_hints` 在 `InfoGatheringService._semantic_query`（task_execution_services.py:178）被访问，惰性触发点从构造期移到首次执行期，首个节点会略慢——可接受。

### P1-6 领域特化图表逻辑迁出

**位置**：`plan_execute.py:437-599`

**现象**：`_looks_like_coverage_bias_payload` + `_create_coverage_bias_summary_figure` 约 160 行，专门识别 `hit_coverage + disease_bias_metrics` 这一种（Reactome 实验的）payload 并画写死配色（`#5C8D89` 等）的 matplotlib 图。业务特化逻辑长在通用执行器里。

**修复方案**：抽到独立模块 `app/services/interpreter/execution/derived_figures.py`，定义注册表：

```python
DERIVED_FIGURE_BUILDERS: list[tuple[Callable[[dict], bool], Callable[..., bool]]] = [
    (looks_like_coverage_bias_payload, create_coverage_bias_summary_figure),
]
```

`_derive_structured_visualizations`（plan_execute.py:561）遍历注册表而非硬编码单一判断。后续新增派生图只需注册，不动执行器。

**验证**：现有 coverage-bias JSON 样例（如有）跑通派生逻辑；`pytest`。

---

## 3. P2 性能 / 成本优化

### P2-1 失败传播按依赖图收窄

**位置**：`plan_execute.py:2276-2284`

**现象**：一层内任一节点失败 → 后续**所有层全部 skip**、report 也不跑。而依赖图（`node.dependencies`）在 `__init__` 中已构建（plan_execute.py:114-148 的 Kahn 拓扑排序），完全可以只跳过失败节点的传递闭包下游。对单次运行成本 $4-6 的流水线，这决定一次局部失败浪费多少已付出的算力。

**修复方案**：
1. `__init__` 时保留邻接表 `self._dependents: Dict[int, List[int]]`（Kahn 排序已建过 `adj`，存下来即可）。
2. 层失败后，BFS 收集失败节点的所有下游标记 SKIPPED，其余 pending 节点继续执行。
3. report 节点策略：若其依赖中存在 FAILED/SKIPPED，仍执行但在 `report_binding.upstream_node_summaries` 中如实标注（该结构已有 status 字段，见 plan_execute.py:2111-2119），让报告声明证据缺口；或由 `REPORT_REQUIRE_ALL_UPSTREAM` 环境变量控制严格模式。

**验证**：单测——构造 A→C、B→D 两条独立链，A 失败后断言 B、D 正常完成、C 被 skip。

**风险**：中。改变了失败语义，需要与使用方（benchmark 脚本）确认预期；建议默认保持向后兼容开关 `PLAN_EXECUTOR_PARTIAL_FAILURE_MODE=subtree|layer`（默认 `subtree`）。

### P2-2 LLMGateway 迁移 httpx

**位置**：`llm_gateway.py:191-212`

**现象**：`urllib.request` 每请求新建 TCP+TLS 连接，无连接池、无流式；`ainvoke` 是线程池包同步的伪异步。

**修复方案**（独立 PR，涉及新依赖）：
- 用 `httpx.Client`（模块级或实例级复用）替换 `request.urlopen`，保留现有 retry/backoff 逻辑（`_should_retry_http_status`、`_compute_retry_delay` 不变）；
- `ainvoke` 换 `httpx.AsyncClient`，删掉 executor 包装；
- `ping()` 现在是一次真实计费调用，改为对 `endpoint_url` 发 HEAD/OPTIONS 或明确文档化其成本。

**验证**：现有 LLM 相关 mock 测试 + 一次真实 provider 冒烟；对比 100 次连续调用总耗时（预期 TLS 握手节省可观）。

### P2-3 调试快照落盘

**位置**：`task_executor_acpx.py:2542-2564`（`attempt_debug.append({...prompt、raw_response、50k 字符 acpx_raw_response...})`）

**现象**：每次重试把完整 prompt + 原始响应留在内存列表，多节点大计划长时间运行内存占用可观，且进程崩溃时快照全部丢失（恰恰是最需要它们的时候）。

**修复方案**：每个 attempt 结束即写 `output_dir/node_<id>/debug/attempt_<n>.json`，`attempt_debug` 内存中只保留 `{"attempt": n, "path": ..., "category": ..., "error_head": ...}` 摘要。下游消费方（写 node_output.json 的逻辑）改读路径。附带收益：调试时可以直接翻文件而不用等运行结束。

**验证**：跑一个 2 次重试的节点，确认 debug 目录出现 attempt 文件、内存结构只含摘要。

### P2-4 小项集合

| 项 | 位置 | 修复 |
|----|------|------|
| Kahn 拓扑排序 `queue.pop(0)` O(n²) | plan_execute.py:133 | `collections.deque` + `popleft()` |
| `_text_summary_cache` FIFO 驱逐（`pop(next(iter(...)))`） | task_executer.py:392-394、plan_execute.py:678-680 | P1-1 收敛后统一用 `OrderedDict.move_to_end` 实现 LRU |
| `_analysis_layer_concurrency` 调用带副作用的私有方法 | plan_execute.py:2156（`task_executor._resolve_code_executor_backend()` 会重置 `acpx_agent_name`） | 读已缓存的 `task_executor.code_executor_backend` 属性即可 |
| `extract_content` 首个 try 块 `except Exception: pass` 掩盖格式 bug | llm_gateway.py:139-140 | 收窄为 `except (AttributeError, IndexError)` 并 debug 日志 |

---

## 4. 测试补充计划

现状：`tests/` 仅 3 个文件、18 个用例，且都针对外围脚本（judge 比较、并行 rerun、research guardrails）。计划分解、层执行、重试策略、LLM 网关等核心零覆盖——这是后续一切重构的最大风险源。

优先补齐**纯逻辑、零网络依赖**的单元测试（新建 `tests/unit/`）：

| 测试对象 | 位置 | 关键用例 |
|----------|------|---------|
| `_build_analysis_layers` / `_detect_report_node_id` | plan_execute.py:277-297 | 混合 layer_index、report 节点排除、position 排序 |
| 依赖拓扑排序 | plan_execute.py:114-151 | 正常 DAG、成环回退、无依赖回退 |
| `_classify_execution_error_text` / retry policy | task_executor_core.py:1179-1301 | 每类错误 → 预期 category & action |
| 超时阶梯 `_build_timeout_ladder` / `_next_timeout_from_ladder` | task_executor_core.py:239-261 | 上限钳制、递增序列 |
| `LLMGateway.extract_content` | llm_gateway.py:126-155 | dict/对象/多段 content/空响应/异常格式 |
| `_trim_text` 截断语义（P0-1 修复后） | 收敛后的 utils | 跳过压缩时仍 `<= max_chars` |
| MRO 锁定断言（P0-3） | task_executer.py | resolver 来自 ACPX mixin |
| `env_utils` / `text_utils` | app/utils | 真值集合、截断边界（`max_chars <= 3`） |

这些测试不需要 mock LLM 即可运行，为第 6 节的分批实施提供回归网。

---

## 5. 实施顺序

按"先低风险高收益、后大改动"分四批，每批一个 PR：

1. **第一批（约半天）**：P0-1 + P0-2。改动极小，直接消除 prompt 膨胀与必崩死代码。
2. **第二批**：P1-1 + P1-2 + P2-4。工具收敛与 env 读取；顺带让 P0-1 只剩一处实现。同批落地第 4 节的 utils/纯逻辑单测。
3. **第三批**：P0-3 + P1-3。死代码与 MRO 冲突（删除量大，独立 PR 便于回滚），配 MRO 锁定测试。
4. **第四批**：P0-4 + P0-5 + P1-5。并发、事件循环与构造惰性化，依赖第二批建立的测试网。
5. **按需排期**：P1-4（可穿插在任意批次逐文件做）、P1-6、P2-1、P2-2、P2-3。

**后续改进路线图**（本文档不展开，仅标记方向）：TaskExecutor 拆分——当前 4 个 mixin 约 9800 行 + services 持 `owner: Any` 反向引用调用私有方法。目标形态是组合式：PromptBuilder / ArtifactValidator / RetryPolicy / FigureCritic 独立对象，services 依赖显式接口。**前置条件**：第 4 节测试全部落地，且第三批死代码清理完成（拆 9800 行和拆 7000 行是两种工作量）。

## 6. 整体验证

每批 PR 的统一验收：

```bash
# 1. 单元与回归测试
python -m pytest tests/ -q

# 2. import 完整性
python -c "from app.run_app import AppConfig, run_app, run_report_only"

# 3. 死代码符号清零（第三批后）
grep -rn "opencode" app/ --include="*.py" | grep -v skills

# 4. 冒烟：基于已有 plan 产物只重跑报告（不重建计划、成本最低）
python -c "
from app.run_app import AppConfig, run_report_only
cfg = AppConfig(data_dir='<已有数据目录>', output_dir='<已有输出目录>', llm_provider='qwen', interpreter_type='acpx')
run_report_only(cfg, plan_id=<已有plan>, force_rerun=True)
"
```

冒烟通过标准：报告生成成功、`node_outputs_index.json` 与改造前节点数一致、日志无新增 ERROR。

---

## 8. 执行记录（2026-07-15，分支 `fix/code-quality-p0-p1`）

第 1-4 批已全部执行完毕，共 11 个 commit。按需项（P1-4、P1-6、P2-1、P2-2、P2-3）与 TaskExecutor 大拆分仍待后续排期。

| 条目 | Commit | 状态 | 备注 / 与文档的偏差 |
|------|--------|------|---------------------|
| P0-1 | `a4d7d8b` + `aa3d857` | ✅ | **偏差**：既有守卫测试 `test_*_skip_llm_compression_defaults_to_full_text_passthrough` 显式断言"全文透传"（当初有意行为）。已更新为"不调 LLM + 强制截断"。若后续报告质量因证据截断回退，应调整调用点的 max_chars，而不是恢复透传。 |
| P0-2 | `b2f79c5` | ✅ | 删除约 190 行。`task_executor_acpx.py` 中的 "opencode" 为 ACPX agent 别名（在用），保留。 |
| P0-3 | `0d056e1` | ✅ | 新增 MRO 锁定测试 `tests/unit/test_task_executor_mro.py`。 |
| P0-4 | `f806d79` | ✅ | `plan_node_execution_service.py` 的写入原本已在锁内（文档预判偏保守），仅补 1 处裸读；plan_execute.py 全部读写收敛到 6 个带锁 helper；LLMGateway trace 改 `threading.local`；单例双检锁。 |
| P0-5 | `a56f643` | ✅ | `_run_layer_nodes` 改 `ThreadPoolExecutor`；`report_flow.py` 两处按计划仅做 `run_coro_blocking` 防御（完整去 asyncio 化留待后续）；新增 `app/utils/async_utils.py`。 |
| P1-1 | `b8f2dcb` | ✅ | 新增 `app/utils/llm_text_compressor.py`（LRU）。**偏差**：`report_latex_export._read_bool_env` 为三态语义，不收敛。行为变化：`read_bool_env` 真值集含 `"y"`；`uniq_str_list` 大小写不敏感去重。 |
| P1-2 | `c067f82` | ✅ | `config/runtime.py` 本已有幂等 `load_dotenv`，无需新增加载点；仅删热路径 dotenv 分支。 |
| P1-3 | `a900bb3` | ✅ | `task_executor_crewai.py` 2584→约 950 行。**偏差 1**：`_select_skill_injection` stub 保留（`skill_selection` 已进入 node_output.json 契约），仅补文档与 debug 日志。**偏差 2**：TreeSimplifier DAG 构建未移入 fallback 分支——`self.dag` 在主路径（`_collect_dependency_context` 一带）仍被使用。`_analyze_task_type` 改纯规则。 |
| P1-5 | `2068255` | ✅ | `readme_path_hints` 惰性 property；`prepare()` 由 `NodeExecutionService.execute()` 统一触发（比文档方案的两个调用点更收口）。 |
| P2-4 | `72001b3` | ✅ | deque 拓扑（顺带抽出可测的 `_dependency_topo_order`）、并发数读缓存属性、`extract_content` 收窄异常、LRU（并入 P1-1 的压缩器）。 |
| 测试 | `72001b3` 等 | ✅ | `tests/unit/` 新增 7 个文件共 48 个用例；全套 66 通过。 |

### 基线与回归说明

- 基线（修复前）：16 通过、2 失败。修复后：66 通过、同样 2 失败。
- 两个失败均为 `tests/test_rerun_reports_parallel.py` 中 Windows 环境问题（`TemporaryDirectory` 清理 `.db` 文件时 `NotADirectoryError`），与本次修复无关，属既有问题（可作为后续 P1-4 顺带修复项：teardown 改 `ignore_cleanup_errors=True`）。

---

## 9. 执行记录：第 5-9 批（2026-07-16，分支 `fix/code-quality-p0-p1`）

行为保持型重构，11 个 commit。硬约束是「每个 commit 行为等价」——不改控制流、默认值、输出格式；唯一例外是 P1-4 新增日志与修复 2 个 Windows-only 测试环境失败。

| 条目 | Commit | 状态 | 备注 / 偏差 |
|------|--------|------|-------------|
| P1-4 吞错治理 | `5eedfb6` | ✅ | 70 处补日志（debug/warning 三级），控制流与返回值全部不变；19 处「异常已在返回值中体现」的保留原样；6 个模块补 module logger。顺带修好 2 个 Windows 临时目录清理失败 → 全套首次 0 失败。 |
| C12 残余重复 | `acfd0c8` | ✅ | `parse_positive_int` 提入 text_utils；`read_tristate_bool_env` 提入 env_utils。**偏差**：3 份 `extract_json_object` **不合并**——策略确实不同（去围栏+最外层 / 首个平衡对象 / 字符串感知扫描），各有活跃调用方，改为互相交叉引用文档说明。 |
| P1-6 图表迁出 | `c599d64` | ✅ | Reactome 专用图迁至 `derived_figures.py` + 注册表；绘图代码逐字节搬移，输出不变。 |
| C14 Protocol | `cc2c4cf` | ✅ | 7 处 `owner: Any`（比计划预估的 5 处多）→ 9 个 Protocol。**关键点**：`__protocol_attrs__` 在 `from __future__ import annotations` 下为空，一致性测试会「假绿」；改用 `__annotations__ + vars()` 并用负向控制验证。 |
| C15 env 收口 | `5743527` | ✅ | 44 个 flag 收入 `app/config/env_flags.py`（含默认值文档）。**语义保持**：按调用读取而非启动缓存（测试与流水线会中途改 env）。环境变量名全部不动（含 `CREWAI_*`——改名会静默丢用户配置）。3 处 `os.getenv` 有意保留（参数化读取器、subprocess env 拷贝、2 处 trace 标签——走归一化访问器会改变 trace 大小写）。 |
| C16 crewai 改名 | `27eeb0d` | ✅ | 85 处改名；928 行的 mixin 按职责拆为 `executor_workspace.py` + `crewai_adapter.py` + core 并删除；`TaskExecutorCoreMixin` 改为直接进入 TaskExecutor 基类（原 mixin 是它进 MRO 的桥）。 |
| C17 文件改名 | `dd5afc3` | ✅ | `task_executer` → `task_executor`（execution + prompts）；旧路径留 deprecated shim 并有测试锁定同一对象。 |
| C18 core 纯函数 | `16a8c50` | ✅ | 26 个 helper → 4 个模块。**抓到 3 个机械搬移引入的缺陷**（残留类限定引用、丢 json/Set、丢 re），全套测试当时仍是绿的——靠逐函数实际调用发现。 |
| C19/C20 report+acpx | `2ed2254` | ⚠️ | 38 个 helper → 3 个模块。**该 commit 的归因是错的**：被拒的 5 个函数并非「含多行字符串不可 dedent」，真因见下。顺带消除 `_prettify_figure_label` 在两个 report mixin 中的重复定义（实现逐字节相同，MRO 谁赢都不改行为）。 |
| C21 retry 家族 | `21f844e` | ✅ | **设计偏差**：计划要抽 `RetryEngine` 类，但代码显示这 11 个方法**零实例状态**（`self.` 全是兄弟调用）——包成类等于造空壳，改为并入 `error_classification.py`。又抓到 2 个搬移缺陷（丢 `os` import、`_hard_truncate_text` 未定义），同样是测试全绿下的潜伏 NameError，已补测试。 |
| C22/C23 | `78aaef1` | ⚠️ | `ArtifactValidator(output_dir)` 抽出（真有状态，合理）。**AcpxPromptBuilder 有意不抽**：`_build_code_execution_prompt` 依赖 13 个兄弟方法（整个 workspace 路径表面 + plot brief + metadata），注入它们等于把 executor 整个传进去，重造 C14 刚消灭的 `owner: Any`。 |

### 工具链真因（值得记录）

多次「无法 dedent」并非多行字符串，而是提取脚本用 `read_bytes().decode()` 保留 CRLF 后 `split("\n")`，每行尾留下裸 `\r`；`textwrap.dedent` 的空行正则是 `^[ \t]+$`，不匹配 `\r`，于是把这些行当成零缩进 → 公共前缀为空 → 拒绝 dedent。后果是函数保持缩进、**被静默嵌套进前一个函数**（语法合法、模块级查不到）。修复后 C19/C20 被拒的 5 个函数可正常提取，留作后续。

### 完成判据核对（**未全部达成**）

| 判据 | 目标 | 实际 | 结论 |
|------|------|------|------|
| `task_executor_crewai.py` 删除 | 是 | 已删除 | ✅ |
| `TaskExecutor` 类本体 | <300 行 | 336 行 | ⚠️ 接近 |
| `task_executor_core.py` | <800 行 | 3015 行（原 3261） | ❌ |
| 无文件 >2500 行 | 是 | core 3015、acpx 2752 | ❌ |

core 现存 60 个方法 2825 行：41 个（1591 行）无实例状态但调用兄弟方法，**可按 C21 的模式继续外移**；19 个（1234 行）真有状态。剩余工作是清晰的增量，不是死路。

### 后续工作（按价值排序）

1. 用修好的工具重跑 C19/C20 被拒的 5 个函数（注意：脚本会覆盖而非追加目标模块，需先改成追加）。
2. 按 C21 模式继续外移 core 里那 41 个 state-free 方法（visual repair bundle/context、prompt guardrail、analysis contract 等），预计可让 core 降到 ~1400 行。
3. 行为变更类（本次明确不做）：P2-1 失败传播按依赖子树收窄、P2-2 httpx 迁移、P2-3 调试快照落盘。

### 验证

- 测试：基线 16 通过/2 失败 → 现在 **131 通过 / 0 失败**（新增 ~113 个用例）。
- 每个 commit 前跑全量测试；搬移类 commit 额外做 symtable 未定义名扫描 + 逐函数实际调用（三次靠它抓到测试覆盖不到的 NameError）。
- import 冒烟：`run_app` / `run_report_only` / `ReportFlow` 全部通过。
- 未做端到端 `run_report_only` 冒烟（需真实数据目录、plan DB 与 LLM key）。
