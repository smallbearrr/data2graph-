"""
计划执行器模块

该模块负责执行整个计划树，从可执行的叶子节点开始，
按依赖关系逐层向上执行，最终完成根任务并生成分析报告。
"""

import os
import json
import logging
import hashlib
import re
import csv
import copy
import asyncio
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Set

from pydantic import BaseModel, Field

from app.services.llm.llm_gateway import LLMGateway
from app.services.observability import new_attempt_id, new_trace_id, trace_context
from app.config.executor_config import get_executor_settings
from app.services.interpreter.execution.plan_node_execution_service import PlanNodeExecutionService
from app.repository.plan_repository import PlanRepository
from app.services.plans.plan_models import PlanNode, PlanTree
from app.services.plans.tree_simplifier import TreeSimplifier, DAG, DAGNode
from app.services.interpreter.execution.task_executer import TaskExecutor, TaskExecutionResult, TaskType
from app.services.interpreter.metadata.image_analyzer import ImageAnalyzer
from app.services.interpreter.shared.evidence_store import EvidenceStore
from app.services.interpreter.execution.plan_execute_models import NodeExecutionStatus, NodeExecutionRecord, PlanExecutionResult

logger = logging.getLogger(__name__)


class PlanExecutorInterpreter:
    """
    计划执行器（解释器版本）
    
    负责执行整个计划树：
    1. 分析计划树结构，确定执行顺序
    2. 从叶子节点或子节点全部完成的节点开始执行
    3. 使用 TaskExecutor 执行每个任务节点
    4. 收集执行结果和生成的文件
    5. 生成最终的分析报告
    
    使用示例:
        executor = PlanExecutorInterpreter(
            plan_id=1,
            data_file_paths=["/path/to/data1.csv", "/path/to/data2.csv"],
            output_dir="./results"
        )
        result = executor.execute()
    """

    def __init__(
        self,
        plan_id: int,
        data_file_paths: Optional[List[str]] = None,
        data_dir: Optional[str] = None,
        output_dir: str = "./results",
        llm_provider: str = "qwen",
        docker_image: str = "agent-plotter",
        docker_timeout: int = 120,
        interpreter_type: str = "acpx",
        venv_path: Optional[str] = None,
        repo: Optional[PlanRepository] = None,
        readme_filenames: Optional[List[str]] = None
    ):
        """
        初始化计划执行器

        Args:
            plan_id: 计划ID
            data_file_paths: 数据文件路径列表（支持多个文件）
                           如果指定了 data_dir，则此参数可选
            data_dir: 数据目录路径，系统会自动发现该目录下的所有数据文件
                     优先使用此参数，如果不指定则使用 data_file_paths
            output_dir: 输出目录（存放生成的文件和报告）
            llm_provider: LLM提供商
            docker_image: Docker镜像
            docker_timeout: 执行超时时间
            interpreter_type: 代码执行器类型（当前分支固定为 "acpx"）
            venv_path: Python虚拟环境路径（仅为兼容旧调用参数，当前不再使用）
            repo: PlanRepository实例（可选，默认创建新实例）
        """
        self.plan_id = plan_id
        self.trace_id = new_trace_id("plan")

        # 兼容单个文件路径的情况
        if data_file_paths and isinstance(data_file_paths, str):
            data_file_paths = [data_file_paths]

        self.data_file_paths = data_file_paths
        self.data_dir = data_dir
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 初始化仓库
        self.repo = repo or PlanRepository()

        # 加载计划树
        logger.info(f"加载计划树: plan_id={plan_id}")
        self.tree: PlanTree = self.repo.get_plan_tree(plan_id)
        logger.info(f"计划树加载完成: {self.tree.title}, 共 {len(self.tree.nodes)} 个节点")
        
        # 保留树到 DAG 的转换用于历史兼容和调试展示；主执行路径不再依赖它。
        simplifier = TreeSimplifier()
        self.dag: DAG = simplifier.tree_to_dag(self.tree)
        try:
            # Prefer dependency-based order if dependencies exist
            dep_edges = []
            for nid, node in self.tree.nodes.items():
                for dep_id in (node.dependencies or []):
                    dep_edges.append((dep_id, nid))

            if dep_edges:
                # Kahn topological sort over dependency edges (dep -> node)
                nodes = sorted(self.tree.nodes.keys())
                indeg = {n: 0 for n in nodes}
                adj = {n: [] for n in nodes}
                for dep_id, nid in dep_edges:
                    if dep_id in indeg and nid in indeg:
                        adj[dep_id].append(nid)
                        indeg[nid] += 1

                queue = [n for n in nodes if indeg[n] == 0]
                order = []
                while queue:
                    current = queue.pop(0)
                    order.append(current)
                    for nxt in adj[current]:
                        indeg[nxt] -= 1
                        if indeg[nxt] == 0:
                            queue.append(nxt)

                if len(order) == len(nodes):
                    self._topo_order = order
                    logger.info(f"Dependency order (deps->tasks): {self._topo_order}")
                else:
                    raise ValueError("cycle in dependency graph")
            else:
                # Fall back to reverse DAG order (leaves -> root)
                self._topo_order = self.dag.topological_sort(reverse=True)
                logger.info(f"DAG topological order (leaves->root): {self._topo_order}")
        except ValueError as e:
            logger.warning(f"Topological order failed: {e}, using node id order")
            self._topo_order = sorted(self.dag.nodes.keys())

        self._analysis_layers: Dict[int, List[int]] = self._build_analysis_layers()
        self._report_node_id: Optional[int] = self._detect_report_node_id()

        # Initialize TaskExecutor for executing individual tasks
        self.task_executor = TaskExecutor(
            data_file_paths=data_file_paths,
            data_dir=data_dir,
            llm_provider=llm_provider,
            docker_image=docker_image,
            docker_timeout=docker_timeout,
            output_dir=str(self.output_dir),
            interpreter_type=interpreter_type,
            venv_path=venv_path,
            readme_filenames=readme_filenames,
        )
        self._known_input_filenames: Set[str] = set()
        for fp in list(self.task_executor.data_file_paths or []):
            name = Path(str(fp)).name.strip().lower()
            if name:
                self._known_input_filenames.add(name)
        readme_name = Path(str(self.task_executor.readme_file_path)).name.strip().lower() if self.task_executor.readme_file_path else ""
        if readme_name:
            self._known_input_filenames.add(readme_name)

        # LLM service for report generation / long-context trimming
        executor_settings = get_executor_settings()
        exec_provider = (
            str(executor_settings.provider).strip()
            if executor_settings.provider
            else llm_provider
        )
        non_code_model = (
            str(executor_settings.non_code_model).strip()
            if executor_settings.non_code_model
            else None
        )
        client_kwargs: Dict[str, Any] = {"provider": exec_provider}
        if executor_settings.api_key:
            client_kwargs["api_key"] = executor_settings.api_key
        if executor_settings.api_url:
            client_kwargs["url"] = executor_settings.api_url
        if non_code_model:
            client_kwargs["model"] = non_code_model
        if executor_settings.timeout is not None:
            try:
                client_kwargs["timeout"] = max(1, int(float(executor_settings.timeout)))
            except (TypeError, ValueError):
                pass
        self.llm_gateway = LLMGateway(**client_kwargs)
        self.llm_service = self.llm_gateway
        logger.info(
            "PlanExecutor LLM config: provider=%s, non_code_model=%s",
            self.llm_gateway.provider,
            non_code_model or self.llm_gateway.model,
        )

        # Execution tracking
        self._node_status: Dict[int, NodeExecutionStatus] = {}
        self._node_records: Dict[int, NodeExecutionRecord] = {}
        self._all_generated_files: List[str] = []
        self._execution_state_lock = threading.RLock()
        self._artifact_scan_lock = threading.RLock()

        # Analysis report path
        self._analysis_report_path = self._init_analysis_report()
        self._node_outputs_index_path = self.output_dir / "node_outputs_index.json"
        self.evidence_store = EvidenceStore(output_dir=self.output_dir)
        self._trim_llm_trigger_chars = self._read_int_env(
            "TRIM_LLM_TRIGGER_CHARS", default=24000
        )
        self._trim_llm_max_input_chars = self._read_int_env(
            "TRIM_LLM_MAX_INPUT_CHARS", default=180000
        )
        self._text_summary_cache: Dict[str, str] = {}
        self.node_execution_service = PlanNodeExecutionService(self)

    @staticmethod
    def _calc_duration_seconds(started_at: Optional[str], completed_at: Optional[str]) -> Optional[float]:
        if not started_at or not completed_at:
            return None
        try:
            start_dt = datetime.fromisoformat(started_at)
            end_dt = datetime.fromisoformat(completed_at)
            return (end_dt - start_dt).total_seconds()
        except ValueError:
            return None

    @staticmethod
    def _read_env_raw(name: str) -> Optional[str]:
        raw = os.getenv(name)
        if raw is None:
            try:
                from dotenv import dotenv_values, find_dotenv  # type: ignore

                dotenv_path = find_dotenv(usecwd=True)
                if dotenv_path:
                    raw = dotenv_values(dotenv_path).get(name)
            except Exception:
                raw = None
        return raw

    @staticmethod
    def _read_int_env(name: str, default: int) -> int:
        raw = PlanExecutorInterpreter._read_env_raw(name)
        if raw is None:
            return default
        try:
            return int(str(raw).strip())
        except (TypeError, ValueError):
            return default

    def _node_layer_index(self, node: PlanNode) -> int:
        try:
            return max(0, int(getattr(node, "layer_index", 0) or 0))
        except (TypeError, ValueError):
            return max(0, int(getattr(node, "depth", 0) or 0))

    def _normalized_task_type_text(self, node: PlanNode) -> str:
        metadata = node.metadata if isinstance(node.metadata, dict) else {}
        raw = str(metadata.get("task_type") or "").strip().lower()
        if raw == "report":
            return "report"
        return "analysis"

    def _build_analysis_layers(self) -> Dict[int, List[int]]:
        grouped: Dict[int, List[int]] = {}
        for node_id, node in self.tree.nodes.items():
            if self._normalized_task_type_text(node) == "report":
                continue
            layer_index = self._node_layer_index(node)
            grouped.setdefault(layer_index, []).append(int(node_id))
        for layer_index in list(grouped.keys()):
            grouped[layer_index] = sorted(grouped[layer_index], key=lambda nid: (self.tree.nodes[nid].position, nid))
        return dict(sorted(grouped.items(), key=lambda item: item[0]))

    def _detect_report_node_id(self) -> Optional[int]:
        candidates: List[tuple[int, int]] = []
        for node_id, node in self.tree.nodes.items():
            if self._normalized_task_type_text(node) != "report":
                continue
            candidates.append((self._node_layer_index(node), int(node_id)))
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]))
        return candidates[-1][1]

    def _resolve_report_node_id(self, report_node_id: Optional[int]) -> int:
        if report_node_id is not None:
            resolved = int(report_node_id)
            node = self.tree.nodes.get(resolved)
            if not node:
                raise ValueError(f"Report node {resolved} not found in plan {self.plan_id}")
            if self._normalized_task_type_text(node) != "report":
                raise ValueError(f"Node {resolved} is not a report node in plan {self.plan_id}")
            return resolved
        if self._report_node_id is None:
            raise ValueError(f"No report node found in plan {self.plan_id}")
        return int(self._report_node_id)

    def _initialize_node_status(self, *, preserve_existing: bool = False) -> None:
        for node_id in self.tree.nodes.keys():
            if preserve_existing and node_id in self._node_status:
                continue
            self._node_status[int(node_id)] = NodeExecutionStatus.PENDING

    def _seed_node_records_from_artifacts(self) -> None:
        for node_id, node in self.tree.nodes.items():
            artifact_path = self.output_dir / f"node_{node_id}" / "node_output.json"
            if not artifact_path.exists():
                continue
            try:
                payload = json.loads(artifact_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            try:
                task_type = TaskType(str(payload.get("task_type") or self._normalized_task_type_text(node)))
            except ValueError:
                task_type = TaskType.ANALYSIS
            status_raw = str(payload.get("status") or "completed").strip().lower()
            status = {
                "running": NodeExecutionStatus.RUNNING,
                "failed": NodeExecutionStatus.FAILED,
                "skipped": NodeExecutionStatus.SKIPPED,
            }.get(status_raw, NodeExecutionStatus.COMPLETED)
            record = NodeExecutionRecord(
                node_id=int(node_id),
                node_name=node.name,
                status=status,
                task_type=task_type,
                code_description=((payload.get("output_summary") or {}).get("code_description") if isinstance(payload.get("output_summary"), dict) else None),
                code_output=((payload.get("output_summary") or {}).get("code_output_preview") if isinstance(payload.get("output_summary"), dict) else None),
                text_response=((payload.get("output_summary") or {}).get("text_response_preview") if isinstance(payload.get("output_summary"), dict) else None),
                generated_files=list(payload.get("generated_files") or []),
                started_at=payload.get("started_at"),
                completed_at=payload.get("completed_at"),
            )
            self._node_records[int(node_id)] = record
            self._node_status[int(node_id)] = status


    def _mark_node_execution_failure(self, node_id: int, *, error_message: str) -> None:
        with self._execution_state_lock:
            node = self.tree.nodes.get(int(node_id))
            started_at = datetime.now().isoformat()
            record = self._node_records.get(int(node_id)) or NodeExecutionRecord(
                node_id=int(node_id),
                node_name=str(getattr(node, 'name', '') or f'Node {node_id}'),
                status=NodeExecutionStatus.FAILED,
                started_at=started_at,
            )
            record.completed_at = datetime.now().isoformat()
            record.duration_seconds = self._calc_duration_seconds(record.started_at, record.completed_at)
            record.success = False
            record.error_message = str(error_message or 'Unhandled execution failure.')
            record.status = NodeExecutionStatus.FAILED
            self._node_records[int(node_id)] = record
            self._node_status[int(node_id)] = NodeExecutionStatus.FAILED

    @staticmethod
    def _read_bool_env(name: str, default: bool) -> bool:
        raw = PlanExecutorInterpreter._read_env_raw(name)
        if raw is None:
            return default
        return str(raw).strip().lower() in {"1", "true", "yes", "on", "y"}

    @staticmethod
    def _evidence_persist_enabled() -> bool:
        raw = os.getenv("PLAN_EXECUTOR_EVIDENCE_PERSIST_ENABLED", "true") or "true"
        return str(raw).strip().lower() not in {"0", "false", "no", "off"}

    def _should_skip_text_nodes(self) -> bool:
        raw = self._read_env_raw("PLAN_EXEC_SKIP_TEXT_NODES")
        if raw is not None:
            return str(raw).strip().lower() in {"1", "true", "yes", "on"}
        return self._read_bool_env("PLAN_EXEC_SKIP_NON_CODE_NODES", default=False)

    @staticmethod
    def _task_type_from_node_metadata(node: Any) -> Optional[TaskType]:
        metadata = getattr(node, "metadata", None)
        if not isinstance(metadata, dict):
            return None
        raw_task_type = str(metadata.get("task_type") or "").strip().lower()
        if not raw_task_type:
            return None
        try:
            return TaskType(raw_task_type)
        except ValueError:
            return None

    def _should_skip_node_by_execution_policy(self, node: Any) -> Optional[str]:
        if not self._should_skip_text_nodes():
            return None
        task_type = self._task_type_from_node_metadata(node)
        if task_type != TaskType.ANALYSIS:
            return None
        return "analysis node execution skipped by PLAN_EXEC_SKIP_TEXT_NODES"

    @staticmethod
    def _relative_output_path(output_dir: Path, target: Path) -> str:
        try:
            return target.resolve().relative_to(output_dir.resolve()).as_posix()
        except Exception:
            return target.as_posix()

    @staticmethod
    def _trim_plot_label(text: str, *, max_chars: int = 44) -> str:
        normalized = " ".join(str(text or "").split()).strip()
        if len(normalized) <= max_chars:
            return normalized
        if max_chars <= 3:
            return normalized[:max_chars]
        return normalized[: max_chars - 3].rstrip() + "..."

    def _auto_derived_visualizations_enabled(self) -> bool:
        return self._read_bool_env("PLAN_AUTO_DERIVE_STRUCTURED_FIGURES", True)

    @staticmethod
    def _load_json_file(path: Path) -> Optional[Dict[str, Any]]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        return payload if isinstance(payload, dict) else None

    @staticmethod
    def _looks_like_coverage_bias_payload(payload: Dict[str, Any]) -> bool:
        if not isinstance(payload, dict):
            return False
        return isinstance(payload.get("hit_coverage"), list) and isinstance(payload.get("disease_bias_metrics"), dict)

    def _create_coverage_bias_summary_figure(
        self,
        *,
        payload: Dict[str, Any],
        output_path: Path,
    ) -> bool:
        if not self._looks_like_coverage_bias_payload(payload):
            return False

        valid_rows: List[Dict[str, Any]] = []
        for row in payload.get("hit_coverage") or []:
            if not isinstance(row, dict):
                continue
            pathway_name = str(row.get("pathway_name", "")).strip()
            try:
                coverage_value = float(row.get("hit_coverage"))
                fdr_value = float(row.get("fdr"))
            except (TypeError, ValueError):
                continue
            if not pathway_name:
                continue
            valid_rows.append({
                "pathway_name": pathway_name,
                "hit_coverage": coverage_value,
                "fdr": fdr_value,
            })
        if not valid_rows:
            return False

        valid_rows.sort(key=lambda item: float(item.get("fdr") or 1.0))
        top_rows = valid_rows[:8]
        metrics = payload.get("disease_bias_metrics") if isinstance(payload.get("disease_bias_metrics"), dict) else {}

        metric_labels: List[str] = []
        metric_values: List[float] = []
        for label, key in [("Disease-marked", "disease_marked_ratio"), ("Cancer-related", "cancer_related_ratio")]:
            raw = metrics.get(key)
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            metric_labels.append(label)
            metric_values.append(max(0.0, value * 100.0))
        if not metric_labels:
            metric_labels = ["Disease-marked", "Cancer-related"]
            metric_values = [0.0, 0.0]

        output_path.parent.mkdir(parents=True, exist_ok=True)

        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), gridspec_kw={"width_ratios": [1.7, 1.0]})
        figure.patch.set_facecolor("white")

        coverage_ax = axes[0]
        labels = [self._trim_plot_label(row["pathway_name"]) for row in top_rows]
        coverage_percent = [float(row["hit_coverage"]) * 100.0 for row in top_rows]
        y_positions = list(range(len(top_rows)))
        bars = coverage_ax.barh(
            y_positions,
            coverage_percent,
            color="#5C8D89",
            edgecolor="black",
            linewidth=0.8,
        )
        coverage_ax.set_yticks(y_positions)
        coverage_ax.set_yticklabels(labels, fontsize=9)
        coverage_ax.invert_yaxis()
        coverage_ax.set_xlabel("Hit coverage (%)", fontsize=10)
        coverage_ax.set_title("Top pathway coverage", fontsize=12, weight="bold")
        coverage_ax.grid(axis="x", linestyle="--", linewidth=0.6, color="#D0D0D0", alpha=0.9)
        coverage_ax.set_axisbelow(True)
        for bar, row in zip(bars, top_rows):
            width = float(bar.get_width())
            coverage_ax.text(
                width + 0.6,
                bar.get_y() + bar.get_height() / 2.0,
                f"{width:.1f}% | FDR {float(row['fdr']):.1e}",
                va="center",
                fontsize=8,
                color="#2D2D2D",
            )

        bias_ax = axes[1]
        bias_bars = bias_ax.bar(
            metric_labels,
            metric_values,
            color=["#D9896C", "#7DA27A"],
            edgecolor="black",
            linewidth=0.8,
            hatch=["//", ".."],
        )
        bias_ax.set_ylim(0, max(40.0, max(metric_values) * 1.3 if metric_values else 40.0))
        bias_ax.set_ylabel("Pathways in top set (%)", fontsize=10)
        bias_ax.set_title("Disease-context bias summary", fontsize=12, weight="bold")
        bias_ax.grid(axis="y", linestyle="--", linewidth=0.6, color="#D0D0D0", alpha=0.9)
        bias_ax.set_axisbelow(True)
        for bar, value in zip(bias_bars, metric_values):
            bias_ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + 1.0,
                f"{value:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                color="#2D2D2D",
            )

        total_pathways = metrics.get("total_top_pathways")
        title_suffix = f" (top {int(total_pathways)})" if isinstance(total_pathways, int) and total_pathways > 0 else ""
        figure.suptitle(f"Pathway coverage and disease-context bias{title_suffix}", fontsize=14, weight="bold", y=1.02)
        figure.tight_layout()
        figure.savefig(output_path, dpi=220, bbox_inches="tight", facecolor="white")
        plt.close(figure)
        return output_path.exists()

    def _derive_structured_visualizations(
        self,
        *,
        node: PlanNode,
        result: TaskExecutionResult,
        generated_files: List[str],
    ) -> List[str]:
        if not self._auto_derived_visualizations_enabled():
            return []
        if not result.success or result.task_type != TaskType.CODE:
            return []
        if any(str(path or "").lower().endswith((".png", ".jpg", ".jpeg", ".svg", ".pdf")) for path in generated_files):
            return []

        derived_paths: List[str] = []
        seen_paths = {str(path or "").strip().lower() for path in generated_files if str(path or "").strip()}
        for rel_path in generated_files:
            normalized = str(rel_path or "").strip()
            if not normalized.lower().endswith(".json"):
                continue
            source_path = self.output_dir / normalized
            payload = self._load_json_file(source_path)
            if not payload or not self._looks_like_coverage_bias_payload(payload):
                continue

            target_path = source_path.with_name(f"{source_path.stem}_summary.png")
            relative_target = self._relative_output_path(self.output_dir, target_path)
            if relative_target.lower() in seen_paths:
                continue
            if self._create_coverage_bias_summary_figure(payload=payload, output_path=target_path):
                logger.info(
                    "Derived structured visualization created | node=%s | source=%s | figure=%s",
                    node.id,
                    normalized,
                    relative_target,
                )
                derived_paths.append(relative_target)
                seen_paths.add(relative_target.lower())
        return derived_paths

    @staticmethod
    def _format_duration(seconds: Optional[float]) -> str:
        if seconds is None:
            return "N/A"
        if seconds < 60:
            return f"{seconds:.2f}s"
        minutes, sec = divmod(seconds, 60)
        if minutes < 60:
            return f"{int(minutes)}m {sec:.2f}s"
        hours, minutes = divmod(minutes, 60)
        return f"{int(hours)}h {int(minutes)}m {sec:.2f}s"

    @staticmethod
    def _truncate_text(value: str, *, max_chars: int) -> str:
        if max_chars <= 0:
            return ""
        if len(value) <= max_chars:
            return value
        if max_chars <= 3:
            return value[:max_chars]
        return value[: max_chars - 3] + "..."

    @staticmethod
    def _report_debug(message: str) -> None:
        text = f"[report-debug] {message}"
        logger.info(text)
        print(text, flush=True)

    def _summarize_text_to_limit(self, value: str, *, max_chars: int) -> Optional[str]:
        if self._read_bool_env("PLAN_EXECUTOR_SKIP_LLM_COMPRESSION", default=True):
            return None
        value_hash = hashlib.sha1(value.encode("utf-8")).hexdigest()
        cache_key = f"{value_hash}:{max_chars}"
        cached = self._text_summary_cache.get(cache_key)
        if cached is not None:
            return cached

        cap = int(self._trim_llm_max_input_chars)
        max_input_chars = max(8000, min(cap, max_chars * 4))
        if len(value) > max_input_chars:
            half = max_input_chars // 2
            value_for_prompt = value[:half] + "\n...\n" + value[-half:]
        else:
            value_for_prompt = value

        prompt = (
            "Compress the following text while keeping critical facts.\n"
            f"Constraints:\n"
            f"1) Output plain text only.\n"
            f"2) Keep important numbers, file paths, and conclusions.\n"
            f"3) Final output must be <= {max_chars} characters.\n\n"
            "Text to compress:\n"
            f"{value_for_prompt}"
        )

        try:
            started = time.perf_counter()
            self._report_debug(
                "LLM compression start "
                f"input_chars={len(value_for_prompt)} max_chars={max_chars}"
            )
            summarized = self.llm_service.chat(prompt, temperature=0.1)
        except Exception as e:
            self._report_debug(f"LLM compression failed error={e}")
            logger.warning("LLM compression failed, fallback to truncation: %s", e)
            return None
        self._report_debug(
            "LLM compression done "
            f"elapsed={time.perf_counter() - started:.2f}s "
            f"output_chars={len(str(summarized or ''))}"
        )

        if not summarized:
            return None

        summarized_text = self._truncate_text(str(summarized).strip(), max_chars=max_chars)
        if summarized_text:
            if len(self._text_summary_cache) >= 256:
                self._text_summary_cache.pop(next(iter(self._text_summary_cache)))
            self._text_summary_cache[cache_key] = summarized_text
        return summarized_text

    def _trim_text(self, value: Optional[str], *, max_chars: int = 2000) -> Optional[str]:
        if value is None:
            return None
        text = str(value)
        if len(text) <= max_chars:
            return text
        if self._read_bool_env("PLAN_EXECUTOR_SKIP_LLM_COMPRESSION", default=True):
            return text
        summarized = self._summarize_text_to_limit(text, max_chars=max_chars)
        if summarized is not None:
            return summarized
        return self._truncate_text(text, max_chars=max_chars)

    def _is_final_task_node(self, node_id: int) -> bool:
        if self._report_node_id is None:
            return False
        return int(node_id) == int(self._report_node_id)

  

    def _build_node_output_payload(
        self,
        *,
        node: PlanNode,
        record: NodeExecutionRecord,
        task_description: str,
        dependency_context: str,
    ) -> Dict[str, Any]:
        retry_history: List[Dict[str, Any]] = []
        for item in record.retry_error_history or []:
            if not isinstance(item, dict):
                continue
            retry_history.append(
                {
                    "attempt": item.get("attempt"),
                    "category": item.get("category"),
                    "action": item.get("action"),
                    "error": self._trim_text(item.get("error"), max_chars=4000),
                    "code_preview": self._trim_text(item.get("code"), max_chars=2000),
                }
            )

        retry_count = len(retry_history)
        attempt_count = record.total_attempts
        if attempt_count is None:
            # Best-effort fallback for historical rows missing total_attempts.
            attempt_count = retry_count + 1 if retry_count else None

        return {
            "schema_version": "1.0",
            "plan_id": self.plan_id,
            "plan_title": self.tree.title,
            "node_id": node.id,
            "node_name": node.name,
            "task_type": record.task_type.value if record.task_type else None,
            "status": record.status.value,
            "started_at": record.started_at,
            "completed_at": record.completed_at,
            "duration": {
                "seconds": record.duration_seconds,
                "display": self._format_duration(record.duration_seconds),
            },
            "input_summary": {
                "task_instruction": self._trim_text(task_description, max_chars=8000),
                "dependency_context_chars": len(dependency_context or ""),
                "dependency_context_preview": self._trim_text(
                    dependency_context, max_chars=5000
                ),
            },
            "output_summary": {
                "code_description": self._trim_text(record.code_description, max_chars=5000),
                "text_response_preview": self._trim_text(record.text_response, max_chars=8000),
                "code_output_preview": self._trim_text(record.code_output, max_chars=8000),
                "metric_plan_preview": self._trim_text(
                    json.dumps(record.metric_plan, ensure_ascii=False, indent=2)
                    if isinstance(record.metric_plan, dict)
                    else None,
                    max_chars=8000,
                ),
                "metric_plan_reuse_preview": self._trim_text(
                    json.dumps(record.metric_plan_reuse, ensure_ascii=False, indent=2)
                    if isinstance(record.metric_plan_reuse, dict)
                    else None,
                    max_chars=4000,
                ),
                "visualization_purpose": self._trim_text(
                    record.visualization_purpose, max_chars=5000
                ),
                "visualization_analysis": self._trim_text(
                    record.visualization_analysis, max_chars=8000
                ),
            },
            "metric_protocol": {
                "metric_plan": record.metric_plan if isinstance(record.metric_plan, dict) else None,
                "metric_plan_reuse": (
                    record.metric_plan_reuse if isinstance(record.metric_plan_reuse, dict) else None
                ),
                "metric_plan_note_id": record.metric_plan_note_id,
            },
            "skill_trace": (
                record.skill_selection
                if isinstance(record.skill_selection, dict)
                else {
                    "selector": "none",
                    "available_skill_ids": [],
                    "candidate_skills": [],
                    "selected_skill_ids": [],
                    "injected_skill_ids": [],
                    "cache": {"hit": False, "key": None},
                    "errors": [],
                }
            ),
            "generated_files": list(record.generated_files or []),
            "retry_trace": {
                "error_categories": list(record.retry_error_categories or []),
                "actions": list(record.retry_actions or []),
                "stop_reason": record.retry_stop_reason,
                "history": retry_history,
            },
            "execution_profile": {
                "code_backend": record.code_backend,
                "backend_trace": (
                    record.backend_trace
                    if isinstance(record.backend_trace, dict)
                    else None
                ),
                "mode": record.execution_mode,
                "timeout_seconds_effective": record.timeout_seconds_effective,
                "timeout_decision": (
                    record.timeout_decision
                    if isinstance(record.timeout_decision, dict)
                    else None
                ),
            },
            "error": self._trim_text(record.error_message, max_chars=5000),
            "metrics": {
                "attempt_count": attempt_count,
                "retry_count": retry_count,
                "generated_file_count": len(record.generated_files or []),
                "has_visualization": bool(record.has_visualization),
                "dependency_count": len(node.dependencies or []),
            },
        }

    def _write_node_output_artifact(self, payload: Dict[str, Any]) -> Path:
        node_id = payload["node_id"]
        node_dir = self.output_dir / f"node_{node_id}"
        node_dir.mkdir(parents=True, exist_ok=True)
        payload = self._write_node_debug_artifacts(node_dir=node_dir, payload=payload)
        artifact_path = node_dir / "node_output.json"
        with open(artifact_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return artifact_path

    def _write_node_debug_artifacts(self, *, node_dir: Path, payload: Dict[str, Any]) -> Dict[str, Any]:
        safe_payload = copy.deepcopy(payload)
        execution_profile = (
            safe_payload.get("execution_profile")
            if isinstance(safe_payload.get("execution_profile"), dict)
            else None
        )
        backend_trace = (
            execution_profile.get("backend_trace")
            if execution_profile and isinstance(execution_profile.get("backend_trace"), dict)
            else None
        )
        debug_trace = (
            backend_trace.pop("debug_trace", None)
            if backend_trace and isinstance(backend_trace.get("debug_trace"), dict)
            else None
        )
        if not isinstance(debug_trace, dict):
            return safe_payload

        debug_dir = node_dir / "debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
        manifest: Dict[str, Any] = {
            "debug_dir": "debug",
            "base_prompt_path": None,
            "attempts": [],
        }

        base_prompt = str(debug_trace.get("base_prompt") or "").strip()
        if base_prompt:
            base_prompt_path = debug_dir / "base_prompt.txt"
            base_prompt_path.write_text(base_prompt, encoding="utf-8")
            manifest["base_prompt_path"] = base_prompt_path.relative_to(node_dir).as_posix()

        attempts = debug_trace.get("attempts")
        if isinstance(attempts, list):
            for item in attempts:
                if not isinstance(item, dict):
                    continue
                attempt_no = item.get("attempt")
                try:
                    attempt_idx = int(attempt_no)
                except Exception:
                    attempt_idx = len(manifest["attempts"]) + 1
                attempt_prefix = f"attempt_{attempt_idx:02d}"
                attempt_entry: Dict[str, Any] = {
                    "attempt": attempt_idx,
                    "timeout_seconds": item.get("timeout_seconds"),
                    "prompt_path": None,
                    "raw_response_path": None,
                    "parsed_response_path": None,
                    "exception_path": None,
                }

                prompt_text = str(item.get("prompt") or "")
                if prompt_text:
                    path = debug_dir / f"{attempt_prefix}_prompt.txt"
                    path.write_text(prompt_text, encoding="utf-8")
                    attempt_entry["prompt_path"] = path.relative_to(node_dir).as_posix()

                raw_text = str(item.get("raw_response") or "")
                if raw_text:
                    path = debug_dir / f"{attempt_prefix}_raw_response.txt"
                    path.write_text(raw_text, encoding="utf-8")
                    attempt_entry["raw_response_path"] = path.relative_to(node_dir).as_posix()

                parsed_payload = item.get("parsed_response")
                if isinstance(parsed_payload, dict) and parsed_payload:
                    path = debug_dir / f"{attempt_prefix}_parsed_response.json"
                    with open(path, "w", encoding="utf-8") as f:
                        json.dump(parsed_payload, f, ensure_ascii=False, indent=2)
                    attempt_entry["parsed_response_path"] = path.relative_to(node_dir).as_posix()

                exception_text = str(item.get("exception") or "").strip()
                if exception_text:
                    path = debug_dir / f"{attempt_prefix}_exception.txt"
                    path.write_text(exception_text, encoding="utf-8")
                    attempt_entry["exception_path"] = path.relative_to(node_dir).as_posix()

                for key in [
                    "summary",
                    "methods",
                    "warnings",
                    "key_results",
                    "reported_artifacts",
                    "persisted_artifacts",
                    "synced_artifacts",
                    "missing_artifacts",
                ]:
                    value = item.get(key)
                    if value not in (None, "", [], {}):
                        attempt_entry[key] = value
                manifest["attempts"].append(attempt_entry)

        manifest_path = debug_dir / "manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        backend_trace["debug_artifacts"] = {
            "manifest_path": manifest_path.relative_to(node_dir).as_posix(),
            "attempt_count": len(manifest["attempts"]),
        }
        return safe_payload

    def _refresh_node_outputs_index(self) -> None:
        entries: List[Dict[str, Any]] = []
        for node_id in sorted(self.tree.nodes.keys()):
            artifact_path = self.output_dir / f"node_{node_id}" / "node_output.json"
            if not artifact_path.exists():
                continue
            node = self.tree.nodes[node_id]
            record = self._node_records.get(node_id)
            entries.append(
                {
                    "node_id": node_id,
                    "node_name": node.name,
                    "status": record.status.value if record else (node.status or "unknown"),
                    "task_type": (
                        record.task_type.value
                        if record and record.task_type
                        else None
                    ),
                    "node_output_path": artifact_path.relative_to(self.output_dir).as_posix(),
                    "evidence_note_id": (
                        record.evidence_note_id
                        if record and record.evidence_note_id
                        else None
                    ),
                    "evidence_note_ids": (
                        list(record.evidence_note_ids)
                        if record and record.evidence_note_ids
                        else []
                    ),
                    "metric_plan_note_id": (
                        record.metric_plan_note_id
                        if record and record.metric_plan_note_id
                        else None
                    ),
                    "updated_at": (
                        record.completed_at
                        if record and record.completed_at
                        else datetime.now().isoformat()
                    ),
                }
            )

        index_payload = {
            "schema_version": "1.0",
            "plan_id": self.plan_id,
            "plan_title": self.tree.title,
            "generated_at": datetime.now().isoformat(),
            "total_nodes": len(self.tree.nodes),
            "node_output_count": len(entries),
            "nodes": entries,
        }
        with open(self._node_outputs_index_path, "w", encoding="utf-8") as f:
            json.dump(index_payload, f, ensure_ascii=False, indent=2)

    def _persist_node_output_artifact(
        self,
        *,
        node: PlanNode,
        record: NodeExecutionRecord,
        task_description: str,
        dependency_context: str,
    ) -> Dict[str, Any]:
        payload = self._build_node_output_payload(
            node=node,
            record=record,
            task_description=task_description,
            dependency_context=dependency_context,
        )
        artifact_path = self._write_node_output_artifact(payload)
        record.node_output_path = artifact_path.relative_to(self.output_dir).as_posix()
        self._refresh_node_outputs_index()
        logger.info(
            "Node output artifact saved for node [%s]: %s",
            node.id,
            artifact_path,
        )
        return {
            "payload": payload,
            "artifact_path": record.node_output_path,
        }

    def _update_analysis_report_for_node(
        self,
        node_id: int,
        node: PlanNode,
        record: NodeExecutionRecord,
    ) -> None:
        task_description = str(getattr(node, "instruction", "") or getattr(node, "name", "") or "").strip()
        dependency_context = self._collect_dependency_context(int(node_id))
        artifact_bundle = self._persist_node_output_artifact(
            node=node,
            record=record,
            task_description=task_description,
            dependency_context=dependency_context,
        )
        node_output_payload = (
            artifact_bundle.get("payload")
            if isinstance(artifact_bundle, dict)
            else None
        )
        self._persist_evidence_from_node(
            node=node,
            record=record,
            node_output_payload=node_output_payload if isinstance(node_output_payload, dict) else None,
        )

        status_text = (
            record.status.value
            if isinstance(record.status, NodeExecutionStatus)
            else str(record.status or "").strip() or "unknown"
        )
        task_type_text = (
            record.task_type.value
            if record.task_type and hasattr(record.task_type, "value")
            else str(record.task_type or "unknown").strip() or "unknown"
        )
        lines: List[str] = []
        lines.append(f"\n## Node {node_id}: {node.name}\n\n")
        lines.append(f"- Status: `{status_text}`\n")
        lines.append(f"- Task Type: `{task_type_text}`\n")
        if record.started_at:
            lines.append(f"- Started At: `{record.started_at}`\n")
        if record.completed_at:
            lines.append(f"- Completed At: `{record.completed_at}`\n")
        if record.duration_seconds is not None:
            lines.append(f"- Duration Seconds: `{record.duration_seconds}`\n")
        if record.summary:
            lines.append(f"- Summary: {self._trim_text(record.summary, max_chars=1000)}\n")
        if record.error_message:
            lines.append(f"- Error: {self._trim_text(record.error_message, max_chars=4000)}\n")
        if record.node_output_path:
            lines.append(f"- Node Output: `{record.node_output_path}`\n")
        if record.generated_files:
            lines.append(f"- Generated Files: {', '.join(f'`{p}`' for p in record.generated_files[:20])}\n")
        if record.evidence_note_ids:
            lines.append(f"- Evidence Notes: {', '.join(f'`{note_id}`' for note_id in record.evidence_note_ids[:20])}\n")
        code_description = self._trim_text(record.code_description or "", max_chars=3000)
        if code_description:
            lines.append("\n### Methods\n\n")
            lines.append(f"{code_description}\n")
        text_response = self._trim_text(record.text_response or "", max_chars=5000)
        code_output = self._trim_text(record.code_output or "", max_chars=5000)
        visualization_analysis = self._trim_text(record.visualization_analysis or "", max_chars=5000)
        findings_text = text_response or visualization_analysis or code_output
        if findings_text:
            lines.append("\n### Findings\n\n")
            lines.append(f"{findings_text}\n")
        lines.append("\n---\n")
        with open(self._analysis_report_path, "a", encoding="utf-8") as f:
            f.write("".join(lines))

    @staticmethod
    def _coerce_int(value: Any) -> Optional[int]:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _record_note_ids(record: NodeExecutionRecord) -> List[str]:
        ids: List[str] = []
        for raw in list(record.evidence_note_ids or []):
            note_id = str(raw).strip()
            if note_id and note_id not in ids:
                ids.append(note_id)
        legacy_id = str(record.evidence_note_id or "").strip()
        if legacy_id and legacy_id not in ids:
            ids.append(legacy_id)
        return ids

    @staticmethod
    def _contains_any_pattern(text: str, patterns: List[str]) -> bool:
        for pattern in patterns:
            if re.search(pattern, text):
                return True
        return False

    def _detect_evidence_quality_flags(self, record: NodeExecutionRecord) -> Dict[str, Any]:
        payload_text = "\n".join(
            [
                str(record.code_output or ""),
                str(record.code_description or ""),
                str(record.text_response or ""),
                str(record.visualization_analysis or ""),
                str(record.error_message or ""),
            ]
        ).strip()
        payload_lower = payload_text.lower()
        payload_lower_wo_error_bar = re.sub(r"\berror\s+bars?\b", " ", payload_lower)

        error_patterns = [
            r"\btraceback\b",
            r"\bexception\b",
            r"\bfilenotfounderror\b",
            r"\bno such file or directory\b",
            r"\bdata file not found\b",
            r"\berror during processing\b",
            r"\bexecution failed\b",
            r"\bfailed to (load|read|parse|process|execute)\b",
        ]
        demo_patterns = [
            r"\bdemo(nstration)?\b",
            r"\bexample\s+(?:ari|score|result|value|data|output|figure|chart|metric)s?\b",
            r"\bmock\b",
            r"\bplaceholder\b",
            r"\bsynthetic\b",
            r"\bfallback\b",
        ]

        has_error_signal = bool(record.error_message) or self._contains_any_pattern(
            payload_lower_wo_error_bar,
            error_patterns,
        )
        has_demo_signal = self._contains_any_pattern(payload_lower, demo_patterns)
        report_eligible = (
            record.status == NodeExecutionStatus.COMPLETED
            and not has_error_signal
            and not has_demo_signal
        )
        return {
            "contains_error_signal": has_error_signal,
            "contains_demo_signal": has_demo_signal,
            "report_eligible": report_eligible,
        }

    def _estimate_evidence_quality(
        self,
        record: NodeExecutionRecord,
        *,
        quality_flags: Optional[Dict[str, Any]] = None,
    ) -> int:
        if quality_flags is None:
            quality_flags = self._detect_evidence_quality_flags(record)
        score = 55
        if record.status == NodeExecutionStatus.COMPLETED:
            score += 15
        else:
            score -= 15

        if record.generated_files:
            score += 10
        if record.has_visualization or (record.code_output and record.code_output.strip()):
            score += 10
        if record.text_response and record.text_response.strip():
            score += 10

        if record.error_message:
            score -= 10
        if quality_flags.get("contains_error_signal"):
            score -= 40
        if quality_flags.get("contains_demo_signal"):
            score -= 45
        if not quality_flags.get("report_eligible", False):
            score -= 10

        return max(0, min(100, score))

    @staticmethod
    def _is_metric_artifact_path(path: str) -> bool:
        normalized = str(path or "").strip().replace("\\", "/").lower()
        if not normalized:
            return False
        return bool(re.search(r"(?:^|/)metrics_[^/]+\.csv$", normalized))

    @staticmethod
    def _infer_metric_name_from_path(path: str) -> str:
        name = Path(str(path or "")).name
        stem = Path(name).stem
        if stem.lower().startswith("metrics_"):
            stem = stem[len("metrics_") :]
        text = re.sub(r"[_\-.]+", " ", stem).strip()
        return text or name or "metric"

    def _read_metric_artifact_preview(
        self,
        *,
        rel_path: str,
        max_rows: int = 12,
    ) -> Optional[Dict[str, Any]]:
        normalized = str(rel_path or "").strip()
        if not normalized:
            return None
        artifact_path = (self.output_dir / normalized).resolve()
        try:
            output_root = self.output_dir.resolve()
            artifact_path.relative_to(output_root)
        except Exception:
            return None
        if not artifact_path.exists() or not artifact_path.is_file():
            return None

        try:
            with open(artifact_path, "r", encoding="utf-8", newline="", errors="ignore") as f:
                reader = csv.DictReader(f)
                fieldnames = [str(x or "").strip() for x in (reader.fieldnames or []) if str(x or "").strip()]
                rows: List[Dict[str, str]] = []
                for idx, row in enumerate(reader):
                    if idx >= max_rows:
                        break
                    if not isinstance(row, dict):
                        continue
                    normalized_row: Dict[str, str] = {}
                    for key, value in row.items():
                        k = str(key or "").strip()
                        if not k:
                            continue
                        normalized_row[k] = str(value or "").strip()
                    if normalized_row:
                        rows.append(normalized_row)
        except Exception as e:
            logger.warning("Failed to parse metric artifact %s: %s", normalized, e)
            return None

        if not fieldnames and not rows:
            return None

        method_candidates = [
            "method",
            "name",
            "label",
            "representation",
            "model",
            "group",
            "algorithm",
        ]
        value_candidates = [
            "value",
            "score",
            "metric_value",
            "mean",
            "result",
        ]

        lower_map = {field.lower(): field for field in fieldnames}
        method_col = next((lower_map.get(x) for x in method_candidates if lower_map.get(x)), None)
        value_col = next((lower_map.get(x) for x in value_candidates if lower_map.get(x)), None)
        if method_col is None and fieldnames:
            method_col = fieldnames[0]
        if value_col is None:
            # Prefer a different column than method_col for value.
            for field in fieldnames:
                if field != method_col:
                    value_col = field
                    break

        preview_lines: List[str] = []
        for row in rows[:8]:
            if method_col and value_col and method_col in row and value_col in row:
                preview_lines.append(f"- {row.get(method_col, '').strip()}: {row.get(value_col, '').strip()}")
            else:
                pairs = [f"{k}={v}" for k, v in row.items()][:4]
                preview_lines.append("- " + ", ".join(pairs))

        return {
            "columns": fieldnames,
            "row_count": len(rows),
            "preview_lines": preview_lines,
            "method_column": method_col,
            "value_column": value_col,
        }

    def _build_evidence_notes(
        self,
        *,
        node: PlanNode,
        record: NodeExecutionRecord,
        artifact_rel_path: Optional[str],
    ) -> List[Dict[str, Any]]:
        task_type = record.task_type.value if record.task_type else 'unknown'
        status = record.status.value
        quality_flags = self._detect_evidence_quality_flags(record)

        summary_text = (
            self._trim_text(record.text_response, max_chars=5000)
            or self._trim_text(record.visualization_analysis, max_chars=5000)
            or self._trim_text(record.code_output, max_chars=5000)
        )
        method_text = self._trim_text(record.code_description, max_chars=5000)

        sources: List[Dict[str, Any]] = []
        if artifact_rel_path:
            sources.append(
                {
                    'path': artifact_rel_path,
                    'kind': 'node_output',
                    'source_tier': 'local',
                }
            )

        artifact_sources: List[Dict[str, Any]] = []
        for file_path in list(record.generated_files or []):
            source = {
                'path': file_path,
                'kind': 'artifact',
                'source_tier': 'local',
            }
            sources.append(source)
            artifact_sources.append(source)

        base_tags = [
            f'plan:{self.plan_id}',
            f'status:{status}',
            f'task_type:{task_type}',
        ]
        if quality_flags.get("contains_error_signal"):
            base_tags.append("quality:error_signal")
        if quality_flags.get("contains_demo_signal"):
            base_tags.append("quality:demo_signal")
        if not quality_flags.get("report_eligible", False):
            base_tags.append("quality:report_excluded")

        cards: List[Dict[str, Any]] = []

        if status == NodeExecutionStatus.COMPLETED.value:
            exec_claim = f'Node {node.id} ({node.name}) completed with task_type={task_type}.'
            if not quality_flags.get("report_eligible", False):
                exec_claim += " Output contains low-confidence markers (error/demo/fallback)."
            exec_support = 'Execution record persisted successfully.'
        else:
            exec_claim = f'Node {node.id} ({node.name}) did not complete successfully.'
            exec_support = (
                self._trim_text(record.error_message, max_chars=300)
                or 'Execution error captured in node record.'
            )

        if artifact_rel_path:
            exec_support += f' Structured output: {artifact_rel_path}.'

        cards.append(
            {
                'title': f'Node {node.id}: {node.name} / Execution',
                'claim': exec_claim,
                'supports': exec_support,
                'summary': self._trim_text(summary_text or method_text, max_chars=300),
                'task_id': str(node.id),
                'node_id': str(node.id),
                'task_type': task_type,
                'status': status,
                'sources': list(sources[:1]) if sources else [],
                'artifacts': [],
                'tags': base_tags + ['card:execution'],
                'quality_score': self._estimate_evidence_quality(
                    record,
                    quality_flags=quality_flags,
                ),
                'metadata': {
                    'plan_id': self.plan_id,
                    'node_name': node.name,
                    'duration_seconds': record.duration_seconds,
                    'report_eligible': bool(quality_flags.get("report_eligible", False)),
                    'contains_error_signal': bool(
                        quality_flags.get("contains_error_signal", False)
                    ),
                    'contains_demo_signal': bool(
                        quality_flags.get("contains_demo_signal", False)
                    ),
                },
            }
        )

        if method_text:
            cards.append(
                {
                    'title': f'Node {node.id}: {node.name} / Method',
                    'claim': 'This node applied a specific analysis method.',
                    'supports': method_text,
                    'summary': self._trim_text(method_text, max_chars=300),
                    'task_id': str(node.id),
                    'node_id': str(node.id),
                    'task_type': task_type,
                    'status': status,
                    'sources': list(sources[:1]) if sources else [],
                    'artifacts': [],
                    'tags': base_tags + ['card:method'],
                    'quality_score': self._estimate_evidence_quality(
                        record,
                        quality_flags=quality_flags,
                    ),
                    'metadata': {
                        'plan_id': self.plan_id,
                        'node_name': node.name,
                        'duration_seconds': record.duration_seconds,
                        'report_eligible': bool(quality_flags.get("report_eligible", False)),
                        'contains_error_signal': bool(
                            quality_flags.get("contains_error_signal", False)
                        ),
                        'contains_demo_signal': bool(
                            quality_flags.get("contains_demo_signal", False)
                        ),
                    },
                }
            )

        if summary_text:
            cards.append(
                {
                    'title': f'Node {node.id}: {node.name} / Findings',
                    'claim': 'This node produced analytical findings.',
                    'supports': summary_text,
                    'summary': self._trim_text(summary_text, max_chars=300),
                    'task_id': str(node.id),
                    'node_id': str(node.id),
                    'task_type': task_type,
                    'status': status,
                    'sources': list(sources[:1]) if sources else [],
                    'artifacts': [],
                    'tags': base_tags + ['card:finding'],
                    'quality_score': self._estimate_evidence_quality(
                        record,
                        quality_flags=quality_flags,
                    ),
                    'metadata': {
                        'plan_id': self.plan_id,
                        'node_name': node.name,
                        'duration_seconds': record.duration_seconds,
                        'report_eligible': bool(quality_flags.get("report_eligible", False)),
                        'contains_error_signal': bool(
                            quality_flags.get("contains_error_signal", False)
                        ),
                        'contains_demo_signal': bool(
                            quality_flags.get("contains_demo_signal", False)
                        ),
                    },
                }
            )

        metric_files = [
            f for f in list(record.generated_files or [])
            if self._is_metric_artifact_path(f)
        ]
        for metric_path in metric_files[:10]:
            preview = self._read_metric_artifact_preview(rel_path=metric_path)
            if not preview:
                continue
            metric_name = self._infer_metric_name_from_path(metric_path)
            columns = list(preview.get("columns") or [])
            method_column = str(preview.get("method_column") or "").strip()
            value_column = str(preview.get("value_column") or "").strip()
            row_count = int(preview.get("row_count") or 0)
            preview_lines = [str(x).strip() for x in (preview.get("preview_lines") or []) if str(x).strip()]

            supports_lines = [
                f"Metric Artifact: {metric_path}",
                f"Columns: {', '.join(columns) if columns else '(unknown)'}",
                f"Rows Previewed: {row_count}",
            ]
            if method_column and value_column:
                supports_lines.append(
                    f"Primary Columns: method={method_column}, value={value_column}"
                )
            if preview_lines:
                supports_lines.append("Preview:")
                supports_lines.extend(preview_lines[:8])

            metric_quality = min(
                100,
                self._estimate_evidence_quality(
                    record,
                    quality_flags=quality_flags,
                )
                + 10,
            )
            cards.append(
                {
                    'title': f'Node {node.id}: {node.name} / Metric - {metric_name}',
                    'claim': (
                        f'This node produced quantitative metric artifact `{metric_path}` '
                        f'for `{metric_name}`.'
                    ),
                    'supports': "\n".join(supports_lines),
                    'summary': self._trim_text(
                        f"{metric_name}: rows={row_count}, path={metric_path}",
                        max_chars=300,
                    ),
                    'task_id': str(node.id),
                    'node_id': str(node.id),
                    'task_type': task_type,
                    'status': status,
                    'sources': [
                        {
                            'path': metric_path,
                            'kind': 'metric_artifact',
                            'source_tier': 'local',
                        }
                    ],
                    'artifacts': [metric_path],
                    'tags': base_tags + ['card:metric'],
                    'quality_score': metric_quality,
                    'metadata': {
                        'plan_id': self.plan_id,
                        'node_name': node.name,
                        'duration_seconds': record.duration_seconds,
                        'metric_name': metric_name,
                        'metric_path': metric_path,
                        'metric_columns': columns,
                        'metric_row_count_previewed': row_count,
                        'report_eligible': bool(quality_flags.get("report_eligible", False)),
                        'contains_error_signal': bool(
                            quality_flags.get("contains_error_signal", False)
                        ),
                        'contains_demo_signal': bool(
                            quality_flags.get("contains_demo_signal", False)
                        ),
                    },
                }
            )

        if record.generated_files:
            figure_files = [
                f for f in record.generated_files
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.svg', '.pdf'))
            ]
            other_files = [
                f for f in record.generated_files
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.svg', '.pdf')) is False
            ]
            artifact_lines: List[str] = []
            if figure_files:
                artifact_lines.append(
                    'Figures: ' + ', '.join(figure_files)
                )
            if other_files:
                artifact_lines.append('Artifacts: ' + ', '.join(other_files))

            cards.append(
                {
                    'title': f'Node {node.id}: {node.name} / Artifacts',
                    'claim': (
                        f'This node produced {len(record.generated_files)} artifact(s), '
                        f'including {len(figure_files)} figure(s).'
                    ),
                    'supports': ' '.join(artifact_lines) or 'Artifacts generated by this node.',
                    'summary': self._trim_text(' | '.join(artifact_lines), max_chars=300),
                    'task_id': str(node.id),
                    'node_id': str(node.id),
                    'task_type': task_type,
                    'status': status,
                    'sources': artifact_sources,
                    'artifacts': list(record.generated_files),
                    'tags': base_tags + ['card:artifact'],
                    'quality_score': self._estimate_evidence_quality(
                        record,
                        quality_flags=quality_flags,
                    ),
                    'metadata': {
                        'plan_id': self.plan_id,
                        'node_name': node.name,
                        'duration_seconds': record.duration_seconds,
                        'report_eligible': bool(quality_flags.get("report_eligible", False)),
                        'contains_error_signal': bool(
                            quality_flags.get("contains_error_signal", False)
                        ),
                        'contains_demo_signal': bool(
                            quality_flags.get("contains_demo_signal", False)
                        ),
                    },
                }
            )

        return cards

    def _persist_evidence_from_node(
        self,
        *,
        node: PlanNode,
        record: NodeExecutionRecord,
        node_output_payload: Optional[Dict[str, Any]],
    ) -> Optional[List[str]]:
        if not self._evidence_persist_enabled():
            record.evidence_note_ids = []
            record.evidence_note_id = None
            return None

        artifact_rel_path = None
        if node_output_payload and isinstance(node_output_payload, dict):
            artifact_rel_path = node_output_payload.get('artifact_path')
        if not artifact_rel_path:
            artifact_rel_path = record.node_output_path

        notes = self._build_evidence_notes(
            node=node,
            record=record,
            artifact_rel_path=artifact_rel_path,
        )
        note_ids: List[str] = []
        for note in notes:
            result = self.evidence_store.write_note(note)
            note_id = str(result.get('note_id', '')).strip()
            if note_id:
                note_ids.append(note_id)

        record.evidence_note_ids = list(note_ids)
        record.evidence_note_id = note_ids[0] if note_ids else None
        return note_ids or None

    def _append_evidence_report_sections(self) -> None:
        if not self._evidence_persist_enabled():
            lines = [
                "\n## Evidence Summary\n",
                "- Evidence mode: disabled by `PLAN_EXECUTOR_EVIDENCE_PERSIST_ENABLED=false`\n",
                "\n---\n",
            ]
            with open(self._analysis_report_path, "a", encoding="utf-8") as f:
                f.write("".join(lines))
            return

        index = self.evidence_store.load_index()
        notes_map = self.evidence_store.load_notes_map()

        covered = 0
        notes_in_order: List[Dict[str, Any]] = []
        seen_note_ids: Set[str] = set()
        for node_id in sorted(self.tree.nodes.keys()):
            record = self._node_records.get(node_id)
            if not record:
                continue
            note_ids = self._record_note_ids(record)
            if not note_ids:
                continue
            node_has_note = False
            for note_id in note_ids:
                note = notes_map.get(note_id)
                if not note:
                    continue
                node_has_note = True
                if note_id in seen_note_ids:
                    continue
                seen_note_ids.add(note_id)
                payload = dict(note) if isinstance(note, dict) else {}
                payload["note_id"] = note_id
                notes_in_order.append(payload)
            if node_has_note:
                covered += 1

        total_nodes = len(self.tree.nodes)
        coverage_rate = (covered / total_nodes * 100.0) if total_nodes else 0.0
        total_notes = int(index.get("total_notes") or 0)
        lines: List[str] = []
        lines.append("\n## Evidence Summary\n")
        lines.append("- Evidence mode: always-on\n")
        lines.append(f"- Plan ID: {self.plan_id}\n")
        lines.append(f"- Nodes with evidence: {covered}/{total_nodes} ({coverage_rate:.1f}%)\n")
        lines.append(f"- Evidence notes in store: {total_notes}\n")
        lines.append(f"- Evidence cards rendered: {len(notes_in_order)}\n")

        if not notes_in_order:
            lines.append("\n_No evidence notes were found for this run._\n")
        else:
            lines.append("\n### Evidence Cards\n")
            for note in notes_in_order:
                note_id = str(note.get("note_id", "")).strip()
                title = str(note.get("title", "")).strip() or "Untitled evidence"
                claim = str(note.get("claim", "")).strip() or "N/A"
                supports = str(note.get("supports", "")).strip() or "N/A"
                quality = note.get("quality_score")
                sources = note.get("sources") or []
                artifact_links: List[str] = []
                for artifact in note.get("artifacts") or []:
                    rel = str(artifact).strip()
                    if rel:
                        artifact_links.append(f"[{Path(rel).name}]({rel})")

                lines.append(f"\n#### {title}\n")
                if note_id:
                    lines.append(f"- Evidence Note ID: `{note_id}`\n")
                lines.append(f"- Claim: {claim}\n")
                lines.append(f"- Support: {supports}\n")
                if quality is not None:
                    lines.append(f"- Quality Score: {quality}\n")
                if sources:
                    source_text = []
                    for src in sources:
                        if not isinstance(src, dict):
                            continue
                        path = str(src.get('path', '')).strip()
                        url = str(src.get('url', '')).strip()
                        kind = str(src.get('kind', 'unknown')).strip()
                        if path:
                            source_text.append(f"`{kind}`: [{Path(path).name}]({path})")
                        elif url:
                            source_text.append(f"`{kind}`: {url}")
                    if source_text:
                        lines.append(f"- Sources: {', '.join(source_text)}\n")
                if artifact_links:
                    lines.append(f"- Artifacts: {', '.join(artifact_links)}\n")

        lines.append("\n---\n")
        with open(self._analysis_report_path, "a", encoding="utf-8") as f:
            f.write("".join(lines))


    def _init_analysis_report(self) -> Path:
        """初始化分析报告 Markdown 文件"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = f"analysis_report_plan{self.plan_id}_{timestamp}.md"
        report_path = self.output_dir / report_filename

        # 创建报告头部
        header = f"""# Data Analysis Report

**Plan ID**: {self.plan_id}
**Plan Title**: {self.tree.title}
**Generated Time**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

---

"""
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(header)

        logger.info(f"分析报告已创建: {report_path}")
        return report_path

    def _get_children_ids(self, node_id: int) -> List[int]:
        """获取节点的所有子节点ID"""
        return self.tree.children_ids(node_id)

    def _is_leaf_node(self, node_id: int) -> bool:
        """判断是否为叶子节点"""
        return len(self._get_children_ids(node_id)) == 0

    def _all_children_completed(self, node_id: int) -> bool:
        """检查节点的所有子节点是否都已完成"""
        children = self._get_children_ids(node_id)
        if not children:
            return True
        return all(
            self._node_status.get(child_id) == NodeExecutionStatus.COMPLETED
            for child_id in children
        )

    def _all_children_done(self, node_id: int) -> bool:
        """
        检查节点的所有子节点是否都已结束（不管成功还是失败）
        
        "结束"状态包括: COMPLETED, FAILED, SKIPPED
        这允许父节点在某些子节点失败后仍然可以执行
        """
        children = self._get_children_ids(node_id)
        if not children:
            return True
        done_statuses = {NodeExecutionStatus.COMPLETED, NodeExecutionStatus.FAILED, NodeExecutionStatus.SKIPPED}
        return all(
            self._node_status.get(child_id) in done_statuses
            for child_id in children
        )

    def _all_dependencies_completed(self, node: PlanNode) -> bool:
        """检查节点的所有依赖是否都已完成"""
        if not node.dependencies:
            return True
        return all(
            self._node_status.get(dep_id) == NodeExecutionStatus.COMPLETED
            for dep_id in node.dependencies
        )

    def _all_dependencies_done(self, node: PlanNode) -> bool:
        """
        检查节点的所有依赖是否都已结束（不管成功还是失败）
        """
        if not node.dependencies:
            return True
        done_statuses = {NodeExecutionStatus.COMPLETED, NodeExecutionStatus.FAILED, NodeExecutionStatus.SKIPPED}
        return all(
            self._node_status.get(dep_id) in done_statuses
            for dep_id in node.dependencies
        )

    def _can_execute_node(self, node_id: int) -> bool:
        """
        判断节点是否可以执行
        
        可执行条件：
        1. 节点状态为 PENDING
        2. 所有子节点都已结束（COMPLETED/FAILED/SKIPPED）
        
        注意：
        - 执行顺序：叶子节点 → 根节点
        - 只检查自己的子节点，不检查其它依赖
        """
        if self._node_status.get(node_id) != NodeExecutionStatus.PENDING:
            return False
        
        dag_node = self.dag.nodes.get(node_id)
        if not dag_node:
            return False
        
        done_statuses = {NodeExecutionStatus.COMPLETED, NodeExecutionStatus.FAILED, NodeExecutionStatus.SKIPPED}
        
        # 只检查子节点是否都已结束
        for child_id in dag_node.child_ids:
            if self._node_status.get(child_id) not in done_statuses:
                return False
        
        return True

    def _get_executable_nodes(self) -> List[int]:
        """获取当前可执行的所有节点（DAG 调度）"""
        executable = []
        for node_id in self.tree.nodes:
            if self._can_execute_node(node_id):
                executable.append(node_id)
        
        # 如果没有可执行节点，输出诊断信息
        if not executable:
            pending_nodes = [nid for nid, s in self._node_status.items() if s == NodeExecutionStatus.PENDING]
            if pending_nodes:
                logger.warning(f"[DAG调度] 存在 {len(pending_nodes)} 个 PENDING 节点但无法执行，诊断信息:")
                for nid in pending_nodes[:10]:  # 显示前10个
                    node = self.tree.nodes.get(nid)
                    if node:
                        deps = node.dependencies or []
                        deps_status = {dep: self._node_status.get(dep).value if self._node_status.get(dep) else "unknown" for dep in deps}
                        pending_deps = [dep for dep in deps if self._node_status.get(dep) == NodeExecutionStatus.PENDING]
                        logger.warning(
                            f"  节点 [{nid}] {node.name}: "
                            f"deps={deps}, deps_status={deps_status}, pending_deps={pending_deps}"
                        )
        
        return executable

    def _collect_dependency_context(self, node_id: int) -> str:
        """
        Collect compact upstream evidence for the current node.

        Layered execution uses BFS layers as the main execution contract:
        - explicit dependencies remain usable as context hints
        - direct parent node output is preferred when available
        - otherwise the immediately previous analysis layer is used as upstream context
        """
        tree_node = self.tree.nodes.get(node_id)
        if not tree_node:
            return ""

        started = time.perf_counter()
        self._report_debug(f"collect_dependency_context start node={node_id}")
        context_parts: List[str] = []
        collected_ids: Set[int] = set()
        render_card_limit = self._read_int_env("EVIDENCE_DEP_CONTEXT_CARD_LIMIT", default=20)
        if render_card_limit <= 0:
            render_card_limit = 20
        current_query_text = " ".join(
            [
                str(tree_node.name or "").strip(),
                str(tree_node.instruction or "").strip(),
            ]
        ).strip()
        evidence_enabled = self._evidence_persist_enabled()
        notes_map = self.evidence_store.load_notes_map() if evidence_enabled else {}
        self._report_debug(
            "collect_dependency_context notes_loaded "
            f"evidence_enabled={evidence_enabled} notes={len(notes_map or {})}"
        )

        def _add_record_context(label: str, record: NodeExecutionRecord) -> str:
            record_started = time.perf_counter()
            self._report_debug(
                "collect_dependency_context render_record start "
                f"node={record.node_id} label={label!r}"
            )
            block = [f"### {label} Evidence Card [{record.node_id}] {record.node_name}"]
            if record.task_type:
                block.append(f"- Task Type: {record.task_type.value}")

            note_ids = self._record_note_ids(record)
            selected_note_ids = note_ids
            self._report_debug(
                "collect_dependency_context record_notes "
                f"node={record.node_id} note_ids={len(note_ids)} limit={render_card_limit}"
            )
            if evidence_enabled and len(note_ids) > render_card_limit:
                try:
                    reranked = self.evidence_store.rerank_note_ids(
                        note_ids,
                        query_text=current_query_text,
                        top_k=render_card_limit,
                    )
                    selected_note_ids = reranked or note_ids[:render_card_limit]
                except Exception as e:
                    logger.warning(
                        "Evidence rerank failed for node [%s], fallback to insertion order: %s",
                        record.node_id,
                        e,
                    )
                    selected_note_ids = note_ids[:render_card_limit]
            else:
                selected_note_ids = note_ids[:render_card_limit]

            rendered_note_count = 0
            for note_id in selected_note_ids:
                note = notes_map.get(note_id)
                if not note or not isinstance(note, dict):
                    continue
                note_started = time.perf_counter()
                rendered_note_count += 1
                title = self._trim_text(str(note.get("title", "")).strip(), max_chars=180) or "Evidence Card"
                claim = self._trim_text(str(note.get("claim", "")).strip(), max_chars=1200)
                summary = self._trim_text(str(note.get("summary", "")).strip(), max_chars=800)
                quality_score = note.get("quality_score")
                self._report_debug(
                    "collect_dependency_context render_note done "
                    f"record={record.node_id} note={note_id} "
                    f"elapsed={time.perf_counter() - note_started:.2f}s"
                )

                block.append(f"- Card `{note_id}`: {title}")
                if claim:
                    block.append(f"  - Claim: {claim}")
                if summary:
                    block.append(f"  - Summary: {summary}")
                if quality_score is not None:
                    block.append(f"  - Quality Score: {quality_score}")

                sources = note.get("sources") or []
                source_lines: List[str] = []
                for src in sources[:10]:
                    if not isinstance(src, dict):
                        continue
                    path = str(src.get("path", "")).strip()
                    url = str(src.get("url", "")).strip()
                    if not path and not url:
                        continue
                    kind = str(src.get("kind", "")).strip()
                    tier = str(src.get("source_tier", "")).strip()
                    prefix = "/".join([x for x in (kind, tier) if x]) or "source"
                    source_lines.append(f"{prefix}: {path or url}")
                if source_lines:
                    block.append("  - Sources:")
                    for line in source_lines:
                        block.append(f"    - {line}")

            if rendered_note_count == 0:
                fallback_summary = (
                    self._trim_text(record.code_description, max_chars=1200)
                    or self._trim_text(record.text_response, max_chars=1200)
                    or self._trim_text(record.visualization_analysis, max_chars=1200)
                    or self._trim_text(record.code_output, max_chars=1200)
                )
                if note_ids:
                    block.append(f"- Evidence Note IDs: {', '.join(f'`{nid}`' for nid in note_ids[:8])}")
                if fallback_summary:
                    block.append(f"- Summary: {fallback_summary}")

            if record.generated_files:
                image_files = [
                    f for f in record.generated_files
                    if f.lower().endswith((".png", ".jpg", ".jpeg", ".svg", ".pdf"))
                ]
                if image_files:
                    block.append("- Available Figures (for citation):")
                    for img in image_files:
                        block.append(f"  - {img}")
                non_image_files = [
                    f for f in record.generated_files
                    if f.lower().endswith((".png", ".jpg", ".jpeg", ".svg", ".pdf")) is False
                ]
                if non_image_files:
                    block.append(f"- Artifacts: {', '.join(non_image_files[:8])}")
            rendered = "\n".join(block)
            self._report_debug(
                "collect_dependency_context render_record done "
                f"node={record.node_id} rendered_notes={rendered_note_count} "
                f"chars={len(rendered)} elapsed={time.perf_counter() - record_started:.2f}s"
            )
            return rendered

        candidate_ids: List[int] = []

        # Explicit dependencies first.
        for dep_id in (tree_node.dependencies or []):
            try:
                candidate_ids.append(int(dep_id))
            except (TypeError, ValueError):
                continue

        # Parent node from the BFS tree often carries the most relevant upstream intent.
        if tree_node.parent_id is not None:
            candidate_ids.append(int(tree_node.parent_id))

        # Fall back to the immediately previous analysis layer.
        current_layer = self._node_layer_index(tree_node)
        if current_layer > 0:
            for candidate_id, candidate_node in self.tree.nodes.items():
                if int(candidate_id) == int(node_id):
                    continue
                if self._normalized_task_type_text(candidate_node) == "report":
                    continue
                if self._node_layer_index(candidate_node) == current_layer - 1:
                    candidate_ids.append(int(candidate_id))

        self._report_debug(
            "collect_dependency_context candidates "
            f"node={node_id} candidate_ids={candidate_ids}"
        )

        for upstream_id in candidate_ids:
            if upstream_id in collected_ids:
                continue
            record = self._node_records.get(upstream_id)
            if record and record.status == NodeExecutionStatus.COMPLETED:
                collected_ids.add(upstream_id)
                label = "Dependency Task" if upstream_id in (tree_node.dependencies or []) else "Upstream Task"
                context_parts.append(_add_record_context(label, record))

        context = "\n\n".join(context_parts)
        self._report_debug(
            "collect_dependency_context done "
            f"node={node_id} collected={sorted(collected_ids)} "
            f"chars={len(context)} elapsed={time.perf_counter() - started:.2f}s"
        )
        return context

    def _scan_generated_file_states(self) -> Dict[str, int]:
        """
        Scan generated files and return path -> mtime_ns.
        Includes root files under output_dir and files in output_dir/results.
        """
        states: Dict[str, int] = {}

        for f in self.output_dir.iterdir():
            if not f.is_file():
                continue
            if f.name.strip().lower() in self._known_input_filenames:
                continue
            try:
                states[f.name] = int(f.stat().st_mtime_ns)
            except Exception:
                states[f.name] = 0

        results_dir = self.output_dir / "results"
        if results_dir.exists():
            for f in results_dir.iterdir():
                if not f.is_file():
                    continue
                relative_path = f"results/{f.name}"
                try:
                    states[relative_path] = int(f.stat().st_mtime_ns)
                except Exception:
                    states[relative_path] = 0
        return states

    def _build_report_binding_upstream_summary(self, dep_id: int) -> Dict[str, Any]:
        node = self.tree.nodes.get(dep_id)
        record = self._node_records.get(dep_id)
        summary_text = None
        generated_files: List[str] = []
        status_text = None
        task_type_text = None
        if record:
            status_text = (
                record.status.value
                if isinstance(record.status, NodeExecutionStatus)
                else str(record.status or "").strip() or None
            )
            task_type_text = (
                record.task_type.value
                if isinstance(record.task_type, TaskType)
                else str(record.task_type or "").strip() or None
            )
            generated_files = list(record.generated_files or [])
            summary_text = (
                self._trim_text(record.text_response, max_chars=320)
                or self._trim_text(record.visualization_analysis, max_chars=320)
                or self._trim_text(record.code_output, max_chars=320)
                or self._trim_text(record.code_description, max_chars=320)
            )
        if not summary_text:
            summary_text = self._trim_text(
                str(getattr(node, "instruction", "") or getattr(node, "name", "") or "").strip(),
                max_chars=200,
            )
        return {
            "node_id": int(dep_id),
            "node_name": str(getattr(node, "name", "") or "").strip(),
            "task_type": task_type_text,
            "status": status_text,
            "summary": summary_text,
            "generated_files": list(generated_files[:8]),
            "artifact_count": len(generated_files),
        }

    def _build_report_binding_metadata(self, *, node_id: int, node: PlanNode) -> Dict[str, Any]:
        upstream_node_ids = [
            int(dep_id)
            for dep_id in (node.dependencies or [])
            if isinstance(dep_id, int) or str(dep_id).isdigit()
        ]
        upstream_node_summaries = [
            self._build_report_binding_upstream_summary(int(dep_id))
            for dep_id in upstream_node_ids
        ]
        return {
            "plan_id": int(self.plan_id),
            "plan_title": str(getattr(self.tree, "title", "") or "").strip(),
            "report_node_id": int(node_id),
            "report_node_name": str(node.name or "").strip(),
            "task_title": str(node.name or "").strip(),
            "upstream_node_ids": upstream_node_ids,
            "upstream_node_summaries": upstream_node_summaries,
        }

    def _execute_single_node(
        self,
        node_id: int,
        *,
        force_task_type_override: Optional[str] = None,
    ) -> NodeExecutionRecord:
        return self.node_execution_service.execute_node(
            node_id,
            force_task_type_override=force_task_type_override,
        )

    def _analysis_layer_concurrency(self) -> int:
        configured = max(1, int(get_executor_settings().dag_concurrency))
        backend = ""
        try:
            backend = str(self.task_executor._resolve_code_executor_backend() or "").strip().lower()
        except Exception:
            backend = ""
        if backend != "acpx":
            return configured
        raw = str(os.getenv("PLAN_EXECUTOR_ACPX_CONCURRENCY", "") or "").strip()
        if raw:
            try:
                return max(1, int(raw))
            except (TypeError, ValueError):
                pass
        return 1

    async def _run_layer_nodes(self, node_ids: List[int]) -> Dict[int, bool]:
        max_concurrency = self._analysis_layer_concurrency()
        semaphore = asyncio.Semaphore(max_concurrency)

        async def _run_one(node_id: int) -> tuple[int, bool]:
            async with semaphore:
                if self._node_status.get(node_id) != NodeExecutionStatus.PENDING:
                    return node_id, False
                try:
                    await asyncio.to_thread(
                        self._execute_single_node,
                        int(node_id),
                        force_task_type_override=TaskType.ANALYSIS.value,
                    )
                    return node_id, True
                except Exception:
                    logger.exception(
                        "Layered analysis node failed with unhandled exception: plan_id=%s node_id=%s",
                        self.plan_id,
                        node_id,
                    )
                    self._mark_node_execution_failure(
                        int(node_id),
                        error_message="Unhandled exception during layered analysis execution.",
                    )
                    return node_id, True

        results = await asyncio.gather(*[_run_one(int(node_id)) for node_id in node_ids])
        return {node_id: progress for node_id, progress in results}

    def _finalize_plan_execution_result(
        self,
        *,
        started_at: str,
        attempt_id: str,
    ) -> PlanExecutionResult:
        counts = {
            "completed": 0,
            "failed": 0,
            "skipped": 0,
            "pending": 0,
        }
        for value in self._node_status.values():
            if value == NodeExecutionStatus.COMPLETED:
                counts["completed"] += 1
            elif value == NodeExecutionStatus.FAILED:
                counts["failed"] += 1
            elif value == NodeExecutionStatus.SKIPPED:
                counts["skipped"] += 1
            else:
                counts["pending"] += 1

        completed_at = datetime.now().isoformat()
        duration_seconds = self._calc_duration_seconds(started_at, completed_at)
        self._append_evidence_report_sections()
        self._finalize_analysis_report(
            counts["completed"],
            counts["failed"],
            counts["skipped"],
            started_at,
            completed_at,
            duration_seconds,
        )
        result = PlanExecutionResult(
            plan_id=self.plan_id,
            plan_title=self.tree.title,
            success=(counts["failed"] == 0 and counts["pending"] == 0),
            total_nodes=len(self.tree.nodes),
            completed_nodes=counts["completed"],
            failed_nodes=counts["failed"],
            skipped_nodes=counts["skipped"],
            node_records=dict(self._node_records),
            all_generated_files=list(dict.fromkeys(self._all_generated_files)),
            report_path=str(self._analysis_report_path),
            started_at=started_at,
            completed_at=completed_at,
            duration_seconds=duration_seconds,
            trace_id=self.trace_id,
            attempt_id=attempt_id,
            metrics={},
        )
        return result

    def execute_analysis_layers(self, *, finalize: bool = True) -> PlanExecutionResult:
        """Execute only analysis nodes, layer by layer."""
        attempt_id = new_attempt_id('plan_analysis_layers')
        started_at = datetime.now().isoformat()
        self._initialize_node_status(preserve_existing=False)
        report_node_id = self._report_node_id
        if report_node_id is not None:
            self._node_status[int(report_node_id)] = NodeExecutionStatus.PENDING

        with trace_context(trace_id=self.trace_id, attempt_id=attempt_id, span='plan.execute_analysis_layers'):
            layer_failed = False
            for layer_index, node_ids in self._analysis_layers.items():
                pending_ids = [int(node_id) for node_id in node_ids if self._node_status.get(int(node_id)) == NodeExecutionStatus.PENDING]
                if not pending_ids:
                    continue
                if layer_failed:
                    break
                logger.info(
                    "Executing analysis layer %s for plan_id=%s with %s nodes",
                    layer_index,
                    self.plan_id,
                    len(pending_ids),
                )
                asyncio.run(self._run_layer_nodes(pending_ids))
                layer_failed = any(self._node_status.get(int(node_id)) == NodeExecutionStatus.FAILED for node_id in pending_ids)

            if layer_failed:
                for later_node_ids in self._analysis_layers.values():
                    for node_id in later_node_ids:
                        if self._node_status.get(int(node_id)) == NodeExecutionStatus.PENDING:
                            self._node_status[int(node_id)] = NodeExecutionStatus.SKIPPED
                if report_node_id is not None and self._node_status.get(int(report_node_id)) == NodeExecutionStatus.PENDING:
                    self._node_status[int(report_node_id)] = NodeExecutionStatus.SKIPPED

        if finalize:
            return self._finalize_plan_execution_result(started_at=started_at, attempt_id=attempt_id)
        return PlanExecutionResult(
            plan_id=self.plan_id,
            plan_title=self.tree.title,
            success=not any(status == NodeExecutionStatus.FAILED for status in self._node_status.values()),
            total_nodes=len(self.tree.nodes),
            completed_nodes=sum(1 for status in self._node_status.values() if status == NodeExecutionStatus.COMPLETED),
            failed_nodes=sum(1 for status in self._node_status.values() if status == NodeExecutionStatus.FAILED),
            skipped_nodes=sum(1 for status in self._node_status.values() if status == NodeExecutionStatus.SKIPPED),
            node_records=dict(self._node_records),
            all_generated_files=list(dict.fromkeys(self._all_generated_files)),
            report_path=str(self._analysis_report_path),
            started_at=started_at,
            completed_at=None,
            duration_seconds=None,
            trace_id=self.trace_id,
            attempt_id=attempt_id,
            metrics={},
        )

    def execute_report_only(
        self,
        *,
        report_node_id: Optional[int] = None,
        force_rerun: bool = True,
        finalize: bool = True,
    ) -> PlanExecutionResult:
        """Execute only the final report node using current or artifact-seeded state."""
        attempt_id = new_attempt_id('plan_report_only')
        started_at = datetime.now().isoformat()
        if not self._node_status:
            self._initialize_node_status(preserve_existing=False)
            self._seed_node_records_from_artifacts()

        target_node_id = self._resolve_report_node_id(report_node_id)
        if force_rerun or self._node_status.get(target_node_id) != NodeExecutionStatus.COMPLETED:
            self._node_status[target_node_id] = NodeExecutionStatus.PENDING
            self._node_records.pop(target_node_id, None)

        with trace_context(trace_id=self.trace_id, attempt_id=attempt_id, span='plan.execute_report_only'):
            self._execute_single_node(
                target_node_id,
                force_task_type_override=TaskType.REPORT.value,
            )
        if finalize:
            return self._finalize_plan_execution_result(started_at=started_at, attempt_id=attempt_id)
        return PlanExecutionResult(
            plan_id=self.plan_id,
            plan_title=self.tree.title,
            success=not any(status == NodeExecutionStatus.FAILED for status in self._node_status.values()),
            total_nodes=len(self.tree.nodes),
            completed_nodes=sum(1 for status in self._node_status.values() if status == NodeExecutionStatus.COMPLETED),
            failed_nodes=sum(1 for status in self._node_status.values() if status == NodeExecutionStatus.FAILED),
            skipped_nodes=sum(1 for status in self._node_status.values() if status == NodeExecutionStatus.SKIPPED),
            node_records=dict(self._node_records),
            all_generated_files=list(dict.fromkeys(self._all_generated_files)),
            report_path=str(self._analysis_report_path),
            started_at=started_at,
            completed_at=None,
            duration_seconds=None,
            trace_id=self.trace_id,
            attempt_id=attempt_id,
            metrics={},
        )

    def execute(self) -> PlanExecutionResult:
        """Execute analysis layers first, then the final report node."""
        attempt_id = new_attempt_id('plan_execute')
        started_at = datetime.now().isoformat()
        with trace_context(trace_id=self.trace_id, attempt_id=attempt_id, span='plan.execute'):
            analysis_result = self.execute_analysis_layers(finalize=False)
            if analysis_result.failed_nodes == 0 and self._report_node_id is not None:
                self.execute_report_only(
                    report_node_id=self._report_node_id,
                    force_rerun=True,
                    finalize=False,
                )
        return self._finalize_plan_execution_result(started_at=started_at, attempt_id=attempt_id)

    def _finalize_analysis_report(
        self,
        completed: int,
        failed: int,
        skipped: int,
        started_at: str,
        completed_at: str,
        duration_seconds: Optional[float]
    ):
        """完成分析报告，添加执行总结"""
        summary = f"""
## Execution Summary

| Metric | Value |
|--------|-------|
| Total Tasks | {len(self.tree.nodes)} |
| Completed | {completed} |
| Failed | {failed} |
| Skipped | {skipped} |

**Started At**: {started_at}
**Completed At**: {completed_at}
**Duration**: {self._format_duration(duration_seconds)}
"""
        with open(self._analysis_report_path, 'a', encoding='utf-8') as f:
            f.write(summary)


# ============================================================
# 便捷函数
# ============================================================

def execute_plan(
    plan_id: int,
    data_file_paths: List[str],
    output_dir: str = "./results",
    **kwargs
) -> PlanExecutionResult:
    """
        plan_id: 计划ID
        data_file_paths: 数据文件路径列表（也支持单个路径字符串）
        output_dir: 输出目录
        **kwargs: 传递给 PlanExecutorInterpreter 的其他参数
    """
    executor = PlanExecutorInterpreter(
        plan_id=plan_id,
        data_file_paths=data_file_paths,
        output_dir=output_dir,
        **kwargs
    )
    return executor.execute()
