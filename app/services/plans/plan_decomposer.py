# noqa: D401 - module-level documentation handled in docs/decompose_task_plan.md
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, Iterable, List, Optional, Tuple

from pydantic import BaseModel, Field

from ...config.decomposer_config import DecomposerSettings, get_decomposer_settings
from ...repository.plan_repository import PlanRepository
from ...utils import parse_json_obj, run_async
from .plan_models import PlanNode, PlanTree
from ..llm.decomposer_service import (
    DecompositionChild,
    PlanDecomposerLLMService,
)
from ..foundation.tools import execute_tool

logger = logging.getLogger(__name__)
VIRTUAL_ROOT_NODE_ID = 0


def _log_job(level: str, message: str, metadata: Optional[Dict[str, Any]] = None) -> None:
    try:
        from .decomposition_jobs import log_job_event
    except Exception:  # pragma: no cover - defensive
        return
    log_job_event(level, message, metadata)


@dataclass
class QueueItem:
    node_id: int
    relative_depth: int


class DecompositionResult(BaseModel):
    plan_id: int
    mode: str
    root_node_id: int = VIRTUAL_ROOT_NODE_ID
    processed_nodes: List[int] = Field(default_factory=list)
    created_tasks: List[PlanNode] = Field(default_factory=list)
    failed_nodes: List[int] = Field(default_factory=list)
    stopped_reason: Optional[str] = None
    stats: Dict[str, Any] = Field(default_factory=dict)


class SearchDecision(BaseModel):
    use_search: bool = False
    query: Optional[str] = None


class DecompositionPromptBuilder:
    """Compose prompts for the decomposition LLM without sharing chat history."""

    SYSTEM_HEADER = (
        "You are a task planning assistant. You must return valid JSON that matches "
        "the provided schema. Decompose the target work item into direct child tasks only."
    )

    def build(
        self,
        *,
        plan: PlanTree,
        node: Optional[PlanNode],
        outline: str,
        web_context: Optional[str],
        mode: str,
        settings: DecomposerSettings,
        depth: int,
        max_depth: int,
    ) -> str:
        if node is None:
            node_title = plan.title
            node_instruction = plan.description or ""
            node_path = "/"
            node_children = []
        else:
            node_title = node.name
            node_instruction = node.instruction or ""
            node_path = node.path or f"/{node.id}"
            node_children = self._summarise_children(plan, node.id)

        constraints = {
            "mode": mode,
            "target_node_path": node_path,
            "current_depth": depth,
            "max_depth": max_depth,
            "min_children": settings.min_children,
            "max_children": settings.max_children,
            "stop_on_empty": settings.stop_on_empty,
        }

        prompt = [
            self.SYSTEM_HEADER,
            "\n=== PLAN OVERVIEW ===",
            outline or "(empty plan)",
        ]
        if web_context:
            prompt.extend(
                [
                    "\n=== WEB CONTEXT ===",
                    web_context,
                ]
            )
        prompt.extend(
            [
                "\n=== TARGET NODE ===",
                f"Name: {node_title}",
                f"Instruction: {node_instruction}",
                f"Existing children count: {len(node_children)}",
                *node_children,
                "\n=== CONSTRAINTS ===",
                self._format_constraints(constraints),
                "\n=== RESPONSE FORMAT ===",
                "{",
                '  "target_node_id": <int or null>,',
                '  "mode": "plan_bfs" | "single_node",',
                '  "should_stop": <true|false>,',
                '  "reason": "<optional string>",',
                '  "children": [',
                "    {",
                '      "name": "<task name>",',
                '      "instruction": "<execution details>",',
                '      "expected_output": "<what success should produce>",',
                '      "task_type": "analysis (default)",',
                '      "analysis_mode": "general|visualization",',
                '      "plot_family": "<optional scatter|volcano|embedding|comparison|ranked-comparison|line|heatmap|confusion-matrix|distribution|calibration|effect-size|pathway-network|composition|missingness|coverage|quality-control|network|circos|composite>",',
                '      "visual_goal": "<optional visualization goal>",',
                '      "visualization_role": "<optional data-overview|core-result|quality-control|ranking|uncertainty|mechanism|supporting-evidence>",',
                '      "figure_budget": <optional integer 1-3>,',
                '      "figure_intent": "<optional concise reason this figure pack belongs in the final report>",',
                '      "complex_visual_type": "<optional matrix-link-composite|circos|chord|network|pathway-network|sankey|alluvial|parallel-sets|clustered-matrix|upset|hierarchy|multivariate|spatial-genomic-track|temporal-flow|composite>",',
                '      "complex_visual_required": <optional true|false>,',
                '      "complex_visual_rationale": "<optional concise data-grounded reason>",',
                '      "uses_upstream_structured_artifacts": <true|false|null>,',
                '      "dependencies": [<int>],',
                '      "leaf": <true|false>,',
                '      "context": {',
                '         "combined": "<optional summary>",',
                '         "sections": [',
                '             {',
                '                 "title": "<section title>",',
                '                 "content": "<section details>"',
                '             }',
                '         ],',
                '         "meta": {',
                '             "<key>": "<value>"',
                '         }',
                "      }",
                "    }",
                "  ]",
                "}",
                "\n=== TASK TYPES ===",
                "Use task_type='analysis' for all generated child tasks.",
                "- analysis: Data processing, reasoning, summarization, visualization, or computation tasks.",
                "- report: Reserved for the system-injected final reporting step; do not emit it here.",
                "- analysis_mode: Use `visualization` only when the child task's primary deliverable is one or more reportable figure artifacts; otherwise use `general`.",
                "- Data loading, parsing, harmonization, integration, and table-building tasks must use `analysis_mode=\"general\"` even if downstream tasks will visualize their outputs.",
                "- plot_family: Provide it for visualization tasks when a suitable family is clear from the data and task intent.",
                "- visualization_role: Use data-overview for cohort/input summaries, core-result for primary findings, quality-control for missingness/filtering/diagnostics, ranking for top entities/pathways/features, uncertainty for confidence/error/calibration, mechanism for networks/pathways, and supporting-evidence otherwise.",
                "- figure_budget: Use 1 for a single focused chart, 2 for paired primary/supporting views, and 3 only when a compact figure pack is clearly useful.",
                "\n=== VISUAL COVERAGE CONTRACT ===",
                "- For broad scientific data-analysis plans, include 2-4 visualization-oriented analysis tasks across the BFS plan when data support it.",
                "- Do not wait for the final report step to invent figures; visualization tasks should create structured, reusable evidence artifacts before reporting.",
                "- Prefer diverse figure roles over many variants of the same chart: data overview, primary result, ranking/comparison, and quality/uncertainty are usually better than repeated bar plots.",
                "- A visualization task may depend on an upstream computation task and should usually set `uses_upstream_structured_artifacts=true`.",
                "- If README.md mandates specific figures, preserve those exactly, then add only clearly useful companion visuals.",
                "- When the data support it, include at least one genuinely complex visualization task and set `complex_visual_required=true` with `complex_visual_type`.",
                "- Complex visualizations include: matrix-link-composite (matrix/correlation heatmap plus arcs or links), circos/chord, network/pathway-network, sankey/alluvial/parallel-sets, clustered-matrix with dendrogram or annotation tracks, UpSet/set-overlap, hierarchy (treemap/sunburst/circle packing/tree), multivariate (parallel coordinates/radar/bubble matrix), spatial/genomic-track, and temporal-flow/stream/timeline-with-dependencies.",
                "- Ordinary grouped comparisons, bar charts, line charts, boxplots, scatterplots, violins, lollipop charts, and simple small multiples do not count as complex visualizations by themselves.",
                "- Never invent network edges, genomic sectors, hierarchy, set memberships, or flow transitions just to satisfy the complex-visual requirement; if unsupported, use ordinary visualization tasks and explain the limitation.",
                "\n=== GLOBAL FIGURE STYLE CONTRACT ===",
                "- Use a low-saturation cool-toned scientific color style, with only one restrained warm accent color for highlighting key results.",
                "- Avoid rainbow palettes, neon colors, highly saturated colors, and decorative color schemes.",
                "",
                "Example:",
                '  "task_type": "analysis"',
                "",
                "\nSTRICT REQUIREMENTS:",
                "- The entire response must be valid JSON (no comments, no trailing commas, no Markdown code fences).",
                "- `children` must be an array. Each child must include `name`, `instruction`, `expected_output`, `dependencies`, `leaf`, and `context`.",
                "- Every child must include `analysis_mode`. Use `visualization` only for tasks expected to write figure artifacts.",
                "- `context.sections` must be an array of JSON objects, never strings. Every object must provide `title` and `content` keys.",
                "- Use empty arrays (`[]`) or empty objects (`{}`) when there is no data.",
                "- Do not invent additional top-level keys beyond this schema.",
                "- **IMPORTANT**: All generated child tasks must use `task_type=\"analysis\"`.",
                "- If `current_depth` is greater than or equal to `max_depth`, every child must be directly executable and set `leaf=true`; do not emit broad umbrella tasks that require another decomposition pass.",
                "- Ground every task in the README, preflight file profile, observed file names, or observed column names. Do not invent tools, datasets, algorithms, cohorts, or comparisons that are not explicitly present.",
                "- If only one alternative tool or comparator appears in the data profile, name only that comparator; do not add examples like \"etc.\" or unrelated tools.",
                "- Respect table-level field availability. If a comparator or score column appears only in one file/table, limit that sub-analysis to that file/table and make other datasets DeepPL-vs-paper/replication-only instead of requiring the missing comparator.",
                f"- Aim to produce between {settings.min_children} and {settings.max_children} well-scoped child tasks when the work warrants it.",
                f"- Returning fewer than {settings.min_children} children is acceptable only if the task is inherently small; explain via `reason` when doing so.",
                "\nOnly return JSON. Do not wrap the response in Markdown code fences.",
            ]
        )
        return "\n".join(prompt)

    def _summarise_children(self, plan: PlanTree, node_id: int) -> List[str]:
        summaries: List[str] = []
        for child_id in plan.children_ids(node_id):
            child = plan.nodes.get(child_id)
            if not child:
                continue
            instruction = (child.instruction or "").strip()
            if len(instruction) > 80:
                instruction = instruction[:77] + "..."
            summaries.append(f"- [{child.id}] {child.name} :: {instruction}")
        return summaries

    def _format_constraints(self, data: Dict[str, Any]) -> str:
        return "\n".join(f"- {key}: {value}" for key, value in data.items())


class PlanDecomposer:
    """High-level façade orchestrating BFS task decomposition."""

    SEARCH_DECISION_HEADER = (
        "You are a search decision assistant. Decide whether web search is required "
        "to decompose the target node into actionable subtasks. Return only JSON."
    )

    def __init__(
        self,
        *,
        repo: Optional[PlanRepository] = None,
        llm_service: Optional[PlanDecomposerLLMService] = None,
        settings: Optional[DecomposerSettings] = None,
    ) -> None:
        self._repo = repo or PlanRepository()
        self._settings = settings or get_decomposer_settings()
        self._llm = llm_service or PlanDecomposerLLMService(settings=self._settings)
        self._prompt_builder = DecompositionPromptBuilder()

    @property
    def settings(self) -> DecomposerSettings:
        return self._settings

    def _build_search_decision_prompt(
        self,
        *,
        plan: PlanTree,
        node: Optional[PlanNode],
        outline: str,
        depth: int,
        max_depth: int,
    ) -> str:
        if node is None:
            node_title = plan.title
            node_instruction = plan.description or ""
            node_path = "/"
            node_children: List[str] = []
        else:
            node_title = node.name
            node_instruction = node.instruction or ""
            node_path = node.path or f"/{node.id}"
            node_children = self._prompt_builder._summarise_children(plan, node.id)

        prompt = [
            self.SEARCH_DECISION_HEADER,
            "\n=== PLAN OVERVIEW ===",
            outline or "(empty plan)",
            "\n=== TARGET NODE ===",
            f"Name: {node_title}",
            f"Instruction: {node_instruction}",
            f"Path: {node_path}",
            f"Depth: {depth} (max {max_depth})",
            f"Existing children count: {len(node_children)}",
            *node_children,
            "\n=== RESPONSE FORMAT ===",
            "{",
            '  "use_search": <true|false>,',
            '  "query": "<string>"',
            "}",
            "\nSTRICT REQUIREMENTS:",
            "- Return only valid JSON (no Markdown, no extra keys).",
            "- Use search only if external info is needed to decompose the node.",
            "- If use_search is false, set query to an empty string.",
            "- Keep query concise (<= 120 characters).",
        ]
        return "\n".join(prompt)

    @staticmethod
    def _parse_search_decision(raw: Any) -> SearchDecision:
        text = "" if raw is None else str(raw)
        parsed = parse_json_obj(text)
        if not isinstance(parsed, dict):
            return SearchDecision(use_search=False, query=None)
        use_search = bool(parsed.get("use_search"))
        query_raw = parsed.get("query")
        query = str(query_raw).strip() if query_raw is not None else ""
        if not use_search or not query:
            return SearchDecision(use_search=False, query=None)
        if len(query) > 120:
            query = query[:120].strip()
        return SearchDecision(use_search=True, query=query)

    @staticmethod
    def _format_web_context(payload: Dict[str, Any]) -> Tuple[str, int, Optional[str]]:
        summary = str(payload.get("response") or payload.get("answer") or "").strip()
        results = payload.get("results") or []
        if not isinstance(results, list):
            results = []
        provider = payload.get("provider")

        lines: List[str] = []
        if summary:
            lines.append(f"Summary: {summary}")
        if results:
            lines.append("Sources:")
            for item in results[:5]:
                if not isinstance(item, dict):
                    continue
                title = str(item.get("title") or "source").strip()
                url = str(item.get("url") or "").strip()
                snippet = str(item.get("snippet") or "").strip()
                line = f"- {title}"
                if url:
                    line += f" | {url}"
                if snippet:
                    line += f" | {snippet}"
                lines.append(line)

        return "\n".join(lines).strip(), len(results), provider

    def _apply_web_context(
        self,
        *,
        plan_id: int,
        node: Optional[PlanNode],
        tree: PlanTree,
        context: str,
        query: str,
        provider: Optional[str],
        results_count: int,
    ) -> None:
        if node is None or not context:
            return
        sections = list(node.context_sections or [])
        sections.append({"title": "web_search", "content": context})
        meta = dict(node.context_meta or {})
        meta["web_search"] = {
            "query": query,
            "provider": provider,
            "results_count": results_count,
        }
        updated = self._repo.update_task(
            plan_id,
            node.id,
            context_sections=sections,
            context_meta=meta,
        )
        tree.nodes[updated.id] = updated

    def run_plan(
        self,
        plan_id: int,
        *,
        max_depth: Optional[int] = None,
        node_budget: Optional[int] = None,
        allow_web_search: Optional[bool] = None,
    ) -> DecompositionResult:
        """Decompose an entire plan by traversing from the plan root."""
        tree = self._repo.get_plan_tree(plan_id)
        queue: Deque[QueueItem] = deque()
        if tree.is_empty():
            # Use 0 to represent virtual plan root; persisted parent_id is still NULL.
            queue.append(QueueItem(node_id=VIRTUAL_ROOT_NODE_ID, relative_depth=0))
        else:
            for root_id in tree.root_node_ids():
                queue.append(QueueItem(node_id=root_id, relative_depth=0))
        root_reference = queue[0].node_id if queue else VIRTUAL_ROOT_NODE_ID
        return self._process_queue(
            plan_id,
            tree=tree,
            mode="plan_bfs",
            queue=queue,
            max_depth=max_depth if max_depth is not None else self._settings.max_depth,
            node_budget=node_budget
            if node_budget is not None
            else self._settings.total_node_budget,
            root_reference=root_reference,
            allow_web_search=allow_web_search,
        )

    def decompose_node(
        self,
        plan_id: int,
        node_id: int,
        *,
        expand_depth: Optional[int] = 1,
        node_budget: Optional[int] = None,
        allow_existing_children: Optional[bool] = None,
        allow_web_search: Optional[bool] = None,
    ) -> DecompositionResult:
        """Decompose a specific node and optionally continue BFS under it."""
        tree = self._repo.get_plan_tree(plan_id)
        if node_id not in tree.nodes:
            raise ValueError(f"Task {node_id} not found in plan {plan_id}")
        depth_limit = (
            expand_depth if expand_depth is not None else self._settings.max_depth
        )
        queue: Deque[QueueItem] = deque([QueueItem(node_id=node_id, relative_depth=0)])
        root_reference = node_id
        return self._process_queue(
            plan_id,
            tree=tree,
            mode="single_node",
            queue=queue,
            max_depth=depth_limit,
            node_budget=node_budget
            if node_budget is not None
            else self._settings.total_node_budget,
            override_allow_existing_children=allow_existing_children,
            root_reference=root_reference,
            allow_web_search=allow_web_search,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _process_queue(
        self,
        plan_id: int,
        *,
        tree: PlanTree,
        mode: str,
        queue: Deque[QueueItem],
        max_depth: int,
        node_budget: int,
        override_allow_existing_children: Optional[bool] = None,
        root_reference: int = VIRTUAL_ROOT_NODE_ID,
        allow_web_search: Optional[bool] = None,
    ) -> DecompositionResult:
        processed: List[int] = []
        created_nodes: List[PlanNode] = []
        failed: List[int] = []
        outline_cache = tree.to_outline(max_depth=5, max_nodes=80)
        budget_remaining = max(node_budget, 0)
        llm_calls = 0
        stopped_reason: Optional[str] = None

        if budget_remaining == 0:
            return DecompositionResult(
                plan_id=plan_id,
                mode=mode,
                root_node_id=root_reference,
                processed_nodes=processed,
                created_tasks=created_nodes,
                failed_nodes=failed,
                stopped_reason="node_budget_exhausted",
                stats={
                    "node_budget": node_budget,
                    "consumed_budget": 0,
                    "queue_remaining": len(queue),
                    "llm_calls": 0,
                },
            )
        allow_existing = (
            self._settings.allow_existing_children
            if override_allow_existing_children is None
            else override_allow_existing_children
        )
        effective_allow_web_search = (
            self._settings.enable_web_search
            if allow_web_search is None
            else allow_web_search
        )

        while queue and budget_remaining > 0:
            current = queue.popleft()
            if current.relative_depth > max_depth:
                continue

            node = (
                tree.nodes.get(current.node_id)
                if current.node_id != VIRTUAL_ROOT_NODE_ID
                else None
            )
            if (
                not allow_existing
                and node is not None
                and tree.children_ids(node.id)
            ):
                logger.debug(
                    "Skip node %s because children already exist and allow_existing=False",
                    node.id,
                )
                _log_job(
                    "debug",
                    "Skipped node because it already has children",
                    {"node_id": node.id, "allow_existing_children": allow_existing},
                )
                continue

            print(f"[run_plan] Decomposing node {current.node_id} at depth {current.relative_depth} (queue={len(queue)}, budget={budget_remaining})")
            
            _log_job(
                "info",
                "Preparing to decompose node",
                {
                    "node_id": current.node_id,
                    "depth": current.relative_depth,
                    "queue_remaining": len(queue),
                    "budget_remaining": budget_remaining,
                },
            )
            web_context: Optional[str] = None
            if effective_allow_web_search and hasattr(self._llm, "decide_search"):
                decision_prompt = self._build_search_decision_prompt(
                    plan=tree,
                    node=node,
                    outline=outline_cache,
                    depth=current.relative_depth,
                    max_depth=max_depth,
                )
                try:
                    raw_decision = self._llm.decide_search(decision_prompt)
                except Exception as exc:  # pragma: no cover - defensive
                    logger.exception(
                        "Search decision failed for node %s: %s",
                        current.node_id,
                        exc,
                    )
                    _log_job(
                        "error",
                        "Search decision LLM call failed",
                        {"node_id": current.node_id, "error": str(exc)},
                    )
                    raw_decision = ""

                decision = self._parse_search_decision(raw_decision)
                _log_job(
                    "info",
                    "Search decision evaluated",
                    {
                        "node_id": current.node_id,
                        "use_search": decision.use_search,
                        "query": decision.query or "",
                    },
                )
                if decision.use_search and decision.query:
                    try:
                        payload = run_async(
                            execute_tool(
                                "web_search",
                                query=decision.query,
                                max_results=5,
                            )
                        )
                    except Exception as exc:  # pragma: no cover - defensive
                        logger.exception(
                            "Web search failed for node %s: %s",
                            current.node_id,
                            exc,
                        )
                        _log_job(
                            "error",
                            "Web search failed",
                            {"node_id": current.node_id, "error": str(exc)},
                        )
                        payload = None

                    if isinstance(payload, dict) and payload.get("success", True):
                        web_context, results_count, provider = self._format_web_context(
                            payload
                        )
                        if web_context:
                            self._apply_web_context(
                                plan_id=plan_id,
                                node=node,
                                tree=tree,
                                context=web_context,
                                query=decision.query,
                                provider=provider,
                                results_count=results_count,
                            )
                        _log_job(
                            "info",
                            "Web search completed",
                            {
                                "node_id": current.node_id,
                                "query": decision.query,
                                "provider": provider,
                                "results_count": results_count,
                            },
                        )
                    elif isinstance(payload, dict):
                        _log_job(
                            "error",
                            "Web search returned failure",
                            {
                                "node_id": current.node_id,
                                "query": decision.query,
                                "error": payload.get("error"),
                            },
                        )
            elif effective_allow_web_search:
                _log_job(
                    "debug",
                    "Search decision skipped (unsupported LLM)",
                    {"node_id": current.node_id},
                )
            prompt = self._prompt_builder.build(
                plan=tree,
                node=node,
                outline=outline_cache,
                web_context=web_context,
                mode=mode,
                settings=self._settings,
                depth=current.relative_depth,
                max_depth=max_depth,
            )

            try:
                llm_result = self._llm.generate(prompt)
                llm_calls += 1
            except Exception as exc:  # pragma: no cover - defensive
                logger.exception("Decomposition failed for node %s: %s", current.node_id, exc)
                _log_job(
                    "error",
                    "LLM decomposition call failed",
                    {"node_id": current.node_id, "error": str(exc)},
                )
                failed.append(current.node_id)
                continue

            processed.append(current.node_id)

            children = self._trim_children(
                llm_result.children, self._settings.max_children
            )
            _log_job(
                "info",
                "LLM returned a decomposition payload",
                {
                    "node_id": current.node_id,
                    "children_count": len(children),
                    "should_stop": llm_result.should_stop,
                },
            )
            if not children:
                if llm_result.should_stop:
                    stopped_reason = llm_result.reason or "llm_requested_stop"
                    _log_job(
                        "info",
                        "LLM requested to stop decomposition",
                        {"node_id": current.node_id, "reason": stopped_reason},
                    )
                    break
                if self._settings.stop_on_empty:
                    stopped_reason = llm_result.reason or "empty_children"
                    _log_job(
                        "info",
                        "No new subtasks; stopping according to settings",
                        {"node_id": current.node_id, "reason": stopped_reason},
                    )
                    break
                continue

            for child in children:
                if budget_remaining <= 0:
                    break
                parent_id = (
                    None
                    if current.node_id == VIRTUAL_ROOT_NODE_ID
                    else current.node_id
                )
                new_node = self._create_child_node(
                    plan_id,
                    parent_id=parent_id,
                    child=child,
                    layer_index=current.relative_depth + 1,
                )
                budget_remaining -= 1
                created_nodes.append(new_node)
                self._update_tree_cache(tree, new_node)
                outline_cache = tree.to_outline(max_depth=5, max_nodes=80)
                
                print(f"  -> Created task [{new_node.id}] {new_node.name}")
                
                _log_job(
                    "info",
                    "Created child task node",
                    {
                        "parent_id": current.node_id,
                        "task_id": new_node.id,
                        "name": new_node.name,
                    },
                )
                if (
                    not child.leaf
                    and current.relative_depth + 1 <= max_depth
                    and budget_remaining > 0
                ):
                    queue.append(
                        QueueItem(
                            node_id=new_node.id,
                            relative_depth=current.relative_depth + 1,
                        )
                    )

            if llm_result.should_stop:
                stopped_reason = llm_result.reason or "llm_requested_stop"
                _log_job(
                    "info",
                    "LLM requested to stop further decomposition",
                    {"node_id": current.node_id, "reason": stopped_reason},
                )
                break

        if budget_remaining <= 0:
            stopped_reason = stopped_reason or "node_budget_exhausted"
            _log_job(
                "info",
                "Decomposition budget exhausted; stopping",
                {"node_budget": node_budget},
            )

        return DecompositionResult(
            plan_id=plan_id,
            mode=mode,
            root_node_id=root_reference,
            processed_nodes=processed,
            created_tasks=created_nodes,
            failed_nodes=failed,
            stopped_reason=stopped_reason,
            stats={
                "node_budget": node_budget,
                "consumed_budget": node_budget - budget_remaining,
                "queue_remaining": len(queue),
                "llm_calls": llm_calls,
            },
        )

    def _trim_children(
        self, children: Iterable[DecompositionChild], limit: int
    ) -> List[DecompositionChild]:
        return list(children)[: max(limit, 0)]

    def _create_child_node(
        self,
        plan_id: int,
        *,
        parent_id: Optional[int],
        child: DecompositionChild,
        layer_index: int,
    ) -> PlanNode:
        task_type = str(child.task_type or "").strip().lower()
        normalized_task_type = "report" if task_type == "report" else "analysis"
        metadata: Dict[str, Any] = {"task_type": normalized_task_type}
        if child.visualization_role:
            metadata["visualization_role"] = child.visualization_role
        if child.figure_budget is not None:
            metadata["figure_budget"] = int(child.figure_budget)
        if child.figure_intent:
            metadata["figure_intent"] = child.figure_intent
        if child.complex_visual_type:
            metadata["complex_visual_type"] = child.complex_visual_type
        if child.complex_visual_required is not None:
            metadata["complex_visual_required"] = bool(child.complex_visual_required)
        if child.complex_visual_rationale:
            metadata["complex_visual_rationale"] = child.complex_visual_rationale
        if str(child.analysis_mode or "").strip().lower() == "visualization":
            metadata["is_visualization"] = True
        node = self._repo.create_task(
            plan_id,
            name=child.name,
            instruction=child.instruction,
            parent_id=parent_id,
            dependencies=child.dependencies,
            layer_index=layer_index,
            expected_output=child.expected_output,
            analysis_mode=child.analysis_mode,
            plot_family=child.plot_family,
            visual_goal=child.visual_goal,
            uses_upstream_structured_artifacts=child.uses_upstream_structured_artifacts,
            metadata=metadata,
        )
        context_meta = dict(child.context_meta or {})
        if child.visualization_role:
            context_meta.setdefault("visualization_role", child.visualization_role)
        if child.figure_budget is not None:
            context_meta.setdefault("figure_budget", int(child.figure_budget))
        if child.figure_intent:
            context_meta.setdefault("figure_intent", child.figure_intent)
        if child.complex_visual_type:
            context_meta.setdefault("complex_visual_type", child.complex_visual_type)
        if child.complex_visual_required is not None:
            context_meta.setdefault("complex_visual_required", bool(child.complex_visual_required))
        if child.complex_visual_rationale:
            context_meta.setdefault("complex_visual_rationale", child.complex_visual_rationale)
        has_context = any(
            [
                child.context_combined,
                child.context_sections,
                context_meta,
            ]
        )
        if has_context:
            update_kwargs: Dict[str, Any] = {
                "context_combined": child.context_combined,
                "context_sections": child.context_sections,
                "context_meta": context_meta,
            }
            self._repo.update_task(
                plan_id,
                node.id,
                **update_kwargs,
            )
            node = self._repo.get_node(plan_id, node.id)
        return node

    def _update_tree_cache(self, tree: PlanTree, node: PlanNode) -> None:
        tree.nodes[node.id] = node
        tree.adjacency.setdefault(node.parent_id, []).append(node.id)
        tree.rebuild_adjacency()


def run_plan_decomposition(plan_id: int) -> DecompositionResult:
    """Convenience helper mirroring high-level API."""
    decomposer = PlanDecomposer()
    return decomposer.run_plan(plan_id)


def decompose_single_node(plan_id: int, node_id: int) -> DecompositionResult:
    decomposer = PlanDecomposer()
    return decomposer.decompose_node(plan_id, node_id)
