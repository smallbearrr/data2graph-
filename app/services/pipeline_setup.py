from __future__ import annotations

from dataclasses import dataclass, field
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

from app.config.database_config import get_database_config
from app.database import close_db_pool, init_db
from app.repository.plan_repository import PlanRepository
from app.services.plans.plan_decomposer import DecompositionResult, PlanDecomposer
from app.services.plans.plan_models import PlanTree
from app.services.plans.preflight_profiler import PreflightDataProfiler
from .foundation.logging_config import setup_logging
import logging

logger = logging.getLogger(__name__)

FINAL_RESULTS_TASK_NAME = "Write Experimental Results Section"
FINAL_RESULTS_TASK_INSTRUCTION = """Write a comprehensive Experimental Results section (1000-2000 words, in English) based only on completed upstream analyses and generated artifacts.

Requirements:
- This must be a `report` task and should not generate visualizations.
- Report all required analyses from README.md (if any).
- Reference generated figures/tables by identifier when available.
- Include concrete quantitative findings and statistical reporting.
- Keep claims grounded in actual computed results; do not invent values.
"""

PLOT_FAMILIES = {
    "scatter",
    "volcano",
    "embedding",
    "comparison",
    "ranked-comparison",
    "line",
    "heatmap",
    "confusion-matrix",
    "distribution",
    "calibration",
    "effect-size",
    "pathway-network",
    "composition",
    "missingness",
    "coverage",
    "quality-control",
    "network",
    "circos",
    "composite",
}

SCIENTIFIC_COLOR_STYLE_CONTRACT = (
    "Use a low-saturation cool-toned scientific color style, with only one restrained "
    "warm accent color for highlighting key results. Avoid rainbow palettes, neon colors, "
    "highly saturated colors, and decorative color schemes."
)

COMPLEX_VISUAL_TYPES = {
    "matrix-link-composite",
    "circos",
    "chord",
    "network",
    "pathway-network",
    "sankey",
    "alluvial",
    "parallel-sets",
    "clustered-matrix",
    "upset",
    "hierarchy",
    "multivariate",
    "spatial-genomic-track",
    "temporal-flow",
    "composite",
}

COMPLEX_VISUAL_PLOT_FAMILIES = {
    "composite",
    "circos",
    "network",
    "pathway-network",
}

VISUALIZATION_KEYWORDS = [
    "plot",
    "figure",
    "fig.",
    "visualization",
    "visualisation",
    "chart",
    "graph",
    "heatmap",
    "scatter",
    "histogram",
    "density",
    "boxplot",
    "box plot",
    "violin",
    "volcano",
    "pca",
    "principal component",
    "umap",
    "tsne",
    "t-sne",
    "confusion matrix",
    "roc",
    "precision-recall",
    "calibration",
    "scree",
    "network",
    "pathway diagram",
    "circos",
    "chord",
    "circular genome",
    "sankey",
    "alluvial",
    "parallel sets",
    "parallel coordinates",
    "upset",
    "sunburst",
    "treemap",
    "dendrogram",
    "clustermap",
]

VISUAL_EVIDENCE_SIGNALS = [
    "distribution",
    "missingness",
    "sample counts",
    "quality",
    "qc",
    "threshold",
    "filter",
    "rank",
    "top ",
    "feature importance",
    "pathway",
    "enrichment",
    "gene set",
    "differential expression",
    "association",
    "effect size",
    "performance",
    "benchmark",
    "ablation",
    "confusion",
    "confidence",
    "error",
    "review_status",
    "classification",
]

DATA_PREPARATION_KEYWORDS = [
    "align",
    "assemble",
    "clean",
    "extract structured",
    "harmonize",
    "ingest",
    "integrate",
    "load",
    "merge",
    "normalize",
    "parse",
    "prepare",
    "standardize",
    "unified",
]

VISUAL_DELIVERABLE_KEYWORDS = [
    "bar plot",
    "boxplot",
    "chart",
    "create plot",
    "draw",
    "generate plot",
    "generate visualization",
    "graph",
    "heatmap",
    "histogram",
    "plot",
    "scatter",
    "visualize",
    "visualization",
]


@dataclass(frozen=True)
class PreparedPlan:
    repo: PlanRepository
    plan_id: int
    plan_tree: PlanTree
    plan_description: str
    readme_content: str
    readme_path: Path
    preflight_context: str
    decomp_result: DecompositionResult
    fallback_task_ids: list[int] = field(default_factory=list)
    final_task_id: int = 0
    outline: str = ""


def extract_mandatory_tasks_from_readme(readme_content: str) -> list[str]:
    text = str(readme_content or "").replace("\r\n", "\n")
    match = re.search(
        r"##\s*Mandatory Tasks\s*(.*?)(?:\n\s*##\s*Output Requirements|\Z)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return []
    block = match.group(1)
    tasks: list[str] = []
    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        task_match = re.match(r"^\d+\.\s*(.+)$", line)
        if task_match:
            task_text = task_match.group(1).strip()
            if task_text:
                tasks.append(task_text)
    return tasks


def _fallback_task_name(task_text: str, index: int) -> str:
    if ":" in task_text:
        name = task_text.split(":", 1)[0].strip()
        if name:
            return name
    words = task_text.strip().split()
    short = " ".join(words[:8]).strip()
    return short or f"Fallback Task {index}"


def _fallback_dependencies(task_text: str, created_ids: list[int]) -> list[int]:
    if not created_ids:
        return []
    text = task_text.lower()
    if any(token in text for token in ["data qa", "missingness", "sample counts"]):
        return []
    if any(token in text for token in ["differential expression", "enrichment", "association profiling", "review_status distribution"]):
        return [created_ids[0]]
    if any(token in text for token in ["top", "representative variants", "effect-size landscape", "retained hit counts"]):
        return [created_ids[min(1, len(created_ids) - 1)]]
    if any(token in text for token in ["pca", "volcano", "figure", "visualization", "plot"]):
        return [created_ids[min(1, len(created_ids) - 1)]]
    return [created_ids[-1]]


def _looks_like_visualization_task(*parts: str) -> bool:
    text = "\n".join(str(part or "") for part in parts).lower()
    if _looks_like_visual_quality_audit_task(text):
        return False
    return any(token in text for token in VISUALIZATION_KEYWORDS)


def _looks_like_visual_quality_audit_task(*parts: str) -> bool:
    text = "\n".join(str(part or "") for part in parts).lower()
    audit_signal = any(
        token in text
        for token in (
            "quality check",
            "quality audit",
            "qc report",
            "visual audit",
            "inspect",
            "verify",
            "validate",
            "review",
        )
    )
    existing_artifact_signal = any(
        token in text
        for token in (
            "final png",
            "final pngs",
            "saved png",
            "saved pngs",
            "existing png",
            "existing pngs",
            "all png",
            "all pngs",
            "final image",
            "final images",
            "saved image",
            "saved images",
            "artifact",
            "artifacts",
        )
    )
    report_signal = any(token in text for token in ("json", "structured summary", "structured report", "report"))
    creation_signal = any(
        re.search(pattern, text)
        for pattern in (
            r"\b(?:generate|create|make|draw|plot|render)\b(?:\W+\w+){0,8}\W+(?:figure|plot|chart|heatmap|visuali[sz]ation|graph|png)",
            r"\bvisuali[sz]e\b",
        )
    )
    return bool(audit_signal and report_signal and (existing_artifact_signal or not creation_signal) and not creation_signal)


def _has_visual_evidence_signal(*parts: str) -> bool:
    text = "\n".join(str(part or "") for part in parts).lower()
    return any(token in text for token in VISUAL_EVIDENCE_SIGNALS)


def _looks_like_data_preparation_task(*parts: str) -> bool:
    text = "\n".join(str(part or "") for part in parts).lower()
    if not any(token in text for token in DATA_PREPARATION_KEYWORDS):
        return False
    explicit_visual_action = any(
        re.search(pattern, text)
        for pattern in [
            r"\b(?:generate|create|make|draw)\b(?:\W+\w+){0,8}\W+(?:figure|plot|chart|heatmap|visuali[sz]ation|graph)",
            r"\bvisuali[sz]e\b",
            r"\bplot\b",
        ]
    )
    return not explicit_visual_action


def _normalize_complex_visual_type(value: Any) -> Optional[str]:
    normalized = str(value or "").strip().lower().replace("_", "-")
    aliases = {
        "matrix-link": "matrix-link-composite",
        "matrix-network": "matrix-link-composite",
        "correlation-network": "matrix-link-composite",
        "mantel": "matrix-link-composite",
        "chord-diagram": "chord",
        "sankey-diagram": "sankey",
        "alluvial-diagram": "alluvial",
        "parallel-categories": "parallel-sets",
        "clustermap": "clustered-matrix",
        "clustered-heatmap": "clustered-matrix",
        "set-overlap": "upset",
        "upset-plot": "upset",
        "tree": "hierarchy",
        "sunburst": "hierarchy",
        "treemap": "hierarchy",
        "circle-packing": "hierarchy",
        "parallel-coordinates": "multivariate",
        "radar": "multivariate",
        "spider": "multivariate",
        "bubble-matrix": "multivariate",
        "genomic-track": "spatial-genomic-track",
        "genome-track": "spatial-genomic-track",
        "streamgraph": "temporal-flow",
        "river": "temporal-flow",
    }
    normalized = aliases.get(normalized, normalized)
    return normalized if normalized in COMPLEX_VISUAL_TYPES else None


def _has_any(text: str, tokens: tuple[str, ...]) -> bool:
    return any(token in text for token in tokens)


def _infer_complex_visual_type(*parts: str) -> Optional[str]:
    text = "\n".join(str(part or "") for part in parts).lower()
    if not text.strip():
        return None
    if _has_any(text, ("mantel", "matrix-link", "matrix link", "correlation network")):
        return "matrix-link-composite"
    if _has_any(text, ("correlation matrix", "distance matrix", "pairwise matrix", "association matrix")) and _has_any(
        text, ("arc", "arcs", "link", "links", "edge", "edges", "network", "relationship")
    ):
        return "matrix-link-composite"
    if _has_any(text, ("circos", "circular genome", "circular genomic", "ribbon plot")):
        return "circos"
    if _has_any(text, ("chord diagram", "chord plot")):
        return "chord"
    if _has_any(text, ("sankey", "alluvial", "parallel sets", "parallel categories", "flow diagram")):
        if "parallel" in text:
            return "parallel-sets"
        if "alluvial" in text:
            return "alluvial"
        return "sankey"
    if _has_any(text, ("source", "target")) and (
        _has_any(text, ("flow", "transition", "stage", "stages"))
        or (_has_any(text, ("value", "weight")) and _has_any(text, ("sankey", "alluvial", "flow")))
    ):
        return "sankey"
    if _has_any(text, ("edge list", "edges", "node", "nodes", "network", "graph topology", "interaction")):
        return "pathway-network" if _has_any(text, ("pathway", "gene", "protein")) else "network"
    if _has_any(text, ("clustermap", "clustered heatmap", "dendrogram", "annotation track", "sample x feature", "sample-by-feature")):
        return "clustered-matrix"
    if _has_any(text, ("upset", "set overlap", "set intersection", "multiple sets", "set membership")):
        return "upset"
    if _has_any(text, ("parent-child", "parent child", "taxonomy", "hierarchy", "hierarchical", "sunburst", "treemap", "circle packing")):
        return "hierarchy"
    if _has_any(text, ("parallel coordinates", "radar", "spider", "bubble matrix", "multivariate")):
        return "multivariate"
    if _has_any(text, ("chromosome", "genomic interval", "genome track", "genomic track", "sv link", "structural variant")):
        return "spatial-genomic-track"
    if _has_any(text, ("streamgraph", "river plot", "temporal flow", "timeline with dependencies", "gantt")):
        return "temporal-flow"
    if _has_any(text, ("cluster membership", "membership heatmap")) and _has_any(text, ("matrix", "heatmap", "network")):
        return "clustered-matrix"
    if _has_any(text, ("multi-panel", "multipanel", "integrated figure", "composite figure")) and _has_any(
        text, ("matrix", "network", "flow", "hierarchy", "genomic", "set", "multivariate")
    ):
        return "composite"
    return None


def _complex_visual_goal(complex_visual_type: str) -> str:
    goals = {
        "matrix-link-composite": "Combine a matrix-like association view with explicit relationship arcs or links so pairwise structure and highlighted associations can be read together.",
        "circos": "Show ordered sectors with sparse explicit links or tracks without inventing unsupported circular relationships.",
        "chord": "Show weighted pairwise flows or relationships between sectors with readable ribbons or arcs.",
        "network": "Expose explicit entity relationships using node-link structure rather than reducing the result to isolated bars.",
        "pathway-network": "Connect biological entities or pathways into a readable mechanism-oriented relationship view.",
        "sankey": "Show source-target-value flow across stages or categories with widths mapped to observed quantities.",
        "alluvial": "Show category transitions across stages while preserving group continuity.",
        "parallel-sets": "Show multi-dimensional categorical flow or overlap across ordered categorical dimensions.",
        "clustered-matrix": "Show high-dimensional matrix structure with clustering or annotation tracks when supported.",
        "upset": "Show multi-set intersections without collapsing overlap structure into stacked bars.",
        "hierarchy": "Show nested taxonomy or containment structure with area, radial, or tree layout.",
        "multivariate": "Show multi-metric profiles across entities without reducing them to a single grouped bar chart.",
        "spatial-genomic-track": "Show genomic, spatial, or interval structure with position-aware tracks and links.",
        "temporal-flow": "Show time/stage-dependent flow or dependency structure beyond a simple trend line.",
        "composite": "Integrate multiple linked views into one coherent report figure where each panel shares a common claim.",
    }
    return goals.get(complex_visual_type, goals["composite"])


def _complex_visual_instruction_block(complex_visual_type: str) -> str:
    return f"""Complex visualization requirement:
- Complex visual type: {complex_visual_type}
- This must not be satisfied by an ordinary bar chart, line chart, boxplot, scatterplot, violin plot, lollipop plot, or generic grouped comparison.
- {_complex_visual_goal(complex_visual_type)}
- If the upstream data do not support this complex structure, state that limitation in warnings and choose the closest honest complex alternative; do not fabricate links, sectors, hierarchy, genomic positions, set memberships, or flow transitions.
"""


def _infer_plot_family(*parts: str) -> Optional[str]:
    text = "\n".join(str(part or "") for part in parts).lower()
    complex_visual_type = _infer_complex_visual_type(text)
    if complex_visual_type == "chord":
        return "circos"
    if complex_visual_type in {"matrix-link-composite", "sankey", "alluvial", "parallel-sets", "clustered-matrix", "upset", "hierarchy", "multivariate", "spatial-genomic-track", "temporal-flow", "composite"}:
        return "composite"
    if complex_visual_type in {"circos", "network", "pathway-network"}:
        return complex_visual_type
    if "volcano" in text:
        return "volcano"
    if any(token in text for token in ["pca", "principal component", "umap", "tsne", "t-sne", "embedding", "projection"]):
        return "embedding"
    if any(token in text for token in ["confusion matrix", "confusion"]):
        return "confusion-matrix"
    if any(token in text for token in ["calibration", "reliability", "confidence vs", "confidence-versus"]):
        return "calibration"
    if any(token in text for token in ["effect size", "effect-size", "odds ratio", "beta coefficient", "fold change"]):
        return "effect-size"
    if any(token in text for token in ["network", "graph topology", "pathway network", "interaction"]):
        return "pathway-network" if any(token in text for token in ["pathway", "gene", "protein"]) else "network"
    if any(token in text for token in ["composition", "proportion", "fraction", "percentage breakdown"]):
        return "composition"
    if any(token in text for token in ["missingness", "missing data", "missing value", "retained", "dropped"]):
        return "missingness"
    if any(token in text for token in ["coverage", "depth", "hit coverage", "sample coverage"]):
        return "coverage"
    if any(token in text for token in ["quality control", "quality-control", "qc", "diagnostic"]):
        return "quality-control"
    if any(token in text for token in ["heatmap", "matrix", "confusion matrix", "correlation matrix"]):
        return "heatmap"
    if any(token in text for token in ["trajectory", "trend", "time series", "epoch", "iteration", "over time"]):
        return "line"
    if any(token in text for token in ["scatter", "correlation", "relationship", "umap", "tsne", "pca"]):
        return "scatter"
    if any(token in text for token in ["distribution", "histogram", "density", "violin", "boxplot", "box plot"]):
        return "distribution"
    if any(token in text for token in ["pathway", "gene set", "enrichment", "rank", "top features", "top genes"]):
        return "ranked-comparison"
    if any(token in text for token in ["compare", "comparison", "benchmark", "ablation", "method", "methods"]):
        return "comparison"
    return None


def _infer_visualization_role(*parts: str) -> Optional[str]:
    text = "\n".join(str(part or "") for part in parts).lower()
    if any(token in text for token in ["missingness", "quality", "qc", "filter", "retained", "dropped", "diagnostic"]):
        return "quality-control"
    if any(token in text for token in ["rank", "top ", "feature importance", "pathway", "enrichment", "gene set"]):
        return "ranking"
    if any(token in text for token in ["confidence", "calibration", "error", "uncertainty", "confusion"]):
        return "uncertainty"
    if any(token in text for token in ["network", "mechanism", "pathway network", "interaction"]):
        return "mechanism"
    if any(token in text for token in ["overview", "distribution", "composition", "sample", "cohort", "pca", "embedding"]):
        return "data-overview"
    if any(token in text for token in ["result", "differential", "association", "performance", "benchmark", "effect"]):
        return "core-result"
    return "supporting-evidence" if _looks_like_visualization_task(*parts) or _has_visual_evidence_signal(*parts) else None


def _infer_figure_budget(*parts: str, plot_family: Optional[str] = None) -> Optional[int]:
    text = "\n".join(str(part or "") for part in parts).lower()
    family = str(plot_family or "").strip().lower()
    if any(token in text for token in ["figure pack", "multi-panel", "multiple figures", "dashboard"]):
        return 3
    if family in {"confusion-matrix", "calibration", "quality-control", "missingness"}:
        return 2
    if family in {"volcano", "embedding", "effect-size", "pathway-network", "ranked-comparison"}:
        return 2
    if _has_visual_evidence_signal(*parts):
        return 2
    return 1 if _looks_like_visualization_task(*parts) else None


def _infer_visual_goal(task_text: str, plot_family: Optional[str]) -> Optional[str]:
    family = str(plot_family or "").strip().lower()
    if family == "volcano":
        return "Separate statistically strong differential signals from background points with explicit effect-size and significance thresholds."
    if family == "embedding":
        return "Show sample or entity separation in a low-dimensional projection while preserving group labels and outliers."
    if family == "confusion-matrix":
        return "Expose error structure across classes or contexts rather than reporting only aggregate accuracy."
    if family == "calibration":
        return "Show whether confidence or probability estimates align with observed correctness."
    if family == "effect-size":
        return "Highlight effect magnitude, direction, and uncertainty for the strongest signals."
    if family == "pathway-network":
        return "Connect ranked biological entities or pathways into an interpretable mechanism-oriented view."
    if family == "composite":
        return "Create an integrated complex scientific figure that links matrix, relationship, flow, hierarchy, genomic, or multivariate structure to one report claim."
    if family == "composition":
        return "Show relative composition across groups without hiding small but meaningful categories."
    if family == "missingness":
        return "Make missing data, filtering, and retained sample structure explicit for quality assessment."
    if family == "coverage":
        return "Show how evidence or hit coverage is distributed across the analyzed entities."
    if family == "quality-control":
        return "Surface data-quality diagnostics that affect trust in the downstream results."
    if family == "network":
        return "Show relationships among entities while keeping node and edge semantics readable."
    if family == "heatmap":
        return "Expose a matrix-like signal pattern while keeping exact local differences readable."
    if family == "line":
        return "Show a clear trend over an ordered axis and make cross-series comparisons easy to read."
    if family == "scatter":
        return "Reveal relationships, gradients, or cluster separation without hiding point density."
    if family == "distribution":
        return "Communicate spread, skew, and outliers rather than only averages."
    if family == "ranked-comparison":
        return "Highlight the ordering and effect size of the strongest ranked signals."
    if family == "comparison":
        return "Compare methods or groups cleanly and make the main contrast immediately obvious."
    if _looks_like_visualization_task(task_text):
        return "Produce a publication-ready figure grounded in the computed results."
    return None


def _normalize_figure_budget(value: Any, *, default: Optional[int] = None) -> Optional[int]:
    try:
        parsed = int(value) if value is not None and str(value).strip() else None
    except (TypeError, ValueError):
        parsed = None
    if parsed is None:
        parsed = default
    return max(1, min(3, parsed)) if parsed is not None else None


def _is_complex_visual_node(node: Any) -> bool:
    metadata = node.metadata if isinstance(getattr(node, "metadata", None), dict) else {}
    context_meta = node.context_meta if isinstance(getattr(node, "context_meta", None), dict) else {}
    explicit = _normalize_complex_visual_type(
        metadata.get("complex_visual_type") or context_meta.get("complex_visual_type")
    )
    if explicit:
        return True
    plot_family = str(getattr(node, "plot_family", "") or metadata.get("plot_family") or "").strip().lower()
    return plot_family in COMPLEX_VISUAL_PLOT_FAMILIES


def _target_visualization_node_count(total_analysis_nodes: int) -> int:
    configured = None
    try:
        import os

        raw = str(os.getenv("REPORT_VISUAL_COVERAGE_TARGET_NODES", "") or "").strip()
        configured = int(raw) if raw else None
    except (TypeError, ValueError):
        configured = None
    if configured is not None:
        return max(1, min(4, configured))
    if total_analysis_nodes <= 2:
        return 1
    if total_analysis_nodes <= 5:
        return 2
    if total_analysis_nodes <= 8:
        return 3
    return 4


def _visualization_companion_instruction(
    *,
    source_name: str,
    source_instruction: str,
    role: str,
    plot_family: str,
    visual_goal: str,
    figure_budget: int,
    complex_visual_type: Optional[str] = None,
) -> str:
    complex_block = (
        "\n" + _complex_visual_instruction_block(complex_visual_type).strip() + "\n"
        if complex_visual_type
        else ""
    )
    return f"""Create a compact scientific figure pack from the completed upstream analysis task `{source_name}`.

Use upstream structured artifacts and findings first; do not recompute unrelated analyses from raw data unless the needed structured artifact is absent.
Target visualization role: {role}.
Preferred plot family: {plot_family}.
Visual goal: {visual_goal}
Figure budget: produce 1-{figure_budget} reportable figure(s), using distinct visual designs when more than one figure is useful.
{complex_block}

Source task instruction:
{source_instruction}

Requirements:
- Save every final figure under `results/` with descriptive filenames.
- Prefer publication-ready, interpretable figures over exploratory screenshots.
- Avoid duplicate variants of the same image; each saved figure must answer a different reporting question.
- {SCIENTIFIC_COLOR_STYLE_CONTRACT}
- Return concise methods, key results, and artifact paths for downstream report generation.
"""


def create_fallback_tasks_from_readme(repo: PlanRepository, plan_id: int, readme_content: str) -> list[int]:
    tasks = extract_mandatory_tasks_from_readme(readme_content)
    created_ids: list[int] = []
    for idx, task_text in enumerate(tasks, start=1):
        complex_visual_type = _infer_complex_visual_type(task_text)
        plot_family = _infer_plot_family(task_text)
        visual_goal = (
            _complex_visual_goal(complex_visual_type)
            if complex_visual_type
            else _infer_visual_goal(task_text, plot_family)
        )
        metadata: Dict[str, Any] = {"task_type": "analysis"}
        if complex_visual_type:
            metadata.update(
                {
                    "is_visualization": True,
                    "complex_visual_type": complex_visual_type,
                    "complex_visual_required": True,
                    "complex_visual_rationale": _complex_visual_goal(complex_visual_type),
                    "figure_budget": 3,
                    "figure_intent": _complex_visual_goal(complex_visual_type),
                }
            )
        node = repo.create_task(
            plan_id,
            name=_fallback_task_name(task_text, idx),
            status="pending",
            instruction=task_text,
            metadata=metadata,
            parent_id=None,
            dependencies=_fallback_dependencies(task_text, created_ids),
            layer_index=max(0, idx - 1),
            expected_output="A grounded analysis result with concrete findings, artifacts, and reproducible evidence.",
            analysis_mode="visualization" if _looks_like_visualization_task(task_text) else "general",
            plot_family=plot_family,
            visual_goal=visual_goal,
            uses_upstream_structured_artifacts=True if _looks_like_visualization_task(task_text) else None,
        )
        created_ids.append(int(node.id))
    return created_ids


def _get_task_type(node) -> str:
    if node.metadata and isinstance(node.metadata, dict):
        task_type = node.metadata.get("task_type")
        if task_type:
            normalized = str(task_type).strip().lower()
            return "report" if normalized == "report" else "analysis"
    return "analysis"


def normalize_task_dependencies(repo: PlanRepository, plan_id: int) -> None:
    """Normalize tasks around layer-first execution and report-last context."""
    plan = repo.get_plan_tree(plan_id)
    type_map = {nid: _get_task_type(node) for nid, node in plan.nodes.items()}
    all_ids = sorted(plan.nodes.keys())
    analysis_order = [
        node
        for node in sorted(
            plan.nodes.values(),
            key=lambda item: (int(getattr(item, "layer_index", 0) or 0), int(item.id)),
        )
        if type_map.get(node.id, "analysis") != "report"
    ]
    earlier_analysis_ids: dict[int, list[int]] = {}
    seen: list[int] = []
    for node in analysis_order:
        earlier_analysis_ids[int(node.id)] = list(seen)
        seen.append(int(node.id))

    for node_id, node in plan.nodes.items():
        task_type = type_map.get(node_id, "auto")
        if task_type == "report":
            deps = [nid for nid in all_ids if nid != node_id]
        else:
            earlier_ids = set(earlier_analysis_ids.get(int(node_id), []))
            deps = []
            for raw_dep in list(node.dependencies or []):
                try:
                    dep_id = int(raw_dep)
                except (TypeError, ValueError):
                    continue
                if dep_id in earlier_ids:
                    deps.append(dep_id)
            metadata = node.metadata if isinstance(node.metadata, dict) else {}
            analysis_mode = str(
                getattr(node, "analysis_mode", "") or metadata.get("analysis_mode") or ""
            ).strip().lower()
            needs_prior_context = (
                analysis_mode == "visualization"
                or bool(metadata.get("is_visualization"))
                or bool(getattr(node, "uses_upstream_structured_artifacts", False))
            )
            if needs_prior_context:
                deps = sorted(set(deps) | earlier_ids)

        if deps != list(node.dependencies or []):
            repo.update_task(plan_id, node_id, dependencies=deps)

    plan = repo.get_plan_tree(plan_id)
    for node_id in sorted(plan.nodes.keys()):
        deps = list(plan.nodes[node_id].dependencies or [])
        repo.update_task(plan_id, node_id, dependencies=deps)


def normalize_task_layers(repo: PlanRepository, plan_id: int) -> None:
    """Treat BFS depth as the execution contract for analysis tasks."""
    plan = repo.get_plan_tree(plan_id)
    max_analysis_layer = 0
    for node in plan.nodes.values():
        task_type = _get_task_type(node)
        if task_type == "report":
            continue
        desired_layer = max(0, int(getattr(node, "layer_index", node.depth) or node.depth or 0))
        if desired_layer != int(getattr(node, "layer_index", 0) or 0):
            repo.update_task(plan_id, node.id, layer_index=desired_layer)
        max_analysis_layer = max(max_analysis_layer, desired_layer)

    plan = repo.get_plan_tree(plan_id)
    for node in plan.nodes.values():
        task_type = _get_task_type(node)
        if task_type != "report":
            continue
        desired_layer = max_analysis_layer + 1
        if int(getattr(node, "layer_index", 0) or 0) != desired_layer:
            repo.update_task(plan_id, node.id, layer_index=desired_layer)


def normalize_analysis_contracts(repo: PlanRepository, plan_id: int) -> None:
    plan = repo.get_plan_tree(plan_id)
    for node in plan.nodes.values():
        task_type = _get_task_type(node)
        if task_type == "report":
            continue
        metadata = dict(node.metadata or {})
        explicit_mode = str(getattr(node, "analysis_mode", "") or metadata.get("analysis_mode") or "").strip().lower()
        inferred_mode = "visualization" if _looks_like_visualization_task(node.name, node.instruction) else "general"
        analysis_mode = "visualization" if explicit_mode == "visualization" else inferred_mode
        if _looks_like_data_preparation_task(node.name, node.instruction or ""):
            analysis_mode = "general"
        if _looks_like_visual_quality_audit_task(node.name, node.instruction or ""):
            analysis_mode = "general"
        plot_family = (
            str(getattr(node, "plot_family", "") or metadata.get("plot_family") or "").strip().lower()
            or _infer_plot_family(node.name, node.instruction or "")
            or None
        )
        complex_visual_type = _normalize_complex_visual_type(
            metadata.get("complex_visual_type")
            or (node.context_meta or {}).get("complex_visual_type")
            or _infer_complex_visual_type(node.name, node.instruction or "")
        )
        if complex_visual_type and not plot_family:
            plot_family = _infer_plot_family(complex_visual_type)
        if complex_visual_type and plot_family not in COMPLEX_VISUAL_PLOT_FAMILIES:
            plot_family = _infer_plot_family(complex_visual_type) or "composite"
        if plot_family and plot_family not in PLOT_FAMILIES:
            plot_family = _infer_plot_family(node.name, node.instruction or "") or plot_family
        visual_goal = (
            str(getattr(node, "visual_goal", "") or metadata.get("visual_goal") or "").strip()
            or _infer_visual_goal(str(node.instruction or node.name or ""), plot_family)
        )
        if complex_visual_type and (
            not visual_goal
            or "bar chart" in visual_goal.lower()
            or "group" in visual_goal.lower()
        ):
            visual_goal = _complex_visual_goal(complex_visual_type)
        visualization_role = (
            str(metadata.get("visualization_role") or "").strip().lower()
            or _infer_visualization_role(node.name, node.instruction or "")
        )
        figure_budget = _normalize_figure_budget(
            metadata.get("figure_budget"),
            default=3 if complex_visual_type else _infer_figure_budget(node.name, node.instruction or "", plot_family=plot_family),
        )
        figure_intent = str(metadata.get("figure_intent") or "").strip()
        if analysis_mode == "visualization" and not figure_intent:
            figure_intent = visual_goal or "Provide report-ready visual evidence for this analysis node."
        uses_structured = getattr(node, "uses_upstream_structured_artifacts", None)
        if uses_structured is None:
            if analysis_mode == "visualization":
                uses_structured = True
        metadata["task_type"] = "analysis"
        metadata["is_visualization"] = bool(analysis_mode == "visualization")
        if analysis_mode == "visualization":
            if visualization_role:
                metadata["visualization_role"] = visualization_role
            if figure_budget is not None:
                metadata["figure_budget"] = figure_budget
            if figure_intent:
                metadata["figure_intent"] = figure_intent
            if complex_visual_type:
                metadata["complex_visual_type"] = complex_visual_type
                metadata["complex_visual_required"] = True
                metadata.setdefault("complex_visual_rationale", _complex_visual_goal(complex_visual_type))
        else:
            metadata.pop("visualization_role", None)
            metadata.pop("figure_budget", None)
            metadata.pop("figure_intent", None)
            metadata.pop("complex_visual_type", None)
            metadata.pop("complex_visual_required", None)
            metadata.pop("complex_visual_rationale", None)
        repo.update_task(
            plan_id,
            node.id,
            metadata=metadata,
            analysis_mode=analysis_mode,
            plot_family=plot_family if analysis_mode == "visualization" else None,
            visual_goal=visual_goal if analysis_mode == "visualization" else None,
            uses_upstream_structured_artifacts=uses_structured,
        )


def ensure_visual_coverage_tasks(repo: PlanRepository, plan_id: int) -> list[int]:
    """Add deterministic companion visualization tasks when decomposition is too sparse."""
    if not read_bool_env("REPORT_VISUAL_COVERAGE_ENABLED", default=True):
        return []

    plan = repo.get_plan_tree(plan_id)
    analysis_nodes = [
        node
        for node in sorted(plan.nodes.values(), key=lambda item: (int(getattr(item, "layer_index", 0) or 0), item.id))
        if _get_task_type(node) != "report"
    ]
    if not analysis_nodes:
        return []

    visual_nodes = [
        node
        for node in analysis_nodes
        if str(getattr(node, "analysis_mode", "") or "").strip().lower() == "visualization"
        or bool((node.metadata or {}).get("is_visualization"))
    ]
    target_count = _target_visualization_node_count(len(analysis_nodes))
    missing_count = max(0, target_count - len(visual_nodes))
    has_complex_visual = any(_is_complex_visual_node(node) for node in visual_nodes)
    needs_complex_visual = not has_complex_visual

    existing_companion_sources = {
        int(value)
        for value in (
            (node.metadata or {}).get("companion_for_node_id")
            for node in analysis_nodes
            if isinstance(node.metadata, dict)
        )
        if value is not None and str(value).strip().isdigit()
    }
    visual_source_names = {
        str((node.metadata or {}).get("companion_source_name") or "").strip().lower()
        for node in visual_nodes
        if isinstance(node.metadata, dict)
    }

    def _candidate_score(node: Any) -> tuple[int, int, int]:
        text = f"{node.name}\n{node.instruction or ''}".lower()
        score = 0
        if _infer_complex_visual_type(text):
            score += 80
        if _has_visual_evidence_signal(text):
            score += 30
        if any(token in text for token in ["result", "differential", "association", "performance", "benchmark"]):
            score += 20
        if any(token in text for token in ["rank", "top ", "pathway", "feature importance", "enrichment"]):
            score += 15
        if any(token in text for token in ["missingness", "quality", "qc", "filter"]):
            score += 12
        return (-score, int(getattr(node, "layer_index", 0) or 0), int(node.id))

    candidates = []
    for node in analysis_nodes:
        metadata = node.metadata if isinstance(node.metadata, dict) else {}
        if node.id in existing_companion_sources:
            continue
        if str(getattr(node, "analysis_mode", "") or "").strip().lower() == "visualization":
            continue
        if bool(metadata.get("is_visualization")):
            continue
        name_key = str(node.name or "").strip().lower()
        if name_key and name_key in visual_source_names:
            continue
        if _has_visual_evidence_signal(node.name, node.instruction or ""):
            candidates.append(node)
    if not candidates:
        candidates = [
            node
            for node in analysis_nodes
            if str(getattr(node, "analysis_mode", "") or "").strip().lower() != "visualization"
            and not bool((node.metadata or {}).get("is_visualization"))
        ]
    candidates = sorted(candidates, key=_candidate_score)
    complex_candidates = [
        node
        for node in candidates
        if _infer_complex_visual_type(node.name, node.instruction or "")
    ]

    created_ids: list[int] = []
    create_count = missing_count
    if needs_complex_visual and complex_candidates:
        create_count = max(1, create_count)
    selected_candidates = list(candidates)
    if needs_complex_visual and complex_candidates:
        selected_candidates = complex_candidates[:1] + [
            node for node in candidates if node.id != complex_candidates[0].id
        ]
    for source in selected_candidates[:create_count]:
        source_text = f"{source.name}\n{source.instruction or ''}"
        complex_visual_type = _infer_complex_visual_type(source_text)
        require_complex = bool(needs_complex_visual and complex_visual_type)
        plot_family = _infer_plot_family(source_text) or "comparison"
        if require_complex and plot_family not in COMPLEX_VISUAL_PLOT_FAMILIES:
            plot_family = _infer_plot_family(complex_visual_type) or "composite"
        role = _infer_visualization_role(source_text) or "supporting-evidence"
        visual_goal = (
            _complex_visual_goal(complex_visual_type)
            if require_complex and complex_visual_type
            else _infer_visual_goal(source_text, plot_family) or "Create report-ready visual evidence for the upstream findings."
        )
        figure_budget = 3 if require_complex else (_infer_figure_budget(source_text, plot_family=plot_family) or 2)
        source_layer = max(0, int(getattr(source, "layer_index", 0) or 0))
        created = repo.create_task(
            plan_id,
            name=f"{'Complex Visual Synthesis for' if require_complex else 'Visualize'} {source.name}",
            status="pending",
            instruction=_visualization_companion_instruction(
                source_name=str(source.name or "").strip(),
                source_instruction=str(source.instruction or source.name or "").strip(),
                role=role,
                plot_family=plot_family,
                visual_goal=visual_goal,
                figure_budget=figure_budget,
                complex_visual_type=complex_visual_type if require_complex else None,
            ),
            metadata={
                "task_type": "analysis",
                "is_visualization": True,
                "visualization_role": role,
                "figure_budget": figure_budget,
                "figure_intent": visual_goal,
                "companion_for_node_id": int(source.id),
                "companion_source_name": str(source.name or "").strip(),
                "created_by": "visual_coverage_contract",
                **(
                    {
                        "complex_visual_type": complex_visual_type,
                        "complex_visual_required": True,
                        "complex_visual_rationale": _complex_visual_goal(complex_visual_type),
                    }
                    if require_complex and complex_visual_type
                    else {}
                ),
            },
            parent_id=None,
            dependencies=[int(source.id)],
            layer_index=source_layer + 1,
            expected_output=(
                f"A compact figure pack with 1-{figure_budget} report-ready figure artifact(s), "
                "plus concise methods and key visual findings."
            ),
            analysis_mode="visualization",
            plot_family=plot_family,
            visual_goal=visual_goal,
            uses_upstream_structured_artifacts=True,
        )
        context_meta = {
            "visualization_role": role,
            "figure_budget": figure_budget,
            "figure_intent": visual_goal,
            "companion_for_node_id": int(source.id),
        }
        if require_complex and complex_visual_type:
            context_meta.update(
                {
                    "complex_visual_type": complex_visual_type,
                    "complex_visual_required": True,
                    "complex_visual_rationale": _complex_visual_goal(complex_visual_type),
                }
            )
        repo.update_task(
            plan_id,
            created.id,
            context_meta=context_meta,
        )
        created_ids.append(int(created.id))
        if require_complex:
            needs_complex_visual = False

    return created_ids


def ensure_final_experimental_results_task(repo: PlanRepository, plan_id: int) -> int:
    """Hard-enforce a final report-generation task."""
    plan = repo.get_plan_tree(plan_id)

    target_id = None
    for node in plan.nodes.values():
        if (node.name or "").strip().lower() == FINAL_RESULTS_TASK_NAME.lower():
            if node.parent_id is None:
                target_id = node.id
                break

    if target_id is None:
        created = repo.create_task(
            plan_id,
            name=FINAL_RESULTS_TASK_NAME,
            status="pending",
            instruction=FINAL_RESULTS_TASK_INSTRUCTION,
            metadata={"task_type": "report", "is_visualization": False},
            parent_id=None,
            expected_output="A polished Experimental Results section in markdown with grounded quantitative findings and figure/table references.",
        )
        target_id = created.id

    plan = repo.get_plan_tree(plan_id)
    for node in plan.nodes.values():
        if node.id == target_id:
            continue
        deps = list(node.dependencies or [])
        if target_id in deps:
            repo.update_task(
                plan_id,
                node.id,
                dependencies=[d for d in deps if d != target_id],
            )

    plan = repo.get_plan_tree(plan_id)
    all_other_ids = sorted([nid for nid in plan.nodes.keys() if nid != target_id])
    max_analysis_layer = max(
        [
            int(getattr(node, "layer_index", node.depth) or node.depth or 0)
            for node in plan.nodes.values()
            if node.id != target_id and _get_task_type(node) != "report"
        ]
        or [0]
    )
    target = plan.nodes[target_id]
    metadata = dict(target.metadata or {})
    metadata["task_type"] = "report"
    metadata["is_visualization"] = False

    repo.update_task(
        plan_id,
        target_id,
        name=FINAL_RESULTS_TASK_NAME,
        instruction=FINAL_RESULTS_TASK_INSTRUCTION,
        metadata=metadata,
        dependencies=all_other_ids,
        layer_index=max_analysis_layer + 1,
        expected_output="A polished Experimental Results section in markdown with grounded quantitative findings and figure/table references.",
        analysis_mode="general",
        plot_family=None,
        visual_goal=None,
        uses_upstream_structured_artifacts=False,
    )

    return target_id


def clear_runtime_databases(output_dir: Path) -> None:
    """Clear all runtime DB state for one-shot run_app execution."""
    print("Resetting runtime databases...")
    try:
        close_db_pool()
    except Exception as exc:
        logger.debug("clear_runtime_databases: suppressed error: %s", exc)

    db_config = get_database_config()
    db_root = Path(db_config.db_root)
    db_subdirs = ["main", "cache", "temp", "backups", "plans", "jobs", "sessions"]

    removed_targets = []
    for name in db_subdirs:
        target = db_root / name
        if not target.exists():
            continue
        try:
            shutil.rmtree(target)
            removed_targets.append(target.as_posix())
        except Exception as e:
            print(f"WARNING: failed to remove database directory {target}: {e}")

    for stale_file in db_root.glob("*.db*"):
        if not stale_file.is_file():
            continue
        try:
            stale_file.unlink()
            removed_targets.append(stale_file.as_posix())
        except Exception as e:
            print(f"WARNING: failed to remove stale db file {stale_file}: {e}")

    db_config.ensure_db_directory()

    evidence_dir = output_dir / "evidence"
    if evidence_dir.exists():
        try:
            shutil.rmtree(evidence_dir)
            removed_targets.append(evidence_dir.as_posix())
        except Exception as e:
            print(f"WARNING: failed to remove evidence database directory {evidence_dir}: {e}")

    if removed_targets:
        print(f"OK: runtime databases cleared ({len(removed_targets)} targets)\n")
    else:
        print("OK: runtime databases already clean\n")


def read_bool_env(name: str, default: bool = False) -> bool:
    import os

    raw = os.getenv(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on", "y"}


def warmup_skill_indexes(output_dir: Path) -> None:
    """CrewAI skills are prompt-native; no local skill index warmup is needed."""
    del output_dir
    if not read_bool_env("SKILLS_PRELOAD_ON_RUN", default=True):
        print("SKILLS_PRELOAD_ON_RUN=0 -> skip CrewAI skills warmup\n")
        return
    print("CrewAI skills enabled; skip legacy local skill index warmup\n")


def initialize_runtime(*, output_dir: Path, reset_state: bool) -> None:
    print("Initializing database...")
    setup_logging()
    if reset_state:
        clear_runtime_databases(output_dir)
    try:
        init_db()
        print("OK: database initialized\n")
    except Exception as e:
        print(f"WARNING: database init failed: {e}\n")
    warmup_skill_indexes(output_dir)


def read_readme(data_dir: Path, readme_filenames: Optional[list[str]] = None) -> tuple[str, Path]:
    if readme_filenames is None:
        readme_filenames = ["README.md", "README.txt", "README.rst", "README"]
    for filename in readme_filenames:
        readme_path = data_dir / filename
        if readme_path.exists():
            readme_content = readme_path.read_text(encoding="utf-8")
            print(f"OK: read {readme_path} ({len(readme_content)} chars)")
            print()
            return readme_content, readme_path
    print(f"WARNING: No README found in {data_dir}; falling back to generic strategy")
    print()
    return "(No README found in data directory)", data_dir


def build_preflight_context(
    *,
    data_dir: Path,
    output_dir: Path,
    readme_content: str,
    llm_provider: str,
) -> str:
    profiler = PreflightDataProfiler(llm_provider=llm_provider)
    try:
        profile, summary = profiler.build_context(
            data_dir=data_dir,
            output_dir=output_dir,
            readme_content=readme_content,
        )
        print(
            "OK: preflight profiling completed "
            f"(files={profile.file_inventory.get('total_files', 0)}, "
            f"groups={len(profile.directory_groups)}, previews={len(profile.structured_previews)})"
        )
        print()
        return summary
    except Exception as e:
        print(f"WARNING: preflight profiling failed: {e}")
        print()
        return ""


def build_plan_description(
    readme_content: str,
    readme_path: Path,
    data_dir: Path,
    preflight_context: str = "",
) -> str:
    return f"""Design and execute a complete data analysis workflow for the dataset in {data_dir.as_posix()}/.

## README.md Content (if available)

Source: {readme_path.as_posix()}

{readme_content}

## Preflight Data Profile

{preflight_context or "(Preflight profiling unavailable; rely on README and file structure during decomposition.)"}

---

## Your Task:

1. **Interpret README.md and define analysis scope**:
   - If README.md ONLY describes the data (file formats, column meanings, data collection notes, etc.) and does not prescribe experiments, you must design an appropriate analysis plan yourself.
   - If README.md specifies experiments, metrics, or figures, those are **mandatory requirements** and must be completed exactly as specified.

2. **Design and execute the analyses**:
   - If README specifies comparison of representations -> compare all representations.
   - If README lists required figures -> generate those figures.
   - If README is descriptive-only -> propose and execute a reasonable, dataset-appropriate analysis (include visualizations).
   - Do not invent tools, cohorts, datasets, algorithms, or file types that are absent from README.md and the preflight profile.
   - If a comparison table contains only one named comparator, compare only that observed comparator; do not add generic examples such as "etc.".
   - Respect per-file/per-table schema differences. If a comparator or score field appears only in one table, limit that comparison to that table and use simpler agreement analysis for tables that lack it.

3. **Produce strong evidence artifacts**:
   - Generate required figures/tables and quantitative outputs.
   - Keep intermediate results reproducible and grounded in real computed outputs.
   - Prioritize tasks that improve evidence quality for downstream reporting.
   - Plan a balanced visual evidence portfolio: usually 2-4 visualization tasks, each producing 1-3 non-duplicate report-ready figures when supported by the data.
   - Prefer diverse visual roles (data overview, primary result, ranking/comparison, quality/uncertainty) over repeated variants of the same chart type.
   - When the data support it, plan at least one genuinely complex visualization task using `complex_visual_required=true` and a specific `complex_visual_type`.
   - Complex visualizations include matrix-link-composite, circos/chord, network/pathway-network, sankey/alluvial/parallel-sets, clustered-matrix, UpSet/set-overlap, hierarchy, multivariate, spatial/genomic-track, and temporal-flow.
   - Ordinary grouped comparisons, bar charts, line charts, boxplots, scatterplots, violins, lollipop charts, and simple small multiples do not count as complex visualizations by themselves.
   - Do not invent links, sectors, hierarchy, genomic positions, set memberships, or flow transitions just to force a complex figure.
   - Figure style: {SCIENTIFIC_COLOR_STYLE_CONTRACT}

4. **Task decomposition boundary (important)**:
   - Focus decomposition on analysis, computation, and visualization tasks.
   - Do NOT create final writing/report tasks such as "Write Experimental Results Section", "Compile ... Draft", or similar report-synthesis tasks.
   - Final report generation is injected and handled by the system as a dedicated final step.

**CRITICAL**:
- README.md is the source of truth for required experiments if it includes them.
- If README.md is descriptive-only, you must design the analysis yourself, but still remain faithful to the dataset context.
"""


def prepare_plan(
    *,
    plan_title: str,
    data_dir: Path,
    output_dir: Path,
    llm_provider: str,
    readme_filenames: Optional[list[str]] = None,
    max_depth: int = 2,
) -> PreparedPlan:
    readme_content, readme_path = read_readme(data_dir, readme_filenames)
    preflight_context = build_preflight_context(
        data_dir=data_dir,
        output_dir=output_dir,
        readme_content=readme_content,
        llm_provider=llm_provider,
    )
    plan_description = build_plan_description(
        readme_content,
        readme_path,
        data_dir,
        preflight_context=preflight_context,
    )

    repo = PlanRepository()
    plan_tree = repo.create_plan(
        title=plan_title,
        description=plan_description,
    )
    plan_id = plan_tree.id

    decomposer = PlanDecomposer(repo=repo)
    decomp_result = decomposer.run_plan(
        plan_id=plan_id,
        max_depth=max_depth,
    )

    fallback_task_ids: list[int] = []
    if not decomp_result.created_tasks:
        fallback_task_ids = create_fallback_tasks_from_readme(repo, plan_id, readme_content)
        if fallback_task_ids:
            fallback_nodes = [repo.get_node(plan_id, task_id) for task_id in fallback_task_ids]
            decomp_result = DecompositionResult(
                plan_id=plan_id,
                mode=decomp_result.mode,
                root_node_id=decomp_result.root_node_id,
                processed_nodes=decomp_result.processed_nodes,
                created_tasks=fallback_nodes,
                failed_nodes=decomp_result.failed_nodes,
                stopped_reason=(
                    decomp_result.stopped_reason
                    or "fallback_tasks_created_after_decomposition_failure"
                ),
                stats={
                    **dict(decomp_result.stats or {}),
                    "fallback_task_ids": list(fallback_task_ids),
                    "fallback_redecomposition_skipped": True,
                },
            )

    normalize_task_layers(repo, plan_id)
    normalize_analysis_contracts(repo, plan_id)
    visual_coverage_task_ids = ensure_visual_coverage_tasks(repo, plan_id)
    if visual_coverage_task_ids:
        decomp_result.stats["visual_coverage_task_ids"] = list(visual_coverage_task_ids)
        normalize_task_layers(repo, plan_id)
        normalize_analysis_contracts(repo, plan_id)
    normalize_task_dependencies(repo, plan_id)
    final_task_id = ensure_final_experimental_results_task(repo, plan_id)
    normalize_task_layers(repo, plan_id)
    normalize_analysis_contracts(repo, plan_id)
    normalize_task_dependencies(repo, plan_id)
    final_plan = repo.get_plan_tree(plan_id)

    return PreparedPlan(
        repo=repo,
        plan_id=plan_id,
        plan_tree=final_plan,
        plan_description=plan_description,
        readme_content=readme_content,
        readme_path=readme_path,
        preflight_context=preflight_context,
        decomp_result=decomp_result,
        fallback_task_ids=fallback_task_ids,
        final_task_id=final_task_id,
        outline=final_plan.to_outline(max_depth=3),
    )
