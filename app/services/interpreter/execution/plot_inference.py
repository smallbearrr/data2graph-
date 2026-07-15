"""Inference of plot family/goal/role and complex-visual contracts.

Pure functions extracted from TaskExecutorCoreMixin.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_SCIENTIFIC_COLOR_STYLE_CONTRACT = (
    "Use a low-saturation cool-toned scientific color style, with only one restrained "
    "warm accent color for highlighting key results. Avoid rainbow palettes, neon colors, "
    "highly saturated colors, and decorative color schemes."
)

_COMPLEX_VISUAL_TYPES = {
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

def _text_has_any(text: str, tokens: tuple[str, ...]) -> bool:
    return any(token in text for token in tokens)

def _scientific_color_style_contract() -> str:
    return _SCIENTIFIC_COLOR_STYLE_CONTRACT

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
    return normalized if normalized in _COMPLEX_VISUAL_TYPES else None

def _infer_complex_visual_type(*parts: str) -> Optional[str]:
    text = "\n".join(str(part or "") for part in parts).lower()
    if not text.strip():
        return None
    if _text_has_any(text, ("mantel", "matrix-link", "matrix link", "correlation network")):
        return "matrix-link-composite"
    if _text_has_any(
        text,
        ("correlation matrix", "distance matrix", "pairwise matrix", "association matrix"),
    ) and _text_has_any(text, ("arc", "arcs", "link", "links", "edge", "edges", "network", "relationship")):
        return "matrix-link-composite"
    if _text_has_any(text, ("circos", "circular genome", "circular genomic", "ribbon plot")):
        return "circos"
    if _text_has_any(text, ("chord diagram", "chord plot")):
        return "chord"
    if _text_has_any(text, ("sankey", "alluvial", "parallel sets", "parallel categories", "flow diagram")):
        if "parallel" in text:
            return "parallel-sets"
        if "alluvial" in text:
            return "alluvial"
        return "sankey"
    if _text_has_any(text, ("source", "target")) and (
        _text_has_any(text, ("flow", "transition", "stage", "stages"))
        or (
            _text_has_any(text, ("value", "weight"))
            and _text_has_any(text, ("sankey", "alluvial", "flow"))
        )
    ):
        return "sankey"
    if _text_has_any(text, ("edge list", "edges", "node", "nodes", "network", "graph topology", "interaction")):
        return "pathway-network" if _text_has_any(text, ("pathway", "gene", "protein")) else "network"
    if _text_has_any(text, ("clustermap", "clustered heatmap", "dendrogram", "annotation track", "sample x feature", "sample-by-feature")):
        return "clustered-matrix"
    if _text_has_any(text, ("upset", "set overlap", "set intersection", "multiple sets", "set membership")):
        return "upset"
    if _text_has_any(text, ("parent-child", "parent child", "taxonomy", "hierarchy", "hierarchical", "sunburst", "treemap", "circle packing")):
        return "hierarchy"
    if _text_has_any(text, ("parallel coordinates", "radar", "spider", "bubble matrix", "multivariate")):
        return "multivariate"
    if _text_has_any(text, ("chromosome", "genomic interval", "genome track", "genomic track", "sv link", "structural variant")):
        return "spatial-genomic-track"
    if _text_has_any(text, ("streamgraph", "river plot", "temporal flow", "timeline with dependencies", "gantt")):
        return "temporal-flow"
    if _text_has_any(text, ("cluster membership", "membership heatmap")) and _text_has_any(text, ("matrix", "heatmap", "network")):
        return "clustered-matrix"
    if _text_has_any(text, ("multi-panel", "multipanel", "integrated figure", "composite figure")) and _text_has_any(
        text,
        ("matrix", "network", "flow", "hierarchy", "genomic", "set", "multivariate"),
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
    return goals.get(str(complex_visual_type or "").strip().lower(), goals["composite"])

def _plot_family_for_complex_visual_type(complex_visual_type: Optional[str]) -> Optional[str]:
    normalized_type = _normalize_complex_visual_type(complex_visual_type)
    if normalized_type == "chord":
        return "circos"
    if normalized_type in {"circos", "network", "pathway-network"}:
        return normalized_type
    if normalized_type:
        return "composite"
    return None

def _complex_visual_contract_block(*,
    complex_visual_type: Optional[str],
    complex_visual_required: Optional[bool],
    complex_visual_rationale: str = "",
) -> str:
    normalized_type = _normalize_complex_visual_type(complex_visual_type)
    if not normalized_type and not complex_visual_required:
        return ""
    normalized_type = normalized_type or "composite"
    required_text = "yes" if complex_visual_required is not False else "recommended when supported"
    rationale = str(complex_visual_rationale or "").strip() or _complex_visual_goal(normalized_type)
    return "\n".join(
        [
            "## Complex Visualization Contract",
            f"- Complex visual required: {required_text}",
            f"- Complex visual type: {normalized_type}",
            f"- Data-grounded rationale: {rationale}",
            "- The requirement is structural: it must use relation, matrix-link, flow, hierarchy, genomic/spatial, set-overlap, clustered-matrix, or multivariate structure.",
            "- Ordinary grouped comparisons, bar charts, line charts, boxplots, scatterplots, violin plots, lollipop plots, and simple small multiples do not count as complex visualizations by themselves.",
            "- Do not invent links, sectors, hierarchy, genomic positions, set memberships, or flow transitions. If the upstream data do not support the requested structure, state that limitation and choose the closest honest complex alternative.",
        ]
    )

def _looks_like_plotting_task_text(
    *,
    task_title: str,
    task_description: str,
) -> bool:
    text = f"{task_title}\n{task_description}".lower()
    plotting_tokens = [
        "plot",
        "chart",
        "figure",
        "visualization",
        "visualisation",
        "graph",
        "scatter",
        "volcano",
        "heatmap",
        "histogram",
        "density",
        "bar chart",
        "line chart",
        "boxplot",
        "violin",
        "pca",
        "principal component",
        "umap",
        "tsne",
        "t-sne",
        "confusion matrix",
        "calibration",
        "scree",
        "network",
        "circos",
        "chord",
        "circular",
        "benchmark",
        "comparison plot",
    ]
    return any(token in text for token in plotting_tokens)

def _infer_plot_family(
    task_title: str,
    task_description: str,
    subtask_results: str = "",
) -> str:
    text = f"{task_title}\n{task_description}\n{subtask_results}".lower()
    complex_family = _plot_family_for_complex_visual_type(
        _infer_complex_visual_type(text)
    )
    if complex_family:
        return complex_family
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
    if any(token in text for token in ["circos", "chord diagram", "circular genome", "circular genomic", "synteny", "ribbon plot"]):
        return "circos"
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
    if any(token in text for token in ["scatter", "correlation", "relationship", "umap", "tsne", "pca", "volcano"]):
        return "scatter"
    if any(token in text for token in ["distribution", "histogram", "density", "violin", "boxplot", "box plot"]):
        return "distribution"
    if any(token in text for token in ["pathway", "gene set", "enrichment", "rank", "top features", "top genes"]):
        return "ranked-comparison"
    if any(token in text for token in ["compare", "comparison", "benchmark", "ablation", "method", "methods"]):
        return "comparison"
    return "comparison"

def _infer_plot_goal(
    *,
    plot_family: str,
    task_title: str,
    task_description: str,
) -> str:
    text = f"{task_title}\n{task_description}".lower()
    if plot_family == "volcano":
        return "Separate statistically strong differential signals from background points with explicit effect-size and significance thresholds."
    if plot_family == "embedding":
        return "Show sample or entity separation in a low-dimensional projection while preserving group labels and outliers."
    if plot_family == "confusion-matrix":
        return "Expose error structure across classes or contexts rather than reporting only aggregate accuracy."
    if plot_family == "calibration":
        return "Show whether confidence or probability estimates align with observed correctness."
    if plot_family == "effect-size":
        return "Highlight effect magnitude, direction, and uncertainty for the strongest signals."
    if plot_family == "pathway-network":
        return "Connect ranked biological entities or pathways into an interpretable mechanism-oriented view."
    if plot_family == "composite":
        return "Create an integrated complex scientific figure that links matrix, relationship, flow, hierarchy, genomic, or multivariate structure to one report claim."
    if plot_family == "composition":
        return "Show relative composition across groups without hiding small but meaningful categories."
    if plot_family == "missingness":
        return "Make missing data, filtering, and retained sample structure explicit for quality assessment."
    if plot_family == "coverage":
        return "Show how evidence or hit coverage is distributed across the analyzed entities."
    if plot_family == "quality-control":
        return "Surface data-quality diagnostics that affect trust in the downstream results."
    if plot_family == "network":
        return "Show relationships among entities while keeping node and edge semantics readable."
    if plot_family == "circos":
        return "Show circular genomic/entity relationships with ordered sectors, readable tracks, and sparse explicit links."
    if plot_family == "heatmap":
        return "Expose a matrix-like signal pattern while preserving exact local differences."
    if plot_family == "line":
        return "Show a trend over an ordered axis and make cross-series changes easy to compare."
    if plot_family == "scatter":
        return "Reveal relationships, gradients, or cluster separation without hiding point density."
    if plot_family == "distribution":
        return "Communicate spread, skew, and outliers rather than only central tendency."
    if plot_family == "ranked-comparison":
        if any(token in text for token in ["pathway", "gene set", "enrichment"]):
            return "Highlight the ordering and effect size of top bioinformatics hits with readable labels and an explicit ranking metric."
        return "Compare ranked entities clearly and emphasize the top signal without clutter."
    return "Compare methods or groups cleanly and make the main ranking or contrast immediately obvious."

def _infer_visualization_role(
    *,
    task_title: str,
    task_description: str,
    plot_family: str = "",
) -> str:
    text = f"{task_title}\n{task_description}\n{plot_family}".lower()
    if any(token in text for token in ["missingness", "quality", "qc", "filter", "retained", "dropped", "diagnostic"]):
        return "quality-control"
    if any(token in text for token in ["rank", "top ", "feature importance", "pathway", "enrichment", "gene set"]):
        return "ranking"
    if any(token in text for token in ["confidence", "calibration", "error", "uncertainty", "confusion"]):
        return "uncertainty"
    if any(token in text for token in ["network", "mechanism", "pathway network", "interaction"]):
        return "mechanism"
    if any(token in text for token in ["circos", "chord", "circular genome", "synteny", "ribbon"]):
        return "mechanism"
    if any(token in text for token in ["overview", "distribution", "composition", "sample", "cohort", "pca", "embedding"]):
        return "data-overview"
    if any(token in text for token in ["result", "differential", "association", "performance", "benchmark", "effect"]):
        return "core-result"
    return "supporting-evidence"

def _normalize_figure_budget(value: Any, *, default: int = 2) -> int:
    try:
        parsed = int(value) if value is not None and str(value).strip() else default
    except (TypeError, ValueError):
        parsed = default
    return max(1, min(3, parsed))
