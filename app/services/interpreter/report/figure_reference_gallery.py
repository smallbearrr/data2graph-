from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from app.services.interpreter.metadata.image_analyzer import ImageAnalyzer
from app.utils.env_utils import read_bool_env, read_positive_int_env
import logging

logger = logging.getLogger(__name__)


SUPPORTED_PLOT_FAMILIES = {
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

_GALLERY_ROOT = Path(__file__).resolve().parents[4] / "assets" / "figure_reference_gallery"
_GALLERY_JSON_PATH = _GALLERY_ROOT / "gallery.json"
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "about",
    "be",
    "by",
    "for",
    "figure",
    "from",
    "in",
    "into",
    "is",
    "of",
    "on",
    "or",
    "plot",
    "show",
    "shows",
    "that",
    "the",
    "this",
    "to",
    "using",
    "with",
}

_PLOT_FAMILY_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "scatter": (
        "scatter",
        "pca",
        "umap",
        "tsne",
        "t-sne",
        "embedding",
        "cluster",
        "clusters",
        "projection",
        "separation",
        "points",
    ),
    "volcano": (
        "volcano",
        "differential",
        "significance",
        "effect",
        "fold",
        "threshold",
        "scatter",
    ),
    "embedding": (
        "embedding",
        "pca",
        "umap",
        "tsne",
        "projection",
        "cluster",
        "separation",
        "scatter",
    ),
    "comparison": (
        "comparison",
        "compare",
        "benchmark",
        "bar",
        "bars",
        "performance",
        "methods",
        "method",
        "ari",
        "nmi",
        "score",
        "scores",
        "variance",
        "metrics",
    ),
    "ranked-comparison": (
        "rank",
        "ranked",
        "ranking",
        "top",
        "ordered",
        "sorted",
        "importance",
        "pathway",
        "enrichment",
        "gene",
        "feature",
        "peak",
        "peaks",
        "frequency",
        "freq",
        "cna",
        "copy-number",
        "gain",
        "loss",
    ),
    "line": (
        "line",
        "trend",
        "trajectory",
        "time",
        "series",
        "epoch",
        "iteration",
        "curve",
        "scree",
    ),
    "heatmap": (
        "heatmap",
        "matrix",
        "correlation",
        "confusion",
        "coefficient",
        "similarity",
    ),
    "confusion-matrix": (
        "confusion",
        "matrix",
        "classification",
        "error",
        "class",
        "accuracy",
        "heatmap",
    ),
    "distribution": (
        "distribution",
        "histogram",
        "density",
        "violin",
        "boxplot",
        "box",
        "spread",
        "outlier",
    ),
    "calibration": (
        "calibration",
        "confidence",
        "reliability",
        "probability",
        "correctness",
        "curve",
        "line",
    ),
    "effect-size": (
        "effect",
        "effect-size",
        "magnitude",
        "direction",
        "odds",
        "fold",
        "forest",
        "lollipop",
    ),
    "pathway-network": (
        "pathway",
        "network",
        "gene",
        "interaction",
        "mechanism",
        "enrichment",
        "graph",
    ),
    "composition": (
        "composition",
        "proportion",
        "fraction",
        "percentage",
        "stacked",
        "breakdown",
    ),
    "missingness": (
        "missingness",
        "missing",
        "retained",
        "dropped",
        "filter",
        "quality",
        "matrix",
    ),
    "coverage": (
        "coverage",
        "depth",
        "hit",
        "retained",
        "cumulative",
        "distribution",
    ),
    "quality-control": (
        "quality",
        "qc",
        "diagnostic",
        "filtering",
        "outlier",
        "missingness",
    ),
    "network": (
        "network",
        "graph",
        "node",
        "edge",
        "relationship",
        "interaction",
    ),
    "circos": (
        "circos",
        "circular",
        "chord",
        "ribbon",
        "genome",
        "genomic",
        "chromosome",
        "synteny",
        "link",
        "links",
        "ring",
        "ideogram",
    ),
    "composite": (
        "composite",
        "integrated",
        "matrix-link",
        "mantel",
        "sankey",
        "alluvial",
        "parallel sets",
        "upset",
        "clustered",
        "dendrogram",
        "hierarchy",
        "sunburst",
        "treemap",
        "parallel coordinates",
        "bubble matrix",
        "genomic track",
        "streamgraph",
    ),
}

_REFERENCE_FAMILY_ALIASES: Dict[str, Tuple[str, ...]] = {
    "volcano": ("scatter",),
    "embedding": ("scatter",),
    "confusion-matrix": ("heatmap",),
    "calibration": ("line", "comparison"),
    "effect-size": ("ranked-comparison", "comparison", "scatter"),
    "pathway-network": ("ranked-comparison", "network", "heatmap"),
    "composition": ("comparison", "distribution"),
    "missingness": ("heatmap", "distribution"),
    "coverage": ("distribution", "ranked-comparison", "line"),
    "quality-control": ("distribution", "heatmap", "comparison"),
    "network": ("heatmap", "ranked-comparison"),
    "circos": ("network", "pathway-network", "heatmap"),
    "composite": ("heatmap", "network", "pathway-network", "circos", "ranked-comparison"),
}


def default_gallery_root() -> Path:
    return _GALLERY_ROOT


def default_gallery_json_path() -> Path:
    return _GALLERY_JSON_PATH


def _safe_text(value: Any) -> str:
    return str(value or "").strip()


def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9][a-z0-9\-\+\.]{1,}", str(text or "").lower())
    return [token for token in tokens if token not in _STOPWORDS]


def _flatten_content(content: Any, *, max_items: int = 12) -> str:
    if isinstance(content, dict):
        parts: List[str] = []
        for key, value in list(content.items())[:max_items]:
            if isinstance(value, list):
                preview = ", ".join(str(item) for item in value[:5])
            else:
                preview = str(value)
            parts.append(f"{key}: {preview}")
        return " | ".join(parts)
    if isinstance(content, list):
        return ", ".join(str(item) for item in content[:max_items])
    return _safe_text(content)


def _parse_canvas_ratio(visual_intent: str) -> str:
    match = re.search(
        r"width\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*height\s*=\s*([0-9]+(?:\.[0-9]+)?)",
        visual_intent or "",
        flags=re.IGNORECASE,
    )
    if not match:
        return ""
    width = float(match.group(1))
    height = float(match.group(2))
    if height <= 0:
        return ""
    return f"{width / height:.1f}"


def _derive_plot_family(*, visual_intent: str, original_category: str) -> str:
    text = f"{visual_intent}\n{original_category}".lower()
    if any(
        token in text
        for token in (
            "mantel",
            "matrix-link",
            "matrix link",
            "sankey",
            "alluvial",
            "parallel sets",
            "upset",
            "clustermap",
            "clustered heatmap",
            "dendrogram",
            "sunburst",
            "treemap",
            "parallel coordinates",
            "bubble matrix",
            "genomic track",
            "streamgraph",
            "composite figure",
            "integrated figure",
        )
    ):
        return "composite"
    if any(token in text for token in _PLOT_FAMILY_SYNONYMS["heatmap"]):
        return "heatmap"
    if any(token in text for token in _PLOT_FAMILY_SYNONYMS["circos"]):
        return "circos"
    if any(token in text for token in ("line chart", "line plot", "trend", "trajectory", "scree", "time series")):
        return "line"
    if any(token in text for token in ("scatter", "pca", "umap", "tsne", "t-sne", "embedding")):
        return "scatter"
    if any(token in text for token in ("distribution", "histogram", "density", "violin", "boxplot", "box plot")):
        return "distribution"
    if any(token in text for token in ("ranked", "top ", "ordered", "sorted", "pathway", "enrichment", "feature importance")):
        return "ranked-comparison"
    if any(
        token in text
        for token in ("bar chart", "comparison", "benchmark", "method", "methods", "error bar", "error point")
    ):
        return "comparison"
    if original_category.lower() in {"scatter", "pip", "quiver"}:
        return "scatter"
    if original_category.lower() in {"bar", "errorbar", "errorpoint", "radar"}:
        return "comparison"
    if original_category.lower() == "line":
        return "line"
    if original_category.lower() == "heatmap":
        return "heatmap"
    return ""


def _derive_style_cues(*, plot_family: str, visual_intent: str, original_category: str, rounded_ratio: str) -> List[str]:
    text = f"{visual_intent}\n{original_category}".lower()
    cues: List[str] = []
    if any(token in text for token in ("2 subplot", "2 subplots", "3 subplot", "4 subplot", "panel")):
        cues.append("multi-panel")
    if plot_family == "scatter":
        cues.extend(["clean-scatter", "cluster-separation"])
    elif plot_family == "comparison":
        cues.extend(["grouped-comparison", "direct-value-contrast"])
    elif plot_family == "ranked-comparison":
        cues.extend(["sorted-ranking", "readable-long-labels"])
    elif plot_family == "line":
        cues.extend(["marked-lines", "ordered-trend"])
    elif plot_family == "heatmap":
        cues.extend(["annotated-matrix", "muted-colormap"])
    elif plot_family == "distribution":
        cues.extend(["spread-and-outliers", "distribution-shape"])
    elif plot_family == "circos":
        cues.extend(["circular-layout", "ribbon-links", "concentric-rings"])
    elif plot_family == "composite":
        cues.extend(["linked-views", "structural-complexity", "integrated-evidence"])
    if any(token in text for token in ("legend", "legends")):
        cues.append("external-legend")
    if any(token in text for token in ("error bar", "error bars", "std", "confidence interval")):
        cues.append("error-encoding")
    if any(token in text for token in ("annotat", "label")):
        cues.append("light-annotation")
    if rounded_ratio:
        try:
            ratio = float(rounded_ratio)
            if ratio >= 1.6:
                cues.append("wide-canvas")
            elif ratio <= 0.9:
                cues.append("square-canvas")
        except ValueError:
            pass
    cues.append("publication-style")
    return list(dict.fromkeys(cues))


def _derive_layout_motifs(*, visual_intent: str, plot_family: str, style_cues: Sequence[str]) -> List[str]:
    text = visual_intent.lower()
    motifs: List[str] = []
    if "multi-panel" in style_cues:
        motifs.append("aligned-subplots")
    if "wide-canvas" in style_cues:
        motifs.append("wide-landscape")
    if "square-canvas" in style_cues:
        motifs.append("square-panel")
    if plot_family in {"comparison", "ranked-comparison"}:
        motifs.append("sorted-category-axis")
    if plot_family == "scatter":
        motifs.append("external-legend" if "external-legend" in style_cues else "light-legend")
    if plot_family == "heatmap":
        motifs.append("tight-matrix")
    if plot_family == "circos":
        motifs.extend(["circular-track-layout", "curved-link-bundles"])
    if plot_family == "composite":
        motifs.extend(["linked-panels", "matrix-or-relation-layout"])
    if any(token in text for token in ("title", "titled")):
        motifs.append("explicit-panel-titles")
    return list(dict.fromkeys(motifs))


def _extract_visual_keywords(*, visual_intent: str, plot_family: str, original_category: str, content_text: str) -> List[str]:
    tokens = _tokenize("\n".join([visual_intent, plot_family, original_category, content_text]))
    expanded: List[str] = list(tokens)
    for family, synonyms in _PLOT_FAMILY_SYNONYMS.items():
        if family == plot_family:
            expanded.extend(synonyms)
    return list(dict.fromkeys(expanded))


def normalize_reference_entry(raw_entry: Dict[str, Any], *, image_path: str) -> Dict[str, Any]:
    visual_intent = _safe_text(raw_entry.get("visual_intent"))
    original_category = _safe_text(raw_entry.get("original_category") or raw_entry.get("category"))
    content = raw_entry.get("content") if isinstance(raw_entry.get("content"), dict) else {}
    content_text = _flatten_content(content)
    rounded_ratio = _parse_canvas_ratio(visual_intent)
    plot_family = _derive_plot_family(
        visual_intent=visual_intent,
        original_category=original_category,
    )
    style_cues = _derive_style_cues(
        plot_family=plot_family,
        visual_intent=visual_intent,
        original_category=original_category,
        rounded_ratio=rounded_ratio,
    )
    layout_motifs = _derive_layout_motifs(
        visual_intent=visual_intent,
        plot_family=plot_family,
        style_cues=style_cues,
    )
    visual_keywords = _extract_visual_keywords(
        visual_intent=visual_intent,
        plot_family=plot_family,
        original_category=original_category,
        content_text=content_text,
    )
    return {
        "id": _safe_text(raw_entry.get("id")),
        "image_path": image_path.replace("\\", "/"),
        "visual_intent": visual_intent,
        "original_category": original_category,
        "content": content,
        "content_text": content_text,
        "rounded_ratio": rounded_ratio,
        "plot_family": plot_family,
        "style_cues": style_cues,
        "visual_keywords": visual_keywords,
        "layout_motifs": layout_motifs,
    }


@dataclass(frozen=True)
class FigureReference:
    id: str
    image_path: str
    visual_intent: str
    original_category: str
    content: Dict[str, Any]
    content_text: str
    rounded_ratio: str
    plot_family: str
    style_cues: List[str]
    visual_keywords: List[str]
    layout_motifs: List[str]


@dataclass(frozen=True)
class FigureReferenceMatch:
    reference: FigureReference
    score: int
    reasons: List[str]


@dataclass(frozen=True)
class FigureCritiqueResult:
    critic_issues: List[str]
    revised_plot_spec: str
    retry_recommended: bool
    issue_flags: List[str]
    reviewed_figure_paths: List[str]
    visual_audits: List[Dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "critic_issues": list(self.critic_issues),
            "revised_plot_spec": self.revised_plot_spec,
            "retry_recommended": bool(self.retry_recommended),
            "issue_flags": list(self.issue_flags),
            "reviewed_figure_paths": list(self.reviewed_figure_paths),
            "visual_audits": list(self.visual_audits),
        }


class FigureReferenceGallery:
    def __init__(self, gallery_path: Path | str):
        self.gallery_path = Path(gallery_path)
        raw = json.loads(self.gallery_path.read_text(encoding="utf-8"))
        self.references = [self._parse_reference(item) for item in raw if isinstance(item, dict)]

    @staticmethod
    def _parse_reference(item: Dict[str, Any]) -> FigureReference:
        return FigureReference(
            id=_safe_text(item.get("id")),
            image_path=_safe_text(item.get("image_path")),
            visual_intent=_safe_text(item.get("visual_intent")),
            original_category=_safe_text(item.get("original_category")),
            content=item.get("content") if isinstance(item.get("content"), dict) else {},
            content_text=_safe_text(item.get("content_text")),
            rounded_ratio=_safe_text(item.get("rounded_ratio")),
            plot_family=_safe_text(item.get("plot_family")),
            style_cues=list(item.get("style_cues") or []),
            visual_keywords=list(item.get("visual_keywords") or []),
            layout_motifs=list(item.get("layout_motifs") or []),
        )

    @classmethod
    @lru_cache(maxsize=1)
    def default(cls) -> "FigureReferenceGallery":
        return cls(default_gallery_json_path())


class FigureReferenceRetriever:
    def __init__(self, gallery: Optional[FigureReferenceGallery] = None):
        self.gallery = gallery or FigureReferenceGallery.default()

    def build_context(
        self,
        *,
        task_title: str,
        task_description: str,
        plot_family: str,
        subtask_results: str = "",
        visualization_purpose: str = "",
        visualization_analysis: str = "",
        top_k: int = 3,
    ) -> Dict[str, Any]:
        normalized_family = plot_family if plot_family in SUPPORTED_PLOT_FAMILIES else ""
        query_text = "\n".join(
            part
            for part in [
                task_title,
                task_description,
                subtask_results,
                visualization_purpose,
                visualization_analysis,
            ]
            if _safe_text(part)
        )
        query_terms = self._expand_query_terms(query_text=query_text, plot_family=normalized_family)
        matches = self._rank_matches(
            query_terms=query_terms,
            plot_family=normalized_family,
            query_text=query_text,
            top_k=top_k,
        )
        aggregated_style_cues = self._aggregate_style_cues(matches)
        reference_visual_patterns = self._derive_reference_visual_patterns(matches, aggregated_style_cues)
        prompt_block = self._build_reference_prompt_block(
            plot_family=normalized_family,
            matches=matches,
            aggregated_style_cues=aggregated_style_cues,
            reference_visual_patterns=reference_visual_patterns,
        )
        planner_spec = self._build_figure_planner_spec(
            plot_family=normalized_family,
            task_title=task_title,
            task_description=task_description,
            aggregated_style_cues=aggregated_style_cues,
            reference_visual_patterns=reference_visual_patterns,
            matches=matches,
        )
        return {
            "plot_family": normalized_family,
            "reference_ids": [match.reference.id for match in matches],
            "reference_summary": [
                {
                    "id": match.reference.id,
                    "image_path": match.reference.image_path,
                    "plot_family": match.reference.plot_family,
                    "score": match.score,
                    "reasons": list(match.reasons),
                    "style_cues": list(match.reference.style_cues),
                }
                for match in matches
            ],
            "style_cues": aggregated_style_cues,
            "reference_visual_patterns": reference_visual_patterns,
            "reference_prompt_block": prompt_block,
            "figure_planner_spec": planner_spec,
        }

    def _expand_query_terms(self, *, query_text: str, plot_family: str) -> List[str]:
        text = query_text.lower()
        terms = set(_tokenize(query_text))
        if plot_family in _PLOT_FAMILY_SYNONYMS:
            terms.update(_PLOT_FAMILY_SYNONYMS[plot_family])
        if any(token in text for token in ("pca", "umap", "tsne", "embedding", "cluster separation")):
            terms.update({"scatter", "cluster", "clusters", "points", "separation", "legend"})
        if "volcano" in text:
            terms.update({"volcano", "scatter", "significance", "effect", "threshold", "differential"})
        if any(token in text for token in ("clustering", "benchmark", "compare", "comparison", "ari", "nmi", "accuracy")):
            terms.update({"comparison", "benchmark", "bar", "bars", "performance", "error", "methods"})
        if any(token in text for token in ("confusion", "classification error")):
            terms.update({"confusion", "matrix", "heatmap", "error", "class", "accuracy"})
        if any(token in text for token in ("calibration", "confidence", "reliability")):
            terms.update({"calibration", "confidence", "curve", "line", "probability", "correctness"})
        if any(token in text for token in ("effect size", "odds ratio", "fold change")):
            terms.update({"effect", "magnitude", "direction", "ranked", "forest", "lollipop"})
        if any(token in text for token in ("missingness", "missing data", "quality control", "qc")):
            terms.update({"missingness", "quality", "matrix", "filter", "diagnostic", "distribution"})
        if any(token in text for token in ("coverage", "hit coverage", "retained")):
            terms.update({"coverage", "distribution", "ranked", "cumulative", "retained"})
        if any(token in text for token in ("network", "interaction", "pathway network")):
            terms.update({"network", "graph", "node", "edge", "pathway", "relationship"})
        if any(token in text for token in ("circos", "circular", "chord", "ribbon", "synteny", "genome", "chromosome")):
            terms.update({"circos", "circular", "chord", "ribbon", "genome", "chromosome", "synteny", "ring", "link"})
        if any(token in text for token in ("explained variance", "variance", "scree", "principal component")):
            terms.update({"comparison", "variance", "ranked", "bar", "bars", "ordered"})
        if any(token in text for token in ("heatmap", "correlation", "matrix")):
            terms.update({"heatmap", "matrix", "annotated"})
        if any(token in text for token in ("histogram", "distribution", "density", "boxplot", "violin")):
            terms.update({"distribution", "histogram", "density", "boxplot", "violin"})
        if any(token in text for token in ("subplot", "panel", "combine")):
            terms.update({"subplots", "panel", "multi-panel"})
        return sorted(terms)

    def _rank_matches(
        self,
        *,
        query_terms: Sequence[str],
        plot_family: str,
        query_text: str,
        top_k: int,
    ) -> List[FigureReferenceMatch]:
        matches: List[FigureReferenceMatch] = []
        query_term_set = set(query_terms)
        for reference in self.gallery.references:
            if not reference.plot_family:
                continue
            score, reasons = self._score_reference(
                reference=reference,
                query_terms=query_term_set,
                plot_family=plot_family,
                query_text=query_text,
            )
            if score <= 0:
                continue
            matches.append(FigureReferenceMatch(reference=reference, score=score, reasons=reasons))
        matches.sort(
            key=lambda item: (
                -item.score,
                item.reference.plot_family != plot_family,
                item.reference.id,
            )
        )
        return matches[: max(1, top_k)]

    def _score_reference(
        self,
        *,
        reference: FigureReference,
        query_terms: set[str],
        plot_family: str,
        query_text: str,
    ) -> Tuple[int, List[str]]:
        score = 0
        reasons: List[str] = []
        if plot_family and reference.plot_family == plot_family:
            score += 120
            reasons.append(f"exact family match ({plot_family})")
        elif plot_family and reference.plot_family in _REFERENCE_FAMILY_ALIASES.get(plot_family, ()):
            score += 82
            reasons.append(f"compatible reference family for {plot_family}")
        elif plot_family in {"comparison", "ranked-comparison"} and reference.plot_family in {
            "comparison",
            "ranked-comparison",
        }:
            score += 70
            reasons.append("close comparison-family match")
        elif plot_family:
            return 0, []

        overlap = sorted(query_terms.intersection(reference.visual_keywords))
        if overlap:
            capped = overlap[:5]
            score += min(48, len(capped) * 10)
            reasons.append("intent overlap: " + ", ".join(capped))

        if "multi-panel" in query_terms and "multi-panel" in reference.style_cues:
            score += 14
            reasons.append("matching multi-panel layout cue")
        if "legend" in query_terms and "external-legend" in reference.style_cues:
            score += 8
            reasons.append("legend placement cue")
        if any(token in query_text.lower() for token in ("pca", "umap", "tsne", "embedding")) and reference.plot_family == "scatter":
            score += 14
            reasons.append("embedding-style scatter preference")
        if any(token in query_text.lower() for token in ("benchmark", "comparison", "performance", "ari", "nmi")) and reference.plot_family in {
            "comparison",
            "ranked-comparison",
        }:
            score += 12
            reasons.append("method comparison semantics")
        if any(token in query_text.lower() for token in ("rank", "top", "ordered", "variance")) and "sorted-category-axis" in reference.layout_motifs:
            score += 8
            reasons.append("ordered category layout")
        return score, reasons

    @staticmethod
    def _aggregate_style_cues(matches: Sequence[FigureReferenceMatch]) -> List[str]:
        counter: Counter[str] = Counter()
        for match in matches:
            counter.update(match.reference.style_cues)
        return [cue for cue, _ in counter.most_common(8)]

    @staticmethod
    def _derive_reference_visual_patterns(
        matches: Sequence[FigureReferenceMatch],
        aggregated_style_cues: Sequence[str],
    ) -> List[str]:
        patterns: List[str] = []
        if "multi-panel" in aggregated_style_cues:
            patterns.append("Use a compact multi-panel layout with aligned titles and shared visual rhythm.")
        if "clean-scatter" in aggregated_style_cues:
            patterns.append("Keep scatter markers compact and separate groups with both color and marker shape.")
        if "grouped-comparison" in aggregated_style_cues:
            patterns.append("Use consistent method ordering so cross-group contrasts are visible at a glance.")
        if "sorted-ranking" in aggregated_style_cues:
            patterns.append("Sort categories explicitly by the reporting metric instead of leaving bars unordered.")
        if "external-legend" in aggregated_style_cues:
            patterns.append("Place the legend outside the densest data region to avoid covering marks.")
        if "annotated-matrix" in aggregated_style_cues:
            patterns.append("For compact matrices, annotate values in-cell and keep the palette muted.")
        if "circular-layout" in aggregated_style_cues:
            patterns.append("Use concentric tracks and curved links sparingly so the circular structure stays readable.")
        if "wide-canvas" in aggregated_style_cues:
            patterns.append("Prefer a wide canvas when labels or comparisons need horizontal breathing room.")
        if not patterns and matches:
            patterns.append("Mirror the reference figures' clean spacing and restrained publication-style typography.")
        return patterns[:5]

    @staticmethod
    def _build_reference_prompt_block(
        *,
        plot_family: str,
        matches: Sequence[FigureReferenceMatch],
        aggregated_style_cues: Sequence[str],
        reference_visual_patterns: Sequence[str],
    ) -> str:
        if not matches:
            return ""
        lines = ["## Reference Figures"]
        for match in matches:
            lines.append(
                f"- {match.reference.id} [{match.reference.plot_family}] ({match.reference.image_path}): "
                f"{match.reference.visual_intent}"
            )
            if match.reasons:
                lines.append(f"  - Why this reference: {'; '.join(match.reasons)}")
            if match.reference.style_cues:
                lines.append(f"  - Style cues: {', '.join(match.reference.style_cues[:6])}")
        if aggregated_style_cues:
            lines.append("## Shared Design Patterns")
            lines.append("- " + ", ".join(aggregated_style_cues[:8]))
        lines.append("## Do/Don't")
        lines.append("- Do borrow layout, spacing, and readability motifs from the references without cloning their subject matter.")
        lines.append("- Do keep titles, legends, and axis labels concise and publication-oriented.")
        lines.append("- Don't fall back to generic default seaborn screenshots or cluttered exploratory layouts.")
        lines.append("- Don't ignore the requested plot family just because a different reference looks more decorative.")
        if reference_visual_patterns:
            lines.append("## Preferred Subplot/Layout Motifs")
            for pattern in reference_visual_patterns:
                lines.append(f"- {pattern}")
        if plot_family:
            lines.append(f"- Resolve any ambiguity in favor of the requested plot family: {plot_family}.")
        return "\n".join(lines)

    @staticmethod
    def _build_figure_planner_spec(
        *,
        plot_family: str,
        task_title: str,
        task_description: str,
        aggregated_style_cues: Sequence[str],
        reference_visual_patterns: Sequence[str],
        matches: Sequence[FigureReferenceMatch],
    ) -> str:
        if not plot_family:
            return ""
        lines = ["## Figure Planner Spec", f"- Plot family: {plot_family}"]
        if plot_family in {"scatter", "embedding"}:
            lines.append("- Figure structure: prefer one focused scatter panel or a small aligned set of scatter panels.")
            lines.append("- Data mapping: x/y should be quantitative axes or embedding axes; encode groups with color and, when useful, marker shape.")
        elif plot_family == "volcano":
            lines.append("- Figure structure: use a significance scatter plot with fold/effect size on x and transformed significance on y.")
            lines.append("- Data mapping: include threshold guide lines and label only the strongest interpretable hits.")
        elif plot_family in {"comparison", "ranked-comparison"}:
            lines.append("- Figure structure: prefer a single strong summary comparison chart before any auxiliary panels.")
            lines.append("- Data mapping: use category/method on one axis and the evaluation metric on the other.")
        elif plot_family == "line":
            lines.append("- Figure structure: prefer one ordered axis with distinct series and markers at each point.")
        elif plot_family in {"heatmap", "confusion-matrix", "missingness"}:
            lines.append("- Figure structure: prefer one compact matrix with a readable scale and optional in-cell values.")
        elif plot_family in {"distribution", "quality-control", "coverage"}:
            lines.append("- Figure structure: prefer one chart that reveals spread and outliers rather than only means.")
        elif plot_family == "calibration":
            lines.append("- Figure structure: prefer confidence-bin or reliability curves with a diagonal reference when applicable.")
        elif plot_family == "effect-size":
            lines.append("- Figure structure: prefer signed dot, lollipop, or forest-style plots that preserve magnitude and direction.")
        elif plot_family in {"pathway-network", "network"}:
            lines.append("- Figure structure: use a compact relationship view only when edges are explicit; otherwise use a ranked pathway/entity summary.")
        elif plot_family == "circos":
            lines.append("- Figure structure: use concentric circular tracks for ordered genomic/entity axes with curved ribbons only for explicit links.")
            lines.append("- Data mapping: keep sectors ordered, track semantics distinct, and link opacity low enough to avoid a dense hairball.")
        elif plot_family == "composite":
            lines.append("- Figure structure: use a genuinely structural complex view such as matrix plus arcs/links, Sankey/alluvial/parallel sets, UpSet, clustered matrix with dendrogram/annotation tracks, hierarchy, genomic tracks, or parallel coordinates.")
            lines.append("- Data mapping: at least one panel or layer must encode explicit relationships, memberships, flows, hierarchy, matrix structure, genomic/spatial position, or multivariate profiles.")
            lines.append("- Ordinary grouped bars, line charts, boxplots, scatters, violins, lollipops, and simple small multiples do not satisfy a composite requirement by themselves.")
        elif plot_family == "composition":
            lines.append("- Figure structure: prefer stacked bars or proportional small multiples over pie charts.")
        lines.append("- Style: use a low-saturation cool-toned scientific color style with only one restrained warm accent for highlighted results; avoid rainbow, jet, neon, highly saturated, or decorative palettes.")
        lines.append("- Figure pack policy: produce 1-3 distinct reportable views only when each view supports a different textual claim.")
        lines.append("- Titles/labels: make the chart self-explanatory without long captions embedded inside the canvas.")
        lines.append("- Legend policy: keep legends away from dense marks and remove redundant legend entries.")
        if aggregated_style_cues:
            lines.append("- Reference-informed style cues: " + ", ".join(aggregated_style_cues[:6]))
        if reference_visual_patterns:
            lines.append("- Reference-informed layout motifs:")
            for pattern in reference_visual_patterns[:4]:
                lines.append(f"  - {pattern}")
        if matches:
            lines.append("- Reference IDs to emulate structurally: " + ", ".join(match.reference.id for match in matches))
        lines.append(f"- Task anchor: {task_title}")
        lines.append(f"- Task framing: {task_description}")
        return "\n".join(lines)


class FigureCritic:
    _read_bool_env = staticmethod(read_bool_env)
    _read_positive_int_env = staticmethod(read_positive_int_env)

    @staticmethod
    def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
        """String-aware JSON object scanner (ignores braces inside strings).

        Deliberately distinct from text_utils.extract_json_object and
        report_json_contract.extract_json_object -- see the docstring in
        app/utils/text_utils.py for the strategy comparison.
        """
        raw = str(text or "")
        if not raw.strip():
            return None
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except Exception as exc:
            logger.debug("_extract_json_object: suppressed error: %s", exc)

        in_string = False
        escape = False
        depth = 0
        start_index: Optional[int] = None
        for index, ch in enumerate(raw):
            if escape:
                escape = False
                continue
            if ch == "\\" and in_string:
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == "{":
                if depth == 0:
                    start_index = index
                depth += 1
                continue
            if ch != "}":
                continue
            if depth == 0:
                continue
            depth -= 1
            if depth != 0 or start_index is None:
                continue
            candidate = raw[start_index : index + 1]
            try:
                parsed = json.loads(candidate)
            except Exception as exc:
                logger.debug("_extract_json_object: suppressed error: %s", exc)
                continue
            if isinstance(parsed, dict):
                return parsed
        return None

    @staticmethod
    def _normalize_visual_severity(value: Any) -> str:
        text = str(value or "").strip().lower()
        if text in {"fail", "failed", "error", "critical", "severe"}:
            return "fail"
        if text in {"warning", "warn", "minor"}:
            return "warning"
        return "pass"

    @staticmethod
    def _resolve_figure_path(path_text: str, output_dir: Optional[Path | str]) -> Optional[Path]:
        normalized = str(path_text or "").strip()
        if not normalized:
            return None
        candidate = Path(normalized)
        if candidate.is_absolute() and candidate.is_file():
            return candidate
        if candidate.is_file():
            return candidate.resolve()
        if output_dir:
            output_candidate = Path(output_dir) / normalized
            if output_candidate.is_file():
                return output_candidate.resolve()
        return None

    @staticmethod
    def _deterministic_visual_audit(
        *,
        plot_family: str,
        task_title: str,
        task_description: str,
        artifact_path: str,
        resolved_path: Path,
    ) -> Optional[Dict[str, Any]]:
        suffix = resolved_path.suffix.lower()
        if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
            return None

        try:
            from PIL import Image
            import numpy as np

            with Image.open(resolved_path) as image:
                rgb = image.convert("RGB")
                if max(rgb.size) > 1400:
                    rgb.thumbnail((1400, 1400))
                arr = np.asarray(rgb)
        except Exception as exc:
            logger.warning("_deterministic_visual_audit: suppressed error: %s", exc)
            return {
                "severity": "warning",
                "issues": [f"Deterministic visual audit unavailable: {exc}"],
                "visual_checks": {},
                "retry_guidance": "",
                "reviewed_artifact": artifact_path,
                "reviewed_path": str(resolved_path),
                "model": "deterministic_pixel_audit",
                "audit_status": "error",
            }

        if arr.size == 0:
            return None

        nonwhite = (arr < 245).any(axis=2)
        full_nonwhite = float(nonwhite.mean())
        issues: List[str] = []
        checks: Dict[str, Any] = {
            "structure_ok": True,
            "blank_ok": True,
            "labels_ok": True,
            "layout_ok": True,
            "clipping_ok": True,
            "palette_ok": True,
            "nonwhite_fraction": round(full_nonwhite, 5),
        }

        if full_nonwhite < 0.018:
            issues.append(
                "The image is almost entirely blank; visible marks occupy too little of the canvas."
            )
            checks["blank_ok"] = False
            checks["structure_ok"] = False

        task_text = f"{task_title}\n{task_description}".lower()
        family_text = str(plot_family or "").strip().lower()
        try:
            import colorsys

            visible_pixels = arr[nonwhite]
            if visible_pixels.size:
                sample = visible_pixels.reshape(-1, 3)
                if sample.shape[0] > 50000:
                    sample = sample[:: max(1, sample.shape[0] // 50000)]
                hsv = np.asarray([colorsys.rgb_to_hsv(*(pixel / 255.0)) for pixel in sample], dtype=float)
                saturation = hsv[:, 1]
                value = hsv[:, 2]
                high_sat_fraction = float(((saturation > 0.72) & (value > 0.45)).mean())
                neon_fraction = float(((saturation > 0.82) & (value > 0.78)).mean())
                hue_bins = np.histogram(hsv[saturation > 0.45, 0], bins=12, range=(0.0, 1.0))[0]
                active_hue_bins = int((hue_bins > max(15, sample.shape[0] * 0.006)).sum())
                checks.update(
                    {
                        "high_saturation_fraction": round(high_sat_fraction, 5),
                        "neon_fraction": round(neon_fraction, 5),
                        "active_hue_bins": active_hue_bins,
                    }
                )
                explicit_palette_exception = any(
                    token in task_text
                    for token in ("rainbow required", "jet required", "spectral colormap", "full spectrum")
                )
                if not explicit_palette_exception and (neon_fraction > 0.18 or (high_sat_fraction > 0.36 and active_hue_bins >= 6)):
                    issues.append(
                        "The palette appears rainbow/neon/highly saturated instead of the required restrained cool-toned scientific style."
                    )
                    checks["palette_ok"] = False
        except Exception as exc:
            logger.warning("_deterministic_visual_audit: suppressed error: %s", exc)

        is_circos = family_text == "circos" or any(
            token in task_text
            for token in (
                "circos",
                "circular genome",
                "circular genomic",
                "circular track",
                "circular ideogram",
                "chord",
            )
        )
        if is_circos:
            height, width = nonwhite.shape
            yy, xx = np.ogrid[:height, :width]
            cx = (width - 1) / 2.0
            cy = (height - 1) / 2.0
            radius = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            max_radius = max(1.0, min(width, height) / 2.0)

            def ring_fraction(low: float, high: float) -> float:
                mask = (radius >= low * max_radius) & (radius < high * max_radius)
                if not bool(mask.any()):
                    return 0.0
                return float(nonwhite[mask].mean())

            inner_links = ring_fraction(0.00, 0.18)
            link_gap = ring_fraction(0.28, 0.45)
            data_rings = max(ring_fraction(0.45, 0.60), ring_fraction(0.60, 0.82))
            checks.update(
                {
                    "circos_inner_nonwhite_fraction": round(inner_links, 5),
                    "circos_middle_annulus_nonwhite_fraction": round(link_gap, 5),
                    "circos_data_ring_nonwhite_fraction": round(data_rings, 5),
                }
            )

            if full_nonwhite < 0.035 or data_rings < 0.03:
                issues.append(
                    "The expected circular genome structure is not visibly present in the main plotting area."
                )
                checks["structure_ok"] = False
                checks["blank_ok"] = False

            requires_inner_links = any(
                token in task_text
                for token in ("sv", "fusion", "breakpoint", "link", "links", "ribbon")
            )
            if requires_inner_links and inner_links < 0.018:
                issues.append(
                    "The requested SV/fusion inner link structure is missing or too sparse to be visible."
                )
                checks["blank_ok"] = False
                checks["structure_ok"] = False

            if data_rings > 0.05 and inner_links > 0.04 and link_gap < 0.02:
                issues.append(
                    "A broad middle annulus between the outer genomic tracks and central links is almost empty."
                )
                checks["blank_ok"] = False
                checks["layout_ok"] = False

        if str(plot_family or "").strip().lower() == "heatmap" or any(
            token in task_text for token in ("heatmap", "matrix", "landscape")
        ):
            height, width = arr.shape[:2]
            top = int(height * 0.08)
            bottom = int(height * 0.88)
            right = int(width * 0.62)
            if bottom > top and right > 0:
                main = arr[top:bottom, :right]
                if main.size > 0:
                    maxc = main.max(axis=2)
                    minc = main.min(axis=2)
                    colored = (maxc - minc > 22) & (maxc < 250) & (minc < 248)
                    colored_fraction = float(colored.mean())
                    left_fraction = float(colored[:, : max(1, int(colored.shape[1] * 0.25))].mean())
                    right_start = int(colored.shape[1] * 0.60)
                    right_fraction = float(colored[:, right_start:].mean()) if right_start < colored.shape[1] else 0.0
                    checks.update(
                        {
                            "heatmap_colored_fraction": round(colored_fraction, 5),
                            "heatmap_left_fraction": round(left_fraction, 5),
                            "heatmap_right_fraction": round(right_fraction, 5),
                        }
                    )
                    if colored_fraction < 0.045:
                        issues.append(
                            "The main heatmap area is mostly blank/white and does not show a complete genomic landscape."
                        )
                        checks["blank_ok"] = False
                        checks["structure_ok"] = False
                    if left_fraction > 0.02 and right_fraction < 0.006:
                        issues.append(
                            "The heatmap content is concentrated in the left portion while the right genomic span remains almost empty."
                        )
                        checks["blank_ok"] = False
                        checks["layout_ok"] = False

        if not issues:
            return None

        return {
            "severity": "fail",
            "issues": issues,
            "visual_checks": checks,
            "retry_guidance": (
                "Regenerate the figure so the main plotting area contains a coherent data-bearing "
                "visualization. For circos figures, fill the middle/inner annulus with visible "
                "links, ribbons, event ticks, or density tracks instead of leaving a broad white gap."
            ),
            "reviewed_artifact": artifact_path,
            "reviewed_path": str(resolved_path),
            "model": "deterministic_pixel_audit",
            "audit_status": "ok",
        }

    @staticmethod
    def _build_visual_audit_prompt(
        *,
        plot_family: str,
        task_title: str,
        task_description: str,
        artifact_path: str,
    ) -> str:
        task_text = f"{task_title}\n{task_description}".lower()
        circos_block = ""
        if str(plot_family or "").strip().lower() == "circos":
            circos_block = """
For circos/chord/genomic circular figures, fail the image if it is not a single coherent circular genome layout, if the center or inner rings are dominated by meaningless blank space, if tracks/links do not form an integrated circular structure, or if labels/legend severely cover the circular data marks.
Be especially strict about annular data tracks: fail if a middle ring or inner track appears as a mostly empty white annulus, if a data-bearing ring has large unexplained blank arcs, or if central links are too faint/sparse to occupy the intended inner circular region. A decorative spacer ring does not count as data.
"""
        complex_required = str(plot_family or "").strip().lower() == "composite" or any(
            token in task_text
            for token in (
                "complex visual required",
                "matrix-link",
                "mantel",
                "sankey",
                "alluvial",
                "parallel sets",
                "upset",
                "clustered-matrix",
                "clustered heatmap",
                "dendrogram",
                "hierarchy",
                "sunburst",
                "treemap",
                "parallel coordinates",
                "bubble matrix",
                "genomic track",
                "spatial-genomic",
                "temporal-flow",
                "streamgraph",
            )
        )
        complex_block = ""
        if complex_required:
            complex_block = """
For required complex/composite figures, fail the image if the visible result is only an ordinary grouped comparison, bar chart, line chart, boxplot, scatterplot, violin plot, lollipop plot, or simple small multiple.
Pass only if a real structural layer is visible: matrix plus arcs/links, node-link relationships, flow bands, set intersections, hierarchy, dendrogram/annotation tracks, genomic/spatial tracks, or multivariate profile geometry. A decorative multi-panel layout without structural relationships does not count.
"""
        design_principles_block = ""
        if FigureCritic._read_bool_env("FIGURE_DESIGN_PRINCIPLES_ENABLED", default=True):
            design_principles_block = """
Apply these manuscript figure design principles during review:
- The visible chart form should match the task's data structure and panel claim; fail obvious mismatches such as generic charts for explicit network/genomic topology.
- Empty space is acceptable only when it separates groups, protects labels, or creates reading order; fail large unexplained blank regions in the main data-bearing area.
- The layout should make comparison auditable through aligned axes, ordered sectors/rows, reference geometry, or readable legends when those are needed for interpretation.
- Typography should form a clear hierarchy; fail severe label overlap, clipped labels, or annotations/legends that obscure data marks.
- Colors should have consistent semantics and should not hide signed effects, ordered magnitudes, or categorical classes through ambiguous palettes.
- Enforce a low-saturation cool-toned scientific color style with only one restrained warm accent for highlights; fail rainbow/jet, neon, highly saturated, or decorative palettes unless explicitly required by the task.
- Titles, panel structure, and visible plotted content should agree; fail caption/title-panel mismatch when it is apparent from the canvas.
"""
        return f"""You are a strict visual-content reviewer for scientific visualization artifacts.

Review the image itself, not the file name. Focus only on visible content quality problems that a downstream report should not accept.

Task title: {task_title}
Task description: {task_description}
Expected plot family: {plot_family or "unknown"}
Artifact path: {artifact_path}
{circos_block}
{complex_block}
{design_principles_block}

Check these visual failure modes:
1. Structural error: the figure type/layout is visibly wrong, broken, fragmented, or not a coherent visualization.
2. Obvious blankness: the main plotting area or expected inner region is mostly empty for no clear reason.
3. Severe label overlap: labels, tick text, annotations, or legend text overlap enough to make the figure unreadable or to obscure data marks.
4. Layout problem: legend, title, labels, or panels cover the data, collide with each other, or are badly mispositioned.
5. Clipping/cropping: important text or plot elements are cut off by image boundaries.
6. Palette violation: rainbow/jet/neon/highly saturated/decorative palettes, or inconsistent color semantics, when the task does not explicitly require them.
7. Complex-figure drift: a required complex/composite output is visibly downgraded to an ordinary chart family.

Use severity:
- "fail" only for severe visible problems that require regenerating the figure.
- "warning" for mild imperfections that do not require regeneration.
- "pass" when no visible problem is apparent.

Return exactly one JSON object with this schema and no markdown:
{{
  "severity": "pass|warning|fail",
  "issues": ["specific visible issue"],
  "visual_checks": {{
    "structure_ok": true,
    "blank_ok": true,
    "labels_ok": true,
    "layout_ok": true,
    "clipping_ok": true
  }},
  "retry_guidance": "specific redraw guidance if severity is fail, otherwise empty"
}}
"""

    def _run_visual_audits(
        self,
        *,
        plot_family: str,
        task_title: str,
        task_description: str,
        figure_paths: Sequence[str],
        output_dir: Optional[Path | str],
    ) -> Tuple[List[Dict[str, Any]], List[str], List[str], List[str], List[str]]:
        if not self._read_bool_env("FIGURE_VISUAL_AUDIT_ENABLED", default=True):
            return [], [], [], [], []

        max_images = max(1, min(10, self._read_positive_int_env("FIGURE_VISUAL_AUDIT_MAX_IMAGES", 3)))
        resolved: List[Tuple[str, Path]] = []
        for path in figure_paths:
            resolved_path = self._resolve_figure_path(path, output_dir)
            if resolved_path is None:
                continue
            resolved.append((str(path), resolved_path))
            if len(resolved) >= max_images:
                break
        if not resolved:
            return [], [], [], [], []
        if len(resolved) > 1:
            primary_resolved = [
                item for item in resolved
                if "legend" not in Path(item[0]).stem.lower()
                and "colorbar" not in Path(item[0]).stem.lower()
            ]
            if primary_resolved:
                resolved = primary_resolved

        try:
            analyzer = ImageAnalyzer.from_qwen_config(model="qwen3.5-plus")
        except Exception as exc:
            audit = {
                "severity": "warning",
                "issues": [f"Visual content audit unavailable: {exc}"],
                "visual_checks": {},
                "retry_guidance": "",
                "reviewed_artifact": "",
                "model": "qwen3.5-plus",
                "audit_status": "unavailable",
            }
            return [audit], [], ["visual_audit_unavailable"], [], [audit["issues"][0]]

        audits: List[Dict[str, Any]] = []
        issues: List[str] = []
        flags: List[str] = []
        guidance: List[str] = []
        warnings: List[str] = []

        for artifact_path, resolved_path in resolved:
            deterministic_audit = self._deterministic_visual_audit(
                plot_family=plot_family,
                task_title=task_title,
                task_description=task_description,
                artifact_path=artifact_path,
                resolved_path=resolved_path,
            )
            if not deterministic_audit:
                continue
            audits.append(deterministic_audit)
            severity = self._normalize_visual_severity(deterministic_audit.get("severity"))
            parsed_issues = [
                str(item).strip()
                for item in list(deterministic_audit.get("issues") or [])
                if str(item or "").strip()
            ]
            if severity == "fail":
                flags.append("deterministic_visual_audit_failed")
                issues.extend(f"{artifact_path}: {item}" for item in parsed_issues)
                retry_guidance = str(deterministic_audit.get("retry_guidance") or "").strip()
                if retry_guidance:
                    guidance.append(f"{artifact_path}: {retry_guidance}")
            elif severity == "warning":
                flags.append("deterministic_visual_audit_warning")
                warnings.extend(f"{artifact_path}: {item}" for item in parsed_issues)

        if issues:
            return audits, issues, flags, guidance, warnings

        for artifact_path, resolved_path in resolved:
            prompt = self._build_visual_audit_prompt(
                plot_family=plot_family,
                task_title=task_title,
                task_description=task_description,
                artifact_path=artifact_path,
            )
            try:
                raw_response = analyzer.analyze(resolved_path, prompt=prompt)
                parsed = self._extract_json_object(raw_response)
                if not isinstance(parsed, dict):
                    raise ValueError("visual audit response did not contain a JSON object")
                severity = self._normalize_visual_severity(parsed.get("severity"))
                raw_issues = parsed.get("issues")
                parsed_issues = [
                    str(item).strip()
                    for item in (raw_issues if isinstance(raw_issues, list) else [raw_issues])
                    if str(item or "").strip()
                ]
                retry_guidance = str(parsed.get("retry_guidance") or "").strip()
                visual_checks = parsed.get("visual_checks") if isinstance(parsed.get("visual_checks"), dict) else {}
                audit = {
                    "severity": severity,
                    "issues": parsed_issues,
                    "visual_checks": dict(visual_checks),
                    "retry_guidance": retry_guidance,
                    "reviewed_artifact": artifact_path,
                    "reviewed_path": str(resolved_path),
                    "model": "qwen3.5-plus",
                    "audit_status": "ok",
                }
                audits.append(audit)
                if severity == "fail":
                    flags.append("visual_content_audit_failed")
                    if parsed_issues:
                        issues.extend(f"{artifact_path}: {item}" for item in parsed_issues)
                    else:
                        issues.append(f"{artifact_path}: visual content audit failed")
                    if retry_guidance:
                        guidance.append(f"{artifact_path}: {retry_guidance}")
                elif severity == "warning":
                    flags.append("visual_content_audit_warning")
                    warnings.extend(f"{artifact_path}: {item}" for item in parsed_issues)
            except Exception as exc:
                warning = f"{artifact_path}: visual content audit unavailable: {exc}"
                audits.append(
                    {
                        "severity": "warning",
                        "issues": [warning],
                        "visual_checks": {},
                        "retry_guidance": "",
                        "reviewed_artifact": artifact_path,
                        "reviewed_path": str(resolved_path),
                        "model": "qwen3.5-plus",
                        "audit_status": "error",
                    }
                )
                flags.append("visual_audit_unavailable")
                warnings.append(warning)

        return audits, issues, flags, guidance, warnings

    def critique(
        self,
        *,
        plot_family: str,
        task_title: str,
        task_description: str,
        artifacts: Sequence[str],
        structured_results_summary: str = "",
        reference_summary: Optional[Sequence[Dict[str, Any]]] = None,
        figure_planner_spec: str = "",
        output_dir: Optional[Path | str] = None,
    ) -> FigureCritiqueResult:
        figure_paths = [str(path) for path in artifacts if str(path).lower().endswith((".png", ".jpg", ".jpeg", ".svg", ".pdf", ".webp"))]
        issues: List[str] = []
        flags: List[str] = []
        basenames = [Path(path).name.lower() for path in figure_paths]
        text = f"{task_title}\n{task_description}\n{structured_results_summary}".lower()
        task_implies_complex = plot_family == "composite" or any(
            token in text
            for token in (
                "complex visual required",
                "matrix-link",
                "matrix link",
                "mantel",
                "sankey",
                "alluvial",
                "parallel sets",
                "upset",
                "clustered-matrix",
                "clustered heatmap",
                "dendrogram",
                "hierarchy",
                "sunburst",
                "treemap",
                "parallel coordinates",
                "bubble matrix",
                "genomic track",
                "spatial-genomic",
                "temporal-flow",
                "streamgraph",
            )
        )
        if task_implies_complex and plot_family not in {"composite", "circos", "network", "pathway-network"}:
            plot_family = "composite"

        if not figure_paths:
            return FigureCritiqueResult(
                critic_issues=["No figure artifacts were produced for a visualization task."],
                revised_plot_spec="Regenerate the visualization and save at least one publication-ready figure under results/.",
                retry_recommended=True,
                issue_flags=["missing_figure_artifact"],
                reviewed_figure_paths=[],
            )

        if any(token in name for name in basenames for token in ("debug", "draft", "temp", "copy", "backup", "example")):
            issues.append("Generated figure filenames still look like temporary/debug outputs instead of final report-ready artifacts.")
            flags.append("nonfinal_figure_output")

        if plot_family in {"scatter", "embedding"}:
            if not any(
                token in name
                for name in basenames
                for token in ("scatter", "pca", "umap", "tsne", "embedding", "projection")
            ):
                issues.append("The produced figure set does not clearly contain a scatter-style embedding view.")
                flags.append("plot_family_drift")
        elif plot_family == "volcano":
            if not any(token in name for name in basenames for token in ("volcano", "differential", "significance", "fold", "effect")):
                issues.append("Expected a volcano/significance scatter artifact, but no saved figure path makes that clear.")
                flags.append("plot_family_drift")
        elif plot_family in {"comparison", "ranked-comparison"}:
            comparison_tokens = (
                "comparison",
                "performance",
                "benchmark",
                "variance",
                "rank",
                "bar",
                "top",
                "metric",
                "summary",
                "association",
                "associations",
                "burden",
                "peak",
                "peaks",
                "frequency",
                "freq",
                "map",
                "landscape",
                "gain",
                "loss",
                "cna",
                "recurrent",
            )
            if not any(token in name for name in basenames for token in comparison_tokens):
                issues.append("The produced figure set does not expose a clear summary comparison chart in its filenames/artifacts.")
                flags.append("plot_family_drift")
            if any(token in text for token in ("rank", "top", "ordered", "variance", "benchmark")) and not any(
                token in name
                for name in basenames
                for token in (
                    "rank",
                    "top",
                    "ordered",
                    "variance",
                    "performance",
                    "comparison",
                    "peak",
                    "peaks",
                    "frequency",
                    "freq",
                    "map",
                    "cna",
                    "recurrent",
                )
            ):
                issues.append("The task implies an ordered or benchmark-style comparison, but the current outputs do not signal that clearly.")
                flags.append("ordering_unclear")
        elif plot_family == "heatmap":
            if not any(token in name for name in basenames for token in ("heatmap", "matrix", "correlation")):
                issues.append("Expected a matrix-like heatmap artifact, but no saved figure path makes that clear.")
                flags.append("plot_family_drift")
        elif plot_family == "confusion-matrix":
            if not any(token in name for name in basenames for token in ("confusion", "matrix", "classification", "error")):
                issues.append("Expected a confusion-matrix/error-structure artifact, but no saved figure path makes that clear.")
                flags.append("plot_family_drift")
        elif plot_family == "distribution":
            if not any(token in name for name in basenames for token in ("hist", "distribution", "violin", "box")):
                issues.append("Expected a distribution-oriented figure, but the current outputs do not clearly indicate one.")
                flags.append("plot_family_drift")
        elif plot_family == "calibration":
            if not any(token in name for name in basenames for token in ("calibration", "confidence", "reliability")):
                issues.append("Expected a calibration/confidence artifact, but no saved figure path makes that clear.")
                flags.append("plot_family_drift")
        elif plot_family == "effect-size":
            if not any(token in name for name in basenames for token in ("effect", "fold", "odds", "beta", "forest", "lollipop")):
                issues.append("Expected an effect-size-oriented artifact, but no saved figure path makes that clear.")
                flags.append("plot_family_drift")
        elif plot_family in {"pathway-network", "network"}:
            if not any(token in name for name in basenames for token in ("network", "pathway", "graph", "interaction")):
                issues.append("Expected a network/pathway relationship artifact, but no saved figure path makes that clear.")
                flags.append("plot_family_drift")
        elif plot_family == "circos":
            if not any(token in name for name in basenames for token in ("circos", "chord", "circular", "ribbon", "synteny")):
                issues.append("Expected a circos/chord-style circular relationship artifact, but no saved figure path makes that clear.")
                flags.append("plot_family_drift")
        elif plot_family == "composite":
            complex_tokens = (
                "composite",
                "integrated",
                "matrix_link",
                "matrix-link",
                "matrixlink",
                "mantel",
                "correlation_network",
                "sankey",
                "alluvial",
                "parallel_sets",
                "parallel-sets",
                "upset",
                "clustered",
                "clustermap",
                "dendrogram",
                "hierarchy",
                "sunburst",
                "treemap",
                "parallel_coordinates",
                "parallel-coordinates",
                "bubble_matrix",
                "bubble-matrix",
                "genomic_track",
                "genome_track",
                "streamgraph",
                "network",
                "flow",
            )
            if not any(token in name for name in basenames for token in complex_tokens):
                issues.append("Expected a structurally complex/composite figure artifact, but no saved figure path signals matrix-link, flow, set-overlap, hierarchy, network, genomic-track, or multivariate structure.")
                flags.append("plot_family_drift")
            ordinary_only_tokens = (
                "bar",
                "bars",
                "box",
                "boxplot",
                "violin",
                "scatter",
                "line",
                "lollipop",
                "comparison",
                "summary",
                "benchmark",
            )
            if basenames and all(any(token in name for token in ordinary_only_tokens) for name in basenames):
                issues.append("The composite requirement appears to have been downgraded to ordinary comparison-style artifacts.")
                flags.append("complex_visual_downgraded")
        elif plot_family == "composition":
            if not any(token in name for name in basenames for token in ("composition", "proportion", "fraction", "stacked", "breakdown")):
                issues.append("Expected a composition-oriented artifact, but no saved figure path makes that clear.")
                flags.append("plot_family_drift")
        elif plot_family == "missingness":
            if not any(token in name for name in basenames for token in ("missing", "missingness", "retained", "dropped", "filter")):
                issues.append("Expected a missingness/filtering artifact, but no saved figure path makes that clear.")
                flags.append("plot_family_drift")
        elif plot_family == "coverage":
            if not any(token in name for name in basenames for token in ("coverage", "depth", "hit", "retained")):
                issues.append("Expected a coverage-oriented artifact, but no saved figure path makes that clear.")
                flags.append("plot_family_drift")
        elif plot_family == "quality-control":
            if not any(token in name for name in basenames for token in ("quality", "qc", "diagnostic", "filter", "missing")):
                issues.append("Expected a quality-control diagnostic artifact, but no saved figure path makes that clear.")
                flags.append("plot_family_drift")

        if len(figure_paths) > 6:
            issues.append("The figure set is unusually fragmented for this task; prefer a compact figure pack with only essential auxiliaries.")
            flags.append("figure_set_fragmented")

        visual_audits, visual_issues, visual_flags, visual_guidance, _visual_warnings = self._run_visual_audits(
            plot_family=plot_family,
            task_title=task_title,
            task_description=task_description,
            figure_paths=figure_paths,
            output_dir=output_dir,
        )
        if visual_issues:
            issues.extend(visual_issues)
        if visual_flags:
            flags.extend(visual_flags)

        if not issues:
            return FigureCritiqueResult(
                critic_issues=[],
                revised_plot_spec=figure_planner_spec,
                retry_recommended=False,
                issue_flags=flags,
                reviewed_figure_paths=figure_paths,
                visual_audits=visual_audits,
            )

        revised_lines = [
            "Regenerate the figure set with the critique addressed.",
            "- Keep the same analytical result, but make the saved artifact names and figure structure match the requested plot family.",
            "- Produce one strong summary figure first and keep only auxiliary figures that add a distinct report claim.",
            "- Keep labels, legends, axes, and visual encodings readable and consistent across panels.",
            "- Use a low-saturation cool-toned scientific color style with only one restrained warm accent; avoid rainbow, jet, neon, highly saturated, and decorative palettes.",
        ]
        if task_implies_complex:
            revised_lines.append(
                "- Preserve the required structural complex visualization; ordinary grouped bars/lines/boxplots/scatters/violins/lollipops/simple small multiples do not satisfy it."
            )
        if flags:
            revised_lines.append("- Critique flags: " + ", ".join(flags))
        if reference_summary:
            ref_ids = [str(item.get("id")) for item in reference_summary if str(item.get("id"))]
            if ref_ids:
                revised_lines.append("- Re-anchor the layout on the reference motifs from: " + ", ".join(ref_ids[:3]))
        if visual_guidance:
            revised_lines.append("- Visual content audit guidance:")
            revised_lines.extend(f"  - {item}" for item in visual_guidance[:6])
        return FigureCritiqueResult(
            critic_issues=issues,
            revised_plot_spec="\n".join(revised_lines),
            retry_recommended=True,
            issue_flags=flags,
            reviewed_figure_paths=figure_paths,
            visual_audits=visual_audits,
        )
