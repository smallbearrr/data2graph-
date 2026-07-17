"""Registry of auto-derived structured figures.

Each entry pairs a payload detector with a figure builder. The plan executor
walks this registry when a code node produces structured JSON but no figure,
so domain-specific derived plots live here rather than inside the generic
execution engine. Add a new derived figure by appending a
(detector, builder) tuple.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

logger = logging.getLogger(__name__)


def _trim_plot_label(text: str, *, max_chars: int = 44) -> str:
    normalized = " ".join(str(text or "").split()).strip()
    if len(normalized) <= max_chars:
        return normalized
    if max_chars <= 3:
        return normalized[:max_chars]
    return normalized[: max_chars - 3].rstrip() + "..."


def looks_like_coverage_bias_payload(payload: Dict[str, Any]) -> bool:
    if not isinstance(payload, dict):
        return False
    return isinstance(payload.get("hit_coverage"), list) and isinstance(
        payload.get("disease_bias_metrics"), dict
    )


def create_coverage_bias_summary_figure(*, payload: Dict[str, Any], output_path: Path) -> bool:
    if not looks_like_coverage_bias_payload(payload):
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
    labels = [_trim_plot_label(row["pathway_name"]) for row in top_rows]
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


# (payload detector, figure builder) pairs, tried in order.
DERIVED_FIGURE_BUILDERS: List[
    Tuple[Callable[[Dict[str, Any]], bool], Callable[..., bool]]
] = [
    (looks_like_coverage_bias_payload, create_coverage_bias_summary_figure),
]
