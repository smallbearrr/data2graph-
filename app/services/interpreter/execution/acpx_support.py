"""Pure helpers for the ACPX crew: critic-feedback triage and payload shaping.

Extracted from TaskExecutorACPXMixin.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)


def _normalize_acpx_payload_nulls(payload: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(payload)
    for key in (
        "status",
        "summary",
        "methods",
        "error",
        "plot_family",
        "visual_goal",
        "visualization_role",
        "revised_plot_spec",
    ):
        if normalized.get(key) is None:
            normalized[key] = ""
    for key in (
        "artifacts",
        "key_results",
        "warnings",
        "figure_plans",
        "implementation_notes",
        "artifact_requirements",
        "quality_checks",
        "critic_issues",
        "approved_artifacts",
    ):
        if normalized.get(key) is None:
            normalized[key] = []
    if normalized.get("retry_recommended") is None:
        normalized["retry_recommended"] = False
    return normalized


def _visual_repair_slug(text: str, *, default: str = "visual_task") -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(text or "").strip().lower()).strip("._-")
    return slug[:96] or default


def _critic_feedback_is_path_only(summary: str, issues: List[str]) -> bool:
    texts = [str(summary or "").strip(), *[str(item or "").strip() for item in issues]]
    texts = [text for text in texts if text]
    if not texts:
        return False
    path_markers = [
        "missing",
        "path",
        "file",
        "artifact",
        "filename",
        "saved to",
        "canonical",
        "directory",
    ]
    non_path_markers = [
        "single category",
        "uninformative",
        "plot family",
        "ordering",
        "benchmark",
        "legend",
        "axis",
        "threshold",
        "label",
        "distribution",
        "comparison",
    ]
    for text in texts:
        lower = text.lower()
        if any(token in lower for token in non_path_markers):
            return False
        if not any(token in lower for token in path_markers):
            return False
    return True


def _critic_feedback_is_single_category_distribution_only(summary: str, issues: List[str]) -> bool:
    texts = [str(summary or "").strip(), *[str(item or "").strip() for item in issues]]
    texts = [text for text in texts if text]
    if not texts:
        return False
    joined = " ".join(t.lower() for t in texts)
    required_marker_groups = [
        ("single category",),
        ("single-bar", "100%"),
        ("homogeneous data",),
        ("multiple categories",),
        ("relative proportions",),
        ("distribution shape",),
        ("spread and outliers",),
        ("conflict prevalence",),
        ("upstream data extraction issues",),
    ]
    disallowed_markers = [
        "missing",
        "path",
        "file",
        "artifact",
        "legend",
        "axis",
        "threshold",
        "label",
        "cropped",
        "resolution",
        "overlap",
        "color",
    ]
    saw_single_category = False
    for text in texts:
        lower = text.lower()
        if any(token in lower for token in ("single category", "single-bar", "homogeneous data")):
            saw_single_category = True
        if any(token in lower for token in disallowed_markers):
            return False
    if not saw_single_category:
        return False
    return any(all(token in joined for token in group) for group in required_marker_groups)
