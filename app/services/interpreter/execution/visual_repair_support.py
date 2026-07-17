"""Helpers for the figure critic / visual repair loop.

Pure functions extracted from TaskExecutorCoreMixin.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

def _visual_repair_is_raster_image(path_text: str) -> bool:
    return str(path_text or "").strip().lower().endswith((".png", ".jpg", ".jpeg", ".webp"))

def _build_figure_critic_retry_guidance(figure_critic_summary: Dict[str, Any]) -> str:
    issues = [str(item).strip() for item in list(figure_critic_summary.get("critic_issues") or []) if str(item).strip()]
    revised_plot_spec = str(figure_critic_summary.get("revised_plot_spec") or "").strip()
    if not issues and not revised_plot_spec:
        return ""
    lines = ["## Figure Critique Guidance"]
    if issues:
        lines.append("- Critique issues:")
        lines.extend(f"  - {issue}" for issue in issues[:8])
    if revised_plot_spec:
        lines.append("- Revised plot spec:")
        lines.append(revised_plot_spec)
    lines.append("- Regenerate the figure artifacts accordingly while keeping the final response JSON-only.")
    return "\n".join(lines)

def _looks_like_visual_quality_audit_task_text(task_text: str) -> bool:
    text = str(task_text or "").lower()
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
