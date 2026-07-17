"""Pure helpers for report chapter assembly and judging.

Extracted from TaskExecutorReportChapterMixin.
"""

from __future__ import annotations

import logging
import re

from pathlib import Path

# _prettify_figure_label was defined identically in both report mixins;
# it lives in outline_support now and is re-exported here so the two
# mixins bind one and the same object.
from app.services.interpreter.report.outline_support import (  # noqa: F401
    _prettify_figure_label,
)

logger = logging.getLogger(__name__)


def _report_debug(message: str) -> None:

    text = f"[report-debug] {message}"

    logger.info(text)

    print(text, flush=True)


def _chapter_notes_map(notes_content: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:

    notes_map: Dict[str, Dict[str, Any]] = {}

    for note in notes_content or []:

        if not isinstance(note, dict):

            continue

        note_id = str(note.get("note_id") or "").strip()

        if not note_id:

            continue

        notes_map[note_id] = dict(note)

    return notes_map


def _chapter_supporting_paper_cap(chapter_role: str) -> int:

    role = str(chapter_role or "").strip().lower()

    if role in {"background", "methods"}:

        return 4

    return 2


def _chapter_method_paper_cap(chapter_role: str) -> int:

    role = str(chapter_role or "").strip().lower()

    if role in {"background", "methods"}:

        return 2

    return 1


def _supporting_similarity_tokens(text: str, *, max_tokens: int = 40) -> Set[str]:

    stopwords = {

        "the", "and", "for", "with", "from", "that", "this", "into", "using", "used",

        "were", "was", "are", "our", "their", "these", "those", "than", "then", "into",

        "results", "result", "study", "analysis", "paper", "chapter", "report", "evidence",

        "cells", "cell", "data", "datasets", "dataset", "method", "methods",

    }

    tokens: List[str] = []

    seen: Set[str] = set()

    for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", str(text or "").lower()):

        if token in stopwords or token in seen:

            continue

        seen.add(token)

        tokens.append(token)

        if len(tokens) >= max_tokens:

            break

    return set(tokens)


def _supporting_trend_markers(text: str) -> Set[str]:

    lowered = str(text or "").casefold()

    marker_groups = {

        "clustering": ["clustering", "cluster", "ari", "nmi", "silhouette"],

        "robustness": ["robust", "robustness", "stable", "stability", "noise", "noisy", "sparse", "sparsity"],

        "network_directness": ["direct", "indirect", "association", "associations", "network", "conditional"],

        "representation": ["representation", "feature", "features", "matrix", "embedding", "degree"],

        "comparison": ["compare", "comparison", "comparative", "benchmark", "evaluation", "assessment"],

    }

    markers: Set[str] = set()

    for group, terms in marker_groups.items():

        if any(term in lowered for term in terms):

            markers.add(group)

    return markers


def _normalize_numeric_method_paper_citations(

    *,

    text: str,

    chapter_role: str,

    selected_method_paper_ids: List[str],

    notes_map: Dict[str, Dict[str, Any]],

) -> str:

    raw_text = str(text or "")

    if not raw_text:

        return raw_text

    role = str(chapter_role or "").strip().lower()

    if role not in {"background", "methods"}:

        return raw_text

    ordered_note_ids = [

        note_id

        for note_id in (selected_method_paper_ids or [])

        if str(note_id).strip() and str(note_id).strip() in notes_map

    ]

    if not ordered_note_ids:

        return raw_text

    if any(f"[Card {note_id}]" in raw_text for note_id in ordered_note_ids):

        return raw_text

    matches = list(re.finditer(r"(?<!Card\s)\[(\d+)\]", raw_text))

    if not matches:

        return raw_text

    ordered_numeric_labels: List[str] = []

    seen_labels: Set[str] = set()

    for match in matches:

        label = str(match.group(1) or "").strip()

        if not label or label in seen_labels:

            continue

        seen_labels.add(label)

        ordered_numeric_labels.append(label)

    if not ordered_numeric_labels or len(ordered_numeric_labels) > len(ordered_note_ids):

        return raw_text

    label_to_note = {

        ordered_numeric_labels[idx]: ordered_note_ids[idx]

        for idx in range(min(len(ordered_numeric_labels), len(ordered_note_ids)))

    }

    return re.sub(

        r"(?<!Card\s)\[(\d+)\]",

        lambda match: (

            f"[Card {label_to_note[str(match.group(1) or '').strip()]}]"

            if str(match.group(1) or "").strip() in label_to_note

            else match.group(0)

        ),

        raw_text,

    )


def _chapter_prefers_synthesis_support(chapter_title: str, chapter_goals: List[str]) -> bool:

    text = " ".join([str(chapter_title or "")] + [str(item or "") for item in (chapter_goals or [])]).casefold()

    return any(

        marker in text

        for marker in ("compare", "comparative", "effectiveness", "benchmark", "synthesize", "synthesis")

    )


def _extract_visual_review_keywords(*parts: str, max_keywords: int = 12) -> List[str]:

    stopwords = {

        "the", "and", "for", "with", "from", "that", "this", "into", "using",

        "figure", "figures", "table", "tables", "chapter", "results", "result", "analysis",

        "summary", "section", "report", "grounded", "evidence", "data", "local", "paper",

    }

    keywords: List[str] = []

    seen: Set[str] = set()

    for part in parts:

        for token in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", str(part or "").lower()):

            if token in stopwords or token in seen:

                continue

            seen.add(token)

            keywords.append(token)

            if len(keywords) >= max_keywords:

                return keywords

    return keywords


def _visual_path_stem_variants(path: str) -> Set[str]:

    stem = Path(str(path or "")).stem.lower().strip()

    if not stem:

        return set()

    suffixes = (

        "_summary",

        "_figure",

        "_fig",

        "_plot",

        "_chart",

        "_graphic",

        "_visualization",

        "_viz",

        "_overview",

    )

    variants: Set[str] = {stem}

    queue: List[str] = [stem]

    while queue:

        current = queue.pop()

        for suffix in suffixes:

            if not current.endswith(suffix):

                continue

            trimmed = current[: -len(suffix)].rstrip("_-")

            if trimmed and trimmed not in variants:

                variants.add(trimmed)

                queue.append(trimmed)

    return variants


def _visual_score_row_map(score_rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:

    mapped: Dict[str, Dict[str, Any]] = {}

    for row in score_rows or []:

        if not isinstance(row, dict):

            continue

        path = str(row.get("path") or "").strip()

        if not path:

            continue

        mapped[path] = dict(row)

    return mapped


def _figure_format_priority(path_text: str) -> int:

    ext = Path(str(path_text or "")).suffix.lower()

    priorities = {

        ".png": 0,

        ".jpg": 1,

        ".jpeg": 1,

        ".webp": 2,

        ".svg": 3,

        ".pdf": 9,

    }

    return priorities.get(ext, 5)


def _to_float(value: Any, default: float = 0.0) -> float:

    try:

        return float(value)

    except (TypeError, ValueError):

        return float(default)
