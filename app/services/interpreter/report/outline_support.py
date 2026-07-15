"""Pure helpers for report outline building.

Extracted from TaskExecutorReportOutlineMixin: none of these touched instance
state, so they are unit-testable without constructing a TaskExecutor.
"""

from __future__ import annotations

import logging
import re

from pathlib import Path

logger = logging.getLogger(__name__)


def _safe_html_text(text: str) -> str:
    return (
        str(text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _figure_identity_key(path: str) -> str:
    normalized = str(path or "").replace("\\", "/").strip().lower()
    if not normalized:
        return ""
    path_obj = Path(normalized)
    stem = path_obj.stem.strip().lower()
    if not stem:
        return normalized
    parent = path_obj.parent.as_posix().strip().lower()
    if not parent or parent == ".":
        return stem
    return f"{parent}/{stem}"


def _is_tabular_preview_path(path: str) -> bool:
    lower = str(path or "").strip().lower()
    if not lower:
        return False
    return lower.endswith((".csv", ".tsv"))


def _extract_cited_card_positions(content_markdown: str) -> Dict[str, int]:
    positions: Dict[str, int] = {}
    for match in re.finditer(r"\[Card\s+([^\]]+)\]", content_markdown or "", flags=re.IGNORECASE):
        note_id = str(match.group(1) or "").strip()
        if note_id and note_id not in positions:
            positions[note_id] = match.start()
    return positions


def _contains_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", str(text or "")))


def _extract_card_ids_from_text(text: str) -> List[str]:
    ids: List[str] = []
    seen: Set[str] = set()
    for match in re.finditer(r"\[Card\s+([^\]]+)\]", str(text or ""), flags=re.IGNORECASE):
        note_id = str(match.group(1) or "").strip()
        if not note_id or note_id in seen:
            continue
        seen.add(note_id)
        ids.append(note_id)
    return ids


def _infer_chapter_role(chapter_title: str) -> str:
    title = str(chapter_title or "").strip().lower()
    if any(x in title for x in {"background", "objective", "introduction"}):
        return "background"
    if "conclusion" in title:
        return "conclusion"
    if "method" in title or "experimental setup" in title:
        return "methods"
    if "quantitative result" in title or title == "quantitative results" or "results" in title:
        return "results"
    return "other"


def _split_markdown_paragraphs(content_markdown: str) -> List[str]:
    content = str(content_markdown or "").strip()
    if not content:
        return []
    raw_blocks = re.split(r"\n\s*\n", content)
    blocks: List[str] = []
    for block in raw_blocks:
        text = str(block or "").strip()
        if not text:
            continue
        if text.startswith("#"):
            continue
        if text.startswith("<div"):
            continue
        if text.startswith("```"):
            continue
        blocks.append(text)
    return blocks


def _split_sentences(text: str) -> List[str]:
    blob = str(text or "").strip()
    if not blob:
        return []
    pieces = re.split(r"(?<=[\.\!\?\;])\s+|\n+", blob)
    return [str(x).strip() for x in pieces if str(x).strip()]


def _normalize_sentence_for_overlap(sentence: str) -> str:
    text = str(sentence or "").lower()
    text = re.sub(r"\[card\s+[^\]]+\]", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"`[^`]+`", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _is_result_numeric_sentence(sentence: str) -> bool:
    text = str(sentence or "")
    lower = text.lower()
    if not re.search(r"\d", text):
        return False
    result_patterns = [
        r"\bari\b",
        r"\bnmi\b",
        r"\bauc\b",
        r"\bf1\b",
        r"\bscore\b",
        r"\bexplained variance\b",
        r"\bcumulative variance\b",
        r"\bimprovement\b",
        r"\boutperform",
        r"\bhigher than\b",
        r"\blower than\b",
        r"\bmetric\b",
        r"\bresults?/metrics?_",
    ]
    return any(re.search(pattern, lower) for pattern in result_patterns)


def _is_result_outcome_sentence(sentence: str) -> bool:
    lower = str(sentence or "").lower()
    if not lower:
        return False
    outcome_patterns = [
        r"\boutperform",
        r"\bunderperform",
        r"\bbetter than\b",
        r"\bworse than\b",
        r"\bhighest\b",
        r"\blowest\b",
        r"\byielded\b",
        r"\bachieved\b",
        r"\bshowed\b",
        r"\bindicat(?:e|es|ed)\b",
        r"\bsuggest(?:s|ed)\b",
        r"\bperformance\b",
        r"\bclustering\b",
        r"\bresults?\b",
        r"\bmetrics?\b",
        r"\bari\b",
        r"\bnmi\b",
        r"\bexplained variance\b",
        r"\bcumulative variance\b",
    ]
    return any(re.search(pattern, lower) for pattern in outcome_patterns)


def _first_occurrence(content_lower: str, *needles: str) -> Optional[int]:
    best: Optional[int] = None
    for needle in needles:
        value = str(needle or "").strip().lower()
        if not value:
            continue
        idx = content_lower.find(value)
        if idx == -1:
            continue
        if best is None or idx < best:
            best = idx
    return best


def _prettify_figure_label(path_text: str) -> str:
    stem = Path(str(path_text or "")).stem
    text = re.sub(r"[_\-]+", " ", stem).strip()
    text = re.sub(r"\s+", " ", text)
    return text.title() if text else "Figure"


def _truncate_table_cell(value: Any, *, max_chars: int) -> str:
    text = str(value or "").replace("\n", " ").replace("\r", " ").strip()
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    return text[: max_chars - 3] + "..."


def _normalize_heading_text(value: str) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def _extract_glossary_lines_from_notes(notes_content: List[Dict[str, Any]]) -> List[str]:
    pairs: Dict[str, str] = {}
    pattern = re.compile(r"^\s*-\s*([A-Za-z0-9_\-]{2,24})\s*:\s*(.+?)\s*$")
    for note in notes_content:
        if not isinstance(note, dict):
            continue
        tags = [str(x).strip().lower() for x in (note.get("tags") or [])]
        if "card:glossary" not in tags:
            continue
        supports = str(note.get("supports", "") or "")
        for raw_line in supports.splitlines():
            match = pattern.match(raw_line)
            if not match:
                continue
            abbr = str(match.group(1)).strip()
            full = str(match.group(2)).strip()
            if not abbr or not full:
                continue
            if abbr not in pairs:
                pairs[abbr] = full
    return [f"- {abbr}: {full}" for abbr, full in sorted(pairs.items(), key=lambda item: item[0].lower())]


def _coerce_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return None


def _report_card_priority(tags: List[Any]) -> int:
    normalized = {str(x).strip().lower() for x in (tags or []) if str(x).strip()}
    if "card:metric" in normalized:
        return 120
    if "card:metric_plan" in normalized:
        return 108
    if "card:method" in normalized:
        return 95
    if "card:finding" in normalized:
        return 85
    if "card:artifact" in normalized:
        return 70
    if "card:execution" in normalized:
        return 60
    if "card:glossary" in normalized:
        return 50
    return 40


def _format_plan_value(value: Any, *, max_chars: int = 240) -> str:
    if value is None:
        return "(none)"
    if isinstance(value, dict):
        text = ", ".join(f"{k}={v}" for k, v in list(value.items())[:8])
    elif isinstance(value, list):
        text = ", ".join(str(x) for x in value[:8])
    else:
        text = str(value)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text or "(none)"
