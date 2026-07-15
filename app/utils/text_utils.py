"""Text manipulation utilities."""

import re
from typing import Any, Dict, List, Optional


def truncate_text(text: str, max_chars: int, suffix: str = "...") -> str:
    """Truncate text to maximum character count.
    
    Args:
        text: Input text.
        max_chars: Maximum character count.
        suffix: Suffix to append when truncated.
        
    Returns:
        Truncated text.
    """
    if len(text) <= max_chars:
        return text
    if max_chars <= len(suffix):
        return text[:max_chars]
    return text[: max_chars - len(suffix)].rstrip() + suffix


def trim_text(text: str, max_chars: int) -> str:
    """Trim and optionally truncate text.
    
    Normalizes whitespace and truncates if needed.
    
    Args:
        text: Input text.
        max_chars: Maximum character count.
        
    Returns:
        Normalized and potentially truncated text.
    """
    normalized = " ".join(str(text or "").split()).strip()
    if len(normalized) <= max_chars:
        return normalized
    return truncate_text(normalized, max_chars)


def summarize_text_to_limit(text: str, max_chars: int) -> str:
    """Summarize text by extracting key sentences up to limit.
    
    Args:
        text: Input text.
        max_chars: Maximum character count.
        
    Returns:
        Summarized text within limit.
    """
    if not text or len(text) <= max_chars:
        return text or ""
    
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    result = []
    current_length = 0
    
    for sentence in sentences:
        if current_length + len(sentence) + 1 > max_chars:
            break
        result.append(sentence)
        current_length += len(sentence) + 1
    
    summarized = " ".join(result)
    if len(summarized) < len(text):
        return truncate_text(summarized, max_chars)
    return summarized[:max_chars]


def parse_positive_int(raw: Any) -> Optional[int]:
    """Parse a positive integer; returns None for invalid or non-positive input."""
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def extract_json_object(raw: str) -> Optional[Dict[str, Any]]:
    """Extract the FIRST balanced JSON object from a string (brace scanning).

    NOTE: this is one of several intentionally distinct strategies in the
    codebase; do not merge them blindly:
    - this version: whole-string parse, then first balanced ``{...}`` span
      (brace counting, not string-aware);
    - app/services/interpreter/report/report_json_contract.extract_json_object:
      also strips markdown code fences and tries the OUTERMOST brace span --
      preferred for parsing LLM output in report pipelines;
    - FigureCritic._extract_json_object (figure_reference_gallery.py):
      string-aware scanner that ignores braces inside JSON strings.

    Args:
        raw: Input string potentially containing JSON.

    Returns:
        Parsed JSON object or None.
    """
    import json
    
    raw = raw.strip()
    
    # Try parsing entire string first
    try:
        result = json.loads(raw)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass
    
    # Try finding JSON object in larger text
    brace_count = 0
    start_idx = None
    
    for i, char in enumerate(raw):
        if char == '{':
            if brace_count == 0:
                start_idx = i
            brace_count += 1
        elif char == '}':
            brace_count -= 1
            if brace_count == 0 and start_idx is not None:
                try:
                    result = json.loads(raw[start_idx:i+1])
                    if isinstance(result, dict):
                        return result
                except json.JSONDecodeError:
                    pass
                start_idx = None
    
    return None


def stable_note_id(seed: str) -> str:
    """Generate stable ID from seed string.
    
    Args:
        seed: Input seed string.
        
    Returns:
        Stable hash-based ID.
    """
    import hashlib
    return "note_" + hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12]


def uniq_str_list(values: List[Any]) -> List[str]:
    """Extract unique non-empty strings from list, preserving order.
    
    Args:
        values: Input list of values.
        
    Returns:
        List of unique strings.
    """
    unique: List[str] = []
    seen = set()
    for item in values or []:
        text = str(item or "").strip()
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        unique.append(text)
    return unique


def normalize_whitespace(text: str) -> str:
    """Normalize whitespace in text.
    
    Args:
        text: Input text.
        
    Returns:
        Text with normalized whitespace.
    """
    return " ".join(str(text or "").split()).strip()
