from __future__ import annotations

from typing import Optional


def parse_report_round_limit(raw: Optional[str], *, default: int, maximum: int) -> int:
    if raw is None:
        return default
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return default
    return max(0, min(value, maximum))
