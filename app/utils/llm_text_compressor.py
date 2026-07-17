"""Shared LLM-backed text compression with a bounded LRU result cache.

Extracted from the previously duplicated ``_summarize_text_to_limit`` +
``_text_summary_cache`` implementations in ``task_executer.py`` and
``plan_execute.py``.
"""

from __future__ import annotations

import hashlib
import logging
from collections import OrderedDict
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

_COMPRESSION_PROMPT_TEMPLATE = (
    "Compress the following text while keeping critical facts.\n"
    "Constraints:\n"
    "1) Output plain text only.\n"
    "2) Keep important numbers, file paths, and conclusions.\n"
    "3) Final output must be <= {max_chars} characters.\n\n"
    "Text to compress:\n"
    "{text}"
)


class LLMTextCompressor:
    """Compress text below a character limit via an LLM, caching results (LRU)."""

    def __init__(
        self,
        llm_service: Any,
        *,
        max_input_chars: int = 180000,
        cache_size: int = 256,
        debug_log: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._llm_service = llm_service
        self._max_input_chars = max(8000, int(max_input_chars))
        self._cache_size = max(1, int(cache_size))
        self._cache: "OrderedDict[str, str]" = OrderedDict()
        self._debug_log = debug_log

    def _debug(self, message: str) -> None:
        if self._debug_log is not None:
            self._debug_log(message)

    def compress(self, text: str, *, max_chars: int) -> Optional[str]:
        """Return text compressed to <= max_chars, or None when unavailable."""
        value = str(text or "")
        if not value:
            return None

        cache_key = f"{hashlib.sha1(value.encode('utf-8')).hexdigest()}:{max_chars}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            self._cache.move_to_end(cache_key)
            return cached

        max_input_chars = max(8000, min(self._max_input_chars, max_chars * 4))
        if len(value) > max_input_chars:
            half = max_input_chars // 2
            value_for_prompt = value[:half] + "\n...\n" + value[-half:]
        else:
            value_for_prompt = value

        prompt = _COMPRESSION_PROMPT_TEMPLATE.format(max_chars=max_chars, text=value_for_prompt)
        try:
            self._debug(
                f"LLM compression start input_chars={len(value_for_prompt)} max_chars={max_chars}"
            )
            summarized = self._llm_service.chat(prompt=prompt, temperature=0.1)
        except Exception as exc:
            self._debug(f"LLM compression failed error={exc}")
            logger.warning("LLM compression failed, falling back to truncation: %s", exc)
            return None

        if not summarized:
            return None

        result = str(summarized).strip()
        if len(result) > max_chars:
            result = result[: max_chars - 3] + "..." if max_chars > 3 else result[:max_chars]
        if not result:
            return None

        self._cache[cache_key] = result
        self._cache.move_to_end(cache_key)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return result
