"""Adapters for the CrewAI SDK objects the ACPX crew orchestration uses.

These are the only genuinely CrewAI-specific pieces left after the CrewAI
code-execution backend was removed: building a CrewAI LLM handle and coercing
CrewOutput/TaskOutput payloads.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class CrewAIAdapterMixin:
    """Bridge between TaskExecutor state and CrewAI SDK types."""

    _CREWAI_ENDPOINT_SUFFIXES = (
        "/chat/completions",
        "/v1/chat/completions",
        "/responses",
    )

    def _build_crewai_llm(self, llm_cls: Any) -> Any:
        model = str(self.code_model or self.non_code_model or self.llm_gateway.model or "").strip()
        if not model:
            raise RuntimeError("CrewAI code backend cannot resolve a code model.")
        api_key = str(getattr(self.llm_gateway, "api_key", "") or "").strip() or None
        base_url = self._normalize_crewai_llm_base_url(
            str(getattr(self.llm_gateway, "url", "") or "").strip() or None
        )
        timeout = getattr(self.llm_gateway, "timeout", None)
        return llm_cls(
            model=model,
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
        )

    def _normalize_crewai_llm_base_url(self, raw_url: Optional[str]) -> Optional[str]:
        if not raw_url:
            return None
        normalized = raw_url.strip().rstrip("/")
        lowered = normalized.lower()
        for suffix in self._CREWAI_ENDPOINT_SUFFIXES:
            if lowered.endswith(suffix):
                trimmed = normalized[: -len(suffix)].rstrip("/")
                return trimmed or normalized
        return normalized

    def _extract_crewai_output_text(self, result: Any) -> str:
        if result is None:
            return ""
        if isinstance(result, str):
            return result.strip()
        json_dict = getattr(result, "json_dict", None)
        if isinstance(json_dict, dict) and json_dict:
            return json.dumps(json_dict, ensure_ascii=False)
        raw = getattr(result, "raw", None)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        to_dict = getattr(result, "to_dict", None)
        if callable(to_dict):
            try:
                payload = to_dict()
            except Exception:
                payload = None
            if isinstance(payload, dict) and payload:
                return json.dumps(payload, ensure_ascii=False)
        return str(result).strip()

    @staticmethod
    def _coerce_crewai_task_output_model(task_output: Any, model_cls: Any) -> BaseModel:
        if task_output is None:
            raise RuntimeError(f"Missing task output for {getattr(model_cls, '__name__', 'unknown model')}")
        structured = getattr(task_output, "pydantic", None)
        if isinstance(structured, model_cls):
            return structured
        if isinstance(structured, BaseModel):
            return model_cls.model_validate(structured.model_dump(mode="python"))
        payload = None
        json_dict = getattr(task_output, "json_dict", None)
        if isinstance(json_dict, dict):
            payload = json_dict
        if not isinstance(payload, dict):
            raw = str(getattr(task_output, "raw", "") or "")
            try:
                payload = json.loads(raw)
            except Exception:
                payload = None
        if not isinstance(payload, dict):
            raise RuntimeError(
                f"Task output for {getattr(model_cls, '__name__', 'unknown model')} did not contain a JSON object"
            )
        return model_cls.model_validate(payload)
