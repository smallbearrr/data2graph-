from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Generic, List, Optional, Type, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
import logging

logger = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)


@dataclass
class JsonContractParseResult(Generic[TModel]):
    schema: str
    status: str
    payload: Optional[Dict[str, Any]] = None
    model: Optional[TModel] = None
    parse_error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.status == "ok" and self.model is not None

    def as_meta(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "status": self.status,
            "parse_error": self.parse_error,
        }


class _ContractBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _coerce_str_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        items = [value]
    return [str(item).strip() for item in items if str(item).strip()]


def _unwrap_content_markdown_value(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    raw = value.strip()
    if not (raw.startswith("{") and raw.endswith("}")):
        return value
    try:
        payload = json.loads(raw)
    except Exception as exc:
        logger.debug("_unwrap_content_markdown_value: suppressed error: %s", exc)
        return value
    if not isinstance(payload, dict):
        return value
    content = payload.get("content_markdown")
    if content is None:
        content = payload.get("content")
    if isinstance(content, str) and content.strip():
        return content.strip()
    return value


class ReportOutlineMiddleChapterContract(_ContractBaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str = Field(default="")
    goals: List[str] = Field(default_factory=list)
    candidate_evidence: List[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        if "title" not in normalized and "chapter_title" in normalized:
            normalized["title"] = normalized.get("chapter_title")
        if "candidate_evidence" not in normalized:
            for alias in ("evidence", "evidence_ids", "candidate_evidence_ids", "note_ids"):
                if alias in normalized:
                    normalized["candidate_evidence"] = normalized.get(alias)
                    break
        for key in ("goals", "candidate_evidence"):
            normalized[key] = _coerce_str_list(normalized.get(key))
        return normalized


class ReportOutlineContract(_ContractBaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str = Field(default="")
    middle_chapters: List[ReportOutlineMiddleChapterContract] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        if "title" not in normalized and "report_title" in normalized:
            normalized["title"] = normalized.get("report_title")
        if "middle_chapters" not in normalized and isinstance(normalized.get("chapters"), list):
            normalized["middle_chapters"] = normalized.get("chapters")
        normalized.pop("report_title", None)
        normalized.pop("chapters", None)
        return normalized


class ReportChapterDraftContract(_ContractBaseModel):
    content_markdown: str = Field(min_length=1)
    reranked_evidence: List[str] = Field(default_factory=list)
    cited_urls: List[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        if "content_markdown" not in normalized and "content" in normalized:
            normalized["content_markdown"] = normalized.get("content")
        if "content_markdown" in normalized:
            normalized["content_markdown"] = _unwrap_content_markdown_value(
                normalized.get("content_markdown")
            )
        normalized.pop("content", None)
        return normalized


class ReportChapterRewriteContract(_ContractBaseModel):
    content_markdown: str = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        if "content_markdown" not in normalized and "content" in normalized:
            normalized["content_markdown"] = normalized.get("content")
        if "content_markdown" in normalized:
            normalized["content_markdown"] = _unwrap_content_markdown_value(
                normalized.get("content_markdown")
            )
        normalized.pop("content", None)
        return normalized


class ReportRepairPatch(_ContractBaseModel):
    issue_id: str = Field(default="")
    find: str = Field(min_length=1)
    replace: str = Field(default="")
    rationale: str = Field(default="")

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        if "find" not in normalized:
            for alias in ("exact_excerpt", "target_text", "old_text"):
                if alias in normalized:
                    normalized["find"] = normalized.get(alias)
                    break
        if "replace" not in normalized:
            for alias in ("replacement", "new_text"):
                if alias in normalized:
                    normalized["replace"] = normalized.get(alias)
                    break
        for alias in ("exact_excerpt", "target_text", "old_text", "replacement", "new_text"):
            normalized.pop(alias, None)
        return normalized


class ReportRepairContract(_ContractBaseModel):
    patches: List[ReportRepairPatch] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        if "patches" not in normalized:
            for alias in ("edits", "replacements", "fixes"):
                if alias in normalized:
                    normalized["patches"] = normalized.get(alias)
                    break
        for alias in ("edits", "replacements", "fixes"):
            normalized.pop(alias, None)
        normalized["notes"] = _coerce_str_list(normalized.get("notes"))
        return normalized


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extract a JSON object from LLM output (fence-stripping + outermost span).

    Deliberately distinct from text_utils.extract_json_object (first balanced
    object) and FigureCritic._extract_json_object (string-aware scan) -- see
    app/utils/text_utils.py for the strategy comparison. Prefer this version
    for parsing report-pipeline LLM responses.
    """
    raw = str(text or "").strip()
    if not raw:
        return None

    candidates: List[str] = [raw]
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        candidates.append("\n".join(lines).strip())

    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        candidates.append(raw[start : end + 1])

    for candidate in candidates:
        candidate = candidate.strip()
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except Exception as exc:
            logger.debug("extract_json_object: suppressed error: %s", exc)
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def parse_json_contract(
    *,
    raw_text: str,
    schema_name: str,
    model_cls: Type[TModel],
) -> JsonContractParseResult[TModel]:
    payload = extract_json_object(raw_text)
    if not isinstance(payload, dict):
        return JsonContractParseResult(
            schema=schema_name,
            status="parse_failed",
            payload=None,
            model=None,
            parse_error="empty_or_invalid_json",
        )

    try:
        model = model_cls.model_validate(payload)
    except ValidationError as e:
        return JsonContractParseResult(
            schema=schema_name,
            status="schema_failed",
            payload=payload,
            model=None,
            parse_error=str(e),
        )

    return JsonContractParseResult(
        schema=schema_name,
        status="ok",
        payload=payload,
        model=model,
        parse_error=None,
    )
