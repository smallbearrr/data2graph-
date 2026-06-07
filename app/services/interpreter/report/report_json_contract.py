from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Generic, List, Optional, Type, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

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


class ReportOutlineMiddleChapterContract(_ContractBaseModel):
    title: str = Field(default="")
    goals: List[str] = Field(default_factory=list)
    candidate_evidence: List[str] = Field(default_factory=list)


class ReportOutlineContract(_ContractBaseModel):
    title: str = Field(default="")
    middle_chapters: List[ReportOutlineMiddleChapterContract] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        if "middle_chapters" not in normalized and isinstance(normalized.get("chapters"), list):
            normalized["middle_chapters"] = normalized.get("chapters")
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
        normalized.pop("content", None)
        return normalized


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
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
        except Exception:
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
