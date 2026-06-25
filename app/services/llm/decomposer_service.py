from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field, ValidationError

from ...config.decomposer_config import DecomposerSettings, get_decomposer_settings
from app.services.llm.llm_gateway import LLMGateway
from .llm_gateway import LLMGateway

logger = logging.getLogger(__name__)


class DecompositionChild(BaseModel):
    """Single child node description returned by the decomposition LLM."""

    name: str
    instruction: str
    expected_output: str = ""
    task_type: Optional[str] = None
    analysis_mode: Optional[str] = None
    plot_family: Optional[str] = None
    visual_goal: Optional[str] = None
    visualization_role: Optional[str] = None
    figure_budget: Optional[int] = None
    figure_intent: Optional[str] = None
    complex_visual_type: Optional[str] = None
    complex_visual_required: Optional[bool] = None
    complex_visual_rationale: Optional[str] = None
    uses_upstream_structured_artifacts: Optional[bool] = None
    dependencies: list[int] = Field(default_factory=list)
    leaf: bool = False

    # Optional context payloads
    context_combined: Optional[str] = None
    context_sections: list[Dict[str, Any]] = Field(default_factory=list)
    context_meta: Dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_payload(cls, payload: Dict[str, Any]) -> "DecompositionChild":
        """Normalise payload that may contain nested `context` objects."""
        data = dict(payload)
        context = data.pop("context", None) or {}
        normalized_sections: list[Dict[str, Any]] = []
        if isinstance(context, dict):
            data.setdefault("context_combined", context.get("combined"))
            raw_sections = context.get("sections") or []
            if isinstance(raw_sections, list):
                for index, item in enumerate(raw_sections, start=1):
                    if isinstance(item, dict):
                        title = item.get("title")
                        content = item.get("content")
                        normalized_sections.append(
                            {
                                "title": str(title).strip()
                                if title is not None
                                else f"Section {index}",
                                "content": str(content).strip()
                                if content is not None
                                else "",
                            }
                        )
                    elif item is None:
                        continue
                    else:
                        normalized_sections.append(
                            {
                                "title": f"Section {index}",
                                "content": str(item).strip(),
                            }
                        )
            data.setdefault("context_sections", normalized_sections)
            raw_meta = context.get("meta")
            if isinstance(raw_meta, dict):
                data.setdefault("context_meta", raw_meta)
            else:
                data.setdefault("context_meta", {})
        else:
            data.setdefault("context_sections", normalized_sections)
            data.setdefault("context_meta", {})

        sections_value = data.get("context_sections", normalized_sections)
        normalised_section_list: list[Dict[str, Any]] = []
        if isinstance(sections_value, list):
            for index, item in enumerate(sections_value, start=1):
                if isinstance(item, dict):
                    title = item.get("title")
                    content = item.get("content")
                    normalised_section_list.append(
                        {
                            "title": str(title).strip()
                            if title is not None
                            else f"Section {index}",
                            "content": str(content).strip()
                            if content is not None
                            else "",
                        }
                    )
                elif item is None:
                    continue
                else:
                    normalised_section_list.append(
                        {"title": f"Section {index}", "content": str(item).strip()}
                    )
        data["context_sections"] = normalised_section_list

        if not isinstance(data.get("context_meta"), dict):
            data["context_meta"] = {}

        deps_raw = data.get("dependencies")
        if deps_raw is not None:
            if not isinstance(deps_raw, list):
                data["dependencies"] = []
            else:
                coerced: list[int] = []
                for value in deps_raw:
                    try:
                        coerced.append(int(value))
                    except (TypeError, ValueError):
                        continue
                data["dependencies"] = coerced
        raw_task_type = str(data.get("task_type") or "").strip().lower()
        if raw_task_type == "report":
            data["task_type"] = "report"
        else:
            data["task_type"] = "analysis"
        raw_analysis_mode = str(data.get("analysis_mode") or "").strip().lower()
        data["analysis_mode"] = (
            "visualization" if raw_analysis_mode == "visualization" else "general"
        )
        plot_family = str(data.get("plot_family") or "").strip().lower()
        data["plot_family"] = plot_family or None
        visual_goal = str(data.get("visual_goal") or "").strip()
        data["visual_goal"] = visual_goal or None
        raw_meta = data.get("context_meta") if isinstance(data.get("context_meta"), dict) else {}
        visualization_role = str(
            data.get("visualization_role") or raw_meta.get("visualization_role") or ""
        ).strip().lower()
        data["visualization_role"] = visualization_role or None
        figure_intent = str(data.get("figure_intent") or raw_meta.get("figure_intent") or "").strip()
        data["figure_intent"] = figure_intent or None
        complex_visual_type = str(
            data.get("complex_visual_type") or raw_meta.get("complex_visual_type") or ""
        ).strip().lower()
        data["complex_visual_type"] = complex_visual_type or None
        complex_visual_rationale = str(
            data.get("complex_visual_rationale") or raw_meta.get("complex_visual_rationale") or ""
        ).strip()
        data["complex_visual_rationale"] = complex_visual_rationale or None
        raw_complex_required = data.get(
            "complex_visual_required",
            raw_meta.get("complex_visual_required"),
        )
        if raw_complex_required is None:
            data["complex_visual_required"] = None
        elif isinstance(raw_complex_required, str):
            data["complex_visual_required"] = raw_complex_required.strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
        else:
            data["complex_visual_required"] = bool(raw_complex_required)
        raw_budget = data.get("figure_budget", raw_meta.get("figure_budget"))
        try:
            budget_value = int(raw_budget) if raw_budget is not None and str(raw_budget).strip() else None
        except (TypeError, ValueError):
            budget_value = None
        data["figure_budget"] = max(1, min(3, budget_value)) if budget_value is not None else None
        uses_structured = data.get("uses_upstream_structured_artifacts")
        if uses_structured is None:
            data["uses_upstream_structured_artifacts"] = None
        else:
            if isinstance(uses_structured, str):
                data["uses_upstream_structured_artifacts"] = uses_structured.strip().lower() in {
                    "1",
                    "true",
                    "yes",
                    "on",
                }
            else:
                data["uses_upstream_structured_artifacts"] = bool(uses_structured)
        return cls(**data)


class DecompositionResponse(BaseModel):
    """Top-level schema for the decomposition LLM response."""

    target_node_id: Optional[int] = None
    mode: str
    should_stop: bool = False
    reason: Optional[str] = None
    children_raw: list[Dict[str, Any]] = Field(default_factory=list)

    @property
    def children(self) -> list[DecompositionChild]:
        return [DecompositionChild.from_payload(item) for item in self.children_raw]

    @classmethod
    def model_validate_json(
        cls,
        json_data: str | bytes | bytearray,
        *,
        strict: bool | None = None,
        extra: Any | None = None,
        context: Any | None = None,
        by_alias: bool | None = None,
        by_name: bool | None = None,
    ) -> "DecompositionResponse":
        try:
            if isinstance(json_data, (bytes, bytearray)):
                text = json_data.decode("utf-8", errors="ignore")
            else:
                text = str(json_data)
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid decomposition JSON: {exc}") from exc
        if isinstance(parsed, dict) and "children" in parsed and "children_raw" not in parsed:
            parsed = dict(parsed)
            parsed["children_raw"] = parsed.pop("children") or []
        return super().model_validate(
            parsed,
            strict=strict,
            context=context,
            from_attributes=by_alias,  # Pydantic v2 adapter if needed, check usage
        )


def strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        # drop opening fence
        while lines and lines[0].startswith("```"):
            lines.pop(0)
        # drop trailing fence
        while lines and lines[-1].strip().startswith("```"):
            lines.pop()
        cleaned = "\n".join(lines).strip()
    return cleaned


class PlanDecomposerLLMService:
    """Wrapper around LLMGateway dedicated to task decomposition prompts."""

    def __init__(
        self,
        *,
        llm: Optional[LLMGateway] = None,
        settings: Optional[DecomposerSettings] = None,
    ) -> None:
        self._settings = settings or get_decomposer_settings()
        if llm is not None:
            self._llm = llm
        else:
            client: Optional[LLMGateway] = None
            if any((self._settings.provider, self._settings.api_url, self._settings.api_key)):
                client = LLMGateway(
                    provider=self._settings.provider,
                    api_key=self._settings.api_key,
                    url=self._settings.api_url,
                    model=self._settings.model,
                )
            self._llm = client or LLMGateway()

    def generate(self, prompt: str) -> DecompositionResponse:
        """Send prompt to LLM and parse the structured decomposition response."""
        response = self._llm.chat(
            prompt,
            model=self._settings.model,
        )
        cleaned = strip_code_fences(response)
        try:
            return DecompositionResponse.model_validate_json(cleaned)
        except ValidationError:
            logger.error("Failed to parse decomposition response: %s", cleaned)
            raise

    def decide_search(self, prompt: str) -> str:
        """Return raw LLM output for search decision prompts."""
        return self._llm.chat(prompt, model=self._settings.model)
