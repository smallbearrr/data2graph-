from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple, Type

from pydantic import BaseModel

from app.config.runtime import get_runtime_config
from app.services.interpreter.report.report_json_contract import (
    ReportChapterDraftContract,
    ReportOutlineContract,
    extract_json_object,
)
from app.services.interpreter.report.report_rounds import parse_report_round_limit
from app.services.observability import bind_trace

from crewai.llm import LLM as CrewAILLM  # type: ignore
from crewai.lite_agent_output import LiteAgentOutput  # type: ignore

from .compat import Agent
from .config_loader import CrewAIConfigMixin
from .crews import _read_verbose_flag
from .report_stage_contracts import ChapterDraftPayload, OutlineStagePayload

logger = logging.getLogger(__name__)


def _report_debug(message: str) -> None:
    text = f"[report-debug] {message}"
    logger.info(text)
    print(text, flush=True)


class _ConfiguredReportAgent(CrewAIConfigMixin):
    stage_name = "ReportStage"
    agent_config_key = ""
    task_config_key = ""
    phase_name = ""

    def __init__(self, executor: Any, *, verbose: Optional[bool] = None) -> None:
        self.executor = executor
        self.verbose = _read_verbose_flag() if verbose is None else bool(verbose)

    @staticmethod
    def _normalize_crewai_llm_base_url(raw_url: Optional[str]) -> Optional[str]:
        if not raw_url:
            return None
        normalized = str(raw_url).strip().rstrip("/")
        lowered = normalized.lower()
        for suffix in ("/chat/completions", "/v1/chat/completions", "/responses"):
            if lowered.endswith(suffix):
                trimmed = normalized[: -len(suffix)].rstrip("/")
                return trimmed or normalized
        return normalized or None

    def _build_runtime_llm(self) -> Optional[Any]:
        client = getattr(self.executor, "llm_gateway", None) or getattr(self.executor, "llm_service", None)
        if client is None:
            return None

        model = str(
            getattr(self.executor, "non_code_model", None)
            or getattr(self.executor, "code_model", None)
            or getattr(client, "model", "")
            or ""
        ).strip()
        if not model:
            return None

        kwargs: Dict[str, Any] = {"model": model}
        api_key = str(getattr(client, "api_key", "") or "").strip()
        if api_key:
            kwargs["api_key"] = api_key
        base_url = self._normalize_crewai_llm_base_url(
            str(getattr(client, "url", "") or "").strip() or None
        )
        if base_url:
            kwargs["base_url"] = base_url
        timeout = getattr(client, "timeout", None)
        if timeout is not None:
            kwargs["timeout"] = timeout
        try:
            return CrewAILLM(**kwargs)
        except Exception as exc:  # pragma: no cover - provider/runtime dependent
            logger.warning("%s failed to initialize CrewAI LLM runtime: %s", self.stage_name, exc)
            return None

    def _materialize_agent(self, config: Dict[str, Any], *, llm: Optional[Any]) -> Agent:
        kwargs: Dict[str, Any] = self._extract_agent_passthrough(config)
        kwargs.update(
            {
                "role": str(config.get("role") or "").strip(),
                "goal": str(config.get("goal") or "").strip(),
                "backstory": str(config.get("backstory") or "").strip(),
                "verbose": self.verbose,
            }
        )
        if llm is not None and kwargs.get("llm") is None:
            kwargs["llm"] = llm
        kwargs.setdefault("allow_delegation", False)
        kwargs.setdefault("max_retry_limit", 0)
        return Agent(**kwargs)

    def _build_runtime_agent(self, *, context: Dict[str, Any]) -> Agent:
        _report_debug(
            f"{self.stage_name} build_runtime_agent start "
            f"runtime_enabled={bool(get_runtime_config().crewai_report_runtime_enabled)} "
            f"context_keys={','.join(sorted(context.keys()))}"
        )
        llm = self._build_runtime_llm()
        if llm is None or not bool(get_runtime_config().crewai_report_runtime_enabled):
            raise RuntimeError(f"{self.stage_name} runtime is not available")
        _report_debug(f"{self.stage_name} build_runtime_agent llm_ready={llm is not None}")
        agent_config = self._get_agent_config(self.agent_config_key, **context)
        _report_debug(
            f"{self.stage_name} build_runtime_agent config_ready "
            f"agent_config_key={self.agent_config_key}"
        )
        agent_obj = self._materialize_agent(agent_config, llm=llm)
        _report_debug(
            f"{self.stage_name} build_runtime_agent done "
            f"role={str(getattr(agent_obj, 'role', '') or '').strip()}"
        )
        return agent_obj

    def _trim_text(self, text: str, *, max_chars: int) -> str:
        raw = str(text or "")
        if max_chars <= 0:
            return ""
        if len(raw) <= max_chars:
            return raw
        if max_chars <= 3:
            return raw[:max_chars]
        return raw[: max_chars - 3].rstrip() + "..."

    def _task_prompt(
        self,
        *,
        context: Dict[str, Any],
        validation_feedback: Optional[str] = None,
    ) -> str:
        task_config = self._get_task_config(self.task_config_key, **context)
        description = str(task_config.get("description") or "").strip()
        expected_output = str(task_config.get("expected_output") or "").strip()
        context_json = json.dumps(context, ensure_ascii=False, indent=2, default=str)
        context_json = self._trim_text(context_json, max_chars=180000)
        parts = [description]
        if expected_output:
            parts.extend(["Expected output:", expected_output])
        parts.extend(["Structured context (JSON):", context_json])
        if validation_feedback:
            parts.extend(
                [
                    "Previous attempt failed validation.",
                    f"Fix exactly this issue and retry: {validation_feedback}",
                ]
            )
        return "\n\n".join(part for part in parts if str(part or "").strip())

    @staticmethod
    def _usage_payload(output: LiteAgentOutput) -> Dict[str, Any]:
        usage_metrics = getattr(output, "usage_metrics", None) if output is not None else None
        return dict(usage_metrics or {}) if isinstance(usage_metrics, dict) else {}

    @staticmethod
    def _output_preview(output: LiteAgentOutput, *, max_chars: int = 500) -> Optional[str]:
        if output is None:
            return None
        raw = getattr(output, "raw", None)
        text = str(raw or "").strip()
        if not text:
            return None
        if len(text) > max_chars:
            return text[: max_chars - 3] + "..."
        return text

    @staticmethod
    def _coerce_response_model(output: LiteAgentOutput, response_model: Type[BaseModel]) -> BaseModel:
        structured = getattr(output, "pydantic", None)
        if isinstance(structured, response_model):
            return structured
        if isinstance(structured, BaseModel):
            return response_model.model_validate(structured.model_dump(mode="python"))
        payload = extract_json_object(str(getattr(output, "raw", "") or ""))
        if not isinstance(payload, dict):
            raise RuntimeError("agent output did not contain a parseable JSON object")
        return response_model.model_validate(payload)

    def _stage_trace(
        self,
        *,
        agent_obj: Agent,
        context: Dict[str, Any],
        output: LiteAgentOutput,
        payload: Dict[str, Any],
        output_model: str,
        response_model: Type[BaseModel],
        retry_count: int,
    ) -> Dict[str, Any]:
        return bind_trace(
            {
                "stage": self.stage_name,
                "phase": self.phase_name,
                "agent_config_key": self.agent_config_key,
                "task_config_key": self.task_config_key,
                "runtime_requested": bool(get_runtime_config().crewai_report_runtime_enabled),
                "runtime_available": bool(self._build_runtime_llm() is not None),
                "agent_id": str(getattr(agent_obj, "id", "") or "") or None,
                "agent_role": str(getattr(agent_obj, "role", "") or "").strip(),
                "context_keys": sorted(context.keys()),
                "payload_keys": sorted(payload.keys()),
                "output_model": output_model,
                "response_model": response_model.__name__,
                "usage_metrics": self._usage_payload(output),
                "retry_count": int(retry_count),
                "raw_output_preview": self._output_preview(output),
            }
        )

    def _kickoff_sync(
        self,
        *,
        context: Dict[str, Any],
        response_model: Type[BaseModel],
        retry_limit: int = 1,
    ) -> Tuple[Agent, LiteAgentOutput, BaseModel, int, float]:
        last_error: Optional[Exception] = None
        feedback: Optional[str] = None
        for attempt in range(max(0, int(retry_limit)) + 1):
            prepare_started = time.perf_counter()
            _report_debug(
                f"{self.stage_name} kickoff_sync prepare_agent start "
                f"attempt={attempt + 1}/{retry_limit + 1}"
            )
            agent_obj = self._build_runtime_agent(context=context)
            _report_debug(
                f"{self.stage_name} kickoff_sync prepare_agent done "
                f"attempt={attempt + 1}/{retry_limit + 1} "
                f"elapsed={time.perf_counter() - prepare_started:.2f}s"
            )
            prompt_started = time.perf_counter()
            _report_debug(
                f"{self.stage_name} kickoff_sync build_prompt start "
                f"attempt={attempt + 1}/{retry_limit + 1}"
            )
            prompt = self._task_prompt(context=context, validation_feedback=feedback)
            _report_debug(
                f"{self.stage_name} kickoff_sync build_prompt done "
                f"attempt={attempt + 1}/{retry_limit + 1} "
                f"prompt_chars={len(prompt)} "
                f"elapsed={time.perf_counter() - prompt_started:.2f}s"
            )
            started = time.perf_counter()
            _report_debug(
                f"{self.stage_name} kickoff_sync start "
                f"attempt={attempt + 1}/{retry_limit + 1} "
                f"response_model={response_model.__name__} prompt_chars={len(prompt)}"
            )
            try:
                output = agent_obj.kickoff(prompt, response_format=response_model)
                if asyncio.iscoroutine(output):
                    raise RuntimeError(f"{self.stage_name} kickoff unexpectedly returned a coroutine")
                structured = self._coerce_response_model(output, response_model)
                _report_debug(
                    f"{self.stage_name} kickoff_sync done "
                    f"attempt={attempt + 1}/{retry_limit + 1} "
                    f"elapsed={time.perf_counter() - started:.2f}s"
                )
                return agent_obj, output, structured, attempt, time.perf_counter() - started
            except Exception as exc:
                last_error = exc
                feedback = str(exc)
                _report_debug(
                    f"{self.stage_name} kickoff_sync error "
                    f"attempt={attempt + 1}/{retry_limit + 1} "
                    f"elapsed={time.perf_counter() - started:.2f}s error={exc}"
                )
                if attempt >= retry_limit:
                    break
        raise RuntimeError(f"{self.stage_name} failed after retries: {last_error}") from last_error

    async def _kickoff_async(
        self,
        *,
        context: Dict[str, Any],
        response_model: Type[BaseModel],
        retry_limit: int = 1,
    ) -> Tuple[Agent, LiteAgentOutput, BaseModel, int, float]:
        last_error: Optional[Exception] = None
        feedback: Optional[str] = None
        for attempt in range(max(0, int(retry_limit)) + 1):
            prepare_started = time.perf_counter()
            _report_debug(
                f"{self.stage_name} kickoff_async prepare_agent start "
                f"attempt={attempt + 1}/{retry_limit + 1}"
            )
            agent_obj = self._build_runtime_agent(context=context)
            _report_debug(
                f"{self.stage_name} kickoff_async prepare_agent done "
                f"attempt={attempt + 1}/{retry_limit + 1} "
                f"elapsed={time.perf_counter() - prepare_started:.2f}s"
            )
            prompt_started = time.perf_counter()
            _report_debug(
                f"{self.stage_name} kickoff_async build_prompt start "
                f"attempt={attempt + 1}/{retry_limit + 1}"
            )
            prompt = self._task_prompt(context=context, validation_feedback=feedback)
            _report_debug(
                f"{self.stage_name} kickoff_async build_prompt done "
                f"attempt={attempt + 1}/{retry_limit + 1} "
                f"prompt_chars={len(prompt)} "
                f"elapsed={time.perf_counter() - prompt_started:.2f}s"
            )
            started = time.perf_counter()
            _report_debug(
                f"{self.stage_name} kickoff_async start "
                f"attempt={attempt + 1}/{retry_limit + 1} "
                f"response_model={response_model.__name__} prompt_chars={len(prompt)}"
            )
            try:
                output = await agent_obj.kickoff_async(prompt, response_format=response_model)
                structured = self._coerce_response_model(output, response_model)
                _report_debug(
                    f"{self.stage_name} kickoff_async done "
                    f"attempt={attempt + 1}/{retry_limit + 1} "
                    f"elapsed={time.perf_counter() - started:.2f}s"
                )
                return agent_obj, output, structured, attempt, time.perf_counter() - started
            except Exception as exc:
                last_error = exc
                feedback = str(exc)
                _report_debug(
                    f"{self.stage_name} kickoff_async error "
                    f"attempt={attempt + 1}/{retry_limit + 1} "
                    f"elapsed={time.perf_counter() - started:.2f}s error={exc}"
                )
                if attempt >= retry_limit:
                    break
        raise RuntimeError(f"{self.stage_name} failed after retries: {last_error}") from last_error


class OutlineStage(_ConfiguredReportAgent):
    stage_name = "OutlineStage"
    agent_config_key = "outline_planner"
    task_config_key = "build_report_outline"
    phase_name = "outline"

    def _task_prompt(
        self,
        *,
        context: Dict[str, Any],
        validation_feedback: Optional[str] = None,
    ) -> str:
        task_config = self._get_task_config(self.task_config_key, **context)
        description = str(task_config.get("description") or "").strip()
        expected_output = str(task_config.get("expected_output") or "").strip()

        evidence_digest_json = str(context.get("evidence_digest_json") or "").strip()
        evidence_note_ids = list(context.get("evidence_note_ids") or [])
        evidence_group_counts = dict(context.get("evidence_group_counts") or {})

        slim_context = dict(context)
        slim_context.pop("evidence_digest_json", None)
        slim_context.pop("evidence_note_ids", None)
        slim_context.pop("evidence_group_counts", None)
        context_json = json.dumps(slim_context, ensure_ascii=False, indent=2, default=str)
        context_json = self._trim_text(context_json, max_chars=30000)

        parts = [description]
        if expected_output:
            parts.extend(["Expected output:", expected_output])
        if evidence_group_counts:
            parts.extend(
                [
                    "Evidence group counts:",
                    json.dumps(evidence_group_counts, ensure_ascii=False, sort_keys=True),
                ]
            )
        if evidence_note_ids:
            parts.extend(
                [
                    "Allowed evidence note IDs:",
                    self._trim_text(", ".join(str(x) for x in evidence_note_ids), max_chars=12000),
                ]
            )
        if evidence_digest_json:
            parts.extend(
                [
                    "Authoritative evidence digest:",
                    (
                        "Use this digest as the source of truth for note grouping and chapter bindings. "
                        "Each entry already includes note_id, title, summary, quality_score, group, and node_id. "
                        "Do not claim that the evidence digest is missing or unavailable."
                    ),
                    evidence_digest_json,
                ]
            )
        parts.extend(["Structured context (JSON):", context_json])
        if validation_feedback:
            parts.extend(
                [
                    "Previous attempt failed validation.",
                    f"Fix exactly this issue and retry: {validation_feedback}",
                ]
            )
        return "\n\n".join(part for part in parts if str(part or "").strip())

    def run(
        self,
        *,
        task_title: str,
        task_description: str,
        evidence_cards: List[Dict[str, Any]],
        style_profile: Dict[str, Any],
    ) -> Dict[str, Any]:
        stage_started = time.perf_counter()
        _report_debug(
            f"OutlineStage run start evidence_cards={len(evidence_cards or [])} "
            f"style_keys={','.join(sorted(dict(style_profile or {}).keys()))}"
        )
        evidence_digest = []
        evidence_note_ids: List[str] = []
        evidence_group_counts: Dict[str, int] = {}
        for card in evidence_cards:
            note_id = str(card.get("note_id") or "").strip()
            if note_id:
                evidence_note_ids.append(note_id)
            tags = [
                str(tag).strip().lower()
                for tag in list(card.get("tags") or [])
                if str(tag).strip()
            ]
            group = "remaining"
            for candidate in ("finding", "metric", "method", "artifact", "execution", "glossary"):
                if f"card:{candidate}" in tags:
                    group = candidate
                    break
            evidence_group_counts[group] = int(evidence_group_counts.get(group, 0) or 0) + 1
            evidence_digest.append(
                {
                    "note_id": note_id,
                    "title": self._trim_text(str(card.get("title") or ""), max_chars=120),
                    "summary": self._trim_text(str(card.get("summary") or ""), max_chars=240),
                    "quality_score": card.get("quality_score"),
                    "group": group,
                    "node_id": card.get("node_id"),
                }
            )
        _report_debug(
            "OutlineStage evidence_digest ready "
            f"entries={len(evidence_digest)} ids={len(evidence_note_ids)} "
            f"groups={json.dumps(evidence_group_counts, ensure_ascii=False, sort_keys=True)}"
        )
        max_total_chapters = self.executor._parse_positive_int_env("REPORT_MAX_CHAPTERS") or 6
        reserve_slots = int(bool(style_profile.get("force_fixed_background", True))) + int(
            bool(style_profile.get("force_fixed_conclusion", True))
        )
        max_middle_chapters = max(1, max_total_chapters - reserve_slots)
        digest_json = self._trim_text(
            json.dumps(evidence_digest, ensure_ascii=False, separators=(",", ":")),
            max_chars=60000,
        )
        context = {
            "task_title": task_title,
            "task_description": task_description,
            "style_profile": dict(style_profile or {}),
            "max_middle_chapters": max_middle_chapters,
            "evidence_count": len(evidence_cards or []),
            "evidence_note_ids": evidence_note_ids,
            "evidence_group_counts": evidence_group_counts,
            "evidence_digest_json": digest_json,
        }
        _report_debug(
            "OutlineStage context ready "
            f"max_total_chapters={max_total_chapters} "
            f"max_middle_chapters={max_middle_chapters} "
            f"digest_chars={len(digest_json)}"
        )
        agent_obj, output, structured, retry_count, _elapsed = self._kickoff_sync(
            context=context,
            response_model=ReportOutlineContract,
            retry_limit=1,
        )
        _report_debug(
            "OutlineStage kickoff returned "
            f"elapsed={_elapsed:.2f}s retry_count={retry_count}"
        )
        parsed = structured.model_dump(mode="python")
        _report_debug(
            "OutlineStage parsed "
            f"middle_chapters={len(list(parsed.get('middle_chapters') or []))}"
        )
        all_ids = {
            str(card.get("note_id", "")).strip()
            for card in evidence_cards
            if str(card.get("note_id", "")).strip()
        }
        dynamic_chapters: List[Dict[str, Any]] = []
        for index, chapter in enumerate(list(parsed.get("middle_chapters") or []), start=1):
            if not isinstance(chapter, dict):
                continue
            title = str(chapter.get("title", "")).strip() or f"Chapter {index}"
            goals = self.executor._uniq_str_list(chapter.get("goals") or [])[:5]
            candidate = self.executor._uniq_str_list(chapter.get("candidate_evidence") or [])
            candidate = [note_id for note_id in candidate if note_id in all_ids]
            dynamic_chapters.append(
                {
                    "title": title,
                    "goals": goals,
                    "candidate_evidence": candidate,
                }
            )

        if not dynamic_chapters:
            raise RuntimeError("OutlineStage produced no usable middle chapters")

        _report_debug(f"OutlineStage dynamic_chapters ready count={len(dynamic_chapters)}")
        chapters = self.executor._compose_outline_with_fixed_chapters(
            dynamic_chapters=dynamic_chapters,
            evidence_cards=evidence_cards,
            style_profile=style_profile,
            max_total_chapters=max_total_chapters,
        )
        _report_debug(f"OutlineStage fixed_chapters composed count={len(chapters)}")
        _report_debug("OutlineStage review_payload start")
        reviewed_outline = self.executor._review_report_outline_payload(
            outline_payload={
                "title": str(parsed.get("title", "")).strip() or f"{task_title} - Experimental Results",
                "chapters": chapters,
                "style_profile": dict(style_profile or {}),
                "contract": {
                    "schema": "report_outline.middle_chapters.v2",
                    "status": "ok",
                    "parse_error": None,
                },
            },
            evidence_cards=evidence_cards,
            style_profile=style_profile,
        )
        _report_debug("OutlineStage review_payload done")
        validated = OutlineStagePayload.model_validate(reviewed_outline)
        payload = validated.model_dump(mode="python")
        trace = self._stage_trace(
            agent_obj=agent_obj,
            context=context,
            output=output,
            payload=payload,
            output_model=OutlineStagePayload.__name__,
            response_model=ReportOutlineContract,
            retry_count=retry_count,
        )
        _report_debug(
            "OutlineStage run done "
            f"chapters={len(list(payload.get('chapters') or []))} "
            f"elapsed={time.perf_counter() - stage_started:.2f}s"
        )
        return {"payload": payload, "trace": trace}


class ChapterDraftStage(_ConfiguredReportAgent):
    stage_name = "ChapterDraftStage"
    agent_config_key = "chapter_writer"
    task_config_key = "draft_report_chapter"
    phase_name = "chapter_draft"

    async def run_async(
        self,
        *,
        task_title: str,
        task_description: str,
        chapter_bundle: Dict[str, Any],
        style_profile: Dict[str, Any],
    ) -> Dict[str, Any]:
        chapter_start = time.perf_counter()
        profile = dict(style_profile or self.executor._get_report_style_profile())
        chapter_id = int(chapter_bundle.get("chapter_id") or 0)
        chapter_title = str(chapter_bundle.get("chapter_title", "")).strip() or f"Chapter {chapter_id or 1}"
        chapter_role = str(chapter_bundle.get("chapter_role", "")).strip() or self.executor._infer_chapter_role(
            chapter_title
        )
        selected_evidence = self.executor._uniq_str_list(chapter_bundle.get("selected_evidence") or [])
        selected_method_paper_ids = self.executor._uniq_str_list(
            chapter_bundle.get("selected_method_paper_ids") or []
        )
        selected_supporting_paper_ids = self.executor._uniq_str_list(
            chapter_bundle.get("selected_supporting_paper_ids") or []
        )
        local_evidence_count = int(chapter_bundle.get("local_evidence_count") or 0)
        paper_evidence_count = int(chapter_bundle.get("paper_evidence_count") or 0)
        supporting_paper_count = int(
            chapter_bundle.get("supporting_paper_count") or len(selected_supporting_paper_ids)
        )
        source_urls = self.executor._uniq_str_list(chapter_bundle.get("source_urls") or [])
        figure_candidates = self.executor._uniq_str_list(chapter_bundle.get("figure_candidates") or [])
        table_candidates = self.executor._uniq_str_list(chapter_bundle.get("table_candidates") or [])

        language = str(profile.get("language", "en")).strip().lower()
        citation_policy = str(profile.get("citation_policy", "mixed")).strip().lower()
        claim_rigor = str(profile.get("claim_rigor", "moderate_conservative")).strip().lower()
        chapter_target = str(profile.get("chapter_target_paragraphs", "2-4")).strip()
        background_numeric_policy = str(profile.get("background_numeric_policy", "forbid")).strip().lower()
        results_numeric_policy = str(profile.get("results_numeric_policy", "require")).strip().lower()
        judge_enabled = self.executor._read_bool_env("REPORT_JUDGE_ENABLED", default=True)
        max_rewrite_rounds = parse_report_round_limit(
            os.getenv("REPORT_JUDGE_MAX_REWRITE_ROUNDS"),
            default=4,
            maximum=5,
        )

        context = {
            "task_title": task_title,
            "task_description": task_description,
            "chapter_id": chapter_id,
            "chapter_title": chapter_title,
            "chapter_role": chapter_role,
            "chapter_goals": list(chapter_bundle.get("chapter_goals") or []),
            "selected_evidence": list(selected_evidence),
            "selected_method_paper_ids": list(selected_method_paper_ids),
            "selected_supporting_paper_ids": list(selected_supporting_paper_ids),
            "local_evidence_count": local_evidence_count,
            "paper_evidence_count": paper_evidence_count,
            "supporting_paper_count": supporting_paper_count,
            "source_urls": list(source_urls),
            "figure_candidates": list(figure_candidates[:12]),
            "table_candidates": list(table_candidates[:12]),
            "style_profile": profile,
            "chapter_target_paragraphs": chapter_target,
            "language": language,
            "citation_policy": citation_policy,
            "claim_rigor": claim_rigor,
            "background_numeric_policy": background_numeric_policy,
            "results_numeric_policy": results_numeric_policy,
            "glossary_lines": self.executor._extract_glossary_lines_from_notes(
                chapter_bundle.get("notes_content") or []
            ),
            "notes_content_json": self._trim_text(
                json.dumps(chapter_bundle.get("notes_content") or [], ensure_ascii=False, indent=2),
                max_chars=160000,
            ),
        }
        agent_obj, output, structured, retry_count, elapsed = await self._kickoff_async(
            context=context,
            response_model=ReportChapterDraftContract,
            retry_limit=1,
        )
        parsed = structured.model_dump(mode="python")
        content_markdown = str(parsed.get("content_markdown") or "").strip()
        if not content_markdown:
            content_markdown = self.executor._build_fallback_chapter_content(
                chapter_title=chapter_title,
                chapter_role=chapter_role,
                chapter_bundle=chapter_bundle,
            )
        payload = {
            "chapter_start": chapter_start,
            "chapter_id": chapter_id,
            "chapter_title": chapter_title,
            "chapter_role": chapter_role,
            "content_markdown": content_markdown,
            "initial_draft_markdown": content_markdown,
            "selected_evidence": list(selected_evidence),
            "selected_local_evidence": list(chapter_bundle.get("selected_local_evidence") or []),
            "selected_paper_evidence": list(chapter_bundle.get("selected_paper_evidence") or []),
            "selected_method_paper_ids": list(selected_method_paper_ids),
            "selected_supporting_paper_ids": list(selected_supporting_paper_ids),
            "local_evidence_count": local_evidence_count,
            "paper_evidence_count": paper_evidence_count,
            "supporting_paper_count": supporting_paper_count,
            "source_urls": list(source_urls),
            "figure_candidates": list(figure_candidates),
            "table_candidates": list(table_candidates),
            "reranked_evidence": self.executor._uniq_str_list(parsed.get("reranked_evidence") or []),
            "cited_urls": self.executor._uniq_str_list(parsed.get("cited_urls") or []),
            "generation_contract": {
                "schema": "report_chapter.generation.v2",
                "status": "ok",
                "parse_error": None,
            },
            "generation_seconds": round(float(elapsed or 0.0), 4),
            "judge_enabled": bool(judge_enabled),
            "max_rewrite_rounds": int(max_rewrite_rounds),
            "background_numeric_policy": background_numeric_policy,
            "results_numeric_policy": results_numeric_policy,
            "style_profile": dict(profile or {}),
        }
        validated = ChapterDraftPayload.model_validate(payload)
        payload = {**payload, **validated.model_dump(mode="python")}
        trace = self._stage_trace(
            agent_obj=agent_obj,
            context=context,
            output=output,
            payload=payload,
            output_model=ChapterDraftPayload.__name__,
            response_model=ReportChapterDraftContract,
            retry_count=retry_count,
        )
        return {"payload": payload, "trace": trace}

    def run(
        self,
        *,
        task_title: str,
        task_description: str,
        chapter_bundle: Dict[str, Any],
        style_profile: Dict[str, Any],
    ) -> Dict[str, Any]:
        return asyncio.run(
            self.run_async(
                task_title=task_title,
                task_description=task_description,
                chapter_bundle=chapter_bundle,
                style_profile=style_profile,
            )
        )
