from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel

from ...config.executor_config import get_executor_settings
from ...utils.async_utils import run_coro_blocking
from ..observability import bind_trace, new_attempt_id, timed_trace, trace_context
from ..interpreter.report.report_figure_composites import build_chapter_composites
from .compat import FlowBase
from .report_agents import (
    ChapterDraftStage,
    OutlineStage,
)
from .report_stage_contracts import (
    ChapterBundlePayload,
    ChapterDraftPayload,
    FinalChapterPayload,
    OutlineStagePayload,
    ResearchStagePayload,
)

logger = logging.getLogger(__name__)


def _report_debug(message: str) -> None:
    text = f"[report-debug] {message}"
    logger.info(text)
    print(text, flush=True)


@dataclass
class ReportFlowState:
    task_title: str
    task_description: str
    style_profile: Dict[str, Any] = field(default_factory=dict)
    continue_options: Dict[str, Any] = field(default_factory=dict)
    report_binding: Dict[str, Any] = field(default_factory=dict)
    research_payload: Optional[ResearchStagePayload] = None
    outline_payload: Optional[OutlineStagePayload] = None
    chapter_bundles: List[ChapterBundlePayload] = field(default_factory=list)
    chapter_drafts: List[ChapterDraftPayload] = field(default_factory=list)
    chapter_outputs: List[FinalChapterPayload] = field(default_factory=list)
    judge_summary: Dict[str, Any] = field(default_factory=dict)
    render_payload: Dict[str, Any] = field(default_factory=dict)
    evidence_count: int = 0
    flow_phase: str = "initialized"
    stage_events: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    pipeline_seconds: float = 0.0
    trace_id: Optional[str] = None

    @staticmethod
    def _as_dict(value: Any) -> Dict[str, Any]:
        if isinstance(value, BaseModel):
            return value.model_dump(mode="python")
        if isinstance(value, dict):
            return dict(value)
        return {}

    @classmethod
    def _summarize_bundle(cls, bundle: Any) -> Dict[str, Any]:
        bundle_dict = cls._as_dict(bundle)
        return {
            "chapter_id": int(bundle_dict.get("chapter_id") or 0),
            "chapter_title": str(bundle_dict.get("chapter_title") or "").strip(),
            "chapter_role": str(bundle_dict.get("chapter_role") or "").strip(),
            "candidate_evidence": list(bundle_dict.get("candidate_evidence") or []),
            "selected_evidence": list(bundle_dict.get("selected_evidence") or []),
            "selected_method_paper_ids": list(bundle_dict.get("selected_method_paper_ids") or []),
            "selected_supporting_paper_ids": list(bundle_dict.get("selected_supporting_paper_ids") or []),
            "local_evidence_count": int(bundle_dict.get("local_evidence_count") or 0),
            "paper_evidence_count": int(bundle_dict.get("paper_evidence_count") or 0),
            "supporting_paper_count": int(bundle_dict.get("supporting_paper_count") or 0),
            "method_paper_selected": bool(bundle_dict.get("method_paper_selected")),
            "supporting_paper_selected": bool(bundle_dict.get("supporting_paper_selected")),
            "paper_mix_summary": dict(bundle_dict.get("paper_mix_summary") or {}),
            "source_urls": list(bundle_dict.get("source_urls") or []),
            "figure_candidates": list(bundle_dict.get("figure_candidates") or []),
            "table_candidates": list(bundle_dict.get("table_candidates") or []),
            "visual_review": dict(bundle_dict.get("visual_review") or {}),
            "visual_critique": dict(bundle_dict.get("visual_critique") or {}),
        }

    @staticmethod
    def _summarize_draft(draft: Any) -> Dict[str, Any]:
        draft_dict = ReportFlowState._as_dict(draft)
        return {
            "chapter_id": int(draft_dict.get("chapter_id") or 0),
            "chapter_title": str(draft_dict.get("chapter_title") or "").strip(),
            "chapter_role": str(draft_dict.get("chapter_role") or "").strip(),
            "selected_evidence": list(draft_dict.get("selected_evidence") or []),
            "reranked_evidence": list(draft_dict.get("reranked_evidence") or []),
            "cited_urls": list(draft_dict.get("cited_urls") or []),
        }

    @staticmethod
    def _summarize_output(output: Any) -> Dict[str, Any]:
        output_dict = ReportFlowState._as_dict(output)
        timing = output_dict.get("timing") if isinstance(output_dict.get("timing"), dict) else {}
        judge_result = output_dict.get("judge_result") if isinstance(output_dict.get("judge_result"), dict) else {}
        return {
            "chapter_id": int(output_dict.get("chapter_id") or 0),
            "chapter_title": str(output_dict.get("chapter_title") or "").strip(),
            "chapter_role": str(output_dict.get("chapter_role") or "").strip(),
            "judge_passed": bool(output_dict.get("judge_passed", judge_result.get("pass", False))),
            "rewrite_rounds": int(timing.get("rewrite_rounds") or 0),
            "evidence_count": int(output_dict.get("evidence_count") or 0),
            "local_evidence_count": int(output_dict.get("local_evidence_count") or 0),
            "paper_evidence_count": int(output_dict.get("paper_evidence_count") or 0),
            "supporting_paper_count": int(output_dict.get("supporting_paper_count") or 0),
            "method_paper_selected": bool(output_dict.get("method_paper_selected")),
            "supporting_paper_selected": bool(output_dict.get("supporting_paper_selected")),
            "selected_supporting_paper_ids": list(output_dict.get("selected_supporting_paper_ids") or []),
            "paper_mix_summary": dict(output_dict.get("paper_mix_summary") or {}),
            "reranked_evidence": list(output_dict.get("reranked_evidence") or []),
            "cited_urls": list(output_dict.get("cited_urls") or []),
            "composite_figure": output_dict.get("composite_figure"),
            "composite_children": list(output_dict.get("composite_children") or []),
            "composite_layout": output_dict.get("composite_layout"),
            "panel_labels": list(output_dict.get("panel_labels") or []),
            "figure_mode": str(output_dict.get("figure_mode") or "").strip(),
            "source_node_ids": list(output_dict.get("source_node_ids") or []),
            "figure_retrieval_trace": dict(output_dict.get("figure_retrieval_trace") or {}),
            "policy_violation_count": len(list(output_dict.get("policy_violations") or [])),
        }

    def record_event(self, *, stage_name: str, phase: str, payload: Optional[Dict[str, Any]] = None) -> None:
        payload_dict = self._as_dict(payload)
        entry: Dict[str, Any] = {
            "stage": str(stage_name or "").strip(),
            "phase": str(phase or "").strip(),
            "agent_role": payload_dict.get("agent_role"),
            "output_model": payload_dict.get("output_model"),
            "usage_metrics": dict(payload_dict.get("usage_metrics") or {}),
            "duration_ms": payload_dict.get("duration_ms"),
            "retry_count": int(payload_dict.get("retry_count") or 0),
        }
        if payload_dict:
            entry["payload"] = payload_dict
        self.stage_events.append(entry)

    def to_meta(self) -> Dict[str, Any]:
        research_meta = self._as_dict(self.research_payload)
        if research_meta:
            research_meta = {
                "enabled": research_meta.get("enabled"),
                "skipped": research_meta.get("skipped"),
                "skip_reason": research_meta.get("skip_reason"),
                "queries": list(research_meta.get("queries") or []),
                "research_note_ids": list(research_meta.get("research_note_ids") or []),
                "method_entities": list(research_meta.get("method_entities") or []),
                "method_query_seeds": list(research_meta.get("method_query_seeds") or []),
                "method_paper_note_ids": list(research_meta.get("method_paper_note_ids") or []),
                "paper_count": int(len(list(research_meta.get("papers") or []))),
            }
        render_meta = dict(self.render_payload or {})
        if render_meta:
            render_meta = {
                "markdown_available": bool(render_meta.get("markdown")),
                "report_md_path": render_meta.get("report_md_path"),
                "report_internal_md_path": render_meta.get("report_internal_md_path"),
                "report_json_path": render_meta.get("report_json_path"),
                "research_note_ids": list(render_meta.get("research_note_ids") or []),
            }
        return {
            "task_title": self.task_title,
            "task_description": self.task_description,
            "style_profile": dict(self.style_profile or {}),
            "continue_options": dict(self.continue_options or {}),
            "report_binding": dict(self.report_binding or {}),
            "research_payload": research_meta,
            "outline_payload": self._as_dict(self.outline_payload),
            "chapter_bundles": [self._summarize_bundle(bundle) for bundle in self.chapter_bundles],
            "chapter_drafts": [self._summarize_draft(draft) for draft in self.chapter_drafts],
            "chapter_outputs": [self._summarize_output(output) for output in self.chapter_outputs],
            "judge_summary": dict(self.judge_summary or {}),
            "render_payload": render_meta,
            "evidence_count": int(self.evidence_count or 0),
            "flow_phase": self.flow_phase,
            "stage_events": list(self.stage_events),
            "errors": list(self.errors),
            "pipeline_seconds": round(float(self.pipeline_seconds or 0.0), 4),
            "trace_id": self.trace_id,
        }


class ReportFlow(FlowBase):
    def __init__(self, executor: Any) -> None:
        self.executor = executor
        self.outline_stage = OutlineStage(executor)
        self.chapter_draft_stage = ChapterDraftStage(executor)
        self.chapter_concurrency = max(1, int(get_executor_settings().report_chapter_concurrency))
        self._state = ReportFlowState(task_title="", task_description="")
        super().__init__()

    def kickoff(
        self,
        *,
        task_title: str,
        task_description: str,
        continue_options: Optional[Dict[str, Any]] = None,
        style_profile: Optional[Dict[str, Any]] = None,
        report_binding: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        return self.run(
            task_title=task_title,
            task_description=task_description,
            continue_options=continue_options,
            style_profile=style_profile,
            report_binding=report_binding,
        )

    @staticmethod
    def _timing_v1(*, chapter_id: int, timing: Dict[str, Any], judge_rounds: int) -> Dict[str, Any]:
        return {
            "schema_version": "timing.v1",
            "unit": "seconds",
            "chapter_id": int(chapter_id),
            "phases": {
                "generation": round(float(timing.get("generation_seconds") or 0.0), 4),
                "judge": round(float(timing.get("judge_seconds") or 0.0), 4),
                "rewrite": round(float(timing.get("rewrite_seconds") or 0.0), 4),
                "total": round(float(timing.get("total_seconds") or 0.0), 4),
            },
            "counts": {
                "judge_rounds": int(judge_rounds),
                "rewrite_rounds": int(timing.get("rewrite_rounds") or 0),
            },
        }

    def _build_chapter_failure_output(
        self,
        *,
        chapter_bundle: Dict[str, Any],
        style_profile: Dict[str, Any],
        error: Exception,
    ) -> Dict[str, Any]:
        chapter_id = int(chapter_bundle.get("chapter_id") or 0)
        chapter_title = str(chapter_bundle.get("chapter_title") or f"Chapter {chapter_id or 1}").strip()
        chapter_role = str(chapter_bundle.get("chapter_role") or "other").strip()
        selected_evidence = list(chapter_bundle.get("selected_evidence") or [])
        source_urls = list(chapter_bundle.get("source_urls") or [])
        content_markdown = self.executor._build_fallback_chapter_content(
            chapter_title=chapter_title,
            chapter_role=chapter_role,
            chapter_bundle=chapter_bundle,
        )
        judge_result = {
            "pass": False,
            "judge_status": "flow_error",
            "critical_issues": [str(error)],
            "rewrite_suggestions": [],
            "contract": {
                "schema": "report_judge.chapter.v1",
                "status": "flow_error",
                "parse_error": str(error),
            },
        }
        timing = {
            "generation_seconds": 0.0,
            "judge_seconds": 0.0,
            "rewrite_seconds": 0.0,
            "rewrite_rounds": 0,
            "total_seconds": 0.0,
        }
        return {
            "chapter_id": chapter_id,
            "chapter_title": chapter_title,
            "chapter_role": chapter_role,
            "draft_markdown": "",
            "content_markdown": content_markdown,
            "candidate_evidence": list(chapter_bundle.get("candidate_evidence") or []),
            "reranked_evidence": list(selected_evidence),
            "selected_method_paper_ids": list(chapter_bundle.get("selected_method_paper_ids") or []),
            "selected_supporting_paper_ids": list(chapter_bundle.get("selected_supporting_paper_ids") or []),
            "local_evidence_count": int(chapter_bundle.get("local_evidence_count") or 0),
            "paper_evidence_count": int(chapter_bundle.get("paper_evidence_count") or 0),
            "supporting_paper_count": int(chapter_bundle.get("supporting_paper_count") or 0),
            "method_paper_selected": bool(chapter_bundle.get("method_paper_selected")),
            "supporting_paper_selected": bool(chapter_bundle.get("supporting_paper_selected")),
            "paper_mix_summary": dict(chapter_bundle.get("paper_mix_summary") or {}),
            "cited_urls": list(source_urls),
            "evidence_count": len(selected_evidence),
            "section_figures": [],
            "section_tables": [],
            "core_numeric_claims": [],
            "narrative_claims": [],
            "numeric_claim_count": 0,
            "figure_hits": [],
            "table_hits": [],
            "policy_violations": [
                {
                    "type": "chapter_flow_error",
                    "message": str(error),
                }
            ],
            "style_profile": dict(style_profile or {}),
            "judge_result": judge_result,
            "judge_rounds": [],
            "rewrite_history": [],
            "contracts": {
                "generation": {
                    "schema": "report_chapter.generation.v1",
                    "status": "flow_error",
                    "parse_error": str(error),
                },
                "rewrite_rounds": [],
                "judge_final": dict(judge_result.get("contract") or {}),
            },
            "judge_passed": False,
            "timing": timing,
            "timing_v1": self._timing_v1(chapter_id=chapter_id, timing=timing, judge_rounds=0),
        }

    def _stage_trace_payload(
        self,
        *,
        stage_name: str,
        phase: str,
        output_model: str,
        duration_ms: Optional[float],
        payload: Optional[Dict[str, Any]] = None,
        agent_role: Optional[str] = None,
        usage_metrics: Optional[Dict[str, Any]] = None,
        retry_count: int = 0,
    ) -> Dict[str, Any]:
        base_payload = {
            "stage": stage_name,
            "phase": phase,
            "agent_role": agent_role,
            "output_model": output_model,
            "usage_metrics": dict(usage_metrics or {}),
            "duration_ms": duration_ms,
            "retry_count": int(retry_count),
        }
        if payload:
            base_payload.update(dict(payload))
        return bind_trace(base_payload, phase=phase)

    def _chapter_trace_event(self, *, phase: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        return {
            'stage': str(payload.get('stage') or '').strip(),
            'phase': phase,
            'payload': bind_trace(dict(payload), phase=phase),
        }

    async def _run_single_chapter_pipeline(
        self,
        *,
        task_title: str,
        task_description: str,
        chapter: Dict[str, Any],
        notes_map: Dict[str, Dict[str, Any]],
        style_profile: Dict[str, Any],
    ) -> Tuple[ChapterBundlePayload, ChapterDraftPayload, FinalChapterPayload, List[Dict[str, Any]], List[str]]:
        chapter_id = int(chapter.get('chapter_id') or 0)
        chapter_title = str(chapter.get("title") or f"Chapter {chapter_id or 1}").strip()
        infer_role = getattr(self.executor, "_infer_chapter_role", lambda _title: "other")
        bundle: Dict[str, Any] = {
            "chapter_id": chapter_id,
            "chapter_title": chapter_title,
            "chapter_role": str(infer_role(chapter_title) or "other").strip() or "other",
            "chapter_goals": list(chapter.get("goals") or []),
            "candidate_evidence": list(chapter.get("candidate_evidence") or []),
            "selected_evidence": list(chapter.get("candidate_evidence") or []),
        }
        chapter_attempt_id = new_attempt_id('chapter')
        events: List[Dict[str, Any]] = []
        errors: List[str] = []

        with trace_context(trace_id=getattr(self.executor, 'trace_id', None), attempt_id=chapter_attempt_id, span='report.chapter', chapter_id=chapter_id):
            try:
                _report_debug(f"ReportFlow chapter {chapter_id} bundle start title={chapter_title!r}")
                with timed_trace(span='report.chapter.bundle') as chapter_metrics:
                    curated_payload = await asyncio.to_thread(
                        self.executor._prepare_chapter_bundle,
                        chapter=chapter,
                        notes_map=notes_map,
                    )
                bundle_model = ChapterBundlePayload.model_validate(curated_payload or bundle)
                bundle = bundle_model.model_dump(mode="python")
                _report_debug(
                    f"ReportFlow chapter {chapter_id} bundle done "
                    f"duration_ms={chapter_metrics.get('duration_ms')} "
                    f"selected={len(list(bundle.get('selected_evidence') or []))}"
                )
                events.append(
                    self._chapter_trace_event(
                        phase='chapter_bundle',
                        payload=self._stage_trace_payload(
                            stage_name='EvidenceCuratorStage',
                            phase='chapter_bundle',
                            output_model=ChapterBundlePayload.__name__,
                            duration_ms=chapter_metrics.get('duration_ms'),
                        ),
                    )
                )

                _report_debug(f"ReportFlow chapter {chapter_id} figure_review start")
                with timed_trace(span='report.chapter.figure_review') as stage_metrics:
                    reviewed_payload = await asyncio.to_thread(
                        self.executor._review_chapter_visual_candidates,
                        chapter_bundle=bundle,
                    )
                bundle_model = ChapterBundlePayload.model_validate(reviewed_payload or bundle)
                bundle = bundle_model.model_dump(mode="python")
                _report_debug(
                    f"ReportFlow chapter {chapter_id} figure_review done "
                    f"duration_ms={stage_metrics.get('duration_ms')} "
                    f"figures={len(list(bundle.get('figure_candidates') or []))} "
                    f"tables={len(list(bundle.get('table_candidates') or []))}"
                )
                events.append(
                    self._chapter_trace_event(
                        phase='figure_review',
                        payload=self._stage_trace_payload(
                            stage_name='FigureReviewStage',
                            phase='figure_review',
                            output_model=ChapterBundlePayload.__name__,
                            duration_ms=stage_metrics.get('duration_ms'),
                        ),
                    )
                )

                _report_debug(f"ReportFlow chapter {chapter_id} figure_critique start")
                with timed_trace(span='report.chapter.figure_critique') as stage_metrics:
                    critiqued_payload = await asyncio.to_thread(
                        self.executor._criticize_chapter_visual_candidates,
                        chapter_bundle=bundle,
                        prior_selected_figures=[],
                        prior_selected_tables=[],
                    )
                bundle_model = ChapterBundlePayload.model_validate(critiqued_payload or bundle)
                bundle = bundle_model.model_dump(mode="python")
                _report_debug(
                    f"ReportFlow chapter {chapter_id} figure_critique done "
                    f"duration_ms={stage_metrics.get('duration_ms')}"
                )
                events.append(
                    self._chapter_trace_event(
                        phase='figure_critique',
                        payload=self._stage_trace_payload(
                            stage_name='FigureCriticStage',
                            phase='figure_critique',
                            output_model=ChapterBundlePayload.__name__,
                            duration_ms=stage_metrics.get('duration_ms'),
                        ),
                    )
                )

                _report_debug(f"ReportFlow chapter {chapter_id} draft start")
                with timed_trace(span='report.chapter.draft') as stage_metrics:
                    drafted = await self.chapter_draft_stage.run_async(
                        task_title=task_title,
                        task_description=task_description,
                        chapter_bundle=bundle,
                        style_profile=style_profile,
                    )
                draft_model = ChapterDraftPayload.model_validate(drafted.get('payload') or {})
                draft_payload = draft_model.model_dump(mode="python")
                _report_debug(
                    f"ReportFlow chapter {chapter_id} draft done "
                    f"duration_ms={stage_metrics.get('duration_ms')} "
                    f"chars={len(str(draft_payload.get('content_markdown') or ''))}"
                )
                events.append(
                    self._chapter_trace_event(
                        phase='chapter_draft',
                        payload=bind_trace(
                            dict(drafted.get('trace') or {}),
                            duration_ms=stage_metrics.get('duration_ms'),
                        ),
                    )
                )

                _report_debug(f"ReportFlow chapter {chapter_id} finalize start")
                with timed_trace(span='report.chapter.finalize') as stage_metrics:
                    finalized_payload = await asyncio.to_thread(
                        self.executor._finalize_report_chapter_candidate,
                        task_title=task_title,
                        task_description=task_description,
                        chapter_bundle=bundle,
                        draft_candidate=draft_payload,
                        style_profile=style_profile,
                    )
                finalized_payload = dict(finalized_payload or {})
                finalized_payload.setdefault(
                    'observability',
                    bind_trace({'chapter_id': chapter_id, 'attempt_id': chapter_attempt_id}),
                )
                output_model = FinalChapterPayload.model_validate(finalized_payload)
                _report_debug(
                    f"ReportFlow chapter {chapter_id} finalize done "
                    f"duration_ms={stage_metrics.get('duration_ms')} "
                    f"judge_passed={bool(finalized_payload.get('judge_passed'))} "
                    f"rewrite_rounds={int(dict(finalized_payload.get('timing') or {}).get('rewrite_rounds') or 0)}"
                )
                events.append(
                    self._chapter_trace_event(
                        phase='judge_rewrite',
                        payload=self._stage_trace_payload(
                            stage_name='ChapterFinalizeStage',
                            phase='judge_rewrite',
                            output_model=FinalChapterPayload.__name__,
                            duration_ms=stage_metrics.get('duration_ms'),
                        ),
                    )
                )
            except Exception as exc:
                logger.warning(
                    'ReportFlow chapter fallback triggered for chapter_id=%s: %s',
                    chapter_id,
                    exc,
                )
                errors.append(str(exc))
                fallback_output = self._build_chapter_failure_output(
                    chapter_bundle=bundle,
                    style_profile=style_profile,
                    error=exc,
                )
                output_model = FinalChapterPayload.model_validate(fallback_output)
                draft_model = ChapterDraftPayload.model_validate(
                    {
                        "chapter_id": int(bundle.get("chapter_id") or chapter_id),
                        "chapter_title": str(bundle.get("chapter_title") or chapter_title).strip(),
                        "chapter_role": str(bundle.get("chapter_role") or "other").strip(),
                        "content_markdown": str(fallback_output.get("content_markdown") or "").strip(),
                        "selected_evidence": list(bundle.get("selected_evidence") or []),
                        "reranked_evidence": list(fallback_output.get("reranked_evidence") or []),
                        "cited_urls": list(fallback_output.get("cited_urls") or []),
                    }
                )
                bundle_model = ChapterBundlePayload.model_validate(bundle)
        return bundle_model, draft_model, output_model, events, errors

    async def _run_parallel_chapter_pipelines(
        self,
        *,
        task_title: str,
        task_description: str,
        chapters: List[Dict[str, Any]],
        notes_map: Dict[str, Dict[str, Any]],
        style_profile: Dict[str, Any],
    ) -> List[Tuple[ChapterBundlePayload, ChapterDraftPayload, FinalChapterPayload, List[Dict[str, Any]], List[str]]]:
        semaphore = asyncio.Semaphore(self.chapter_concurrency)

        async def _run(
            chapter: Dict[str, Any],
        ) -> Tuple[ChapterBundlePayload, ChapterDraftPayload, FinalChapterPayload, List[Dict[str, Any]], List[str]]:
            async with semaphore:
                return await self._run_single_chapter_pipeline(
                    task_title=task_title,
                    task_description=task_description,
                    chapter=chapter,
                    notes_map=notes_map,
                    style_profile=style_profile,
                )

        return await asyncio.gather(*[_run(chapter) for chapter in chapters])

    def _load_continue_outline(self) -> Optional[Dict[str, Any]]:
        output_dir = Path(self.executor.output_dir)
        report_dir = self.executor._report_output_dir(output_dir)
        outline = self.executor._read_json_file(report_dir / "report_outline.json")
        if not isinstance(outline, dict):
            outline = self.executor._read_json_file(output_dir / "report_outline.json")
        return dict(outline or {}) if isinstance(outline, dict) else None

    def _run_continue_pipeline(self, *, started: float) -> Optional[Dict[str, Any]]:
        chapter_id = int(self.state.continue_options.get("chapter_id") or 0)
        if chapter_id <= 0:
            return None

        output_dir = Path(self.executor.output_dir)
        outline = self._load_continue_outline()
        if not isinstance(outline, dict):
            logger.info("Continue-run skipped: report_outline.json not found.")
            return None

        chapter_outputs = self.executor._load_existing_report_chapter_outputs(
            output_dir=output_dir,
            style_profile=self.state.style_profile,
        )
        if not chapter_outputs:
            logger.info("Continue-run skipped: existing chapter outputs not found.")
            return None

        outline_chapters = outline.get("chapters")
        if not isinstance(outline_chapters, list):
            logger.info("Continue-run skipped: outline chapters missing.")
            return None

        target_outline = None
        for chapter in outline_chapters:
            if not isinstance(chapter, dict):
                continue
            if int(chapter.get("chapter_id") or 0) == chapter_id:
                target_outline = chapter
                break
        if not isinstance(target_outline, dict):
            logger.info("Continue-run skipped: chapter_id=%s not present in outline.", chapter_id)
            return None

        self.state.outline_payload = OutlineStagePayload.model_validate(outline)
        self.state.flow_phase = "research"
        with timed_trace(span="report.research") as stage_metrics:
            research_payload = self.executor._run_report_deep_research(
                task_title=self.state.task_title,
                task_description=self.state.task_description,
            )
        self.state.research_payload = ResearchStagePayload.model_validate(research_payload or {})
        self.state.record_event(
            stage_name="ResearchPrepStage",
            phase="research",
            payload=self._stage_trace_payload(
                stage_name="ResearchPrepStage",
                phase="research",
                output_model=ResearchStagePayload.__name__,
                duration_ms=stage_metrics.get("duration_ms"),
            ),
        )

        evidence_cards, notes_map = self.executor._collect_report_evidence()
        self.state.evidence_count = len(evidence_cards or [])
        reproducibility_section, reproducibility_protocol = self.executor._build_reproducibility_protocol_section(
            notes_map=notes_map,
            evidence_cards=evidence_cards,
        )

        rewrite_instruction = str(self.state.continue_options.get("rewrite_instruction") or "").strip()
        chapter_task_description = self.state.task_description
        if rewrite_instruction:
            chapter_task_description = (
                f"{self.state.task_description}\n\n"
                "[Continue-Run Rewrite Instruction]\n"
                f"{rewrite_instruction}"
            )

        self.state.flow_phase = "chapter_continue"
        bundle_model, draft_model, output_model, events, errors = run_coro_blocking(
            self._run_single_chapter_pipeline(
                task_title=self.state.task_title,
                task_description=chapter_task_description,
                chapter=target_outline,
                notes_map=notes_map,
                style_profile=self.state.style_profile,
            ),
            operation="ReportFlow continue-run chapter pipeline",
        )
        self.state.chapter_bundles = [bundle_model]
        self.state.chapter_drafts = [draft_model]
        self.state.chapter_outputs = [output_model]
        for event in events:
            self.state.record_event(
                stage_name=str(event.get("stage") or ""),
                phase=str(event.get("phase") or ""),
                payload=dict(event.get("payload") or {}),
            )
        self.state.errors.extend(list(errors))

        merged_chapters: List[Dict[str, Any]] = []
        replaced = False
        updated_output = output_model.model_dump(mode="python")
        for chapter in chapter_outputs:
            current_id = int(chapter.get("chapter_id") or 0)
            if current_id == chapter_id:
                merged_chapters.append(updated_output)
                replaced = True
            else:
                merged_chapters.append(chapter)
        if not replaced:
            merged_chapters.append(updated_output)
        merged_chapters.sort(key=lambda row: int(row.get("chapter_id") or 0))

        merged_chapters, dedupe_audit = self.executor._prune_methods_overlap_with_results(
            chapter_outputs=merged_chapters
        )
        merged_chapters, table_dedupe_audit = self.executor._dedupe_section_tables_across_chapters(
            chapter_outputs=merged_chapters
        )

        composite_meta: Dict[str, Any] = {}
        try:
            merged_chapters, composite_meta = build_chapter_composites(
                output_dir=self.executor.output_dir,
                chapter_outputs=merged_chapters,
                outline=outline,
                notes_map=notes_map,
                report_binding=dict(self.state.report_binding or {}),
                embed_texts=getattr(getattr(self.executor, "evidence_store", None), "_embed_texts", None),
            )
        except Exception as exc:
            logger.warning("ReportFlow chapter composite figure build failed during continue-run: %s", exc)
            composite_meta = {"enabled": False, "status": "error", "error": str(exc), "chapters": []}

        dedupe_audit = dict(dedupe_audit or {})
        dedupe_audit.update(table_dedupe_audit or {})
        dedupe_audit["chapter_composites"] = composite_meta
        self.state.record_event(
            stage_name="CompositeFigureBuilder",
            phase="composite_figures",
            payload={
                "status": composite_meta.get("status"),
                "chapter_count": len(list(composite_meta.get("chapters") or [])),
                "composite_count": sum(
                    1 for row in list(composite_meta.get("chapters") or []) if row.get("composite_figure")
                ),
            },
        )

        validated_outputs: List[FinalChapterPayload] = []
        for chapter_output in merged_chapters:
            try:
                validated_outputs.append(FinalChapterPayload.model_validate(chapter_output))
            except Exception as exc:
                logger.debug("_run_continue_pipeline: suppressed error: %s", exc)
                continue
        if validated_outputs:
            self.state.chapter_outputs = validated_outputs

        self.state.flow_phase = "render"
        report_markdown, references, appendix_figures, figure_usage = self.executor._assemble_report_draft(
            report_title=str(outline.get("title", "")).strip() or self.state.task_title,
            chapter_outputs=merged_chapters,
            reproducibility_section=reproducibility_section,
        )

        flow_meta = self.state.to_meta()
        result = self.executor._finalize_report_pipeline_outputs(
            task_title=self.state.task_title,
            task_description=self.state.task_description,
            outline=outline,
            chapter_outputs=merged_chapters,
            report_markdown=report_markdown,
            references=references,
            appendix_figures=appendix_figures,
            figure_usage=figure_usage,
            dedupe_audit=dedupe_audit,
            reproducibility_protocol=reproducibility_protocol,
            pipeline_start=started,
            notes_map=notes_map,
            research_payload=ReportFlowState._as_dict(self.state.research_payload),
            flow_meta=flow_meta,
            report_binding=dict(self.state.report_binding or {}),
        )
        result["continue_run"] = {
            "enabled": True,
            "chapter_id": chapter_id,
            "rewrite_instruction": rewrite_instruction,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self.state.render_payload = dict(result or {})
        self.state.judge_summary = dict((result or {}).get("report_judge") or {})
        self.state.flow_phase = "completed"
        return result

    def run(
        self,
        *,
        task_title: str,
        task_description: str,
        continue_options: Optional[Dict[str, Any]] = None,
        style_profile: Optional[Dict[str, Any]] = None,
        report_binding: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        started = time.perf_counter()
        profile = dict(style_profile or self.executor._get_report_style_profile())
        continue_payload = dict(continue_options or {})
        _report_debug(
            f"ReportFlow start task={task_title!r} "
            f"continue={bool(continue_payload.get('enabled'))}"
        )
        self._state = ReportFlowState(
            task_title=task_title,
            task_description=task_description,
            style_profile=profile,
            continue_options=continue_payload,
            report_binding=dict(report_binding or {}),
            trace_id=getattr(self.executor, 'trace_id', None),
        )
        try:
            if continue_payload.get("enabled"):
                _report_debug("ReportFlow continue_run start")
                self.state.flow_phase = "continue_run"
                result = self._run_continue_pipeline(started=started)
                self.state.render_payload = dict(result or {})
                self.state.judge_summary = dict((result or {}).get("report_judge") or {})
                self.state.flow_phase = "completed"
                self.state.pipeline_seconds = time.perf_counter() - started
                _report_debug(
                    f"ReportFlow continue_run done elapsed={self.state.pipeline_seconds:.2f}s"
                )
                return {
                    "result": result,
                    "flow_state": self.state.to_meta(),
                }

            self.state.flow_phase = "research"
            _report_debug("ReportFlow research start")
            with timed_trace(span="report.research") as stage_metrics:
                research_payload = self.executor._run_report_deep_research(
                    task_title=task_title,
                    task_description=task_description,
                )
            self.state.research_payload = ResearchStagePayload.model_validate(research_payload or {})
            _report_debug(
                "ReportFlow research done "
                f"duration_ms={stage_metrics.get('duration_ms')} "
                f"skipped={getattr(self.state.research_payload, 'skipped', None)}"
            )
            self.state.record_event(
                stage_name="ResearchPrepStage",
                phase="research",
                payload=self._stage_trace_payload(
                    stage_name="ResearchPrepStage",
                    phase="research",
                    output_model=ResearchStagePayload.__name__,
                    duration_ms=stage_metrics.get("duration_ms"),
                ),
            )

            _report_debug("ReportFlow collect_evidence start")
            evidence_cards, notes_map = self.executor._collect_report_evidence()
            self.state.evidence_count = len(evidence_cards or [])
            _report_debug(f"ReportFlow collect_evidence done count={self.state.evidence_count}")
            if not evidence_cards:
                logger.info("ReportFlow skipped structured pipeline because no evidence cards were available.")
                self.state.flow_phase = "no_evidence"
                self.state.pipeline_seconds = time.perf_counter() - started
                return None

            reproducibility_section, reproducibility_protocol = self.executor._build_reproducibility_protocol_section(
                notes_map=notes_map,
                evidence_cards=evidence_cards,
            )

            self.state.flow_phase = "outline"
            _report_debug("ReportFlow outline start")
            with timed_trace(span="report.outline") as stage_metrics:
                outline_result = self.outline_stage.run(
                    task_title=task_title,
                    task_description=task_description,
                    evidence_cards=evidence_cards,
                    style_profile=profile,
                )
            outline_trace = bind_trace(
                dict(outline_result.get("trace") or {}),
                duration_ms=stage_metrics.get("duration_ms"),
            )
            self.state.record_event(
                stage_name=self.outline_stage.stage_name,
                phase="outline",
                payload=outline_trace,
            )
            outline_model = OutlineStagePayload.model_validate(outline_result.get("payload") or {})
            outline = outline_model.model_dump(mode="python")
            _report_debug(
                "ReportFlow outline done "
                f"duration_ms={stage_metrics.get('duration_ms')} "
                f"chapters={len(list(outline.get('chapters') or []))}"
            )

            self.state.flow_phase = "outline_review"
            _report_debug("ReportFlow outline_review start")
            with timed_trace(span="report.outline_review") as stage_metrics:
                reviewed_outline_payload = self.executor._review_report_outline_payload(
                    outline_payload=outline,
                    evidence_cards=evidence_cards,
                    style_profile=profile,
                )
            reviewed_outline = OutlineStagePayload.model_validate(reviewed_outline_payload or outline)
            self.state.record_event(
                stage_name="CoverageReviewStage",
                phase="outline_review",
                payload=self._stage_trace_payload(
                    stage_name="CoverageReviewStage",
                    phase="outline_review",
                    output_model=OutlineStagePayload.__name__,
                    duration_ms=stage_metrics.get("duration_ms"),
                ),
            )
            outline = reviewed_outline.model_dump(mode="python")
            self.state.outline_payload = reviewed_outline
            chapters = list(outline.get("chapters") or [])
            _report_debug(
                "ReportFlow outline_review done "
                f"duration_ms={stage_metrics.get('duration_ms')} chapters={len(chapters)}"
            )
            if not chapters:
                logger.info("ReportFlow produced no chapters; structured report generation will be skipped.")
                self.state.flow_phase = "no_chapters"
                self.state.pipeline_seconds = time.perf_counter() - started
                return None

            self.state.flow_phase = "chapter_parallel"
            _report_debug(
                f"ReportFlow chapter_parallel start chapters={len(chapters)} "
                f"concurrency={self.chapter_concurrency}"
            )
            chapter_results = run_coro_blocking(
                self._run_parallel_chapter_pipelines(
                    task_title=task_title,
                    task_description=task_description,
                    chapters=chapters,
                    notes_map=notes_map,
                    style_profile=profile,
                ),
                operation="ReportFlow parallel chapter pipelines",
            )
            chapter_bundles: List[ChapterBundlePayload] = []
            chapter_drafts: List[ChapterDraftPayload] = []
            chapter_outputs_models: List[FinalChapterPayload] = []
            for bundle, draft, output, events, errors in chapter_results:
                chapter_bundles.append(bundle)
                chapter_drafts.append(draft)
                chapter_outputs_models.append(output)
                for event in events:
                    self.state.record_event(
                        stage_name=str(event.get('stage') or ''),
                        phase=str(event.get('phase') or ''),
                        payload=dict(event.get('payload') or {}),
                    )
                self.state.errors.extend(list(errors))

            self.state.chapter_bundles = chapter_bundles
            self.state.chapter_drafts = chapter_drafts
            self.state.chapter_outputs = chapter_outputs_models

            chapter_outputs = [output.model_dump(mode="python") for output in chapter_outputs_models]
            _report_debug(
                "ReportFlow chapter_parallel done "
                f"outputs={len(chapter_outputs)} errors={len(self.state.errors)}"
            )

            _report_debug("ReportFlow postprocess start")
            chapter_outputs, dedupe_audit = self.executor._prune_methods_overlap_with_results(
                chapter_outputs=chapter_outputs
            )
            chapter_outputs, table_dedupe_audit = self.executor._dedupe_section_tables_across_chapters(
                chapter_outputs=chapter_outputs
            )
            composite_meta: Dict[str, Any] = {}
            try:
                chapter_outputs, composite_meta = build_chapter_composites(
                    output_dir=self.executor.output_dir,
                    chapter_outputs=chapter_outputs,
                    outline=outline,
                    notes_map=notes_map,
                    report_binding=dict(report_binding or {}),
                    embed_texts=getattr(getattr(self.executor, "evidence_store", None), "_embed_texts", None),
                )
            except Exception as exc:
                logger.warning("ReportFlow chapter composite figure build failed: %s", exc)
                composite_meta = {"enabled": False, "status": "error", "error": str(exc), "chapters": []}
            _report_debug(
                "ReportFlow postprocess done "
                f"composite_status={composite_meta.get('status')} "
                f"chapter_outputs={len(chapter_outputs)}"
            )
            self.state.chapter_outputs = [
                FinalChapterPayload.model_validate(output)
                for output in chapter_outputs
            ]
            dedupe_audit = dict(dedupe_audit or {})
            dedupe_audit.update(table_dedupe_audit or {})
            dedupe_audit["chapter_composites"] = composite_meta
            self.state.record_event(
                stage_name="CompositeFigureBuilder",
                phase="composite_figures",
                payload={
                    "status": composite_meta.get("status"),
                    "chapter_count": len(list(composite_meta.get("chapters") or [])),
                    "composite_count": sum(1 for row in list(composite_meta.get("chapters") or []) if row.get("composite_figure")),
                },
            )

            self.state.flow_phase = "render"
            _report_debug("ReportFlow render start")
            report_markdown, references, appendix_figures, figure_usage = self.executor._assemble_report_draft(
                report_title=str(outline.get("title", "")).strip() or task_title,
                chapter_outputs=chapter_outputs,
                reproducibility_section=reproducibility_section,
            )
            _report_debug(
                "ReportFlow render done "
                f"markdown_chars={len(report_markdown or '')} references={len(references or [])}"
            )

            flow_meta = self.state.to_meta()
            _report_debug("ReportFlow finalize_artifacts start")
            result = self.executor._finalize_report_pipeline_outputs(
                task_title=task_title,
                task_description=task_description,
                outline=outline,
                chapter_outputs=chapter_outputs,
                report_markdown=report_markdown,
                references=references,
                appendix_figures=appendix_figures,
                figure_usage=figure_usage,
                dedupe_audit=dedupe_audit,
                reproducibility_protocol=reproducibility_protocol,
                pipeline_start=started,
                notes_map=notes_map,
                research_payload=ReportFlowState._as_dict(self.state.research_payload),
                flow_meta=flow_meta,
                report_binding=dict(report_binding or {}),
            )
            self.state.render_payload = dict(result or {})
            self.state.judge_summary = dict((result or {}).get("report_judge") or {})
            self.state.flow_phase = "completed"
            self.state.pipeline_seconds = time.perf_counter() - started
            _report_debug(
                "ReportFlow finalize_artifacts done "
                f"elapsed={self.state.pipeline_seconds:.2f}s "
                f"report_md={dict(result or {}).get('report_md_path')}"
            )
            final_flow_meta = self.state.to_meta()
            if isinstance(result, dict):
                pipeline_meta = result.get("pipeline_meta")
                if isinstance(pipeline_meta, dict):
                    pipeline_meta["report_flow"] = final_flow_meta
                pipeline_meta_path = str(result.get("report_pipeline_meta_path") or "").strip()
                if pipeline_meta_path:
                    try:
                        absolute_meta_path = Path(self.executor.output_dir) / pipeline_meta_path
                        if absolute_meta_path.exists():
                            payload = json.loads(absolute_meta_path.read_text(encoding="utf-8"))
                            if isinstance(payload, dict):
                                payload["report_flow"] = final_flow_meta
                                absolute_meta_path.write_text(
                                    json.dumps(payload, ensure_ascii=False, indent=2),
                                    encoding="utf-8",
                                )
                    except Exception as exc:
                        logger.warning("Failed to refresh report_flow metadata in pipeline meta: %s", exc)
            return {
                "result": result,
                "flow_state": final_flow_meta,
            }
        except Exception as exc:
            self.state.flow_phase = "failed"
            self.state.errors.append(str(exc))
            self.state.pipeline_seconds = time.perf_counter() - started
            raise
