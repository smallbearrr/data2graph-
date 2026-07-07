from __future__ import annotations

import inspect
import json
import logging
import time
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.services.llm.llm_gateway import LLMGateway
from app.services.interpreter.report.report_json_contract import (
    ReportRepairContract,
    extract_json_object,
    parse_json_contract,
)
from app.services.interpreter.prompts.report_judge_prompt import (
    build_chapter_judge_prompt,
    build_chapter_rewrite_prompt,
    build_global_report_repair_prompt,
    build_global_judge_prompt,
)

logger = logging.getLogger(__name__)


def _report_debug(message: str) -> None:
    text = f"[report-debug] {message}"
    logger.info(text)
    print(text, flush=True)


class JudgeDimensionScores(BaseModel):
    faithfulness: float = Field(ge=0.0, le=100.0)
    citation_integrity: float = Field(ge=0.0, le=100.0)
    readability: float = Field(ge=0.0, le=100.0)
    structure_completeness: float = Field(ge=0.0, le=100.0)

    model_config = {"extra": "forbid"}


class _ChapterJudgeRaw(BaseModel):
    dimension_scores: JudgeDimensionScores
    overall_score: float = Field(ge=0.0, le=100.0)
    critical_issues: List[str] = Field(default_factory=list)
    rewrite_suggestions: List[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    model_config = {"extra": "forbid"}


class _GlobalJudgeRaw(BaseModel):
    dimension_scores: JudgeDimensionScores
    overall_score: float = Field(ge=0.0, le=100.0)
    document_issues: List[Dict[str, Any]] = Field(default_factory=list)
    document_level_issues: List[str] = Field(default_factory=list)
    priority_fix_order: List[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    model_config = ConfigDict(extra="ignore")


class ChapterJudgeResult(BaseModel):
    chapter_id: int
    chapter_title: str
    dimension_scores: JudgeDimensionScores
    overall_score: float = Field(ge=0.0, le=100.0)
    critical_issues: List[str] = Field(default_factory=list)
    rewrite_suggestions: List[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    pass_: bool = Field(default=False, alias="pass")
    judge_status: str = "ok"
    parse_error: Optional[str] = None
    contract: Dict[str, Any] = Field(default_factory=dict)

    model_config = {"populate_by_name": True}


class GlobalJudgeResult(BaseModel):
    dimension_scores: JudgeDimensionScores
    overall_score: float = Field(ge=0.0, le=100.0)
    document_issues: List[Dict[str, Any]] = Field(default_factory=list)
    document_level_issues: List[str] = Field(default_factory=list)
    priority_fix_order: List[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    pass_: bool = Field(default=False, alias="pass")
    judge_status: str = "ok"
    parse_error: Optional[str] = None
    contract: Dict[str, Any] = Field(default_factory=dict)

    model_config = {"populate_by_name": True}


class ReportJudgeService:
    def __init__(
        self,
        *,
        llm_service: LLMGateway,
        dim_min: int = 70,
        overall_min: int = 75,
    ) -> None:
        self.llm_service = llm_service
        self.dim_min = max(0, min(100, int(dim_min)))
        self.overall_min = max(0, min(100, int(overall_min)))

    def _chat(self, *, prompt: str, temperature: float, timeout_seconds: Optional[int]) -> str:
        chat = getattr(self.llm_service, "chat")
        timeout_value = (
            max(1, int(timeout_seconds))
            if timeout_seconds is not None
            else None
        )
        try:
            parameters = inspect.signature(chat).parameters
        except (TypeError, ValueError):
            parameters = {}
        if timeout_value is not None and "timeout" in parameters:
            return chat(prompt=prompt, temperature=temperature, timeout=timeout_value)
        return chat(prompt=prompt, temperature=temperature)

    @staticmethod
    def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
        return extract_json_object(text)

    def _compute_pass(self, scores: JudgeDimensionScores, overall_score: float) -> bool:
        values = [
            float(scores.faithfulness),
            float(scores.citation_integrity),
            float(scores.readability),
            float(scores.structure_completeness),
        ]
        return all(v >= float(self.dim_min) for v in values) and float(overall_score) >= float(
            self.overall_min
        )

    def judge_chapter(
        self,
        *,
        task_title: str,
        task_description: str,
        chapter_id: int,
        chapter_title: str,
        chapter_role: str,
        content_markdown: str,
        notes_content: List[Dict[str, Any]],
        citation_audit: Dict[str, Any],
        policy_violations: List[Dict[str, Any]],
        style_profile: Dict[str, Any],
        timeout_seconds: Optional[int] = None,
    ) -> ChapterJudgeResult:
        prompt = build_chapter_judge_prompt(
            task_title=task_title,
            task_description=task_description,
            chapter_id=chapter_id,
            chapter_title=chapter_title,
            chapter_role=chapter_role,
            content_markdown=content_markdown,
            notes_content=notes_content,
            citation_audit=citation_audit,
            policy_violations=policy_violations,
            style_profile=style_profile,
        )

        try:
            started = time.perf_counter()
            _report_debug(
                "ReportJudge chapter start "
                f"chapter={chapter_id} timeout={timeout_seconds} "
                f"prompt_chars={len(prompt)}"
            )
            raw_text = self._chat(
                prompt=prompt,
                temperature=0.1,
                timeout_seconds=timeout_seconds,
            )
            _report_debug(
                "ReportJudge chapter done "
                f"chapter={chapter_id} elapsed={time.perf_counter() - started:.2f}s "
                f"raw_chars={len(str(raw_text or ''))}"
            )
        except Exception as e:
            _report_debug(f"ReportJudge chapter error chapter={chapter_id} error={e}")
            logger.warning("Chapter judge LLM call failed: %s", e)
            zero = JudgeDimensionScores(
                faithfulness=0.0,
                citation_integrity=0.0,
                readability=0.0,
                structure_completeness=0.0,
            )
            return ChapterJudgeResult(
                chapter_id=chapter_id,
                chapter_title=chapter_title,
                dimension_scores=zero,
                overall_score=0.0,
                critical_issues=["Judge request failed."],
                rewrite_suggestions=["Retry generation manually and inspect chapter evidence mapping."],
                confidence=0.0,
                pass_=False,
                judge_status="llm_error",
                parse_error=str(e),
                contract={
                    "schema": "report_judge.chapter.v1",
                    "status": "llm_error",
                    "parse_error": str(e),
                },
            )

        contract_parse = parse_json_contract(
            raw_text=raw_text,
            schema_name="report_judge.chapter.v1",
            model_cls=_ChapterJudgeRaw,
        )
        if not contract_parse.ok:
            zero = JudgeDimensionScores(
                faithfulness=0.0,
                citation_integrity=0.0,
                readability=0.0,
                structure_completeness=0.0,
            )
            if contract_parse.status == "schema_failed":
                logger.warning("Chapter judge schema validation failed: %s", contract_parse.parse_error)
            return ChapterJudgeResult(
                chapter_id=chapter_id,
                chapter_title=chapter_title,
                dimension_scores=zero,
                overall_score=0.0,
                critical_issues=[
                    "Judge output does not match contract."
                    if contract_parse.status == "schema_failed"
                    else "Judge output is not valid JSON."
                ],
                rewrite_suggestions=[
                    "Regenerate chapter and verify judge contract."
                    if contract_parse.status == "schema_failed"
                    else "Regenerate chapter with stricter structure and explicit citations."
                ],
                confidence=0.0,
                pass_=False,
                judge_status=(
                    "schema_failed" if contract_parse.status == "schema_failed" else "parse_failed"
                ),
                parse_error=str(contract_parse.parse_error or contract_parse.status),
                contract=contract_parse.as_meta(),
            )
        raw = contract_parse.model

        judge_pass = self._compute_pass(raw.dimension_scores, raw.overall_score)
        return ChapterJudgeResult(
            chapter_id=chapter_id,
            chapter_title=chapter_title,
            dimension_scores=raw.dimension_scores,
            overall_score=float(raw.overall_score),
            critical_issues=[str(x).strip() for x in (raw.critical_issues or []) if str(x).strip()],
            rewrite_suggestions=[
                str(x).strip() for x in (raw.rewrite_suggestions or []) if str(x).strip()
            ],
            confidence=float(raw.confidence),
            pass_=judge_pass,
            judge_status="ok",
            parse_error=None,
            contract=contract_parse.as_meta(),
        )

    def build_chapter_rewrite_prompt(
        self,
        *,
        task_title: str,
        task_description: str,
        chapter_title: str,
        chapter_role: str,
        current_content_markdown: str,
        critical_issues: List[str],
        rewrite_suggestions: List[str],
        policy_violations: List[Dict[str, Any]],
    ) -> str:
        return build_chapter_rewrite_prompt(
            task_title=task_title,
            task_description=task_description,
            chapter_title=chapter_title,
            chapter_role=chapter_role,
            current_content_markdown=current_content_markdown,
            critical_issues=critical_issues,
            rewrite_suggestions=rewrite_suggestions,
            policy_violations=policy_violations,
        )

    def judge_global(
        self,
        *,
        task_title: str,
        task_description: str,
        report_markdown: str,
        chapter_judge_results: List[Dict[str, Any]],
        citation_totals: Dict[str, Any],
        rhetoric_totals: Dict[str, Any],
        figure_usage: Dict[str, Any],
        timeout_seconds: Optional[int] = None,
    ) -> GlobalJudgeResult:
        prompt = build_global_judge_prompt(
            task_title=task_title,
            task_description=task_description,
            report_markdown=report_markdown,
            chapter_judge_results=chapter_judge_results,
            citation_totals=citation_totals,
            rhetoric_totals=rhetoric_totals,
            figure_usage=figure_usage,
        )

        try:
            started = time.perf_counter()
            _report_debug(
                "ReportJudge global start "
                f"timeout={timeout_seconds} prompt_chars={len(prompt)}"
            )
            raw_text = self._chat(
                prompt=prompt,
                temperature=0.1,
                timeout_seconds=timeout_seconds,
            )
            _report_debug(
                "ReportJudge global done "
                f"elapsed={time.perf_counter() - started:.2f}s "
                f"raw_chars={len(str(raw_text or ''))}"
            )
        except Exception as e:
            _report_debug(f"ReportJudge global error error={e}")
            logger.warning("Global judge LLM call failed: %s", e)
            zero = JudgeDimensionScores(
                faithfulness=0.0,
                citation_integrity=0.0,
                readability=0.0,
                structure_completeness=0.0,
            )
            return GlobalJudgeResult(
                dimension_scores=zero,
                overall_score=0.0,
                document_issues=[],
                document_level_issues=["Global judge request failed."],
                priority_fix_order=["Retry global judge after report stabilization."],
                confidence=0.0,
                pass_=False,
                judge_status="llm_error",
                parse_error=str(e),
                contract={
                    "schema": "report_judge.global.v1",
                    "status": "llm_error",
                    "parse_error": str(e),
                },
            )

        contract_parse = parse_json_contract(
            raw_text=raw_text,
            schema_name="report_judge.global.v1",
            model_cls=_GlobalJudgeRaw,
        )
        if not contract_parse.ok:
            zero = JudgeDimensionScores(
                faithfulness=0.0,
                citation_integrity=0.0,
                readability=0.0,
                structure_completeness=0.0,
            )
            if contract_parse.status == "schema_failed":
                logger.warning("Global judge schema validation failed: %s", contract_parse.parse_error)
            return GlobalJudgeResult(
                dimension_scores=zero,
                overall_score=0.0,
                document_issues=[],
                document_level_issues=[
                    "Global judge output does not match contract."
                    if contract_parse.status == "schema_failed"
                    else "Global judge output is not valid JSON."
                ],
                priority_fix_order=[
                    "Inspect judge prompt and output contract."
                    if contract_parse.status == "schema_failed"
                    else "Regenerate global summary and rerun judge."
                ],
                confidence=0.0,
                pass_=False,
                judge_status=(
                    "schema_failed" if contract_parse.status == "schema_failed" else "parse_failed"
                ),
                parse_error=str(contract_parse.parse_error or contract_parse.status),
                contract=contract_parse.as_meta(),
            )
        raw = contract_parse.model

        judge_pass = self._compute_pass(raw.dimension_scores, raw.overall_score)
        return GlobalJudgeResult(
            dimension_scores=raw.dimension_scores,
            overall_score=float(raw.overall_score),
            document_issues=[
                dict(x) for x in (raw.document_issues or []) if isinstance(x, dict)
            ],
            document_level_issues=[
                str(x).strip() for x in (raw.document_level_issues or []) if str(x).strip()
            ],
            priority_fix_order=[
                str(x).strip() for x in (raw.priority_fix_order or []) if str(x).strip()
            ],
            confidence=float(raw.confidence),
            pass_=judge_pass,
            judge_status="ok",
            parse_error=None,
            contract=contract_parse.as_meta(),
        )

    def build_global_report_repair_patches(
        self,
        *,
        task_title: str,
        task_description: str,
        report_markdown: str,
        global_judge: Dict[str, Any],
        judge_issues: List[Dict[str, Any]],
        previous_failures: List[Dict[str, Any]],
        timeout_seconds: Optional[int] = None,
    ) -> Dict[str, Any]:
        prompt = build_global_report_repair_prompt(
            task_title=task_title,
            task_description=task_description,
            report_markdown=report_markdown,
            global_judge=global_judge,
            judge_issues=judge_issues,
            previous_failures=previous_failures,
        )
        try:
            started = time.perf_counter()
            _report_debug(
                "ReportJudge repair start "
                f"timeout={timeout_seconds} prompt_chars={len(prompt)} "
                f"issues={len(judge_issues or [])}"
            )
            raw_text = self._chat(
                prompt=prompt,
                temperature=0.1,
                timeout_seconds=timeout_seconds,
            )
            _report_debug(
                "ReportJudge repair done "
                f"elapsed={time.perf_counter() - started:.2f}s "
                f"raw_chars={len(str(raw_text or ''))}"
            )
        except Exception as e:
            _report_debug(f"ReportJudge repair error error={e}")
            logger.warning("Global report repair LLM call failed: %s", e)
            return {
                "patches": [],
                "notes": [],
                "status": "llm_error",
                "parse_error": str(e),
                "contract": {
                    "schema": "report_repair.global.v1",
                    "status": "llm_error",
                    "parse_error": str(e),
                },
            }

        contract_parse = parse_json_contract(
            raw_text=raw_text,
            schema_name="report_repair.global.v1",
            model_cls=ReportRepairContract,
        )
        if not contract_parse.ok or contract_parse.model is None:
            return {
                "patches": [],
                "notes": [],
                "status": contract_parse.status,
                "parse_error": str(contract_parse.parse_error or contract_parse.status),
                "contract": contract_parse.as_meta(),
            }
        return {
            "patches": [patch.model_dump() for patch in contract_parse.model.patches],
            "notes": list(contract_parse.model.notes or []),
            "status": "ok",
            "parse_error": None,
            "contract": contract_parse.as_meta(),
        }
