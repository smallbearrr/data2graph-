from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from app.services.interpreter.execution.task_executor_types import TaskExecutionResult, TaskType
from .report_artifact_service import ReportArtifactService
from .report_flow_service import ReportFlowService
from .report_render_service import ReportRenderService

logger = logging.getLogger(__name__)


class TaskExecutorReportArtifactsMixin:
    """Thin compatibility layer delegating report behavior to focused services."""

    def _report_flow_service(self) -> ReportFlowService:
        service = getattr(self, "_report_flow_runtime_service", None)
        if service is None:
            service = ReportFlowService(self)
            self._report_flow_runtime_service = service
        return service

    def _report_render_service(self) -> ReportRenderService:
        service = getattr(self, "_report_render_runtime_service", None)
        if service is None:
            service = ReportRenderService(self)
            self._report_render_runtime_service = service
        return service

    def _report_artifact_service(self) -> ReportArtifactService:
        service = getattr(self, "_report_artifact_runtime_service", None)
        if service is None:
            service = ReportArtifactService(
                self,
                flow_service=self._report_flow_service(),
                render_service=self._report_render_service(),
            )
            self._report_artifact_runtime_service = service
        return service

    @staticmethod
    def _report_output_dir(output_dir: Path) -> Path:
        return ReportFlowService.report_output_dir(output_dir)

    def _report_llm_timeout_seconds(
        self,
        env_name: str,
        *,
        default_seconds: Optional[int] = None,
    ) -> Optional[int]:
        return self._report_flow_service().report_llm_timeout_seconds(
            env_name,
            default_seconds=default_seconds,
        )

    def _report_outline_timeout_seconds(self) -> Optional[int]:
        return self._report_flow_service().report_outline_timeout_seconds()

    def _report_chapter_draft_timeout_seconds(self) -> Optional[int]:
        return self._report_flow_service().report_chapter_draft_timeout_seconds()

    def _report_chapter_judge_timeout_seconds(self) -> Optional[int]:
        return self._report_flow_service().report_chapter_judge_timeout_seconds()

    def _report_chapter_rewrite_timeout_seconds(self) -> Optional[int]:
        return self._report_flow_service().report_chapter_rewrite_timeout_seconds()

    def _report_global_judge_timeout_seconds(self) -> Optional[int]:
        return self._report_flow_service().report_global_judge_timeout_seconds()

    def _run_report_deep_research(
        self,
        *,
        task_title: str,
        task_description: str,
    ) -> Dict[str, Any]:
        return self._report_flow_service().run_report_deep_research(
            task_title=task_title,
            task_description=task_description,
        )

    def _run_report_flow(
        self,
        *,
        task_title: str,
        task_description: str,
        style_profile: Optional[Dict[str, Any]] = None,
        continue_options: Optional[Dict[str, Any]] = None,
        report_binding: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        return self._report_flow_service().run_report_flow(
            task_title=task_title,
            task_description=task_description,
            style_profile=style_profile,
            continue_options=continue_options,
            report_binding=report_binding,
        )

    @staticmethod
    def _normalize_report_binding_payload(report_binding: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        return ReportFlowService.normalize_report_binding_payload(report_binding)

    @staticmethod
    def _strip_public_reference_section(report_markdown: str) -> str:
        return ReportRenderService.strip_public_reference_section(report_markdown)

    @staticmethod
    def _select_public_paper_source(note: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        return ReportRenderService.select_public_paper_source(note)

    def _note_method_entities(self, note: Dict[str, Any]) -> List[str]:
        return self._report_render_service().note_method_entities(note)

    def _note_is_method_paper(self, note: Dict[str, Any]) -> bool:
        return self._report_render_service().note_is_method_paper(note)

    def _note_report_paper_eligible(self, note: Dict[str, Any]) -> bool:
        return self._report_render_service().note_report_paper_eligible(note)

    @staticmethod
    def _format_public_bibliography_entry(source: Dict[str, Any]) -> str:
        return ReportRenderService.format_public_bibliography_entry(source)

    @staticmethod
    def _canonical_paper_reference_url(url: str) -> str:
        return ReportRenderService.canonical_paper_reference_url(url)

    @classmethod
    def _paper_reference_aliases(cls, source: Dict[str, Any]) -> Set[str]:
        return ReportRenderService.paper_reference_aliases(source)

    def _normalize_raw_paper_card_citations(
        self,
        *,
        text: str,
        notes_map: Dict[str, Dict[str, Any]],
    ) -> str:
        return self._report_render_service().normalize_raw_paper_card_citations(
            text=text,
            notes_map=notes_map,
        )

    def _infer_render_method_paper_ids(
        self,
        *,
        chapter: Dict[str, Any],
        notes_map: Dict[str, Dict[str, Any]],
    ) -> List[str]:
        return self._report_render_service().infer_render_method_paper_ids(
            chapter=chapter,
            notes_map=notes_map,
        )

    def _normalize_chapter_output_for_render(
        self,
        *,
        chapter: Dict[str, Any],
        notes_map: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        return self._report_render_service().normalize_chapter_output_for_render(
            chapter=chapter,
            notes_map=notes_map,
        )

    def _render_chapter_report_section(self, *, chapter: Dict[str, Any]) -> str:
        return self._report_render_service().render_chapter_report_section(chapter=chapter)

    def _rewrite_internal_report_from_chapter_outputs(
        self,
        *,
        report_markdown: str,
        chapter_outputs: List[Dict[str, Any]],
        notes_map: Dict[str, Dict[str, Any]],
    ) -> str:
        return self._report_render_service().rewrite_internal_report_from_chapter_outputs(
            report_markdown=report_markdown,
            chapter_outputs=chapter_outputs,
            notes_map=notes_map,
        )

    def _build_public_report_view(
        self,
        *,
        report_markdown: str,
        chapter_outputs: List[Dict[str, Any]],
        notes_map: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        return self._report_render_service().build_public_report_view(
            report_markdown=report_markdown,
            chapter_outputs=chapter_outputs,
            notes_map=notes_map,
        )

    def _write_report_runtime_contract(
        self,
        *,
        output_dir: Path,
        chapter_outputs: List[Dict[str, Any]],
        report_judge_summary: Dict[str, Any],
        pipeline_meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        return self._report_artifact_service().write_report_runtime_contract(
            output_dir=output_dir,
            chapter_outputs=chapter_outputs,
            report_judge_summary=report_judge_summary,
            pipeline_meta=pipeline_meta,
        )

    def _write_report_artifacts(self, **kwargs: Any) -> Dict[str, Any]:
        return self._report_artifact_service().write_report_artifacts(**kwargs)

    def _parse_report_continue_options(
        self,
        execution_profile: Dict[str, Any],
    ) -> Dict[str, Any]:
        return self._report_flow_service().parse_report_continue_options(execution_profile)

    @staticmethod
    def _resolve_output_artifact_path(output_dir: Path, raw_path: Any) -> Path:
        return ReportFlowService.resolve_output_artifact_path(output_dir, raw_path)

    @staticmethod
    def _read_json_file(path: Path) -> Optional[Any]:
        return ReportFlowService.read_json_file(path)

    def _load_existing_report_chapter_outputs(
        self,
        *,
        output_dir: Path,
        style_profile: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        return self._report_artifact_service().load_existing_report_chapter_outputs(
            output_dir=output_dir,
            style_profile=style_profile,
        )

    def _finalize_report_pipeline_outputs(self, **kwargs: Any) -> Dict[str, Any]:
        return self._report_artifact_service().finalize_report_pipeline_outputs(**kwargs)

    def _run_report_continue_pipeline(
        self,
        *,
        task_title: str,
        task_description: str,
        style_profile: Dict[str, Any],
        continue_options: Dict[str, Any],
        report_binding: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        return self._report_flow_service().run_report_continue_pipeline(
            task_title=task_title,
            task_description=task_description,
            style_profile=style_profile,
            continue_options=continue_options,
            report_binding=report_binding,
        )

    def _run_evidence_report_pipeline(
        self,
        *,
        task_title: str,
        task_description: str,
        report_binding: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        return self._report_flow_service().run_evidence_report_pipeline(
            task_title=task_title,
            task_description=task_description,
            report_binding=report_binding,
        )

    def _execute_report_task(
        self,
        task_title: str,
        task_description: str,
        subtask_results: str = "",
        gathered_info: str = "",
        execution_profile: Optional[Dict[str, Any]] = None,
    ) -> TaskExecutionResult:
        """Generate final report section from evidence bundle."""
        style_profile = self._get_report_style_profile()
        profile = execution_profile if isinstance(execution_profile, dict) else {}
        _, report_skill_injection, report_skill_trace = self._select_skill_injection(
            task_title=task_title,
            task_description=task_description,
            task_type=TaskType.REPORT,
            is_visualization=False,
        )
        continue_options = self._parse_report_continue_options(profile)
        report_binding = self._normalize_report_binding_payload(
            profile.get("report_binding") if isinstance(profile.get("report_binding"), dict) else {}
        )
        try:
            flow_payload = self._run_report_flow(
                task_title=task_title,
                task_description=task_description,
                style_profile=style_profile,
                continue_options=continue_options,
                report_binding=report_binding,
            )
            structured = (
                dict(flow_payload.get("result") or {})
                if isinstance(flow_payload, dict)
                else {}
            )
            if structured.get("markdown"):
                backend_trace = {
                    "report_flow": (
                        flow_payload.get("flow_state")
                        if isinstance(flow_payload, dict)
                        else {}
                    )
                }
                return TaskExecutionResult(
                    task_type=TaskType.REPORT,
                    success=True,
                    text_response=str(structured["markdown"]),
                    gathered_info=gathered_info if gathered_info else None,
                    skill_selection=report_skill_trace,
                    backend_trace=backend_trace,
                    execution_mode="foreground",
                )
        except Exception as e:
            logger.warning(
                "ReportFlow failed, fallback to single-pass report prompt: %s",
                e,
            )

        metadata_desc = (
            self._trim_text(self.readme_path_hints, max_chars=8000)
            if self.readme_path_hints
            else "(No README path hints available)"
        )
        language = str(style_profile.get("language", "en")).strip().lower()
        citation_policy = str(style_profile.get("citation_policy", "mixed")).strip().lower()
        claim_rigor = str(style_profile.get("claim_rigor", "moderate_conservative")).strip().lower()
        chapter_target = str(style_profile.get("chapter_target_paragraphs", "2-4")).strip()
        language_rule = {
            "en": "Write in English only.",
            "zh": "Write in Chinese with formal academic tone.",
            "bilingual": "Write in bilingual format (Chinese first, then English translation).",
        }.get(language, "Write in English only.")
        citation_rule = {
            "strict": "Every numeric statement must include sentence-level [Card <note_id>] citation.",
            "paragraph": "Numeric statements may use paragraph-level citations, but core metrics should still prefer sentence-level citation.",
            "mixed": "Core numeric statements require sentence-level [Card <note_id>] citations; narrative numeric statements may use paragraph-level citation.",
        }.get(
            citation_policy,
            "Core numeric statements require sentence-level [Card <note_id>] citations; narrative numeric statements may use paragraph-level citation.",
        )
        rigor_rule = {
            "strict_conservative": "Avoid causal wording; avoid significance wording without p-values or confidence intervals in evidence.",
            "moderate_conservative": "Prefer conservative wording (suggests/indicates), avoid unsupported significance and causal claims.",
            "open": "Use standard scientific writing while remaining evidence-grounded.",
        }.get(
            claim_rigor,
            "Prefer conservative wording (suggests/indicates), avoid unsupported significance and causal claims.",
        )
        evidence_bundle = subtask_results.strip() or "(No evidence bundle provided)"
        report_prompt = f"""You are a scientific report writer for experimental results.

## Task
- Title: {task_title}
- Description: {task_description}

## Path Hints (README Extracted)
{metadata_desc}

## Evidence Bundle (Primary Ground Truth)
{evidence_bundle}

## Additional Gathered Information
{gathered_info if gathered_info else "(No additional information gathered)"}

## Requirements
1. Write a publication-style "Experimental Results" section in Markdown.
2. Ground every quantitative claim in the evidence bundle. If evidence is missing, state it explicitly.
3. Use evidence card references when possible (for example: [Card abc123]).
4. Use only figure file names/paths and artifact names that appear in the evidence bundle.
5. Do not invent metrics, tables, or citations.
6. Do not invent acronym/abbreviation expansions. Expand only when explicitly defined in evidence.
7. If an abbreviation has no explicit definition in evidence, keep it unchanged (for example, "CNDM") and note the definition is unavailable.
8. Keep structure clear with subsection headings.
9. {language_rule}
10. Citation policy: {citation_rule}
11. Academic rigor: {rigor_rule}
12. Length target: approximately {chapter_target} paragraphs per major subsection.
13. Figure rendering behavior: any explicit figure path in markdown (for example, `results/xxx.png`) may be automatically rendered in the corresponding section. Include explicit paths only when you want that figure rendered there, otherwise describe it generically without file paths.
14. Do not write contradictions such as "this section/chapter does not include figures" when explicit figure paths are present.

Return only the section content in Markdown.
"""
        if report_skill_injection:
            report_prompt = f"{report_skill_injection}\n\n{report_prompt}"
        response = self.llm_service.chat(prompt=report_prompt)
        return TaskExecutionResult(
            task_type=TaskType.REPORT,
            success=True,
            text_response=response,
            gathered_info=gathered_info if gathered_info else None,
            skill_selection=report_skill_trace,
            execution_mode="foreground",
        )
