from __future__ import annotations

import os
import unittest
from pathlib import Path

from app.services.interpreter.execution.plan_execute import PlanExecutorInterpreter
from app.services.interpreter.execution.task_executor import TaskExecutor
from app.services.interpreter.report.report_artifact_service import ReportArtifactService
from app.services.interpreter.report.report_render_service import ReportRenderService
from app.services.interpreter.research.query_builder import build_query_context, generate_queries
from app.services.interpreter.research.research_ranking import ResearchPaperRanker


class _RenderOwner:
    @staticmethod
    def _uniq_str_list(values):
        out = []
        seen = set()
        for value in values or []:
            text = str(value or "").strip()
            if text and text not in seen:
                seen.add(text)
                out.append(text)
        return out

    @staticmethod
    def _infer_chapter_role(_title):
        return "results"

    @staticmethod
    def _extract_card_ids_from_text(text):
        import re

        return re.findall(r"\[Card\s+([^\]]+)\]", text or "")

    @staticmethod
    def _append_section_figure_gallery(content_markdown, figure_paths):
        return content_markdown

    @staticmethod
    def _append_section_table_previews(content_markdown, table_paths):
        return content_markdown


class _FailingLLM:
    def __init__(self):
        self.called = False

    def chat(self, *args, **kwargs):
        del args, kwargs
        self.called = True
        raise AssertionError("LLM compression should not be called")


class ReportResearchGuardrailTests(unittest.TestCase):
    def test_plan_executor_skip_llm_compression_truncates_without_llm_call(self):
        # P0-1: skipping LLM compression must never call the LLM, but it must
        # still enforce max_chars via hard truncation (no full-text passthrough).
        previous = os.environ.pop("PLAN_EXECUTOR_SKIP_LLM_COMPRESSION", None)
        try:
            executor = PlanExecutorInterpreter.__new__(PlanExecutorInterpreter)
            executor._text_summary_cache = {}
            executor._trim_llm_max_input_chars = 180000
            executor.llm_service = _FailingLLM()
            text = "important context " * 1000

            result = executor._trim_text(text, max_chars=20)
            self.assertLessEqual(len(result), 20)
            self.assertFalse(executor.llm_service.called)
        finally:
            if previous is not None:
                os.environ["PLAN_EXECUTOR_SKIP_LLM_COMPRESSION"] = previous

    def test_task_executor_skip_llm_compression_truncates_without_llm_call(self):
        previous = os.environ.pop("PLAN_EXECUTOR_SKIP_LLM_COMPRESSION", None)
        try:
            executor = TaskExecutor.__new__(TaskExecutor)
            executor._text_summary_cache = {}
            executor.llm_service = _FailingLLM()
            text = "report evidence " * 1000

            result = executor._trim_text(text, max_chars=20)
            self.assertLessEqual(len(result), 20)
            self.assertFalse(executor.llm_service.called)
        finally:
            if previous is not None:
                os.environ["PLAN_EXECUTOR_SKIP_LLM_COMPRESSION"] = previous

    def test_report_chapter_rewrite_default_is_four_rounds(self):
        targets = [
            Path("app/services/crewai_flow/report_agents.py"),
            Path("app/services/interpreter/report/task_executor_report_chapter.py"),
        ]
        for path in targets:
            source = path.read_text(encoding="utf-8")
            self.assertIn("parse_report_round_limit", source, path.as_posix())
            self.assertIn('os.getenv("REPORT_JUDGE_MAX_REWRITE_ROUNDS")', source, path.as_posix())
            self.assertIn("default=4", source, path.as_posix())
            self.assertIn("maximum=5", source, path.as_posix())

    def test_rbp_query_context_filters_report_instruction_words(self):
        task_description = (
            "Write a comprehensive Experimental Results section (1000-2000 words, in English) "
            "based only on completed upstream analyses and generated artifacts. Requirements: "
            "Report all required analyses from README.md. Reference generated figures/tables."
        )
        evidence_cards = [
            {
                "title": "RBP dataset profiling",
                "claim": "BLASTP comparison metrics and RNA-binding protein feature importance were computed.",
            }
        ]
        generated_files = [
            "result/blastp_comparison_metrics.csv",
            "result/terminal_ablation_metrics.csv",
            "result/threshold_scan_metrics.csv",
            "result/top10_feature_importance.tsv",
        ]

        context = build_query_context(
            task_title="Write Experimental Results Section",
            task_description=task_description,
            readme_summary="",
            evidence_cards=evidence_cards,
            generated_files=generated_files,
        )
        anchors = {item.casefold() for item in context["anchor_terms"]}
        self.assertTrue(context["research_ready"])
        self.assertFalse({"english", "requirements", "readme", "reference"} & anchors)
        self.assertTrue(
            any(
                marker in " ".join(context["anchor_terms"]).casefold()
                for marker in ("rbp", "rna-binding", "blastp", "protein")
            )
        )

        queries = generate_queries(
            task_title="Write Experimental Results Section",
            task_description=task_description,
            readme_summary="",
            evidence_cards=evidence_cards,
            generated_files=generated_files,
            domain_context=context["domain_context"],
            anchor_terms=context["anchor_terms"],
            method_entities=context["method_entities"],
            llm_service=None,
        )
        self.assertTrue(queries)
        self.assertNotIn("English Requirements README Reference", queries)
        self.assertTrue(any("rbp" in query.casefold() or "blastp" in query.casefold() for query in queries))

    def test_bio_ranker_rejects_out_of_domain_papers(self):
        ranker = ResearchPaperRanker()
        bad = {
            "title": "Identifying relevant Factors of Requirements Quality: an industrial Case Study",
            "summary": "Requirements quality defects in software engineering projects affect downstream activities.",
            "abstract": "This empirical software requirements study analyzes issue reports and interviews.",
            "url": "https://example.org/requirements",
            "provider": "arxiv",
        }
        good = {
            "title": "RNA-binding protein sequence analysis with BLASTP",
            "summary": "We analyze RNA-binding proteins using sequence alignment and feature importance.",
            "abstract": "The study evaluates RBP protein sequence features and BLASTP similarity.",
            "url": "https://example.org/rbp",
            "provider": "pubmed",
            "doi": "10.0000/rbp",
        }

        ranked = ranker.dedupe_rank_and_filter_papers(
            [bad, good],
            keyword_terms=["RNA-binding protein", "BLASTP", "feature importance"],
            anchor_terms=["RNA-binding protein", "BLASTP"],
            method_entities=[],
            domain_context="bioinformatics",
            max_papers=5,
        )

        self.assertEqual([paper["title"] for paper in ranked["accepted"]], [good["title"]])
        self.assertEqual([paper["title"] for paper in ranked["rejected"]], [bad["title"]])
        self.assertEqual(ranked["rejected"][0]["relevance_decision"]["reason"], "no_bio_domain_terms")

    def test_public_report_sanitize_removes_non_public_card_markers(self):
        service = ReportRenderService(_RenderOwner())
        notes = {
            "paper1": {
                "metadata": {"report_eligible": True, "relevance_decision": {"accepted": True}},
                "sources": [
                    {
                        "source_kind": "paper",
                        "title": "RNA-binding protein sequence analysis with BLASTP",
                        "authors": ["A. Example"],
                        "year": "2026",
                        "doi": "10.0000/rbp",
                    }
                ],
            },
            "local1": {
                "sources": [{"source_kind": "artifact", "path": "result/table.csv"}],
            },
            "oldpaper": {
                "metadata": {"report_eligible": True, "agent": "deep_research"},
                "sources": [
                    {
                        "source_kind": "paper",
                        "title": "Old unchecked paper",
                        "authors": ["B. Example"],
                        "year": "2024",
                        "doi": "10.0000/old",
                    }
                ],
            },
        }
        payload = service.sanitize_public_report_markdown(
            text=(
                "A supported statement [Card paper1]. "
                "A local result [Card local1]. "
                "An unchecked old paper [Card oldpaper]."
            ),
            notes_map=notes,
        )

        self.assertNotIn("[Card", payload["public_markdown"])
        self.assertIn("[1]", payload["public_markdown"])
        self.assertIn("## References", payload["public_markdown"])
        self.assertIn("RNA-binding protein sequence analysis", payload["public_markdown"])
        self.assertNotIn("Old unchecked paper", payload["public_markdown"])

        repaired = service.sanitize_public_report_markdown(
            text="Only the second paper remains [2].\n\n## References\n\n1. Irrelevant.\n2. Relevant.",
            notes_map=notes,
            citation_map={"paper1": 2},
            bibliography_entries=[
                {"index": 1, "paper_key": "unused", "note_ids": [], "formatted_text": "Irrelevant."},
                {
                    "index": 2,
                    "paper_key": "doi:10.0000/rbp",
                    "note_ids": ["paper1"],
                    "formatted_text": "Relevant.",
                    "source": notes["paper1"]["sources"][0],
                },
            ],
        )
        self.assertIn("remains [1]", repaired["public_markdown"])
        self.assertNotIn("Irrelevant", repaired["public_markdown"])

    def test_public_report_sanitize_handles_card_like_variants_and_json_envelopes(self):
        service = ReportRenderService(_RenderOwner())
        notes = {
            "paper1": {
                "metadata": {"report_eligible": True, "relevance_decision": {"accepted": True}},
                "sources": [
                    {
                        "source_kind": "paper",
                        "title": "Verified RBP paper",
                        "authors": ["A. Example"],
                        "year": "2026",
                        "doi": "10.0000/rbp",
                    }
                ],
            }
        }

        payload = service.sanitize_public_report_markdown(
            text=(
                "## Dataset Profile\n\n"
                "{\n"
                '  "content_markdown": "A supported profile result [Card-paper1]. '
                'An unresolved local marker [Card-3]."\n'
                "}\n"
            ),
            notes_map=notes,
        )

        public = payload["public_markdown"]
        self.assertIn("A supported profile result [1].", public)
        self.assertNotIn("content_markdown", public)
        self.assertNotIn("[Card", public)
        self.assertNotIn("[Card-3]", public)
        self.assertIn("Verified RBP paper", public)

    def test_report_repair_patch_applies_only_inside_allowed_section(self):
        report = (
            "# Report\n\n"
            "## A\n\n"
            "Shared sentence. Keep this section.\n\n"
            "## B\n\n"
            "Shared sentence. Fix only this section.\n"
        )
        allowed = "## B\n\nShared sentence. Fix only this section.\n"

        result = ReportArtifactService._apply_report_repair_patches(
            report_markdown=report,
            patches=[
                {
                    "issue_id": "b-only",
                    "find": "Shared sentence.",
                    "replace": "Repaired sentence.",
                }
            ],
            allowed_excerpts=[allowed],
        )

        self.assertTrue(result["changed"])
        self.assertEqual(len(result["applied"]), 1)
        self.assertIn("## A\n\nShared sentence. Keep this section.", result["report_markdown"])
        self.assertIn("## B\n\nRepaired sentence. Fix only this section.", result["report_markdown"])

    def test_report_summary_detects_card_marker_variants(self):
        self.assertTrue(ReportArtifactService._has_raw_card_marker("Residual [Card-3] marker."))
        self.assertTrue(ReportArtifactService._has_raw_card_marker("Residual [Card:paper1] marker."))
        self.assertTrue(ReportArtifactService._has_raw_card_marker("Residual [Card paper1] marker."))
        self.assertFalse(ReportArtifactService._has_raw_card_marker("Resolved citation [1]."))

    def test_report_repair_prompt_does_not_request_full_report_for_local_patch(self):
        source = Path("app/services/interpreter/prompts/report_judge_prompt.py").read_text(encoding="utf-8")
        self.assertIn("Report markdown section to patch", source)
        self.assertNotIn("Full report markdown to patch", source)

    def test_external_judge_does_not_penalize_verified_recent_references_by_year_only(self):
        source = Path("judge.py").read_text(encoding="utf-8")
        self.assertIn("Do not penalize references solely because they are dated 2026", source)


if __name__ == "__main__":
    unittest.main()
