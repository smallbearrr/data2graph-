from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_reactome_report_ablation import (
    REPORT_NODE_ID,
    VariantConfig,
    build_cap_variants,
    build_dense_evidence_caps,
    build_extended_variants,
    build_group_judge_prompt,
    evidence_rank_key,
    annotate_extended_metrics,
    extract_metrics,
    latest_report_markdown_path,
    load_dotenv_values,
    is_paper_or_deep_research_note,
    is_report_eligible_note,
    read_report_markdown_for_judge,
    score_group_existing_reports,
)
from app.services.interpreter.report.report_rounds import parse_report_round_limit


class ReactomeReportAblationTests(unittest.TestCase):
    def test_build_cap_variants_uses_baseline_distribution(self) -> None:
        variants = build_cap_variants(82)

        self.assertEqual(variants["evidence_100"], 82)
        self.assertEqual(variants["evidence_50"], 41)
        self.assertEqual(variants["evidence_25"], 21)
        self.assertEqual(variants["evidence_0"], 0)

    def test_build_dense_evidence_caps_uses_planned_reactome_counts(self) -> None:
        caps = build_dense_evidence_caps(82)

        self.assertEqual(
            caps,
            {
                "evidence_100": 82,
                "evidence_75": 62,
                "evidence_60": 49,
                "evidence_50": 41,
                "evidence_375": 31,
                "evidence_25": 21,
                "evidence_125": 11,
                "evidence_0": 0,
            },
        )

    def test_build_extended_repair_variants_use_round_env_overrides(self) -> None:
        variants = {v.name: v for v in build_extended_variants(["repair_dense"], 82)}

        self.assertEqual(variants["repair_0"].env_overrides["REPORT_JUDGE_MAX_REWRITE_ROUNDS"], "0")
        self.assertEqual(variants["repair_0"].env_overrides["REPORT_JUDGE_MAX_REPAIR_ROUNDS"], "0")
        self.assertEqual(variants["repair_5"].env_overrides["REPORT_JUDGE_MAX_REWRITE_ROUNDS"], "5")
        self.assertEqual(variants["repair_5"].env_overrides["REPORT_JUDGE_MAX_REPAIR_ROUNDS"], "5")
        self.assertEqual(variants["repair_4"].reuse_from_variant, "evidence_100")

    def test_report_round_limit_allows_zero_for_repair_ablation(self) -> None:
        self.assertEqual(parse_report_round_limit("0", default=4, maximum=5), 0)
        self.assertEqual(parse_report_round_limit("5", default=4, maximum=5), 5)
        self.assertEqual(parse_report_round_limit(None, default=4, maximum=5), 4)

    def test_report_agent_round_context_allows_zero_rewrite_rounds(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        source = (repo_root / "app/services/crewai_flow/report_agents.py").read_text(
            encoding="utf-8"
        )

        self.assertIn("parse_report_round_limit", source)
        self.assertNotIn(
            '_parse_positive_int_env("REPORT_JUDGE_MAX_REWRITE_ROUNDS")',
            source,
        )

    def test_env_config_points_to_qwen35plus(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        values = load_dotenv_values(repo_root / ".env")

        self.assertEqual(values.get("QWEN_MODEL"), "qwen3.5-plus")
        self.assertEqual(values.get("OPENCODE_MODEL"), "qwen/qwen3.5-plus")

    def test_report_eligibility_excludes_report_and_bad_quality_notes(self) -> None:
        base = {
            "task_type": "analysis",
            "status": "completed",
            "quality_score": 25,
            "tags": ["card:finding"],
            "metadata": {},
        }

        self.assertTrue(is_report_eligible_note(base))
        self.assertFalse(is_report_eligible_note({**base, "task_type": "report"}))
        self.assertFalse(is_report_eligible_note({**base, "status": "failed"}))
        self.assertFalse(is_report_eligible_note({**base, "quality_score": 24}))
        self.assertFalse(
            is_report_eligible_note(
                {**base, "metadata": {"report_eligible": False}}
            )
        )

    def test_report_task_seed_can_still_be_eligible(self) -> None:
        note = {
            "task_type": "report",
            "status": "completed",
            "quality_score": 90,
            "tags": ["seed:actual_data"],
            "metadata": {},
        }

        self.assertTrue(is_report_eligible_note(note))

    def test_paper_detection_finds_deep_research_tags_and_source_fields(self) -> None:
        self.assertTrue(
            is_paper_or_deep_research_note(
                {
                    "tags": ["agent:deep_research"],
                    "sources": [],
                    "metadata": {},
                }
            )
        )
        self.assertTrue(
            is_paper_or_deep_research_note(
                {
                    "tags": [],
                    "sources": [{"kind": "paper", "doi": "10.1000/example"}],
                    "metadata": {},
                }
            )
        )
        self.assertTrue(
            is_paper_or_deep_research_note(
                {
                    "tags": [],
                    "sources": [],
                    "metadata": {"source": "deep_research"},
                }
            )
        )
        self.assertFalse(
            is_paper_or_deep_research_note(
                {
                    "tags": ["card:metric"],
                    "sources": [{"kind": "local", "path": "results/table.csv"}],
                    "metadata": {},
                }
            )
        )

    def test_evidence_rank_prefers_priority_figure_quality_then_order(self) -> None:
        metric = {
            "note_id": "a",
            "tags": ["card:metric"],
            "quality_score": 80,
            "artifacts": [],
        }
        finding_figure = {
            "note_id": "b",
            "tags": ["card:finding"],
            "quality_score": 95,
            "artifacts": ["results/plot.png"],
        }
        metric_lower_quality = {
            "note_id": "c",
            "tags": ["card:metric"],
            "quality_score": 70,
            "artifacts": [],
        }

        ranked = sorted(
            [
                ("b", finding_figure, 1),
                ("c", metric_lower_quality, 2),
                ("a", metric, 3),
            ],
            key=lambda row: evidence_rank_key(row[0], row[1], row[2]),
        )

        self.assertEqual([row[0] for row in ranked], ["a", "c", "b"])

    def test_evidence_zero_metrics_ignore_stale_report_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            report_dir = output_dir / "report"
            node_dir = output_dir / f"node_{REPORT_NODE_ID}"
            report_dir.mkdir()
            node_dir.mkdir()

            meta_path = report_dir / "report_pipeline_meta.json"
            judge_path = report_dir / "report_judge_summary.json"
            node_path = node_dir / "node_output.json"

            meta_path.write_text(
                json.dumps(
                    {
                        "report_flow": {
                            "flow_phase": "completed",
                            "outline_payload": {"total_evidence": 82},
                            "chapter_outputs": [{"evidence_count": 16}],
                        },
                        "research": {
                            "enabled": True,
                            "skipped": False,
                            "research_note_ids": ["old-note"],
                        },
                    }
                ),
                encoding="utf-8",
            )
            (node_dir / "node_output.json").write_text(
                json.dumps({"status": "completed"}), encoding="utf-8"
            )

            metrics = extract_metrics(
                VariantConfig(
                    name="evidence_0",
                    paper_research_enabled=False,
                    evidence_cap=0,
                    boundary_variant=True,
                    remove_report_eligible=True,
                    remove_paper_or_deep_research=True,
                ),
                output_dir,
                subprocess.CompletedProcess([], 0),
                dotenv_values={"QWEN_MODEL": "qwen3.5-plus"},
            )

        self.assertEqual(metrics["flow_phase"], "no_evidence")
        self.assertEqual(metrics["outline_total_evidence"], 0)
        self.assertEqual(metrics["chapter_count"], 0)
        self.assertEqual(metrics["chapter_evidence_counts"], [])
        self.assertFalse(metrics["research_enabled_meta"])
        self.assertTrue(metrics["research_skipped_meta"])
        self.assertEqual(metrics["research_note_count"], 0)

    def test_stale_report_artifacts_are_not_used_for_new_variant_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            report_dir = output_dir / "report"
            node_dir = output_dir / f"node_{REPORT_NODE_ID}"
            report_dir.mkdir()
            node_dir.mkdir(parents=True)
            old_report = output_dir / "report.md"
            new_report = output_dir / "analysis_report_plan1_20260713_091747.md"
            meta_path = report_dir / "report_pipeline_meta.json"
            judge_path = report_dir / "report_judge_summary.json"
            node_path = node_dir / "node_output.json"

            meta_path.write_text(
                json.dumps(
                    {
                        "report_flow": {
                            "flow_phase": "completed",
                            "outline_payload": {"total_evidence": 82},
                            "chapter_outputs": [{"evidence_count": 16}],
                        },
                    }
                ),
                encoding="utf-8",
            )
            judge_path.write_text(
                json.dumps(
                    {
                        "enabled": True,
                        "global": {
                            "overall_score": 99,
                            "pass": True,
                            "dimension_scores": {
                                "faithfulness": 99,
                                "citation_integrity": 99,
                                "readability": 99,
                                "structure_completeness": 99,
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            old_report.write_text("old", encoding="utf-8")
            new_report.write_text("new", encoding="utf-8")
            node_path.write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "duration": {"seconds": 12.5},
                    }
                ),
                encoding="utf-8",
            )
            os.utime(meta_path, (1000, 1000))
            os.utime(judge_path, (1000, 1000))
            os.utime(old_report, (1000, 1000))
            os.utime(new_report, (2000, 2000))
            os.utime(node_path, (3000, 3000))

            metrics = extract_metrics(
                VariantConfig(
                    name="evidence_60",
                    paper_research_enabled=True,
                    evidence_cap=49,
                ),
                output_dir,
                subprocess.CompletedProcess([], 0),
                dotenv_values={"QWEN_MODEL": "qwen3.5-plus"},
            )

        self.assertTrue(metrics["report_meta_stale"])
        self.assertEqual(metrics["flow_phase"], "completed")
        self.assertEqual(metrics["outline_total_evidence"], 49)
        self.assertEqual(metrics["chapter_count"], 0)
        self.assertEqual(metrics["report_path"], new_report.name)
        self.assertEqual(metrics["pipeline_seconds"], 12.5)
        self.assertIsNone(metrics["judge_global_overall_score"])

    def test_annotate_extended_metrics_sets_ablation_evidence_count(self) -> None:
        row = annotate_extended_metrics(
            {"outline_total_evidence": 82},
            VariantConfig(
                name="evidence_60",
                paper_research_enabled=True,
                evidence_cap=49,
                experiment_group="evidence_dense",
            ),
        )

        self.assertEqual(row["outline_total_evidence"], 49)
        self.assertEqual(row["ablation_evidence_count"], 49)

    def test_latest_report_markdown_prefers_timestamped_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            old_report = output_dir / "report.md"
            new_report = output_dir / "analysis_report_plan1_20260713_091747.md"
            old_report.write_text("old", encoding="utf-8")
            new_report.write_text("new", encoding="utf-8")

            selected = latest_report_markdown_path(output_dir)

        self.assertEqual(selected, new_report)

    def test_group_judge_reads_public_report_md_not_timestamped_wrapper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            public_report = output_dir / "report.md"
            timestamped_wrapper = output_dir / "analysis_report_plan1_20260713_091747.md"
            public_report.write_text("PUBLIC REPORT", encoding="utf-8")
            timestamped_wrapper.write_text("NODE WRAPPER", encoding="utf-8")
            os.utime(public_report, (1000, 1000))
            os.utime(timestamped_wrapper, (2000, 2000))

            text, report_path = read_report_markdown_for_judge(output_dir)

        self.assertEqual(text, "PUBLIC REPORT")
        self.assertEqual(report_path, "report.md")

    def test_group_judge_scores_no_evidence_when_public_report_exists(self) -> None:
        class FakeGateway:
            def chat(self, **_kwargs):
                return json.dumps(
                    {
                        "schema": "report_ablation.group_judge.v1",
                        "experiment_group": "evidence_dense",
                        "variant_scores": [
                            {
                                "variant": "evidence_0",
                                "dimension_scores": {
                                    "faithfulness": 10,
                                    "citation_integrity": 10,
                                    "readability": 20,
                                    "structure_completeness": 30,
                                },
                                "overall_score": 15,
                                "pass": False,
                                "key_issues": ["No evidence support"],
                                "relative_notes": "No-evidence report is scored.",
                                "confidence": 0.9,
                            }
                        ],
                    }
                )

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "evidence_0"
            output_dir.mkdir()
            (output_dir / "report.md").write_text("PUBLIC REPORT", encoding="utf-8")
            judge_dir = Path(tmp) / "judge"
            records = [
                {
                    "variant": "evidence_0",
                    "experiment_group": "evidence_dense",
                    "flow_phase": "no_evidence",
                    "output_dir": str(output_dir),
                    "ablation_evidence_count": 0,
                }
            ]

            with patch("run_reactome_report_ablation.make_qwen_gateway", return_value=FakeGateway()):
                updated = score_group_existing_reports(
                    records=records,
                    experiment_group="evidence_dense",
                    judge_dir=judge_dir,
                    dotenv_values={"QWEN_MODEL": "qwen3.5-plus"},
                    force=True,
                    max_chars_per_report=1000,
                )

        self.assertEqual(updated[0]["judge_evaluation_scope"], "group_horizontal")
        self.assertEqual(updated[0]["judge_global_overall_score"], 15)
        self.assertEqual(updated[0]["report_path"], "report.md")
        self.assertEqual(updated[0]["judge_report_path"], "report.md")

    def test_group_judge_prompt_scores_no_evidence_when_report_is_supplied(self) -> None:
        prompt = build_group_judge_prompt(
            experiment_group="evidence_dense",
            records=[
                {
                    "variant": "evidence_0",
                    "experiment_group": "evidence_dense",
                    "flow_phase": "no_evidence",
                    "ablation_evidence_count": 0,
                }
            ],
            reports={"evidence_0": "PUBLIC REPORT"},
            max_chars_per_report=1000,
        )

        self.assertIn('"variant": "evidence_0"', prompt)
        self.assertIn('"has_report": true', prompt)
        self.assertIn("### VARIANT: evidence_0", prompt)


if __name__ == "__main__":
    unittest.main()
