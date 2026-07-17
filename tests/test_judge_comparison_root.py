from __future__ import annotations

import tempfile
import unittest
from pathlib import Path


class JudgeComparisonRootTests(unittest.TestCase):
    def _write_method_result(self, root: Path, dataset: str, method: str) -> Path:
        method_root = root / dataset / method
        method_root.mkdir(parents=True)
        (method_root / "report.md").write_text(f"# {dataset} {method}\n", encoding="utf-8")
        if method == "ours":
            figure_dir = method_root / "results"
            figure_dir.mkdir()
            (figure_dir / "ours_summary.png").write_bytes(b"not-a-real-png")
            (method_root / "report_latex").mkdir()
            (method_root / "report_latex" / "duplicate.png").write_bytes(b"not-a-real-png")
        else:
            (method_root / f"{method}_summary.png").write_bytes(b"not-a-real-png")
        return method_root

    def test_comparison_root_uses_dataset_method_layout(self):
        import judge

        with tempfile.TemporaryDirectory() as tmp:
            comparison_root = Path(tmp) / "results"
            for dataset in ("02_rbp", "geo_bulkrna_a"):
                for method in ("ours", "opencode", "qwencoder", "codex"):
                    self._write_method_result(comparison_root, dataset, method)

            dataset_roots = judge.prepare_comparison_root_dataset_roots(
                comparison_root,
                requested_datasets=["02_rbp", "geo_bulkrna_a"],
            )

        self.assertEqual(list(dataset_roots), ["02_rbp", "geo_bulkrna_a"])
        self.assertEqual(
            set(dataset_roots["02_rbp"]),
            {"ours", "opencode", "qwencoder", "codex"},
        )
        self.assertTrue(dataset_roots["02_rbp"]["opencode"].as_posix().endswith("02_rbp/opencode"))

    def test_comparison_figure_paths_prefer_ours_results_directory(self):
        import judge

        with tempfile.TemporaryDirectory() as tmp:
            comparison_root = Path(tmp) / "results"
            ours_root = self._write_method_result(comparison_root, "02_rbp", "ours")

            figures = judge.find_figure_paths("ours", ours_root)

        self.assertEqual([path.name for path in figures], ["ours_summary.png"])

    def test_resolve_main_models_honors_cli_overrides(self):
        import judge

        class Args:
            api_key = "cli-text-key"
            api_url = "https://example.test/v1"
            text_model = "qwen3-max"
            vision_key = ""
            vision_url = ""
            vision_model = "qwen-vl-plus"

        config = judge.resolve_judge_model_config(Args())

        self.assertEqual(config["qwen_api_key"], "cli-text-key")
        self.assertEqual(config["qwen_api_url"], "https://example.test/v1")
        self.assertEqual(config["qwen_model"], "qwen3-max")
        self.assertEqual(config["vision_key"], "cli-text-key")
        self.assertEqual(config["vision_url"], "https://example.test/v1")
        self.assertEqual(config["vision_model"], "qwen-vl-plus")

    def test_report_payload_keeps_full_report_text_for_comparison_judging(self):
        import judge

        with tempfile.TemporaryDirectory() as tmp:
            method_root = Path(tmp) / "results" / "02_rbp" / "ours"
            method_root.mkdir(parents=True)
            long_report = "# Full report\n\n" + ("Quantitative result 123 supports the conclusion.\n" * 500)
            (method_root / "report.md").write_text(long_report, encoding="utf-8")

            payload = judge.report_payload_for_method("ours", "02_rbp", method_root)

        self.assertEqual(payload["report_text"], judge.clean_text(long_report))
        self.assertNotIn("[TRUNCATED FOR JUDGING]", payload["report_text"])


if __name__ == "__main__":
    unittest.main()
