"""P1-6: derived-figure registry behavior (detector + builder pairs)."""

import tempfile
import unittest
from pathlib import Path

from app.services.interpreter.execution.derived_figures import (
    DERIVED_FIGURE_BUILDERS,
    create_coverage_bias_summary_figure,
    looks_like_coverage_bias_payload,
)

_VALID_PAYLOAD = {
    "hit_coverage": [
        {"pathway_name": "Signal transduction", "hit_coverage": 0.42, "fdr": 1e-6},
        {"pathway_name": "Immune system", "hit_coverage": 0.31, "fdr": 3e-4},
    ],
    "disease_bias_metrics": {
        "disease_marked_ratio": 0.25,
        "cancer_related_ratio": 0.12,
        "total_top_pathways": 8,
    },
}


class CoverageBiasDetectorTests(unittest.TestCase):
    def test_accepts_valid_payload(self):
        self.assertTrue(looks_like_coverage_bias_payload(_VALID_PAYLOAD))

    def test_rejects_missing_or_wrong_shape(self):
        for payload in (
            {},
            {"hit_coverage": []},
            {"disease_bias_metrics": {}},
            {"hit_coverage": {}, "disease_bias_metrics": {}},
            {"hit_coverage": [], "disease_bias_metrics": []},
            "not a dict",
        ):
            self.assertFalse(looks_like_coverage_bias_payload(payload), payload)


class CoverageBiasBuilderTests(unittest.TestCase):
    def test_builds_figure_for_valid_payload(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            target = Path(tmp) / "nested" / "summary.png"
            created = create_coverage_bias_summary_figure(payload=_VALID_PAYLOAD, output_path=target)
            self.assertTrue(created)
            self.assertTrue(target.exists())
            self.assertGreater(target.stat().st_size, 0)

    def test_returns_false_when_no_valid_rows(self):
        payload = {
            "hit_coverage": [{"pathway_name": "", "hit_coverage": "x", "fdr": None}],
            "disease_bias_metrics": {},
        }
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            target = Path(tmp) / "summary.png"
            self.assertFalse(create_coverage_bias_summary_figure(payload=payload, output_path=target))
            self.assertFalse(target.exists())

    def test_returns_false_for_unrelated_payload(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            target = Path(tmp) / "summary.png"
            self.assertFalse(
                create_coverage_bias_summary_figure(payload={"rows": []}, output_path=target)
            )


class RegistryTests(unittest.TestCase):
    def test_registry_pairs_detector_with_builder(self):
        self.assertTrue(DERIVED_FIGURE_BUILDERS)
        for detect, build in DERIVED_FIGURE_BUILDERS:
            self.assertTrue(callable(detect))
            self.assertTrue(callable(build))

    def test_registry_lookup_selects_coverage_bias_builder(self):
        builder = next(
            (build for detect, build in DERIVED_FIGURE_BUILDERS if detect(_VALID_PAYLOAD)),
            None,
        )
        self.assertIs(builder, create_coverage_bias_summary_figure)

    def test_registry_lookup_returns_none_for_unknown_payload(self):
        builder = next(
            (build for detect, build in DERIVED_FIGURE_BUILDERS if detect({"foo": 1})),
            None,
        )
        self.assertIsNone(builder)


if __name__ == "__main__":
    unittest.main()
