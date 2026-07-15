"""Batch 9B: ArtifactValidator, extracted as a real object (it owns output_dir)."""

import tempfile
import unittest
from pathlib import Path

from app.services.interpreter.execution.artifact_validator import (
    ArtifactValidator,
    normalize_path_text,
)
from app.services.interpreter.execution.task_executor import TaskExecutor


class NormalizePathTextTests(unittest.TestCase):
    def test_strips_quoting_and_brackets(self):
        self.assertEqual(normalize_path_text("`<results/a.png>`"), "results/a.png")
        self.assertEqual(normalize_path_text('"results/a.png"'), "results/a.png")
        self.assertEqual(normalize_path_text("  results/a.png  "), "results/a.png")

    def test_empty_input(self):
        self.assertEqual(normalize_path_text(""), "")
        self.assertEqual(normalize_path_text(None), "")

    def test_normalizes_separators(self):
        self.assertEqual(normalize_path_text("results\\a.png"), "results/a.png")


class ArtifactValidatorTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.out = Path(self._tmp.name)
        (self.out / "results").mkdir()
        (self.out / "results" / "table.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    def tearDown(self):
        self._tmp.cleanup()

    def test_declared_artifacts_only_returns_files_that_exist(self):
        validator = ArtifactValidator(self.out)
        found = validator._existing_task_declared_artifacts(
            task_title="write results/table.csv",
            task_description="and results/missing.csv which was never created",
        )
        self.assertEqual(found, ["results/table.csv"])

    def test_declared_artifacts_empty_without_matches(self):
        validator = ArtifactValidator(self.out)
        self.assertEqual(
            validator._existing_task_declared_artifacts(task_title="", task_description=""),
            [],
        )

    def test_content_validation_short_circuits_for_unrelated_tasks(self):
        validator = ArtifactValidator(self.out)
        self.assertEqual(
            validator._validate_acpx_analysis_artifact_content(
                task_title="generic analysis", task_description="", persisted_artifacts=[]
            ),
            [],
        )


class TaskExecutorDelegationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.out = Path(self._tmp.name)
        (self.out / "results").mkdir()
        (self.out / "results" / "table.csv").write_text("x\n", encoding="utf-8")

    def tearDown(self):
        self._tmp.cleanup()

    def test_executor_delegates_to_the_validator(self):
        executor = TaskExecutor.__new__(TaskExecutor)
        executor.output_dir = str(self.out)
        self.assertEqual(
            executor._existing_task_declared_artifacts(
                task_title="write results/table.csv", task_description=""
            ),
            ["results/table.csv"],
        )
        self.assertEqual(
            executor._validate_acpx_analysis_artifact_content(
                task_title="generic", task_description="", persisted_artifacts=[]
            ),
            [],
        )

    def test_validator_follows_output_dir_changes(self):
        executor = TaskExecutor.__new__(TaskExecutor)
        executor.output_dir = str(self.out)
        self.assertEqual(
            executor._existing_task_declared_artifacts(
                task_title="results/table.csv", task_description=""
            ),
            ["results/table.csv"],
        )
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as other:
            (Path(other) / "results").mkdir()
            executor.output_dir = other
            # a cached validator bound to the old directory would wrongly report a hit
            self.assertEqual(
                executor._existing_task_declared_artifacts(
                    task_title="results/table.csv", task_description=""
                ),
                [],
            )


if __name__ == "__main__":
    unittest.main()
