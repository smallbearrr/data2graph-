"""P1-5: TaskExecutor construction must not trigger LLM/network calls."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch


class _FakeGateway:
    provider = "fake"
    model = "fake-model"
    api_key = "fake-key"
    url = "http://localhost/fake"

    def __init__(self, *args, **kwargs):
        del args, kwargs

    def chat(self, *args, **kwargs):
        raise AssertionError("LLM must not be called during TaskExecutor.__init__")

    invoke = chat


class TaskExecutorLazyInitTests(unittest.TestCase):
    def setUp(self):
        # ignore_cleanup_errors: EvidenceStore's chroma keeps its sqlite file
        # open on Windows, which otherwise breaks TemporaryDirectory cleanup.
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        data_dir = Path(self._tmp.name) / "data"
        data_dir.mkdir()
        (data_dir / "README.md").write_text("data files live in data/table.csv", encoding="utf-8")
        (data_dir / "table.csv").write_text("a,b\n1,2\n", encoding="utf-8")
        self.data_dir = str(data_dir)
        self.output_dir = str(Path(self._tmp.name) / "output")
        self._env_prev = os.environ.get("EVIDENCE_REQUIRE_EMBEDDING")
        os.environ["EVIDENCE_REQUIRE_EMBEDDING"] = "false"

    def tearDown(self):
        if self._env_prev is None:
            os.environ.pop("EVIDENCE_REQUIRE_EMBEDDING", None)
        else:
            os.environ["EVIDENCE_REQUIRE_EMBEDDING"] = self._env_prev
        self._tmp.cleanup()

    def _build_executor(self):
        from app.services.interpreter.execution.task_executer import TaskExecutor

        with patch(
            "app.services.interpreter.execution.task_execution_services.LLMGateway",
            _FakeGateway,
        ):
            return TaskExecutor(data_dir=self.data_dir, output_dir=self.output_dir)

    def test_constructor_defers_llm_bootstrap_work(self):
        from app.services.interpreter.execution.task_executer import TaskExecutor

        with patch.object(
            TaskExecutor, "_extract_readme_path_hints_llm", return_value="hints"
        ) as extract_mock, patch.object(
            TaskExecutor, "_bootstrap_readme_glossary_card"
        ) as glossary_mock, patch.object(
            TaskExecutor, "_bootstrap_local_index_cards"
        ) as index_mock:
            executor = self._build_executor()

            extract_mock.assert_not_called()
            glossary_mock.assert_not_called()
            index_mock.assert_not_called()

            # prepare() runs the bootstrap exactly once, even when repeated.
            executor.prepare()
            executor.prepare()
            glossary_mock.assert_called_once()
            index_mock.assert_called_once()

            # readme_path_hints derives lazily on first access and caches.
            self.assertEqual(executor.readme_path_hints, "hints")
            self.assertEqual(executor.readme_path_hints, "hints")
            extract_mock.assert_called_once()


if __name__ == "__main__":
    unittest.main()
