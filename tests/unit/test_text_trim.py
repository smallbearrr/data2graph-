"""P0-1: _trim_text must enforce max_chars even when LLM compression is skipped."""

import os
import unittest

from app.services.interpreter.execution.plan_execute import PlanExecutorInterpreter
from app.services.interpreter.execution.task_executor import TaskExecutor


class _TaskExecutorStub:
    _read_bool_env = staticmethod(TaskExecutor._read_bool_env)


class _PlanExecutorStub:
    _read_bool_env = staticmethod(PlanExecutorInterpreter._read_bool_env)
    _truncate_text = staticmethod(PlanExecutorInterpreter._truncate_text)


class TrimTextFallbackTests(unittest.TestCase):
    def setUp(self):
        self._previous = os.environ.get("PLAN_EXECUTOR_SKIP_LLM_COMPRESSION")

    def tearDown(self):
        if self._previous is None:
            os.environ.pop("PLAN_EXECUTOR_SKIP_LLM_COMPRESSION", None)
        else:
            os.environ["PLAN_EXECUTOR_SKIP_LLM_COMPRESSION"] = self._previous

    def test_task_executor_trim_enforces_limit_when_compression_skipped(self):
        os.environ["PLAN_EXECUTOR_SKIP_LLM_COMPRESSION"] = "true"
        result = TaskExecutor._trim_text(_TaskExecutorStub(), "x" * 100_000, max_chars=320)
        self.assertLessEqual(len(result), 320)
        self.assertTrue(result.endswith("..."))

    def test_task_executor_trim_enforces_limit_with_default_env(self):
        os.environ.pop("PLAN_EXECUTOR_SKIP_LLM_COMPRESSION", None)
        result = TaskExecutor._trim_text(_TaskExecutorStub(), "x" * 100_000, max_chars=320)
        self.assertLessEqual(len(result), 320)

    def test_task_executor_trim_keeps_short_text_untouched(self):
        os.environ["PLAN_EXECUTOR_SKIP_LLM_COMPRESSION"] = "true"
        result = TaskExecutor._trim_text(_TaskExecutorStub(), "short text", max_chars=320)
        self.assertEqual(result, "short text")

    def test_plan_executor_trim_enforces_limit_when_compression_skipped(self):
        os.environ["PLAN_EXECUTOR_SKIP_LLM_COMPRESSION"] = "true"
        result = PlanExecutorInterpreter._trim_text(
            _PlanExecutorStub(), "x" * 100_000, max_chars=320
        )
        self.assertLessEqual(len(result), 320)

    def test_plan_executor_trim_preserves_none(self):
        self.assertIsNone(
            PlanExecutorInterpreter._trim_text(_PlanExecutorStub(), None, max_chars=320)
        )


if __name__ == "__main__":
    unittest.main()
