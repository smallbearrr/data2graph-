"""Unit tests for error classification, retry policy, and timeout ladder logic."""

import os
import unittest

from app.services.interpreter.execution.task_executer import TaskExecutor
from app.services.interpreter.execution.task_executor_types import (
    ExecutionErrorCategory,
    RetryAction,
    TaskExecutionPolicy,
)


def _executor():
    return TaskExecutor.__new__(TaskExecutor)


class ClassifyExecutionErrorTests(unittest.TestCase):
    def _classify(self, *, status="failed", error_text="", output_text=""):
        return _executor()._classify_execution_error_text(
            status=status, error_text=error_text, output_text=output_text
        )

    def test_timeout_status_wins(self):
        self.assertEqual(self._classify(status="timeout"), ExecutionErrorCategory.TIMEOUT)

    def test_timeout_keyword_in_output(self):
        self.assertEqual(
            self._classify(output_text="operation timed out after 60s"),
            ExecutionErrorCategory.TIMEOUT,
        )

    def test_permission_error(self):
        self.assertEqual(
            self._classify(error_text="PermissionError: access denied"),
            ExecutionErrorCategory.PERMISSION,
        )

    def test_syntax_error(self):
        self.assertEqual(
            self._classify(error_text="SyntaxError: invalid syntax at line 3"),
            ExecutionErrorCategory.SYNTAX,
        )

    def test_missing_dependency(self):
        self.assertEqual(
            self._classify(error_text="ModuleNotFoundError: No module named 'seaborn'"),
            ExecutionErrorCategory.MISSING_DEPENDENCY,
        )

    def test_data_path_error(self):
        self.assertEqual(
            self._classify(error_text="FileNotFoundError: no such file or directory"),
            ExecutionErrorCategory.DATA_PATH,
        )

    def test_data_shape_error(self):
        self.assertEqual(
            self._classify(error_text="KeyError: 'sample_id'"),
            ExecutionErrorCategory.DATA_SHAPE,
        )

    def test_generic_failure_is_runtime(self):
        self.assertEqual(
            self._classify(error_text="ZeroDivisionError: division by zero"),
            ExecutionErrorCategory.RUNTIME,
        )

    def test_unknown_when_status_not_failed(self):
        self.assertEqual(
            self._classify(status="", error_text="something odd"),
            ExecutionErrorCategory.UNKNOWN,
        )


class DecideRetryActionTests(unittest.TestCase):
    def setUp(self):
        self.policy = TaskExecutionPolicy(max_attempts=5, max_fix_attempts=2)

    def _decide(self, *, category, attempt, has_rethink_handler=True):
        return _executor()._decide_retry_action(
            policy=self.policy,
            category=category,
            attempt=attempt,
            has_rethink_handler=has_rethink_handler,
        )

    def test_stop_at_max_attempts(self):
        action = self._decide(category=ExecutionErrorCategory.RUNTIME, attempt=5)
        self.assertEqual(action, RetryAction.STOP)

    def test_permission_is_non_retryable(self):
        action = self._decide(category=ExecutionErrorCategory.PERMISSION, attempt=1)
        self.assertEqual(action, RetryAction.STOP)

    def test_fix_on_early_attempt(self):
        action = self._decide(category=ExecutionErrorCategory.RUNTIME, attempt=1)
        self.assertEqual(action, RetryAction.FIX)

    def test_rethink_after_fix_attempts_exhausted(self):
        action = self._decide(category=ExecutionErrorCategory.RUNTIME, attempt=2)
        self.assertEqual(action, RetryAction.RETHINK)

    def test_no_rethink_without_handler(self):
        action = self._decide(
            category=ExecutionErrorCategory.RUNTIME, attempt=2, has_rethink_handler=False
        )
        self.assertEqual(action, RetryAction.FIX)


class TimeoutLadderTests(unittest.TestCase):
    def setUp(self):
        self._previous = os.environ.pop("CODE_EXEC_TIMEOUT_LADDER", None)

    def tearDown(self):
        if self._previous is not None:
            os.environ["CODE_EXEC_TIMEOUT_LADDER"] = self._previous

    def test_ladder_is_sorted_and_bounded(self):
        ladder = _executor()._build_timeout_ladder(default_timeout=120, max_timeout=600)
        self.assertEqual(ladder, sorted(set(ladder)))
        self.assertEqual(ladder[0], 120)
        self.assertIn(600, ladder)
        self.assertTrue(all(120 <= value <= 600 for value in ladder))

    def test_ladder_ignores_invalid_tokens(self):
        os.environ["CODE_EXEC_TIMEOUT_LADDER"] = "abc,-5,240,"
        ladder = _executor()._build_timeout_ladder(default_timeout=100, max_timeout=300)
        self.assertIn(240, ladder)
        self.assertIn(100, ladder)
        self.assertIn(300, ladder)

    def test_next_timeout_escalates(self):
        self.assertEqual(TaskExecutor._next_timeout_from_ladder(120, [120, 240, 600]), 240)
        self.assertIsNone(TaskExecutor._next_timeout_from_ladder(600, [120, 240, 600]))


if __name__ == "__main__":
    unittest.main()
