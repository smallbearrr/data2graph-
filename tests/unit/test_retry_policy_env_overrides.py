"""Batch 9B: the retry-policy family after it moved to error_classification.

These paths had no coverage before, which is why two extraction defects (a
missing `os` import and an undefined _hard_truncate_text) survived a green
suite. They are exercised through the TaskExecutor surface, exactly as
production calls them.
"""

import os
import unittest
from contextlib import contextmanager

from app.services.interpreter.execution import error_classification
from app.services.interpreter.execution.task_executor import TaskExecutor
from app.services.interpreter.execution.task_executor_types import (
    ExecutionErrorCategory,
    RetryAction,
)


@contextmanager
def _env(**values):
    previous = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _executor():
    return TaskExecutor.__new__(TaskExecutor)


class RetryFamilyBindingTests(unittest.TestCase):
    MOVED = [
        "_parse_category_set_env",
        "_parse_category_limits_env",
        "_build_execution_policy",
        "_categorize_code_execution_error",
        "_build_code_execution_retry_policy",
        "_resolve_code_execution_retry_action",
        "_build_code_execution_retry_guidance",
        "_build_code_exec_retry_policy",
        "_resolve_code_exec_retry_action",
        "_categorize_code_exec_error",
        "_build_code_exec_retry_guidance",
    ]

    def test_moved_functions_bind_to_error_classification(self):
        for name in self.MOVED:
            with self.subTest(function=name):
                self.assertIs(getattr(TaskExecutor, name), getattr(error_classification, name))


class BuildExecutionPolicyTests(unittest.TestCase):
    def test_defaults_without_env(self):
        with _env(
            TASK_RETRY_MAX_ATTEMPTS=None,
            TASK_RETRY_MAX_FIX_ATTEMPTS=None,
            TASK_RETRY_CATEGORY_LIMITS=None,
            TASK_RETRY_NON_RETRYABLE=None,
            TASK_RETRY_FORCE_RETHINK=None,
        ):
            policy = _executor()._build_execution_policy(max_fix_attempts=4)
            self.assertGreaterEqual(policy.max_attempts, 1)
            self.assertLessEqual(policy.max_fix_attempts, policy.max_attempts)

    def test_category_limits_override(self):
        # regression: this path needed `os`, whose import was dropped in the move
        with _env(TASK_RETRY_CATEGORY_LIMITS="timeout_error=2"):
            policy = _executor()._build_execution_policy(max_fix_attempts=4)
            self.assertEqual(policy.category_attempt_limits[ExecutionErrorCategory.TIMEOUT], 2)

    def test_non_retryable_and_force_rethink_overrides(self):
        with _env(TASK_RETRY_NON_RETRYABLE="syntax_error", TASK_RETRY_FORCE_RETHINK="syntax_error"):
            policy = _executor()._build_execution_policy(max_fix_attempts=4)
            self.assertIn(ExecutionErrorCategory.SYNTAX, policy.non_retryable_categories)
            # a category cannot be both non-retryable and force-rethink
            self.assertNotIn(ExecutionErrorCategory.SYNTAX, policy.force_rethink_categories)

    def test_max_attempts_env_override(self):
        with _env(TASK_RETRY_MAX_ATTEMPTS="3"):
            policy = _executor()._build_execution_policy(max_fix_attempts=4)
            self.assertEqual(policy.max_attempts, 3)

    def test_invalid_entries_are_ignored(self):
        with _env(TASK_RETRY_CATEGORY_LIMITS="bogus=2,timeout_error=notanint,timeout_error=2"):
            policy = _executor()._build_execution_policy(max_fix_attempts=4)
            self.assertEqual(policy.category_attempt_limits[ExecutionErrorCategory.TIMEOUT], 2)

    def test_category_env_parsers_handle_unset(self):
        e = _executor()
        self.assertIsNone(e._parse_category_set_env("DEFINITELY_UNSET_VAR"))
        self.assertEqual(e._parse_category_limits_env("DEFINITELY_UNSET_VAR"), {})


class CodeExecRetryTests(unittest.TestCase):
    def test_policy_respects_hard_cap(self):
        with _env(TASK_RETRY_MAX_ATTEMPTS=None):
            policy = _executor()._build_code_exec_retry_policy(max_attempts=3)
            self.assertEqual(policy.max_attempts, 3)
            self.assertLessEqual(policy.max_fix_attempts, 3)

    def test_categorize_and_resolve(self):
        e = _executor()
        self.assertEqual(
            e._categorize_code_exec_error("ModuleNotFoundError: no module named x"),
            ExecutionErrorCategory.MISSING_DEPENDENCY,
        )
        policy = e._build_code_exec_retry_policy(max_attempts=3)
        self.assertEqual(
            e._resolve_code_exec_retry_action(
                policy=policy, category=ExecutionErrorCategory.PERMISSION, attempt=1
            ),
            RetryAction.STOP,
        )

    def test_guidance_includes_guardrail_and_truncates_long_errors(self):
        # regression: the moved guidance builder referenced a helper that did
        # not exist in the new module (NameError only on long-error inputs)
        guidance = _executor()._build_code_exec_retry_guidance(
            category=ExecutionErrorCategory.DATA_PATH,
            error_text="FileNotFoundError: " + "x" * 5000,
            timeout_sec=120,
        )
        self.assertIn("Retry Guidance", guidance)
        self.assertIn("Python-Only Guardrail", guidance)
        self.assertNotIn("x" * 5000, guidance)

    def test_artifact_persistence_recovery_section(self):
        guidance = _executor()._build_code_exec_retry_guidance(
            category=ExecutionErrorCategory.RUNTIME,
            error_text="ACPX artifact persistence validation failed. missing results/a.csv",
            timeout_sec=60,
        )
        self.assertIn("Artifact Persistence Recovery", guidance)


if __name__ == "__main__":
    unittest.main()
