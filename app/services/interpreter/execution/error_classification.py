"""Execution error classification and retry decisions.

Pure functions extracted from TaskExecutorCoreMixin: they never touched
instance state, so they are testable without constructing a TaskExecutor.
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional

from app.services.interpreter.execution.task_executor_types import (
    ExecutionErrorCategory,
    RetryAction,
    TaskExecutionPolicy,
)
from app.config import env_flags

logger = logging.getLogger(__name__)

def _parse_error_category_token(
    token: str,
) -> Optional[ExecutionErrorCategory]:
    text = str(token or "").strip().lower()
    if not text:
        return None
    try:
        return ExecutionErrorCategory(text)
    except ValueError:
        text = text.replace("-", "_").upper()
        try:
            return ExecutionErrorCategory[text]
        except Exception as exc:
            logger.debug("_parse_error_category_token: suppressed error: %s", exc)
            return None

def _classify_execution_error_text(*,
    status: str,
    error_text: str,
    output_text: str = "",
) -> ExecutionErrorCategory:
    normalized_status = str(status or "").lower()
    merged_text = f"{str(error_text or '').lower()}\n{str(output_text or '').lower()}"

    if normalized_status == "timeout" or any(
        key in merged_text
        for key in (
            "timed out",
            "timeout",
            "deadline exceeded",
            "context deadline exceeded",
        )
    ):
        return ExecutionErrorCategory.TIMEOUT

    if any(
        key in merged_text
        for key in (
            "permissionerror",
            "permission denied",
            "operation not permitted",
            "read-only file system",
            "authenticationerror",
            "unauthorized",
            "forbidden",
            "access denied",
            "insufficient permissions",
            "invalid x-api-key",
            "invalid api key",
            "incorrect api key",
            "api key is invalid",
            "expired api key",
            "usage_limit_exceeded",
            "you've hit your usage limit",
            "quota exceeded",
            "rate limit exceeded",
            "insufficient_quota",
        )
    ):
        return ExecutionErrorCategory.PERMISSION

    if any(
        key in merged_text
        for key in (
            "syntaxerror",
            "indentationerror",
            "taberror",
            "invalid syntax",
        )
    ):
        return ExecutionErrorCategory.SYNTAX

    if any(
        key in merged_text
        for key in (
            "modulenotfounderror",
            "no module named",
            "importerror",
            "cannot import name",
        )
    ):
        return ExecutionErrorCategory.MISSING_DEPENDENCY

    if any(
        key in merged_text
        for key in (
            "filenotfounderror",
            "no such file or directory",
            "path does not exist",
            "notadirectoryerror",
            "isadirectoryerror",
        )
    ):
        return ExecutionErrorCategory.DATA_PATH

    shape_patterns = [
        r"\bkeyerror\b",
        r"\bindexerror\b",
        r"length mismatch",
        r"shape",
        r"columns? not found",
        r"could not convert",
        r"broadcast",
    ]
    if any(re.search(pattern, merged_text) for pattern in shape_patterns):
        return ExecutionErrorCategory.DATA_SHAPE

    if normalized_status in {"failed", "error"}:
        return ExecutionErrorCategory.RUNTIME
    return ExecutionErrorCategory.UNKNOWN

def _decide_retry_action(*,
    policy: TaskExecutionPolicy,
    category: ExecutionErrorCategory,
    attempt: int,
    has_rethink_handler: bool,
) -> RetryAction:
    if attempt >= policy.max_attempts:
        return RetryAction.STOP

    if category in policy.non_retryable_categories:
        return RetryAction.STOP

    category_limit = policy.category_attempt_limits.get(category, policy.max_attempts)
    category_limit = max(1, min(category_limit, policy.max_attempts))
    if attempt >= category_limit:
        return RetryAction.STOP

    if has_rethink_handler and category in policy.force_rethink_categories:
        return RetryAction.RETHINK

    if has_rethink_handler and attempt >= policy.max_fix_attempts:
        return RetryAction.RETHINK

    return RetryAction.FIX

def _clamp_timeout_seconds(value: int, *, lower: int, upper: int) -> int:
    return max(lower, min(upper, int(value)))

def _next_timeout_from_ladder(current: int, ladder: List[int]) -> Optional[int]:
    for value in sorted(set(int(x) for x in ladder if int(x) > 0)):
        if value > current:
            return value
    return None
