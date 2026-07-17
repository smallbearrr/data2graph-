"""Execution error classification and retry decisions.

Pure functions extracted from TaskExecutorCoreMixin: they never touched
instance state, so they are testable without constructing a TaskExecutor.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Dict, List, Optional, Set

from app.services.interpreter.execution.task_executor_types import (
    ExecutionErrorCategory,
    RetryAction,
    TaskExecutionPolicy,
)
from app.config import env_flags
from app.utils.text_utils import parse_positive_int as _parse_positive_int
from app.utils.text_utils import truncate_text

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


def _parse_category_set_env(env_name: str
) -> Optional[set[ExecutionErrorCategory]]:
    raw = os.getenv(env_name)
    if raw is None:
        return None
    categories: set[ExecutionErrorCategory] = set()
    for token in str(raw).split(","):
        category = _parse_error_category_token(token)
        if category is not None:
            categories.add(category)
            continue
        stripped = str(token).strip()
        if stripped:
            logger.warning(
                f"Unknown retry category {stripped!r} in {env_name}; ignoring."
            )
    return categories


def _parse_category_limits_env(env_name: str
) -> Dict[ExecutionErrorCategory, int]:
    raw = os.getenv(env_name)
    if raw is None:
        return {}

    parsed: Dict[ExecutionErrorCategory, int] = {}
    entries = [entry.strip() for entry in str(raw).split(",") if entry.strip()]
    for entry in entries:
        if "=" not in entry:
            logger.warning(
                f"Invalid retry limit entry {entry!r} in {env_name}; expected category=value."
            )
            continue
        key, value = entry.split("=", 1)
        category = _parse_error_category_token(key)
        limit = _parse_positive_int(value)
        if category is None:
            logger.warning(
                f"Unknown retry category {key!r} in {env_name}; ignoring."
            )
            continue
        if limit is None:
            logger.warning(
                f"Invalid retry limit value {value!r} for {key!r} in {env_name}; ignoring."
            )
            continue
        parsed[category] = limit
    return parsed


def _build_execution_policy(max_fix_attempts: int) -> TaskExecutionPolicy:
    """
    Build retry policy with env overrides.

    Supported env vars:
    - TASK_RETRY_MAX_ATTEMPTS
    - TASK_RETRY_MAX_FIX_ATTEMPTS
    - TASK_RETRY_CATEGORY_LIMITS (e.g. "syntax_error=3,data_path_error=2")
    - TASK_RETRY_NON_RETRYABLE (comma-separated categories)
    - TASK_RETRY_FORCE_RETHINK (comma-separated categories)
    """
    policy = TaskExecutionPolicy()

    # Backward-compatible default: call-site parameter controls fallback max attempts.
    # Keep policy defaults as lower bound so we do not accidentally regress retry depth.
    fallback_attempts = _parse_positive_int(str(max_fix_attempts)) or policy.max_attempts
    policy.max_attempts = max(policy.max_attempts, fallback_attempts)
    policy.max_fix_attempts = min(policy.max_fix_attempts, policy.max_attempts)

    env_max_attempts = env_flags.task_retry_max_attempts()
    if env_max_attempts is not None:
        policy.max_attempts = env_max_attempts

    env_max_fix_attempts = env_flags.task_retry_max_fix_attempts()
    if env_max_fix_attempts is not None:
        policy.max_fix_attempts = min(env_max_fix_attempts, policy.max_attempts)
    else:
        policy.max_fix_attempts = min(policy.max_fix_attempts, policy.max_attempts)

    for category, limit in list(policy.category_attempt_limits.items()):
        policy.category_attempt_limits[category] = max(1, min(limit, policy.max_attempts))

    category_limits = _parse_category_limits_env("TASK_RETRY_CATEGORY_LIMITS")
    for category, limit in category_limits.items():
        policy.category_attempt_limits[category] = max(1, min(limit, policy.max_attempts))

    non_retryable = _parse_category_set_env("TASK_RETRY_NON_RETRYABLE")
    if non_retryable is not None:
        policy.non_retryable_categories = non_retryable

    force_rethink = _parse_category_set_env("TASK_RETRY_FORCE_RETHINK")
    if force_rethink is not None:
        policy.force_rethink_categories = force_rethink

    # A category cannot be both non-retryable and force-rethink.
    policy.force_rethink_categories = (
        policy.force_rethink_categories - policy.non_retryable_categories
    )
    return policy


def _categorize_code_execution_error(error_text: str) -> ExecutionErrorCategory:
    return _classify_execution_error_text(
        status="failed",
        error_text=str(error_text or ""),
        output_text="",
    )


def _build_code_execution_retry_policy(max_attempts: int) -> TaskExecutionPolicy:
    policy = _build_execution_policy(max_fix_attempts=max_attempts)
    hard_cap = max(1, _parse_positive_int(str(max_attempts)) or 1)
    policy.max_attempts = max(1, min(policy.max_attempts, hard_cap))
    policy.max_fix_attempts = min(policy.max_fix_attempts, policy.max_attempts)
    for category, limit in list(policy.category_attempt_limits.items()):
        policy.category_attempt_limits[category] = max(1, min(limit, policy.max_attempts))
    return policy


def _resolve_code_execution_retry_action(*,
    policy: TaskExecutionPolicy,
    category: ExecutionErrorCategory,
    attempt: int,
) -> RetryAction:
    action = _decide_retry_action(
        policy=policy,
        category=category,
        attempt=attempt,
        has_rethink_handler=True,
    )
    if action == RetryAction.FIX:
        return RetryAction.RETHINK
    return action


def _build_code_execution_retry_guidance(*,
    category: ExecutionErrorCategory,
    error_text: str,
    timeout_sec: int,
) -> str:
    lines = [
        "## Retry Guidance",
        f"- Previous error category: {category.value}",
        f"- Current per-attempt timeout budget: {int(timeout_sec)} seconds.",
    ]

    if category == ExecutionErrorCategory.DATA_PATH:
        lines.extend(
            [
                "- Validate all input paths before heavy computation.",
                "- Use only files that actually exist under the provided data directory.",
                "- If required files are missing, return failed with explicit missing path.",
            ]
        )
    elif category == ExecutionErrorCategory.DATA_SHAPE:
        lines.extend(
            [
                "- Inspect schema/columns before metric computation.",
                "- Add shape/column guards to avoid KeyError/length mismatch.",
            ]
        )
    elif category == ExecutionErrorCategory.TIMEOUT:
        lines.extend(
            [
                "- Reduce unnecessary scans and expensive loops.",
                "- Persist intermediate outputs under results/ so reruns avoid duplicate work.",
            ]
        )
    elif category == ExecutionErrorCategory.PERMISSION:
        lines.extend(
            [
                "- Do not write outside output/results directories.",
                "- Do not call unavailable remote dependencies when local alternatives exist.",
            ]
        )
    elif category == ExecutionErrorCategory.MISSING_DEPENDENCY:
        lines.extend(
            [
                "- Prefer built-in libraries and already-available dependencies.",
                "- Avoid optional packages unless they are guaranteed in this environment.",
            ]
        )
    else:
        lines.append("- Re-plan the approach and keep the workflow deterministic.")

    if error_text:
        lines.append("- Previous error snippet:")
        lines.append(truncate_text(str(error_text or ""), 1400))
    return "\n".join(lines)


def _build_code_exec_retry_policy(max_attempts: int) -> TaskExecutionPolicy:
    return _build_code_execution_retry_policy(max_attempts=max_attempts)


def _resolve_code_exec_retry_action(*,
    policy: TaskExecutionPolicy,
    category: ExecutionErrorCategory,
    attempt: int,
) -> RetryAction:
    return _resolve_code_execution_retry_action(
        policy=policy,
        category=category,
        attempt=attempt,
    )


def _categorize_code_exec_error(error_text: str) -> ExecutionErrorCategory:
    return _categorize_code_execution_error(error_text)


def _build_code_exec_retry_guidance(*,
    category: ExecutionErrorCategory,
    error_text: str,
    timeout_sec: int,
) -> str:
    guidance = _build_code_execution_retry_guidance(
        category=category,
        error_text=error_text,
        timeout_sec=timeout_sec,
    )
    extra = [
        "## CrewAI Python-Only Guardrail",
        "- Use only Python execution inside the mounted workspace.",
        "- Do not rely on host-native binaries, shell commands, or `*.exe` tooling.",
        "- If the task fundamentally requires a host CLI, return failed with a clear explanation.",
    ]
    error_lower = str(error_text or "").lower()
    if "artifact persistence validation failed" in error_lower:
        extra.extend(
            [
                "## Artifact Persistence Recovery",
                "- The previous attempt reported artifact paths that did not exist on disk.",
                "- In the next attempt, create parent directories explicitly with `Path(...).parent.mkdir(parents=True, exist_ok=True)` before writing files.",
                "- Write every declared result file under the mounted `/workspace/output/.../results/` directory and every reusable script under `/workspace/output/.../scripts/`.",
                "- Do not describe a script or result file without actually writing it.",
                "- Before returning JSON, verify every artifact with `Path(path).exists()` and `Path(path).is_file()` and only report paths that pass both checks.",
                "- If verification fails, return `status=failed` with the concrete path that could not be persisted.",
            ]
        )
    return f"{guidance}\n\n" + "\n".join(extra)
