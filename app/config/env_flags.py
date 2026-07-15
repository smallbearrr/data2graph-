"""Central registry of runtime environment flags for the execution pipeline.

This module is the answer to "what can I tune?" -- every accessor below names
one environment variable, states its default, and explains what it affects.

Design notes:
- Accessors read os.environ on every call. This is deliberate: the pipeline
  (and its tests) toggle flags mid-process, so caching into a settings object
  at import time would change behavior.
- Each accessor reproduces the exact semantics of the call site it replaced,
  including clamping and fallback quirks. Keep it that way: fix the caller,
  not the flag reader, if a default looks wrong.
- .env is loaded once at import time by app.config.runtime.
"""

from __future__ import annotations

import os
from typing import List, Optional

from app.utils.env_utils import read_bool_env, read_int_env, read_positive_int_env

# --------------------------------------------------------------------------
# Text trimming / LLM compression
# --------------------------------------------------------------------------


def skip_llm_compression() -> bool:
    """Skip the LLM summarization step in _trim_text and hard-truncate instead.

    Default True; every runner entrypoint sets it explicitly.
    """
    return read_bool_env("PLAN_EXECUTOR_SKIP_LLM_COMPRESSION", default=True)


def trim_llm_max_input_chars() -> int:
    """Upper bound on characters fed to the LLM text compressor. Default 180000."""
    return read_int_env("TRIM_LLM_MAX_INPUT_CHARS", default=180000)


# --------------------------------------------------------------------------
# Plan execution
# --------------------------------------------------------------------------


def evidence_persist_enabled() -> bool:
    """Persist evidence cards during plan execution. Default True."""
    raw = os.getenv("PLAN_EXECUTOR_EVIDENCE_PERSIST_ENABLED", "true") or "true"
    return str(raw).strip().lower() not in {"0", "false", "no", "off"}


def skip_text_nodes() -> Optional[bool]:
    """PLAN_EXEC_SKIP_TEXT_NODES override; None means "not set, use the legacy flag"."""
    raw = os.getenv("PLAN_EXEC_SKIP_TEXT_NODES")
    if raw is None:
        return None
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def skip_non_code_nodes() -> bool:
    """Legacy fallback for skip_text_nodes(). Default False."""
    return read_bool_env("PLAN_EXEC_SKIP_NON_CODE_NODES", default=False)


def auto_derive_structured_figures() -> bool:
    """Derive summary figures from structured JSON artifacts. Default True."""
    return read_bool_env("PLAN_AUTO_DERIVE_STRUCTURED_FIGURES", default=True)


def evidence_dep_context_card_limit() -> int:
    """Evidence cards rendered into a node's dependency context. Default 20."""
    return read_int_env("EVIDENCE_DEP_CONTEXT_CARD_LIMIT", default=20)


def acpx_layer_concurrency() -> Optional[int]:
    """Analysis nodes run in parallel per layer on the ACPX backend.

    None means unset (callers default to serial execution). Invalid values are
    ignored, i.e. also treated as unset.
    """
    raw = str(os.getenv("PLAN_EXECUTOR_ACPX_CONCURRENCY", "") or "").strip()
    if not raw:
        return None
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------
# ACPX backend
# --------------------------------------------------------------------------


def analysis_executor_backend() -> str:
    """Analysis backend selector, e.g. "acpx" or "acpx:opencode". Default "acpx"."""
    return str(
        os.getenv("ANALYSIS_EXECUTOR_BACKEND")
        or os.getenv("CODE_EXECUTOR_BACKEND")
        or "acpx"
    ).strip().lower()


def acpx_agent() -> str:
    """ACPX coding agent name (codex/opencode/qwen/...). Empty means unset."""
    return str(os.getenv("ACPX_AGENT") or "").strip().lower()


def acpx_timeout_sec() -> Optional[int]:
    """Per-invocation ACPX timeout override; None means use the caller's fallback."""
    return read_positive_int_env("ACPX_TIMEOUT_SEC")


def acpx_fast_visualization() -> bool:
    """Single-pass visualization instead of the plan/execute/critique crew. Default False."""
    return read_bool_env("ACPX_FAST_VISUALIZATION", default=False)


def acpx_max_turns() -> int:
    """Max agent turns per ACPX invocation. Default 24."""
    return max(1, read_positive_int_env("ACPX_MAX_TURNS") or 24)


def acpx_model() -> Optional[str]:
    """Model override passed to the ACPX agent; None means the agent decides."""
    raw = str(os.getenv("ACPX_MODEL", "") or "").strip()
    return raw or None


def acpx_allowed_tools() -> Optional[str]:
    """Tool allowlist passed through to ACPX; None means unset (no restriction)."""
    raw = os.getenv("ACPX_ALLOWED_TOOLS")
    if raw is None:
        return None
    return str(raw).strip()


# --------------------------------------------------------------------------
# Code execution timeouts and retries
# --------------------------------------------------------------------------


def code_exec_timeout_ladder() -> str:
    """Comma-separated timeout escalation ladder. Default "120,240,360,600"."""
    return str(os.getenv("CODE_EXEC_TIMEOUT_LADDER", "120,240,360,600") or "").strip()


def code_exec_timeout_default_sec() -> int:
    """Baseline code-execution timeout. Default 120."""
    return read_positive_int_env("CODE_EXEC_TIMEOUT_DEFAULT_SEC") or 120


def code_exec_timeout_max_sec() -> Optional[int]:
    """Ceiling for timeout escalation; None means the caller picks its own cap."""
    return read_positive_int_env("CODE_EXEC_TIMEOUT_MAX_SEC")


def code_exec_background_threshold_sec() -> int:
    """Estimated runtime above which a task may go background. Default 900."""
    return read_positive_int_env("CODE_EXEC_BACKGROUND_THRESHOLD_SEC") or 900


def code_exec_allow_background() -> bool:
    """Allow background execution mode at all. Default True."""
    return read_bool_env("CODE_EXEC_ALLOW_BACKGROUND", default=True)


def code_exec_timeout_confirm_mode() -> str:
    """How timeout suggestions get confirmed. Default "llm_plus_system"."""
    return str(
        os.getenv("CODE_EXEC_TIMEOUT_CONFIRM_MODE", "llm_plus_system") or "llm_plus_system"
    ).strip().lower()


def crewai_code_timeout_sec() -> int:
    """Fallback code timeout for the ACPX node executor. Default 90.

    Name retains the CREWAI_ prefix: renaming the variable would silently drop
    existing user configuration.
    """
    return read_positive_int_env("CREWAI_CODE_TIMEOUT") or 90


def crewai_code_max_attempts() -> int:
    """Max attempts per code task. Default 2. (CREWAI_ prefix kept, see above.)"""
    return max(1, read_positive_int_env("CREWAI_CODE_MAX_ATTEMPTS") or 2)


def task_retry_max_attempts() -> Optional[int]:
    """Override for total retry attempts; None means keep the policy default."""
    return read_positive_int_env("TASK_RETRY_MAX_ATTEMPTS")


def task_retry_max_fix_attempts() -> Optional[int]:
    """Override for fix-attempts before rethink; None means keep the policy default."""
    return read_positive_int_env("TASK_RETRY_MAX_FIX_ATTEMPTS")


def figure_critic_max_repairs() -> Optional[int]:
    """Redraw rounds the figure critic may request; None means derive from max attempts."""
    return read_positive_int_env("FIGURE_CRITIC_MAX_REPAIRS")


def crewai_code_workspace_directory(default: str) -> str:
    """Workspace root for code execution; falls back to the caller's computed default.

    (CREWAI_ prefix kept: renaming would drop existing user configuration.)
    """
    return str(os.getenv("CREWAI_CODE_WORKSPACE_DIRECTORY", default) or default).strip()


# Retry-policy tuning parsed by TaskExecutorCoreMixin helpers (comma-separated
# category tokens / category=limit pairs), documented here for discoverability:
#   TASK_RETRY_CATEGORY_LIMITS  e.g. "timeout_error=2,runtime_error=4"
#   TASK_RETRY_NON_RETRYABLE    e.g. "permission_error"
#   TASK_RETRY_FORCE_RETHINK    e.g. "data_shape_error"
RETRY_CATEGORY_LIMITS_ENV = "TASK_RETRY_CATEGORY_LIMITS"
RETRY_NON_RETRYABLE_ENV = "TASK_RETRY_NON_RETRYABLE"
RETRY_FORCE_RETHINK_ENV = "TASK_RETRY_FORCE_RETHINK"


# --------------------------------------------------------------------------
# Info gathering / evidence bootstrap
# --------------------------------------------------------------------------


def info_gather_reuse_evidence() -> bool:
    """Reuse cached evidence cards instead of re-gathering. Default True."""
    return read_bool_env("INFO_GATHER_REUSE_EVIDENCE", default=True)


def info_gather_reuse_top_k() -> int:
    """Bundle cards retrieved per query. Default 8."""
    return read_positive_int_env("INFO_GATHER_REUSE_TOP_K") or 8


def info_gather_max_files_from_bundles() -> int:
    """Files selected out of retrieved bundles. Default 20."""
    return read_positive_int_env("INFO_GATHER_MAX_FILES_FROM_BUNDLES") or 20


def info_gather_reuse_min_similarity() -> float:
    """Similarity floor for bundle retrieval, clamped to [0, 1]. Default 0.65."""
    try:
        value = float(os.getenv("INFO_GATHER_REUSE_MIN_SIMILARITY", "0.65"))
    except Exception:
        value = 0.65
    return max(0.0, min(1.0, value))


def info_gather_bootstrap_local_cards() -> bool:
    """Build local manifest/bundle evidence cards at prepare() time. Default True."""
    return read_bool_env("INFO_GATHER_BOOTSTRAP_LOCAL_CARDS", default=True)


def info_gather_local_card_max_files() -> int:
    """Files indexed into local cards. Default 1200."""
    return read_positive_int_env("INFO_GATHER_LOCAL_CARD_MAX_FILES") or 1200


def info_gather_bundle_max_files() -> int:
    """Files per bundle card. Default 60."""
    return read_positive_int_env("INFO_GATHER_BUNDLE_MAX_FILES") or 60


def info_gather_bundle_max_count() -> int:
    """Max bundle cards created. Default 80."""
    return read_positive_int_env("INFO_GATHER_BUNDLE_MAX_COUNT") or 80


def info_gather_manifest_top_dirs() -> int:
    """Directories summarized in the manifest card. Default 30."""
    return read_positive_int_env("INFO_GATHER_MANIFEST_TOP_DIRS") or 30


def info_gather_shared_card_limit() -> int:
    """Cards rendered into the shared info context. Default 10."""
    return read_positive_int_env("INFO_GATHER_SHARED_CARD_LIMIT") or 10


def info_gather_shared_max_chars() -> int:
    """Character budget for the shared info context. Default 12000."""
    return read_positive_int_env("INFO_GATHER_SHARED_MAX_CHARS") or 12000


def readme_glossary_card_enabled() -> bool:
    """Extract a glossary evidence card from the README. Default True."""
    return read_bool_env("README_GLOSSARY_CARD_ENABLED", default=True)


def readme_glossary_max_entries() -> int:
    """Max glossary entries extracted. Default 120."""
    return read_positive_int_env("README_GLOSSARY_MAX_ENTRIES") or 120


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def code_reuse_strict_vis_only() -> bool:
    """Restrict upstream structured reuse to visualization tasks. Default True."""
    return read_bool_env("CODE_REUSE_STRICT_VIS_ONLY", default=True)


def figure_reference_prompt_enabled() -> bool:
    """Inject reference-gallery context into plotting prompts. Default True."""
    return read_bool_env("FIGURE_REFERENCE_PROMPT_ENABLED", default=True)


def figure_design_principles_enabled() -> bool:
    """Append figure design principles to plotting guardrails. Default True."""
    return read_bool_env("FIGURE_DESIGN_PRINCIPLES_ENABLED", default=True)


def figure_visual_repair_pixel_upload_enabled() -> bool:
    """Send rendered figures to a multimodal model during visual repair. Default True."""
    return str(os.getenv("FIGURE_VISUAL_REPAIR_PIXEL_UPLOAD_ENABLED", "1")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
        "y",
    }


def figure_visual_repair_model() -> str:
    """Multimodal model used for visual repair. Default "qwen3.5-plus"."""
    return str(os.getenv("FIGURE_VISUAL_REPAIR_MODEL", "qwen3.5-plus") or "qwen3.5-plus").strip()


def figure_visual_repair_max_images() -> int:
    """Images uploaded per visual-repair round, clamped to [1, 10]. Default 3."""
    return max(1, min(10, read_positive_int_env("FIGURE_VISUAL_REPAIR_MAX_IMAGES") or 3))


__all__ = [name for name in dir() if not name.startswith("_") and callable(globals().get(name))]
