"""C15: env_flags accessors must read live env and keep their documented defaults.

The defaults here are transcribed from the call sites the accessors replaced;
a diff in this table is a behavior change, not a test bug.
"""

import os
import unittest
from contextlib import contextmanager

from app.config import env_flags


@contextmanager
def _env(**values):
    previous = {name: os.environ.get(name) for name in values}
    try:
        for name, value in values.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


class EnvFlagDefaultsTests(unittest.TestCase):
    """Each entry: accessor, env var, expected default when unset."""

    CASES = [
        (env_flags.skip_llm_compression, "PLAN_EXECUTOR_SKIP_LLM_COMPRESSION", True),
        (env_flags.trim_llm_max_input_chars, "TRIM_LLM_MAX_INPUT_CHARS", 180000),
        (env_flags.evidence_persist_enabled, "PLAN_EXECUTOR_EVIDENCE_PERSIST_ENABLED", True),
        (env_flags.skip_non_code_nodes, "PLAN_EXEC_SKIP_NON_CODE_NODES", False),
        (env_flags.auto_derive_structured_figures, "PLAN_AUTO_DERIVE_STRUCTURED_FIGURES", True),
        (env_flags.evidence_dep_context_card_limit, "EVIDENCE_DEP_CONTEXT_CARD_LIMIT", 20),
        (env_flags.analysis_executor_backend, "ANALYSIS_EXECUTOR_BACKEND", "acpx"),
        (env_flags.acpx_fast_visualization, "ACPX_FAST_VISUALIZATION", False),
        (env_flags.acpx_max_turns, "ACPX_MAX_TURNS", 24),
        (env_flags.acpx_model, "ACPX_MODEL", None),
        (env_flags.acpx_allowed_tools, "ACPX_ALLOWED_TOOLS", None),
        (env_flags.code_exec_timeout_ladder, "CODE_EXEC_TIMEOUT_LADDER", "120,240,360,600"),
        (env_flags.code_exec_timeout_default_sec, "CODE_EXEC_TIMEOUT_DEFAULT_SEC", 120),
        (env_flags.code_exec_timeout_max_sec, "CODE_EXEC_TIMEOUT_MAX_SEC", None),
        (env_flags.code_exec_background_threshold_sec, "CODE_EXEC_BACKGROUND_THRESHOLD_SEC", 900),
        (env_flags.code_exec_allow_background, "CODE_EXEC_ALLOW_BACKGROUND", True),
        (env_flags.code_exec_timeout_confirm_mode, "CODE_EXEC_TIMEOUT_CONFIRM_MODE", "llm_plus_system"),
        (env_flags.crewai_code_timeout_sec, "CREWAI_CODE_TIMEOUT", 90),
        (env_flags.crewai_code_max_attempts, "CREWAI_CODE_MAX_ATTEMPTS", 2),
        (env_flags.task_retry_max_attempts, "TASK_RETRY_MAX_ATTEMPTS", None),
        (env_flags.task_retry_max_fix_attempts, "TASK_RETRY_MAX_FIX_ATTEMPTS", None),
        (env_flags.figure_critic_max_repairs, "FIGURE_CRITIC_MAX_REPAIRS", None),
        (env_flags.info_gather_reuse_evidence, "INFO_GATHER_REUSE_EVIDENCE", True),
        (env_flags.info_gather_reuse_top_k, "INFO_GATHER_REUSE_TOP_K", 8),
        (env_flags.info_gather_max_files_from_bundles, "INFO_GATHER_MAX_FILES_FROM_BUNDLES", 20),
        (env_flags.info_gather_reuse_min_similarity, "INFO_GATHER_REUSE_MIN_SIMILARITY", 0.65),
        (env_flags.info_gather_bootstrap_local_cards, "INFO_GATHER_BOOTSTRAP_LOCAL_CARDS", True),
        (env_flags.info_gather_local_card_max_files, "INFO_GATHER_LOCAL_CARD_MAX_FILES", 1200),
        (env_flags.info_gather_bundle_max_files, "INFO_GATHER_BUNDLE_MAX_FILES", 60),
        (env_flags.info_gather_bundle_max_count, "INFO_GATHER_BUNDLE_MAX_COUNT", 80),
        (env_flags.info_gather_manifest_top_dirs, "INFO_GATHER_MANIFEST_TOP_DIRS", 30),
        (env_flags.info_gather_shared_card_limit, "INFO_GATHER_SHARED_CARD_LIMIT", 10),
        (env_flags.info_gather_shared_max_chars, "INFO_GATHER_SHARED_MAX_CHARS", 12000),
        (env_flags.readme_glossary_card_enabled, "README_GLOSSARY_CARD_ENABLED", True),
        (env_flags.readme_glossary_max_entries, "README_GLOSSARY_MAX_ENTRIES", 120),
        (env_flags.code_reuse_strict_vis_only, "CODE_REUSE_STRICT_VIS_ONLY", True),
        (env_flags.figure_reference_prompt_enabled, "FIGURE_REFERENCE_PROMPT_ENABLED", True),
        (env_flags.figure_design_principles_enabled, "FIGURE_DESIGN_PRINCIPLES_ENABLED", True),
        (env_flags.figure_visual_repair_pixel_upload_enabled, "FIGURE_VISUAL_REPAIR_PIXEL_UPLOAD_ENABLED", True),
        (env_flags.figure_visual_repair_model, "FIGURE_VISUAL_REPAIR_MODEL", "qwen3.5-plus"),
        (env_flags.figure_visual_repair_max_images, "FIGURE_VISUAL_REPAIR_MAX_IMAGES", 3),
        (env_flags.skip_text_nodes, "PLAN_EXEC_SKIP_TEXT_NODES", None),
        (env_flags.acpx_layer_concurrency, "PLAN_EXECUTOR_ACPX_CONCURRENCY", None),
        (env_flags.acpx_agent, "ACPX_AGENT", ""),
        (env_flags.acpx_timeout_sec, "ACPX_TIMEOUT_SEC", None),
    ]

    def test_documented_defaults_when_unset(self):
        for accessor, name, expected in self.CASES:
            with self.subTest(flag=name):
                with _env(**{name: None}):
                    if name == "ANALYSIS_EXECUTOR_BACKEND":
                        # falls back to CODE_EXECUTOR_BACKEND before its own default
                        with _env(CODE_EXECUTOR_BACKEND=None):
                            self.assertEqual(accessor(), expected)
                        continue
                    self.assertEqual(accessor(), expected)


class EnvFlagReadsLiveEnvTests(unittest.TestCase):
    def test_accessors_are_not_cached(self):
        with _env(ACPX_MAX_TURNS="7"):
            self.assertEqual(env_flags.acpx_max_turns(), 7)
        with _env(ACPX_MAX_TURNS="9"):
            self.assertEqual(env_flags.acpx_max_turns(), 9)

    def test_skip_llm_compression_toggles(self):
        with _env(PLAN_EXECUTOR_SKIP_LLM_COMPRESSION="false"):
            self.assertFalse(env_flags.skip_llm_compression())
        with _env(PLAN_EXECUTOR_SKIP_LLM_COMPRESSION="true"):
            self.assertTrue(env_flags.skip_llm_compression())


class EnvFlagEdgeCaseTests(unittest.TestCase):
    def test_acpx_layer_concurrency_ignores_invalid(self):
        with _env(PLAN_EXECUTOR_ACPX_CONCURRENCY="abc"):
            self.assertIsNone(env_flags.acpx_layer_concurrency())
        with _env(PLAN_EXECUTOR_ACPX_CONCURRENCY="0"):
            self.assertEqual(env_flags.acpx_layer_concurrency(), 1)
        with _env(PLAN_EXECUTOR_ACPX_CONCURRENCY="4"):
            self.assertEqual(env_flags.acpx_layer_concurrency(), 4)

    def test_skip_text_nodes_distinguishes_unset_from_false(self):
        with _env(PLAN_EXEC_SKIP_TEXT_NODES=None):
            self.assertIsNone(env_flags.skip_text_nodes())
        with _env(PLAN_EXEC_SKIP_TEXT_NODES="0"):
            self.assertIs(env_flags.skip_text_nodes(), False)
        with _env(PLAN_EXEC_SKIP_TEXT_NODES="1"):
            self.assertIs(env_flags.skip_text_nodes(), True)

    def test_min_similarity_is_clamped(self):
        with _env(INFO_GATHER_REUSE_MIN_SIMILARITY="5"):
            self.assertEqual(env_flags.info_gather_reuse_min_similarity(), 1.0)
        with _env(INFO_GATHER_REUSE_MIN_SIMILARITY="-2"):
            self.assertEqual(env_flags.info_gather_reuse_min_similarity(), 0.0)
        with _env(INFO_GATHER_REUSE_MIN_SIMILARITY="bogus"):
            self.assertEqual(env_flags.info_gather_reuse_min_similarity(), 0.65)

    def test_visual_repair_max_images_is_clamped(self):
        with _env(FIGURE_VISUAL_REPAIR_MAX_IMAGES="99"):
            self.assertEqual(env_flags.figure_visual_repair_max_images(), 10)

    def test_workspace_directory_uses_caller_default(self):
        with _env(CREWAI_CODE_WORKSPACE_DIRECTORY=None):
            self.assertEqual(env_flags.crewai_code_workspace_directory("/fallback"), "/fallback")
        with _env(CREWAI_CODE_WORKSPACE_DIRECTORY="  /custom  "):
            self.assertEqual(env_flags.crewai_code_workspace_directory("/fallback"), "/custom")

    def test_backend_falls_back_to_legacy_variable(self):
        with _env(ANALYSIS_EXECUTOR_BACKEND=None, CODE_EXECUTOR_BACKEND="acpx:opencode"):
            self.assertEqual(env_flags.analysis_executor_backend(), "acpx:opencode")


if __name__ == "__main__":
    unittest.main()
