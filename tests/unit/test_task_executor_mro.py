"""P0-3 / C16: lock in which mixin provides each TaskExecutor entrypoint.

The ACPX and (now deleted) CrewAI coding mixins historically defined same-named
methods with conflicting semantics, so behavior silently depended on
TaskExecutor's base-class order. These assertions fail loudly if a duplicate
definition is reintroduced or the MRO changes.
"""

import unittest

from app.services.interpreter.execution.crewai_adapter import CrewAIAdapterMixin
from app.services.interpreter.execution.executor_workspace import (
    TaskExecutorWorkspaceMixin,
)
from app.services.interpreter.execution.task_executor import TaskExecutor
from app.services.interpreter.execution.task_executor_acpx import TaskExecutorACPXMixin
from app.services.interpreter.execution.task_executor_core import TaskExecutorCoreMixin


class TaskExecutorMROTests(unittest.TestCase):
    def test_backend_resolver_comes_from_acpx_mixin(self):
        self.assertIs(
            TaskExecutor._resolve_code_executor_backend,
            TaskExecutorACPXMixin._resolve_code_executor_backend,
        )

    def test_required_figure_paths_comes_from_acpx_mixin(self):
        self.assertIs(
            TaskExecutor._extract_required_figure_paths,
            TaskExecutorACPXMixin._extract_required_figure_paths,
        )

    def test_no_mixin_shadows_the_acpx_entrypoints(self):
        for mixin in (
            TaskExecutorWorkspaceMixin,
            CrewAIAdapterMixin,
            TaskExecutorCoreMixin,
        ):
            for name in ("_resolve_code_executor_backend", "_extract_required_figure_paths"):
                self.assertNotIn(
                    name,
                    vars(mixin),
                    f"{name} must not be redefined in {mixin.__name__}",
                )

    def test_workspace_and_adapter_members_resolve_to_their_mixins(self):
        cases = [
            ("_sync_workspace_artifacts_to_output", TaskExecutorWorkspaceMixin),
            ("_resolve_workspace_artifact_source", TaskExecutorWorkspaceMixin),
            ("_workspace_results_path", TaskExecutorWorkspaceMixin),
            ("_sanitize_workspace_prompt_text", TaskExecutorWorkspaceMixin),
            ("_build_crewai_llm", CrewAIAdapterMixin),
            ("_coerce_crewai_task_output_model", CrewAIAdapterMixin),
            ("_extract_crewai_output_text", CrewAIAdapterMixin),
            ("_build_code_execution_prompt", TaskExecutorCoreMixin),
            ("_resolve_analysis_contract", TaskExecutorCoreMixin),
            ("_build_code_exec_retry_guidance", TaskExecutorCoreMixin),
        ]
        for name, expected_owner in cases:
            with self.subTest(member=name):
                self.assertIs(
                    getattr(TaskExecutor, name),
                    getattr(expected_owner, name),
                    f"{name} should resolve to {expected_owner.__name__}",
                )

    def test_deleted_crewai_coding_mixin_is_gone(self):
        with self.assertRaises(ModuleNotFoundError):
            __import__("app.services.interpreter.execution.task_executor_crewai")


if __name__ == "__main__":
    unittest.main()
