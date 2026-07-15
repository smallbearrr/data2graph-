"""P0-3: lock in which mixin provides backend resolution and figure-path extraction.

The ACPX and CrewAI mixins historically defined same-named methods with
conflicting semantics; behavior silently depended on TaskExecutor's base-class
order. These assertions fail loudly if a duplicate definition is reintroduced
or the MRO changes.
"""

import unittest

from app.services.interpreter.execution.task_executer import TaskExecutor
from app.services.interpreter.execution.task_executor_acpx import TaskExecutorACPXMixin
from app.services.interpreter.execution.task_executor_crewai import (
    TaskExecutorCrewAICodingMixin,
)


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

    def test_crewai_mixin_does_not_shadow_acpx_entrypoints(self):
        for name in ("_resolve_code_executor_backend", "_extract_required_figure_paths"):
            self.assertNotIn(
                name,
                vars(TaskExecutorCrewAICodingMixin),
                f"{name} must not be redefined in TaskExecutorCrewAICodingMixin",
            )


if __name__ == "__main__":
    unittest.main()
