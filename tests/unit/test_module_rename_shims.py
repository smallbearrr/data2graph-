"""C17: the misspelled task_executer paths must keep working after the rename."""

import unittest


class TaskExecutorShimTests(unittest.TestCase):
    def test_execution_shim_reexports_the_same_objects(self):
        from app.services.interpreter.execution import task_executer as shim
        from app.services.interpreter.execution import task_executor as real

        for name in ("TaskExecutor", "TaskExecutionResult", "TaskType", "execute_task"):
            with self.subTest(symbol=name):
                self.assertIs(getattr(shim, name), getattr(real, name))

    def test_prompts_shim_reexports_the_same_objects(self):
        from app.services.interpreter.prompts import task_executer as shim
        from app.services.interpreter.prompts import task_executor as real

        for name in (
            "TEXT_TASK_PROMPT_TEMPLATE",
            "TASK_TYPE_SYSTEM_PROMPT",
            "INFO_GATHERING_SYSTEM_PROMPT",
        ):
            with self.subTest(symbol=name):
                self.assertIs(getattr(shim, name), getattr(real, name))

    def test_package_reexports_point_at_the_real_module(self):
        from app.services.interpreter import TaskExecutor as from_package
        from app.services.interpreter.execution import TaskExecutor as from_subpackage
        from app.services.interpreter.execution.task_executor import TaskExecutor

        self.assertIs(from_package, TaskExecutor)
        self.assertIs(from_subpackage, TaskExecutor)


if __name__ == "__main__":
    unittest.main()
