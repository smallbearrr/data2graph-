"""Deprecated module path (misspelled). Use task_executor instead.

Kept so external scripts importing the old path keep working; will be removed
once no callers remain.
"""

from app.services.interpreter.execution.task_executor import (  # noqa: F401
    TaskExecutionResult,
    TaskExecutor,
    TaskType,
    execute_task,
)

__all__ = ["TaskExecutor", "TaskExecutionResult", "TaskType", "execute_task"]
