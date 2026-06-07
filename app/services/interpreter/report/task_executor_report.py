from __future__ import annotations

from app.services.interpreter.report.task_executor_report_artifacts import TaskExecutorReportArtifactsMixin
from app.services.interpreter.report.task_executor_report_chapter import TaskExecutorReportChapterMixin
from app.services.interpreter.report.task_executor_report_outline import TaskExecutorReportOutlineMixin


class TaskExecutorReportMixin(
    TaskExecutorReportArtifactsMixin,
    TaskExecutorReportChapterMixin,
    TaskExecutorReportOutlineMixin,
):
    """Composed report pipeline mixin for TaskExecutor."""

