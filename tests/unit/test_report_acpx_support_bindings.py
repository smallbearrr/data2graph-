"""Batch 9A: pure helpers moved out of the report and ACPX mixins.

Mirrors test_extracted_pure_helpers.py for the second extraction wave. The
binding assertions matter because a helper that fails to land at module level
still leaves a working-looking class (the extraction tooling produced exactly
that failure mode before it was guarded).
"""

import unittest

from app.services.interpreter.execution import acpx_support
from app.services.interpreter.execution.task_executor import TaskExecutor
from app.services.interpreter.execution.task_executor_acpx import TaskExecutorACPXMixin
from app.services.interpreter.report import chapter_support, outline_support
from app.services.interpreter.report.task_executor_report_chapter import (
    TaskExecutorReportChapterMixin,
)
from app.services.interpreter.report.task_executor_report_outline import (
    TaskExecutorReportOutlineMixin,
)


def _module_helpers(module):
    return [
        name
        for name in dir(module)
        if name.startswith("_") and not name.startswith("__") and callable(getattr(module, name))
    ]


class BindingTests(unittest.TestCase):
    CASES = [
        (outline_support, TaskExecutorReportOutlineMixin),
        (chapter_support, TaskExecutorReportChapterMixin),
        (acpx_support, TaskExecutorACPXMixin),
    ]

    def test_every_moved_helper_binds_to_its_module(self):
        checked = 0
        for module, mixin in self.CASES:
            for name in _module_helpers(module):
                checked += 1
                with self.subTest(module=module.__name__, helper=name):
                    self.assertIs(getattr(mixin, name), getattr(module, name))
                    self.assertIs(getattr(TaskExecutor, name), getattr(module, name))
        self.assertGreater(checked, 30)

    def test_helpers_that_could_not_be_extracted_stay_on_the_class(self):
        # These contain multi-line string literals, so they cannot be dedented
        # without altering the literal; they stay on their mixins by design.
        for name in (
            "_normalize_chapter_heading_levels",
            "_summarize_report_audits",
            "_render_report_judge_summary_markdown",
            "_figure_alias_tokens",
            "_critic_feedback_is_nonfatal_visual_revision",
        ):
            with self.subTest(helper=name):
                self.assertTrue(callable(getattr(TaskExecutor, name, None)))


class MovedHelperBehaviorTests(unittest.TestCase):
    def test_outline_helpers(self):
        e = TaskExecutor.__new__(TaskExecutor)
        self.assertTrue(e._infer_chapter_role("Results and discussion"))
        self.assertIs(e._coerce_bool("yes"), True)
        self.assertIs(e._coerce_bool("no"), False)
        self.assertEqual(e._prettify_figure_label("my_cool_figure.png"), "My Cool Figure")

    def test_chapter_helpers(self):
        e = TaskExecutor.__new__(TaskExecutor)
        self.assertEqual(
            e._chapter_notes_map([{"note_id": "a", "x": 1}]), {"a": {"note_id": "a", "x": 1}}
        )
        self.assertEqual(e._figure_format_priority("a.png"), 0)
        self.assertGreater(e._figure_format_priority("a.pdf"), 0)

    def test_acpx_helpers(self):
        e = TaskExecutor.__new__(TaskExecutor)
        self.assertIsInstance(e._normalize_acpx_payload_nulls({"summary": None}), dict)

    def test_prettify_figure_label_is_one_shared_object(self):
        # It used to be defined identically in both report mixins, so which one
        # won depended on the MRO.
        self.assertIs(chapter_support._prettify_figure_label, outline_support._prettify_figure_label)


if __name__ == "__main__":
    unittest.main()
