"""Batch 9A: pure helpers moved out of TaskExecutorCoreMixin.

Two things are locked in here:
1. Every moved helper still resolves through the TaskExecutor surface (the
   class keeps `_x = staticmethod(module.x)` bindings, so the historical
   self._x(...) call sites must keep working).
2. The functions behave the same after the move. During the extraction three
   real breakages slipped past the existing suite -- a leftover
   TaskExecutorCoreMixin.* reference and two missing imports (json/Set, re) --
   because no test exercised those branches. These tests cover them.
"""

import unittest

from app.services.interpreter.execution import (
    error_classification,
    metric_plan_support,
    plot_inference,
    visual_repair_support,
)
from app.services.interpreter.execution.task_executor import TaskExecutor
from app.services.interpreter.execution.task_executor_types import (
    ExecutionErrorCategory,
    RetryAction,
    TaskExecutionPolicy,
)


def _executor():
    return TaskExecutor.__new__(TaskExecutor)


class BindingTests(unittest.TestCase):
    def test_moved_helpers_bind_to_their_modules(self):
        cases = [
            (error_classification, ["_parse_error_category_token", "_classify_execution_error_text",
                                    "_decide_retry_action", "_clamp_timeout_seconds",
                                    "_next_timeout_from_ladder"]),
            (plot_inference, ["_text_has_any", "_scientific_color_style_contract",
                              "_normalize_complex_visual_type", "_infer_complex_visual_type",
                              "_complex_visual_goal", "_plot_family_for_complex_visual_type",
                              "_complex_visual_contract_block", "_looks_like_plotting_task_text",
                              "_infer_plot_family", "_infer_plot_goal",
                              "_infer_visualization_role", "_normalize_figure_budget"]),
            (metric_plan_support, ["_extract_metric_names", "_is_metric_task_generic",
                                   "_infer_metric_family", "_build_metric_input_signature",
                                   "_metric_plan_to_prompt_block",
                                   "_code_contains_metric_recompute_signal"]),
            (visual_repair_support, ["_visual_repair_is_raster_image",
                                     "_build_figure_critic_retry_guidance",
                                     "_looks_like_visual_quality_audit_task_text"]),
        ]
        for module, names in cases:
            for name in names:
                with self.subTest(module=module.__name__, helper=name):
                    self.assertIs(getattr(TaskExecutor, name), getattr(module, name))


class ErrorClassificationTests(unittest.TestCase):
    def test_classification_through_executor(self):
        e = _executor()
        self.assertEqual(
            e._classify_execution_error_text(status="timeout", error_text=""),
            ExecutionErrorCategory.TIMEOUT,
        )
        self.assertEqual(
            e._classify_execution_error_text(status="failed", error_text="SyntaxError: bad"),
            ExecutionErrorCategory.SYNTAX,
        )

    def test_category_token_and_timeouts(self):
        e = _executor()
        self.assertEqual(e._parse_error_category_token("timeout_error"), ExecutionErrorCategory.TIMEOUT)
        self.assertIsNone(e._parse_error_category_token("not_a_category"))
        self.assertEqual(e._clamp_timeout_seconds(50, lower=60, upper=600), 60)
        self.assertEqual(e._clamp_timeout_seconds(9000, lower=60, upper=600), 600)
        self.assertEqual(e._next_timeout_from_ladder(120, [120, 240]), 240)

    def test_retry_decision(self):
        e = _executor()
        policy = TaskExecutionPolicy(max_attempts=5, max_fix_attempts=2)
        self.assertEqual(
            e._decide_retry_action(
                policy=policy,
                category=ExecutionErrorCategory.PERMISSION,
                attempt=1,
                has_rethink_handler=True,
            ),
            RetryAction.STOP,
        )


class PlotInferenceTests(unittest.TestCase):
    def test_plot_family_simple_and_complex_branch(self):
        e = _executor()
        self.assertEqual(
            e._infer_plot_family(task_title="volcano plot", task_description="", subtask_results=""),
            "volcano",
        )
        # regression: this branch called through a class-qualified reference that
        # the extraction had left dangling (NameError at runtime).
        self.assertTrue(
            e._infer_plot_family(
                task_title="sankey diagram of flows", task_description="", subtask_results=""
            )
        )

    def test_complex_visual_helpers(self):
        e = _executor()
        self.assertEqual(e._normalize_complex_visual_type("sankey"), "sankey")
        self.assertIsNotNone(e._infer_complex_visual_type("draw a chord diagram"))
        self.assertTrue(e._plot_family_for_complex_visual_type("sankey"))
        self.assertIsInstance(e._complex_visual_goal("sankey"), str)
        self.assertIsInstance(
            e._complex_visual_contract_block(
                complex_visual_type="sankey",
                complex_visual_required=True,
                complex_visual_rationale="reason",
            ),
            str,
        )

    def test_goal_role_budget_and_text_helpers(self):
        e = _executor()
        self.assertTrue(e._infer_plot_goal(plot_family="comparison", task_title="compare", task_description=""))
        self.assertIsNotNone(
            e._infer_visualization_role(task_title="x", task_description="", plot_family="comparison")
        )
        self.assertEqual(e._normalize_figure_budget("3"), 3)
        self.assertTrue(e._text_has_any("draw a plot", ("plot",)))
        self.assertIsInstance(e._scientific_color_style_contract(), str)
        self.assertIn(
            e._looks_like_plotting_task_text(task_title="plot a heatmap", task_description=""),
            (True, False),
        )


class MetricPlanSupportTests(unittest.TestCase):
    def test_metric_names_and_family(self):
        e = _executor()
        names = e._extract_metric_names("compute ARI and NMI", "")
        self.assertIn("ari", names)
        self.assertIn("nmi", names)
        self.assertTrue(e._infer_metric_family(names))

    def test_signature_and_prompt_block_need_json(self):
        # regression: json/Set imports were dropped during extraction
        e = _executor()
        signature = e._build_metric_input_signature(["ari"], ["a.csv"])
        self.assertIsInstance(signature, str)
        self.assertTrue(signature)
        self.assertIsInstance(e._metric_plan_to_prompt_block({"metrics": ["ari"]}), str)


class VisualRepairSupportTests(unittest.TestCase):
    def test_raster_and_guidance(self):
        e = _executor()
        self.assertTrue(e._visual_repair_is_raster_image("a/b.png"))
        self.assertFalse(e._visual_repair_is_raster_image("a/b.csv"))
        self.assertIsInstance(
            e._build_figure_critic_retry_guidance(
                {"critic_issues": ["x"], "revised_plot_spec": "y"}
            ),
            str,
        )

    def test_visual_audit_text_needs_re(self):
        # regression: the re import was dropped during extraction
        e = _executor()
        self.assertIn(
            e._looks_like_visual_quality_audit_task_text("generate a figure and audit it"),
            (True, False),
        )


if __name__ == "__main__":
    unittest.main()
