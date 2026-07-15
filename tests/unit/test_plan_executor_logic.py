"""Pure-logic unit tests for PlanExecutorInterpreter helpers (no DB / no LLM)."""

import unittest
from types import SimpleNamespace

from app.services.interpreter.execution.plan_execute import PlanExecutorInterpreter


def _node(node_id, *, task_type="analysis", layer_index=0, position=0, dependencies=None):
    return SimpleNamespace(
        id=node_id,
        metadata={"task_type": task_type},
        layer_index=layer_index,
        depth=layer_index,
        position=position,
        dependencies=dependencies or [],
    )


def _executor_with_nodes(nodes):
    executor = PlanExecutorInterpreter.__new__(PlanExecutorInterpreter)
    executor.tree = SimpleNamespace(nodes=nodes)
    return executor


class DependencyTopoOrderTests(unittest.TestCase):
    def test_linear_chain_orders_dependencies_first(self):
        nodes = {
            1: _node(1),
            2: _node(2, dependencies=[1]),
            3: _node(3, dependencies=[2]),
        }
        self.assertEqual(PlanExecutorInterpreter._dependency_topo_order(nodes), [1, 2, 3])

    def test_diamond_dependencies_respect_partial_order(self):
        nodes = {
            1: _node(1),
            2: _node(2, dependencies=[1]),
            3: _node(3, dependencies=[1]),
            4: _node(4, dependencies=[2, 3]),
        }
        order = PlanExecutorInterpreter._dependency_topo_order(nodes)
        self.assertEqual(sorted(order), [1, 2, 3, 4])
        self.assertLess(order.index(1), order.index(2))
        self.assertLess(order.index(1), order.index(3))
        self.assertLess(order.index(2), order.index(4))
        self.assertLess(order.index(3), order.index(4))

    def test_no_dependencies_returns_none(self):
        nodes = {1: _node(1), 2: _node(2)}
        self.assertIsNone(PlanExecutorInterpreter._dependency_topo_order(nodes))

    def test_cycle_raises_value_error(self):
        nodes = {
            1: _node(1, dependencies=[2]),
            2: _node(2, dependencies=[1]),
        }
        with self.assertRaises(ValueError):
            PlanExecutorInterpreter._dependency_topo_order(nodes)

    def test_unknown_dependency_ids_are_ignored(self):
        nodes = {
            1: _node(1, dependencies=[99]),
            2: _node(2, dependencies=[1]),
        }
        self.assertEqual(PlanExecutorInterpreter._dependency_topo_order(nodes), [1, 2])


class AnalysisLayerTests(unittest.TestCase):
    def test_layers_group_by_layer_index_and_exclude_report(self):
        executor = _executor_with_nodes({
            1: _node(1, layer_index=0, position=1),
            2: _node(2, layer_index=0, position=0),
            3: _node(3, layer_index=1),
            4: _node(4, task_type="report", layer_index=2),
        })
        layers = executor._build_analysis_layers()
        self.assertEqual(list(layers.keys()), [0, 1])
        self.assertEqual(layers[0], [2, 1])  # sorted by position, then id
        self.assertEqual(layers[1], [3])

    def test_detect_report_node_picks_last_report_candidate(self):
        executor = _executor_with_nodes({
            1: _node(1, layer_index=0),
            2: _node(2, task_type="report", layer_index=1),
            3: _node(3, task_type="report", layer_index=2),
        })
        self.assertEqual(executor._detect_report_node_id(), 3)

    def test_detect_report_node_returns_none_without_report(self):
        executor = _executor_with_nodes({1: _node(1), 2: _node(2)})
        self.assertIsNone(executor._detect_report_node_id())


if __name__ == "__main__":
    unittest.main()
