"""P0-5: layered execution must work from inside an already-running event loop."""

import asyncio
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.services.interpreter.execution.plan_execute import PlanExecutorInterpreter
from app.services.interpreter.execution.plan_execute_models import NodeExecutionStatus
from app.utils.async_utils import run_coro_blocking


def _bare_executor(node_ids):
    executor = PlanExecutorInterpreter.__new__(PlanExecutorInterpreter)
    executor.plan_id = 1
    executor.tree = SimpleNamespace(
        nodes={i: SimpleNamespace(id=i, name=f"node {i}") for i in node_ids}
    )
    executor._node_status = {i: NodeExecutionStatus.PENDING for i in node_ids}
    executor._node_records = {}
    executor._execution_state_lock = threading.RLock()
    return executor


class LayerExecutionEventLoopTests(unittest.TestCase):
    def test_run_layer_nodes_inside_running_event_loop(self):
        node_ids = [1, 2, 3]
        executor = _bare_executor(node_ids)
        executed = []

        def _fake_execute(node_id, *, force_task_type_override=None):
            executed.append(int(node_id))
            executor._set_node_status(int(node_id), NodeExecutionStatus.COMPLETED)

        async def _within_loop():
            with patch.object(executor, "_analysis_layer_concurrency", return_value=2), \
                    patch.object(executor, "_execute_single_node", side_effect=_fake_execute):
                return executor._run_layer_nodes(node_ids)

        results = asyncio.run(_within_loop())
        self.assertEqual(sorted(executed), node_ids)
        self.assertTrue(all(results[i] for i in node_ids))

    def test_run_layer_nodes_marks_failure_on_unhandled_exception(self):
        executor = _bare_executor([1])

        def _boom(node_id, *, force_task_type_override=None):
            raise RuntimeError("unexpected")

        with patch.object(executor, "_analysis_layer_concurrency", return_value=1), \
                patch.object(executor, "_execute_single_node", side_effect=_boom):
            executor._run_layer_nodes([1])
        self.assertEqual(executor._get_node_status(1), NodeExecutionStatus.FAILED)


class RunCoroBlockingTests(unittest.TestCase):
    def test_runs_outside_event_loop(self):
        async def _coro():
            return 42

        self.assertEqual(run_coro_blocking(_coro(), operation="test"), 42)

    def test_raises_clear_error_inside_event_loop(self):
        async def _coro():
            return 42

        async def _outer():
            run_coro_blocking(_coro(), operation="test op")

        with self.assertRaises(RuntimeError) as ctx:
            asyncio.run(_outer())
        self.assertIn("test op", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
