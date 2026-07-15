"""P0-4: concurrent access to shared execution state must stay consistent."""

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from app.services.interpreter.execution.plan_execute import PlanExecutorInterpreter
from app.services.interpreter.execution.plan_execute_models import (
    NodeExecutionRecord,
    NodeExecutionStatus,
)


def _bare_executor(node_count):
    executor = PlanExecutorInterpreter.__new__(PlanExecutorInterpreter)
    executor.tree = SimpleNamespace(
        nodes={i: SimpleNamespace(id=i, name=f"node {i}") for i in range(1, node_count + 1)}
    )
    executor._node_status = {}
    executor._node_records = {}
    executor._execution_state_lock = threading.RLock()
    return executor


class ExecutionStateThreadSafetyTests(unittest.TestCase):
    def test_concurrent_state_transitions_keep_counts_consistent(self):
        node_count = 32
        executor = _bare_executor(node_count)
        executor._initialize_node_status()

        def _run_node(node_id):
            self.assertEqual(executor._get_node_status(node_id), NodeExecutionStatus.PENDING)
            executor._set_node_status(node_id, NodeExecutionStatus.RUNNING)
            record = NodeExecutionRecord(
                node_id=node_id,
                node_name=f"node {node_id}",
                status=NodeExecutionStatus.COMPLETED,
            )
            final = (
                NodeExecutionStatus.COMPLETED
                if node_id % 4 != 0
                else NodeExecutionStatus.FAILED
            )
            executor._set_node_state(node_id, status=final, record=record)
            return node_id

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_run_node, range(1, node_count + 1)))

        self.assertEqual(sorted(results), list(range(1, node_count + 1)))
        statuses = executor._node_status_snapshot()
        completed = sum(1 for s in statuses.values() if s == NodeExecutionStatus.COMPLETED)
        failed = sum(1 for s in statuses.values() if s == NodeExecutionStatus.FAILED)
        self.assertEqual(completed + failed, node_count)
        self.assertEqual(failed, node_count // 4)
        self.assertEqual(len(executor._node_records_snapshot()), node_count)

    def test_snapshots_are_copies(self):
        executor = _bare_executor(2)
        executor._initialize_node_status()
        snapshot = executor._node_status_snapshot()
        snapshot[1] = NodeExecutionStatus.FAILED
        self.assertEqual(executor._get_node_status(1), NodeExecutionStatus.PENDING)


if __name__ == "__main__":
    unittest.main()
