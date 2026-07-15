"""C14: the owner Protocols must stay in sync with the real host classes.

The Protocols are typing-only, so nothing checks them at runtime. These tests
assert that every member each Protocol declares actually exists on the class
that gets passed in as `owner` -- catching drift when a host method is renamed
or removed.
"""

import unittest

from app.services.interpreter import protocols
from app.services.interpreter.execution.plan_execute import PlanExecutorInterpreter
from app.services.interpreter.execution.task_executor import TaskExecutor
from app.services.interpreter.report.report_flow_service import ReportFlowService
from app.services.interpreter.report.report_render_service import ReportRenderService


_PROTOCOL_INTERNALS = {"_is_protocol", "_is_runtime_protocol", "_abc_impl"}


def _declared_members(proto):
    """Members a Protocol declares: annotated attributes + defined methods.

    __protocol_attrs__ is unusable here: with `from __future__ import
    annotations` the attribute declarations are annotations only, so it comes
    back empty and every assertion would vacuously pass.
    """
    members = set(getattr(proto, "__annotations__", {}))
    members |= {
        name
        for name in vars(proto)
        if not name.startswith("__") and name not in _PROTOCOL_INTERNALS
    }
    return members


class ProtocolHostConsistencyTests(unittest.TestCase):
    def _assert_host_satisfies(self, proto, host, *, allow_instance_attrs=()):
        missing = []
        for name in sorted(_declared_members(proto)):
            if name in allow_instance_attrs:
                continue
            if not hasattr(host, name):
                missing.append(name)
        self.assertEqual(
            missing,
            [],
            f"{host.__name__} is missing members declared by {proto.__name__}: {missing}",
        )

    def test_plan_node_execution_owner_matches_plan_executor(self):
        self._assert_host_satisfies(
            protocols.PlanNodeExecutionOwner,
            PlanExecutorInterpreter,
            # set in __init__, not visible on the class object
            allow_instance_attrs={
                "tree",
                "task_executor",
                "_all_generated_files",
                "_node_status",
                "_node_records",
                "_execution_state_lock",
                "_artifact_scan_lock",
            },
        )

    def test_task_executor_owner_protocols_match_task_executor(self):
        for proto in (
            protocols.InfoGatheringOwner,
            protocols.ReportExecutionOwner,
            protocols.NodeExecutionOwner,
            protocols.ReportArtifactOwner,
            protocols.ReportFlowOwner,
            protocols.ReportRenderOwner,
        ):
            self._assert_host_satisfies(
                proto,
                TaskExecutor,
                allow_instance_attrs={
                    "evidence_store",
                    "readme_path_hints",
                    "_data_fingerprint",
                    "code_executor_backend",
                    "output_dir",
                    "report_judge_service",
                    "llm_service",
                },
            )

    def test_report_service_like_protocols_match_services(self):
        self._assert_host_satisfies(protocols.ReportFlowServiceLike, ReportFlowService)
        self._assert_host_satisfies(protocols.ReportRenderServiceLike, ReportRenderService)


if __name__ == "__main__":
    unittest.main()
