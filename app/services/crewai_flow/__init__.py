from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_RUNTIME_ROOT = _PROJECT_ROOT / ".runtime"
_HOME = Path.home()

if not os.access(_HOME, os.W_OK):
    os.environ.setdefault("DATA2GRAPH_ORIGINAL_HOME", str(_HOME))
    os.environ["HOME"] = str((_RUNTIME_ROOT / "home").resolve())

os.environ.setdefault("XDG_DATA_HOME", str((_RUNTIME_ROOT / "xdg").resolve()))
os.environ.setdefault("CREWAI_STORAGE_DIR", str((_RUNTIME_ROOT / "crewai").resolve()))
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_DISABLE_TRACKING", "true")

if TYPE_CHECKING:
    from .app_flow import AppFlow, AppFlowState
    from .execution_flow import ExecutionFlow, ReportOnlyFlow
    from .state import DagExecutionState

__all__ = ["AppFlow", "AppFlowState", "ExecutionFlow", "ReportOnlyFlow", "DagExecutionState"]


def __getattr__(name: str):
    if name in {"AppFlow", "AppFlowState"}:
        from .app_flow import AppFlow, AppFlowState

        return {"AppFlow": AppFlow, "AppFlowState": AppFlowState}[name]
    if name in {"ExecutionFlow", "ReportOnlyFlow"}:
        from .execution_flow import ExecutionFlow, ReportOnlyFlow

        return {"ExecutionFlow": ExecutionFlow, "ReportOnlyFlow": ReportOnlyFlow}[name]
    if name == "DagExecutionState":
        from .state import DagExecutionState

        return DagExecutionState
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
