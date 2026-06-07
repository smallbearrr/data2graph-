from __future__ import annotations

from typing import Any

from crewai import Agent, Crew, Process, Task  # type: ignore
from crewai.tools import BaseTool  # type: ignore


class FlowBase:
    def kickoff(self, *args: Any, **kwargs: Any) -> Any:
        if hasattr(self, "run"):
            return self.run(*args, **kwargs)
        raise NotImplementedError("FlowBase requires run() or kickoff().")

    @property
    def state(self) -> Any:
        return getattr(self, "_state", None)

    @state.setter
    def state(self, value: Any) -> None:
        self._state = value
