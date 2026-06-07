from __future__ import annotations

from app.config.runtime import get_runtime_config


def _read_verbose_flag() -> bool:
    return bool(get_runtime_config().crewai_verbose)


__all__ = ["_read_verbose_flag"]
