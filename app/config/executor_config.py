from __future__ import annotations

from .runtime import ExecutorSettings, get_runtime_config


def get_executor_settings() -> ExecutorSettings:
    return get_runtime_config().executor


__all__ = ['ExecutorSettings', 'get_executor_settings']
