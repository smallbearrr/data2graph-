from __future__ import annotations

from .runtime import SearchSettings, get_runtime_config, reset_runtime_config_cache


def get_search_settings() -> SearchSettings:
    return get_runtime_config().search


def reset_search_settings_cache() -> None:
    reset_runtime_config_cache()
