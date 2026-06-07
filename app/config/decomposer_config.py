from __future__ import annotations

from .runtime import DecomposerSettings, get_runtime_config


def get_decomposer_settings() -> DecomposerSettings:
    return get_runtime_config().decomposer
