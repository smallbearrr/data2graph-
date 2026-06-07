from __future__ import annotations

from .runtime import GraphRAGSettings, get_runtime_config, reset_runtime_config_cache


def get_graph_rag_settings() -> GraphRAGSettings:
    return get_runtime_config().graph_rag


def reset_graph_rag_settings_cache() -> None:
    reset_runtime_config_cache()
