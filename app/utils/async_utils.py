"""Helpers for bridging sync entrypoints and coroutines."""

from __future__ import annotations

import asyncio
from typing import Any, Coroutine


def run_coro_blocking(coro: Coroutine[Any, Any, Any], *, operation: str) -> Any:
    """Run a coroutine to completion from synchronous code.

    Unlike a bare asyncio.run(), this fails with a clear, actionable message
    when called from a thread that already runs an event loop (FastAPI,
    Streamlit, Jupyter, ...), instead of a generic RuntimeError deep inside
    asyncio internals.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    coro.close()
    raise RuntimeError(
        f"{operation} cannot be started from inside a running event loop; "
        "call it from a worker thread or use the async API instead."
    )
