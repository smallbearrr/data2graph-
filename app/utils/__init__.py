"""Common utility modules for the application."""

from .env_utils import (
    read_bool_env,
    read_env_raw,
    read_float_env,
    read_fraction_env,
    read_int_env,
    read_positive_int_env,
)
from .text_utils import (
    extract_json_object,
    normalize_whitespace,
    stable_note_id,
    summarize_text_to_limit,
    trim_text,
    truncate_text,
    uniq_str_list,
)
from .type_utils import (
    coerce_bool,
    coerce_int,
    is_numeric,
    safe_dict_get,
    to_float,
)


def parse_json_obj(raw: str) -> dict:
    """Parse JSON object from string, extracting first object if needed.
    
    Args:
        raw: Input string potentially containing JSON.
        
    Returns:
        Parsed dictionary.
        
    Raises:
        ValueError: If no valid JSON object found.
    """
    result = extract_json_object(raw)
    if result is None:
        raise ValueError(f"No valid JSON object found in input: {raw[:100]}...")
    return result


def run_async(coro):
    """Run async coroutine synchronously.
    
    Args:
        coro: Async coroutine to run.
        
    Returns:
        Coroutine result.
    """
    import asyncio
    import queue
    import threading
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            result_queue: "queue.Queue[tuple[bool, object]]" = queue.Queue(maxsize=1)

            def _runner() -> None:
                try:
                    result_queue.put((True, asyncio.run(coro)))
                except Exception as exc:  # pragma: no cover - propagated below
                    result_queue.put((False, exc))

            thread = threading.Thread(target=_runner, daemon=True)
            thread.start()
            ok, payload = result_queue.get()
            thread.join()
            if ok:
                return payload
            raise payload  # type: ignore[misc]
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


__all__ = [
    # env_utils
    'read_bool_env',
    'read_env_raw',
    'read_float_env',
    'read_fraction_env',
    'read_int_env',
    'read_positive_int_env',
    # text_utils
    'extract_json_object',
    'normalize_whitespace',
    'stable_note_id',
    'summarize_text_to_limit',
    'trim_text',
    'truncate_text',
    'uniq_str_list',
    # type_utils
    'coerce_bool',
    'coerce_int',
    'is_numeric',
    'safe_dict_get',
    'to_float',
    # compatibility
    'parse_json_obj',
    'run_async',
]
