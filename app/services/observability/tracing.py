from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any, Dict, Iterator, Optional

_TRACE_CONTEXT: ContextVar[Dict[str, Any]] = ContextVar('trace_context', default={})


def new_trace_id(prefix: str = 'trace') -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def new_attempt_id(prefix: str = 'attempt') -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def current_trace_context() -> Dict[str, Any]:
    return dict(_TRACE_CONTEXT.get() or {})


def bind_trace(payload: Optional[Dict[str, Any]] = None, **extra: Any) -> Dict[str, Any]:
    data = current_trace_context()
    if payload:
        data.update(dict(payload))
    data.update({key: value for key, value in extra.items() if value is not None})
    return data


@contextmanager
def trace_context(*, trace_id: Optional[str] = None, attempt_id: Optional[str] = None, span: Optional[str] = None, **extra: Any) -> Iterator[Dict[str, Any]]:
    parent = current_trace_context()
    payload = dict(parent)
    if trace_id is not None:
        payload['trace_id'] = trace_id
    if attempt_id is not None:
        payload['attempt_id'] = attempt_id
    if span is not None:
        payload['span'] = span
    payload.update({key: value for key, value in extra.items() if value is not None})
    token: Token = _TRACE_CONTEXT.set(payload)
    try:
        yield dict(payload)
    finally:
        _TRACE_CONTEXT.reset(token)


@contextmanager
def timed_trace(*, trace_id: Optional[str] = None, attempt_id: Optional[str] = None, span: Optional[str] = None, **extra: Any) -> Iterator[Dict[str, Any]]:
    started = time.perf_counter()
    with trace_context(trace_id=trace_id, attempt_id=attempt_id, span=span, **extra) as payload:
        try:
            yield payload
        finally:
            payload['duration_ms'] = round((time.perf_counter() - started) * 1000, 3)


def summarize_usage(usage: Optional[Dict[str, Any]]) -> Dict[str, int]:
    payload = dict(usage or {})
    return {
        'prompt_tokens': int(payload.get('prompt_tokens') or payload.get('input_tokens') or 0),
        'completion_tokens': int(payload.get('completion_tokens') or payload.get('output_tokens') or 0),
        'total_tokens': int(payload.get('total_tokens') or 0),
    }


def cache_metrics(*, hit: bool = False, key: Optional[str] = None) -> Dict[str, Any]:
    return {'hit': bool(hit), 'key': key}
