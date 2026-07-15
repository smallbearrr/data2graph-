"""Single-entry LLM gateway used across the application."""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import random
import threading
import time
from typing import Any, Dict, List, Optional
from urllib import error, request

from app.config.runtime import get_runtime_config
from app.services.observability import bind_trace, cache_metrics, summarize_usage

from ...interfaces import LLMProvider
from ..foundation.settings import get_settings

try:  # pragma: no cover - optional runtime
    from crewai.llm import LLM as CrewAILLM  # type: ignore
except Exception:  # pragma: no cover - tests/CI fallback
    CrewAILLM = None

PROVIDER_CONFIGS: Dict[str, Dict[str, Any]] = {
    'glm': {'settings_api_key': 'glm_api_key', 'settings_url': 'glm_api_url', 'settings_model': 'glm_model', 'default_url': 'https://open.bigmodel.cn/api/paas/v4/chat/completions', 'default_model': 'glm-4-flash', 'endpoint_path': ''},
    'perplexity': {'settings_api_key': 'perplexity_api_key', 'settings_url': 'perplexity_api_url', 'settings_model': 'perplexity_model', 'default_url': 'https://api.perplexity.ai/chat/completions', 'default_model': 'sonar-reasoning-pro', 'endpoint_path': ''},
    'qwen': {'settings_api_key': 'qwen_api_key', 'settings_url': 'qwen_api_url', 'settings_model': 'qwen_model', 'default_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions', 'default_model': 'qwen-turbo', 'endpoint_path': ''},
    'doubao': {'settings_api_key': 'doubao_api_key', 'settings_url': 'doubao_api_url', 'settings_model': 'doubao_model', 'default_url': 'https://ark.cn-beijing.volces.com/api/v3', 'default_model': 'doubao-seed-1-6-251015', 'endpoint_path': '/chat/completions'},
    'moonshot': {'settings_api_key': 'moonshot_api_key', 'settings_url': 'moonshot_api_url', 'settings_model': 'moonshot_model', 'default_url': 'https://api.moonshot.cn/v1', 'default_model': 'kimi-k2-turbo-preview', 'endpoint_path': '/chat/completions'},
    'deepseek': {'settings_api_key': 'deepseek_api_key', 'settings_url': 'deepseek_api_url', 'settings_model': 'deepseek_model', 'default_url': 'https://api.deepseek.com', 'default_model': 'deepseek-chat', 'endpoint_path': '/chat/completions'},
    'grok': {'settings_api_key': 'grok_api_key', 'settings_url': 'grok_api_url', 'settings_model': 'grok_model', 'default_url': 'https://api.x.ai/v1', 'default_model': 'grok-4', 'endpoint_path': '/chat/completions'},
    'gemini': {'settings_api_key': 'gemini_api_key', 'settings_url': 'gemini_api_url', 'settings_model': 'gemini_model', 'default_url': 'https://generativelanguage.googleapis.com/v1beta/openai/', 'default_model': 'gemini-2.5-flash', 'endpoint_path': '/chat/completions'},
}

DEFAULT_PROVIDER = 'glm'
_default_gateway: Optional['LLMGateway'] = None
logger = logging.getLogger(__name__)


class LLMResponseFormatError(ValueError):
    """Raised when the upstream response cannot be normalized into text."""


def _normalize_message_content(content: Any) -> str:
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, dict):
                text = part.get('text')
                if text is not None:
                    parts.append(str(text))
                    continue
                if part.get('type') == 'text' and part.get('content') is not None:
                    parts.append(str(part.get('content')))
                    continue
            elif part is not None:
                parts.append(str(part))
        return ''.join(parts)
    if content is None:
        return ''
    return str(content)


def _get_settings_attr(settings: Any, attr: Optional[str]) -> Optional[str]:
    return getattr(settings, attr, None) if attr else None


def _compose_endpoint(base_url: str, path: Optional[str]) -> str:
    if not path:
        return base_url
    if path.startswith('http://') or path.startswith('https://'):
        return path
    return f"{base_url.rstrip('/')}/{path.lstrip('/')}"


def _normalize_crewai_base_url(raw_url: Optional[str]) -> Optional[str]:
    if not raw_url:
        return None
    normalized = str(raw_url).strip().rstrip('/')
    lowered = normalized.lower()
    for suffix in ('/chat/completions', '/v1/chat/completions', '/responses'):
        if lowered.endswith(suffix):
            trimmed = normalized[:-len(suffix)].rstrip('/')
            return trimmed or normalized
    return normalized or None


class LLMGateway(LLMProvider):
    """Single synchronous/asynchronous/batch LLM entrypoint."""

    def __init__(self, provider: Optional[str] = None, api_key: Optional[str] = None, url: Optional[str] = None, model: Optional[str] = None, timeout: Optional[int] = None, retries: Optional[int] = None, backoff_base: Optional[float] = None) -> None:
        settings = get_settings()
        runtime = get_runtime_config()
        provider_name = str(provider or settings.llm_provider or DEFAULT_PROVIDER).strip().lower()
        config = PROVIDER_CONFIGS.get(provider_name)
        if not config:
            raise ValueError(f'Unsupported LLM provider: {provider_name}')
        provider_settings = runtime.llm_providers.get(provider_name)
        self.provider = provider_name
        self.api_key = api_key or getattr(provider_settings, 'api_key', None) or _get_settings_attr(settings, config.get('settings_api_key'))
        self.url = str(url or getattr(provider_settings, 'url', None) or _get_settings_attr(settings, config.get('settings_url')) or config.get('default_url') or '')
        self.model = model or getattr(provider_settings, 'model', None) or _get_settings_attr(settings, config.get('settings_model')) or config.get('default_model')
        self.extra_headers: Dict[str, str] = dict(config.get('headers', {}))
        self.payload_defaults: Dict[str, Any] = dict(config.get('payload_defaults', {}))
        self.endpoint_url = _compose_endpoint(self.url, config.get('endpoint_path'))
        self.mock = False
        # Per-thread trace storage: batch_invoke runs invoke() on worker
        # threads, so a plain instance dict would interleave traces.
        self._call_trace_local = threading.local()
        if not self.url:
            raise RuntimeError(f'{self.provider.upper()} base URL is not configured.')
        if not self.api_key:
            raise RuntimeError(f'{self.provider.upper()} API key is not configured.')
        try:
            self.timeout = max(1, int(timeout if timeout is not None else getattr(settings, 'llm_request_timeout', 180)))
        except Exception:
            self.timeout = 180
        try:
            self.retries = max(0, int(retries if retries is not None else getattr(settings, 'llm_retries', 2)))
        except Exception:
            self.retries = 2
        try:
            self.backoff_base = max(0.0, float(backoff_base if backoff_base is not None else getattr(settings, 'llm_backoff_base', 0.5)))
        except Exception:
            self.backoff_base = 0.5

    @staticmethod
    def extract_content(response: Any) -> str:
        def _warn_if_empty(content: str, source: str) -> str:
            if not content.strip():
                logger.warning('LLM response extracted empty content from %s: %r', source, response)
            return content
        try:
            if hasattr(response, 'choices') and response.choices:
                choice = response.choices[0]
                if hasattr(choice, 'message') and hasattr(choice.message, 'content'):
                    return _warn_if_empty(_normalize_message_content(choice.message.content), 'choices[0].message.content')
                if hasattr(choice, 'text'):
                    return _warn_if_empty(str(choice.text), 'choices[0].text')
        except (AttributeError, IndexError, TypeError) as exc:
            logger.debug('LLM response object-shape extraction failed, trying dict shapes: %s', exc)
        if isinstance(response, dict):
            if 'content' in response:
                return _warn_if_empty(_normalize_message_content(response['content']), 'dict.content')
            choices = response.get('choices')
            if isinstance(choices, list) and choices:
                choice = choices[0]
                if isinstance(choice, dict):
                    message = choice.get('message')
                    if isinstance(message, dict) and 'content' in message:
                        return _warn_if_empty(_normalize_message_content(message['content']), 'dict.choices[0].message.content')
                    if 'text' in choice:
                        return _warn_if_empty(str(choice['text']), 'dict.choices[0].text')
        if hasattr(response, 'content'):
            return _warn_if_empty(_normalize_message_content(response.content), 'generic.content')
        raise LLMResponseFormatError(f'Unsupported LLM response format: {type(response).__name__} | value={response!r}')

    @staticmethod
    def _should_retry_http_status(code: Optional[int]) -> bool:
        return isinstance(code, int) and (500 <= code < 600 or code == 429)

    def _compute_retry_delay(self, attempt: int, retry_after: Optional[str] = None) -> float:
        if retry_after is not None:
            try:
                return max(0.0, float(retry_after))
            except (TypeError, ValueError):
                pass
        return max(0.0, self.backoff_base * (2 ** attempt) + random.uniform(0, self.backoff_base / 4.0))

    @staticmethod
    def _run_coro_sync(coro: Any, *, operation: str) -> Any:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        raise RuntimeError(f'{operation} cannot be used inside an active event loop. Use the async API instead.')

    def _build_payload(self, *, prompt: Optional[str], model: Optional[str], messages: Optional[List[Dict[str, Any]]], kwargs: Dict[str, Any]) -> Dict[str, Any]:
        payload_messages = messages or [{'role': 'user', 'content': [{'type': 'text', 'text': str(prompt or '')}]}]
        payload: Dict[str, Any] = {'model': model or self.model, 'messages': payload_messages}
        payload.update(self.payload_defaults)
        for key, value in kwargs.items():
            if key in {'prompt', 'messages', 'timeout'} or value is None:
                continue
            payload[key] = value
        return payload

    def _usage_payload(self, response_payload: Dict[str, Any]) -> Dict[str, Any]:
        usage = response_payload.get('usage') if isinstance(response_payload, dict) else None
        return dict(usage) if isinstance(usage, dict) else {}

    def _request_once(self, *, prompt: Optional[str], model: Optional[str], timeout: Optional[int], messages: Optional[List[Dict[str, Any]]], kwargs: Dict[str, Any]) -> str:
        payload = self._build_payload(prompt=prompt, model=model, messages=messages, kwargs=kwargs)
        headers = {'Content-Type': 'application/json', 'Authorization': f'Bearer {self.api_key}'}
        headers.update(self.extra_headers)
        req = request.Request(self.endpoint_url, data=json.dumps(payload).encode('utf-8'), headers=headers, method='POST')
        started = time.perf_counter()
        with request.urlopen(req, timeout=timeout or self.timeout) as resp:
            response_payload = json.loads(resp.read().decode('utf-8'))
        usage = self._usage_payload(response_payload)
        cached_tokens = 0
        prompt_details = usage.get('prompt_tokens_details') if isinstance(usage, dict) else None
        if isinstance(prompt_details, dict):
            cached_tokens = int(prompt_details.get('cached_tokens') or 0)
        self._call_trace_local.value = bind_trace({
            'provider': self.provider,
            'model': model or self.model,
            'duration_ms': round((time.perf_counter() - started) * 1000, 3),
            'token_usage': summarize_usage(usage),
            'cache': cache_metrics(hit=cached_tokens > 0),
            'endpoint_url': self.endpoint_url,
        })
        return self.extract_content(response_payload)

    def invoke(self, prompt: Optional[str] = None, *, model: Optional[str] = None, timeout: Optional[int] = None, messages: Optional[List[Dict[str, Any]]] = None, **kwargs: Any) -> str:
        last_error: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            try:
                return self._request_once(prompt=prompt, model=model, timeout=timeout, messages=messages, kwargs=kwargs)
            except error.HTTPError as exc:
                last_error = exc
                code = getattr(exc, 'code', None)
                if not (self._should_retry_http_status(code) and attempt < self.retries):
                    try:
                        body = exc.read().decode('utf-8')
                    except Exception:
                        body = str(exc)
                    raise RuntimeError(f'LLM HTTPError: {code} {body}') from exc
                delay = self._compute_retry_delay(attempt, exc.headers.get('Retry-After') if exc.headers else None)
            except Exception as exc:
                last_error = exc
                if attempt >= self.retries:
                    raise RuntimeError(f'LLM request failed: {exc}') from exc
                delay = self._compute_retry_delay(attempt)
            time.sleep(delay)
        raise RuntimeError(f'LLM request failed after retries: {last_error}')

    async def ainvoke(self, prompt: Optional[str] = None, *, model: Optional[str] = None, timeout: Optional[int] = None, messages: Optional[List[Dict[str, Any]]] = None, **kwargs: Any) -> str:
        loop = asyncio.get_event_loop()
        bound = functools.partial(self.invoke, prompt, model=model, timeout=timeout, messages=messages, **kwargs)
        return await loop.run_in_executor(None, bound)

    def batch_invoke(self, prompts: List[str], *, max_concurrent: int = 3, **kwargs: Any) -> List[str]:
        async def _batch() -> List[str]:
            semaphore = asyncio.Semaphore(max(1, int(max_concurrent)))
            async def _run(item: str) -> str:
                async with semaphore:
                    return await self.ainvoke(item, **kwargs)
            return await asyncio.gather(*[_run(prompt) for prompt in prompts])
        return self._run_coro_sync(_batch(), operation='batch_invoke')

    async def abatch_invoke(self, prompts: List[str], *, max_concurrent: int = 3, **kwargs: Any) -> List[str]:
        semaphore = asyncio.Semaphore(max(1, int(max_concurrent)))
        async def _run(item: str) -> str:
            async with semaphore:
                return await self.ainvoke(item, **kwargs)
        return await asyncio.gather(*[_run(prompt) for prompt in prompts])

    def to_crewai_llm(self, *, model: Optional[str] = None) -> Optional[Any]:
        if CrewAILLM is None:
            return None
        kwargs: Dict[str, Any] = {'model': model or self.model, 'api_key': self.api_key, 'max_retry_limit': 0}
        base_url = _normalize_crewai_base_url(self.url)
        if base_url:
            kwargs['base_url'] = base_url
        if self.timeout is not None:
            kwargs['timeout'] = self.timeout
        try:
            return CrewAILLM(**kwargs)
        except TypeError:
            kwargs.pop('max_retry_limit', None)
            return CrewAILLM(**kwargs)

    def chat(self, prompt: str, **kwargs: Any) -> str:
        return self.invoke(prompt, **kwargs)

    async def chat_async(self, prompt: str, **kwargs: Any) -> str:
        return await self.ainvoke(prompt, **kwargs)

    def ping(self) -> bool:
        try:
            self.invoke('ping')
            return True
        except Exception:
            return False

    def config(self) -> Dict[str, Any]:
        return {'provider': self.provider, 'url': self.url, 'model': self.model, 'has_api_key': bool(self.api_key), 'timeout': self.timeout, 'retries': self.retries}

    def last_call_trace(self) -> Dict[str, Any]:
        """Trace of the most recent call made on the current thread."""
        return dict(getattr(self._call_trace_local, 'value', {}))


_default_gateway_lock = threading.Lock()


def get_default_gateway() -> LLMGateway:
    global _default_gateway
    if _default_gateway is None:
        with _default_gateway_lock:
            if _default_gateway is None:
                _default_gateway = LLMGateway()
    return _default_gateway
