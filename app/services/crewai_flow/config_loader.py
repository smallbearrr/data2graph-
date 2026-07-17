from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Mapping

import yaml
import logging

logger = logging.getLogger(__name__)

try:
    from crewai.skills import activate_skill, discover_skills  # type: ignore
except Exception:  # pragma: no cover - optional runtime
    activate_skill = None
    discover_skills = None

_CONFIG_DIR = Path(__file__).resolve().parent / 'config'
_AGENT_PASSTHROUGH_KEYS = {
    'llm',
    'function_calling_llm',
    'cache',
    'max_rpm',
    'max_iter',
    'max_tokens',
    'knowledge',
    'knowledge_sources',
    'knowledge_storage',
    'knowledge_config',
    'knowledge_search_query',
    'agent_knowledge_context',
    'crew_knowledge_context',
    'security_config',
    'checkpoint',
    'callbacks',
    'max_execution_time',
    'step_callback',
    'use_system_prompt',
    'system_template',
    'prompt_template',
    'response_template',
    'allow_code_execution',
    'respect_context_window',
    'max_retry_limit',
    'multimodal',
    'inject_date',
    'date_format',
    'code_execution_mode',
    'planning_config',
    'planning',
    'reasoning',
    'max_reasoning_attempts',
    'embedder',
    'memory',
    'skills',
    'apps',
    'mcps',
    'from_repository',
    'guardrail',
    'guardrail_max_retries',
    'allow_delegation',
}


def _read_yaml_mapping(filename: str) -> Dict[str, Dict[str, Any]]:
    path = (_CONFIG_DIR / filename).resolve()
    payload = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    if not isinstance(payload, dict):
        raise TypeError(f'CrewAI config file must contain a mapping: {path}')
    normalized: Dict[str, Dict[str, Any]] = {}
    for key, value in payload.items():
        if not isinstance(value, dict):
            raise TypeError(f'CrewAI config entry must be a mapping: {path} -> {key!r}')
        normalized[str(key)] = dict(value)
    return normalized


@lru_cache(maxsize=1)
def load_agent_configs() -> Dict[str, Dict[str, Any]]:
    return _read_yaml_mapping('agents.yaml')


@lru_cache(maxsize=1)
def load_task_configs() -> Dict[str, Dict[str, Any]]:
    return _read_yaml_mapping('tasks.yaml')


def _render_value(value: Any, context: Mapping[str, Any]) -> Any:
    if isinstance(value, str):
        return value.format(**context)
    if isinstance(value, list):
        return [_render_value(item, context) for item in value]
    if isinstance(value, dict):
        return {key: _render_value(item, context) for key, item in value.items()}
    return value


class CrewAIConfigMixin:
    def _get_agent_config(self, key: str, **context: Any) -> Dict[str, Any]:
        config = copy.deepcopy(load_agent_configs()[str(key)])
        return _render_value(config, context)

    def _extract_agent_passthrough(self, config: Mapping[str, Any]) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        for key in _AGENT_PASSTHROUGH_KEYS:
            if key in config and config[key] is not None:
                if key == "skills":
                    payload[str(key)] = self._resolve_skill_paths(config[key])
                else:
                    payload[str(key)] = config[key]
        return payload

    def _get_task_config(self, key: str, **context: Any) -> Dict[str, Any]:
        config = copy.deepcopy(load_task_configs()[str(key)])
        return _render_value(config, context)

    @staticmethod
    def _resolve_skill_paths(value: Any) -> Any:
        if not isinstance(value, list):
            return value
        skill_root = _CONFIG_DIR.parent
        resolved: list[Any] = []
        for item in value:
            if isinstance(item, Path):
                resolved.append(item if item.is_absolute() else (skill_root / item).resolve())
                continue
            text = str(item or "").strip()
            if not text:
                continue
            path = Path(text)
            resolved.append(path if path.is_absolute() else (skill_root / path).resolve())
        if activate_skill is None or discover_skills is None:
            return resolved
        activated: list[Any] = []
        discovered_cache: dict[Path, list[Any]] = {}
        for path in resolved:
            if not isinstance(path, Path):
                activated.append(path)
                continue
            try:
                if path.is_dir() and (path / "SKILL.md").exists():
                    root = path.parent.resolve()
                    discovered = discovered_cache.setdefault(root, discover_skills(root))
                    matched = [
                        skill for skill in discovered
                        if Path(getattr(skill, "path", "")).resolve() == path.resolve()
                    ]
                    if matched:
                        activated.extend(activate_skill(skill) for skill in matched)
                        continue
                discovered = discover_skills(path)
                if discovered:
                    activated.extend(activate_skill(skill) for skill in discovered)
                    continue
            except Exception as exc:
                logger.debug("_resolve_skill_paths: suppressed error: %s", exc)
            activated.append(path)
        return activated
