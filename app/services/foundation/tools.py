from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from importlib import import_module
from typing import Any, Awaitable, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

ToolHandler = Callable[..., Awaitable[Any]]


@dataclass
class UnifiedToolDefinition:
    name: str
    description: str
    category: str
    parameters_schema: Dict[str, Any]
    handler: ToolHandler
    version: str = "1.0.0"
    author: str = "foundation"
    tags: List[str] = field(default_factory=list)
    examples: List[str] = field(default_factory=list)


class UnifiedToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, UnifiedToolDefinition] = {}
        self._categories: Dict[str, List[str]] = {}
        self._lock = threading.RLock()

    def register(self, tool_def: UnifiedToolDefinition) -> None:
        with self._lock:
            existing = self._tools.get(tool_def.name)
            if existing is not None and existing.category in self._categories:
                names = self._categories.get(existing.category) or []
                if tool_def.name in names:
                    names.remove(tool_def.name)
            self._tools[tool_def.name] = tool_def
            self._categories.setdefault(tool_def.category, [])
            if tool_def.name not in self._categories[tool_def.category]:
                self._categories[tool_def.category].append(tool_def.name)

    def unregister(self, tool_name: str) -> bool:
        with self._lock:
            tool_def = self._tools.pop(tool_name, None)
            if tool_def is None:
                return False
            names = self._categories.get(tool_def.category) or []
            if tool_name in names:
                names.remove(tool_name)
            if not names and tool_def.category in self._categories:
                self._categories.pop(tool_def.category, None)
            return True

    def get(self, tool_name: str) -> Optional[UnifiedToolDefinition]:
        with self._lock:
            return self._tools.get(tool_name)

    def list(self, category: Optional[str] = None) -> List[UnifiedToolDefinition]:
        with self._lock:
            if category:
                return [
                    self._tools[name]
                    for name in list(self._categories.get(category) or [])
                    if name in self._tools
                ]
            return list(self._tools.values())

    def search(self, query: str) -> List[UnifiedToolDefinition]:
        needle = str(query or '').strip().lower()
        if not needle:
            return self.list()
        results: List[UnifiedToolDefinition] = []
        with self._lock:
            for tool in self._tools.values():
                if (
                    needle in tool.name.lower()
                    or needle in tool.description.lower()
                    or any(needle in str(tag).lower() for tag in tool.tags)
                ):
                    results.append(tool)
        return results


class FoundationToolManager:
    def __init__(self) -> None:
        self._registry = UnifiedToolRegistry()
        self._initialized = False
        self._lock = threading.Lock()

    def initialize(self) -> None:
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            builtin_modules = (
                ('app.services.foundation.tools_impl.web_search', 'web_search_tool'),
                ('app.services.foundation.tools_impl.file_operations', 'file_operations_tool'),
                ('app.services.foundation.tools_impl.database_query', 'database_query_tool'),
                ('app.services.foundation.tools_impl.internal_api', 'internal_api_tool'),
                ('app.services.foundation.tools_impl.graph_rag', 'graph_rag_tool'),
            )
            for module_name, attr_name in builtin_modules:
                try:
                    payload = getattr(import_module(module_name), attr_name)
                except Exception as exc:
                    logger.warning('Skipping builtin tool registration for %s due to import error: %s', module_name, exc)
                    continue
                self.register_tool(
                    name=payload['name'],
                    description=payload['description'],
                    category=payload['category'],
                    parameters_schema=dict(payload.get('parameters_schema') or {}),
                    handler=payload['handler'],
                    tags=list(payload.get('tags') or []),
                    examples=list(payload.get('examples') or []),
                    author='foundation',
                )
            self._initialized = True

    @property
    def registry(self) -> UnifiedToolRegistry:
        self.initialize()
        return self._registry

    def register_tool(
        self,
        *,
        name: str,
        description: str,
        category: str,
        parameters_schema: Dict[str, Any],
        handler: ToolHandler,
        version: str = '1.0.0',
        author: str = 'foundation',
        tags: Optional[List[str]] = None,
        examples: Optional[List[str]] = None,
    ) -> None:
        self._registry.register(
            UnifiedToolDefinition(
                name=name,
                description=description,
                category=category,
                parameters_schema=parameters_schema,
                handler=handler,
                version=version,
                author=author,
                tags=list(tags or []),
                examples=list(examples or []),
            )
        )

    async def execute(self, tool_name: str, **kwargs: Any) -> Any:
        tool_def = self.registry.get(tool_name)
        if tool_def is None:
            raise ValueError(f"Tool '{tool_name}' not found")
        return await tool_def.handler(**kwargs)

    def list_tools(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        return [
            {
                'name': tool.name,
                'description': tool.description,
                'category': tool.category,
                'parameters': tool.parameters_schema,
                'tags': list(tool.tags),
                'examples': list(tool.examples),
                'version': tool.version,
                'author': tool.author,
            }
            for tool in self.registry.list(category)
        ]

    def search_tools(self, query: str) -> List[Dict[str, Any]]:
        return [
            {
                'name': tool.name,
                'description': tool.description,
                'category': tool.category,
                'tags': list(tool.tags),
            }
            for tool in self.registry.search(query)
        ]

    def route_tools(self, query: str) -> List[Dict[str, Any]]:
        routed = self.registry.search(query)
        if routed:
            return [
                {
                    'tool_name': tool.name,
                    'reason': 'matched by unified foundation tool routing',
                }
                for tool in routed
            ]
        return []


class MCPToolAdapter:
    def __init__(self, manager: FoundationToolManager) -> None:
        self._manager = manager

    async def handle_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        method = str(request.get('method') or '').strip()
        request_id = request.get('id')
        params = request.get('params') if isinstance(request.get('params'), dict) else {}
        try:
            if method == 'tools/list':
                return {
                    'jsonrpc': '2.0',
                    'id': request_id,
                    'result': {'tools': self._manager.list_tools()},
                }
            if method == 'tools/call':
                tool_name = str(params.get('name') or '').strip()
                arguments = params.get('arguments') if isinstance(params.get('arguments'), dict) else {}
                result = await self._manager.execute(tool_name, **arguments)
                return {'jsonrpc': '2.0', 'id': request_id, 'result': result}
            return {
                'jsonrpc': '2.0',
                'id': request_id,
                'error': {'code': -32601, 'message': f'Unsupported method: {method}'},
            }
        except Exception as exc:
            logger.exception('Foundation MCP tool adapter error')
            return {
                'jsonrpc': '2.0',
                'id': request_id,
                'error': {'code': -32000, 'message': str(exc)},
            }


_tool_manager = FoundationToolManager()
_mcp_adapter = MCPToolAdapter(_tool_manager)


def get_tool_registry() -> UnifiedToolRegistry:
    return _tool_manager.registry


def register_tool(
    name: str,
    description: str,
    category: str,
    parameters_schema: Dict[str, Any],
    handler: ToolHandler,
    version: str = '1.0.0',
    author: str = 'foundation',
    tags: Optional[List[str]] = None,
    examples: Optional[List[str]] = None,
) -> None:
    _tool_manager.register_tool(
        name=name,
        description=description,
        category=category,
        parameters_schema=parameters_schema,
        handler=handler,
        version=version,
        author=author,
        tags=tags,
        examples=examples,
    )


def unregister_tool(tool_name: str) -> bool:
    return _tool_manager.registry.unregister(tool_name)


async def initialize_tools() -> None:
    _tool_manager.initialize()


async def execute_tool(tool_name: str, **kwargs: Any) -> Any:
    return await _tool_manager.execute(tool_name, **kwargs)


async def list_available_tools(category: Optional[str] = None) -> List[Dict[str, Any]]:
    return _tool_manager.list_tools(category)


async def search_available_tools(query: str) -> List[Dict[str, Any]]:
    return _tool_manager.search_tools(query)


async def route_user_request(user_request: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    del context
    return {
        'request': user_request,
        'tool_calls': _tool_manager.route_tools(user_request),
        'routing_method': 'foundation_registry',
        'confidence': 0.35,
    }


async def handle_mcp_request(request: Dict[str, Any]) -> Dict[str, Any]:
    return await _mcp_adapter.handle_request(request)


__all__ = [
    'UnifiedToolDefinition',
    'UnifiedToolRegistry',
    'FoundationToolManager',
    'MCPToolAdapter',
    'get_tool_registry',
    'register_tool',
    'unregister_tool',
    'initialize_tools',
    'execute_tool',
    'list_available_tools',
    'search_available_tools',
    'route_user_request',
    'handle_mcp_request',
]
