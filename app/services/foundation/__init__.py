"""Foundation subpackage: core settings/config/logging/tools."""

from .tools import (
    FoundationToolManager,
    MCPToolAdapter,
    UnifiedToolDefinition,
    UnifiedToolRegistry,
    execute_tool,
    get_tool_registry,
    handle_mcp_request,
    initialize_tools,
    list_available_tools,
    register_tool,
    route_user_request,
    search_available_tools,
    unregister_tool,
)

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
