from __future__ import annotations

from typing import Any

from nova_agent.tools.base import BaseTool, ToolResult


class ToolRegistry:
    """Registry for managing and executing tools."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[str]:
        return list(self._tools.keys())

    async def execute(self, name: str, **kwargs: Any) -> ToolResult | None:
        tool = self._tools.get(name)
        if not tool:
            return ToolResult.err(f"Tool '{name}' not found. Available: {self.list_tools()}")
        return await tool.execute(**kwargs)

    def get_openai_schemas(self) -> list[dict[str, Any]]:
        return [t.get_schema() for t in self._tools.values()]

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools
