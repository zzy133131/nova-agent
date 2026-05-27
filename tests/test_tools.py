"""Tests for the tool system."""

import pytest

from nova_agent.tools.base import BaseTool, ToolResult
from nova_agent.tools.registry import ToolRegistry
from nova_agent.tools.code_executor import CodeExecutorTool
from nova_agent.tools.web_search import WebSearchTool


class _EchoTool(BaseTool):
    @property
    def name(self) -> str:
        return "echo"

    @property
    def description(self) -> str:
        return "Echoes the input."

    @property
    def parameters(self) -> dict:
        return {"text": {"type": "string", "description": "Text to echo."}}

    async def execute(self, text: str = "", **kwargs):
        return ToolResult.ok(text)


class TestToolRegistry:
    def test_register_and_get(self):
        reg = ToolRegistry()
        reg.register(_EchoTool())
        assert reg.get("echo") is not None
        assert "echo" in reg

    def test_list_tools(self):
        reg = ToolRegistry()
        reg.register(_EchoTool())
        assert reg.list_tools() == ["echo"]

    def test_unregister(self):
        reg = ToolRegistry()
        reg.register(_EchoTool())
        reg.unregister("echo")
        assert "echo" not in reg

    def test_get_openai_schemas(self):
        reg = ToolRegistry()
        reg.register(_EchoTool())
        schemas = reg.get_openai_schemas()
        assert len(schemas) == 1
        assert schemas[0]["name"] == "echo"
        assert "parameters" in schemas[0]


@pytest.mark.asyncio
async def test_echo_tool_execute():
    tool = _EchoTool()
    result = await tool.execute(text="hello world")
    assert result.success
    assert result.output == "hello world"


@pytest.mark.asyncio
async def test_code_executor_basic():
    tool = CodeExecutorTool()
    result = await tool.execute(code="print(1 + 2)")
    assert result.success
    assert "3" in result.output


@pytest.mark.asyncio
async def test_code_executor_empty():
    tool = CodeExecutorTool()
    result = await tool.execute(code="")
    assert not result.success
    assert "required" in result.output.lower()


@pytest.mark.asyncio
async def test_web_search_empty_query():
    tool = WebSearchTool()
    result = await tool.execute(query="")
    assert not result.success
