"""Tests for the core agent module."""

import pytest

from nova_agent.core.message import Message, MessageRole, ToolCall, ToolResult


class TestMessage:
    def test_create_simple_message(self):
        msg = Message(role=MessageRole.USER, content="hello")
        assert msg.role == MessageRole.USER
        assert msg.content == "hello"
        assert msg.tool_calls == []

    def test_message_with_tool_calls(self):
        tc = ToolCall(id="1", name="search", arguments={"q": "test"})
        msg = Message(
            role=MessageRole.ASSISTANT,
            content="",
            tool_calls=[tc],
        )
        assert len(msg.tool_calls) == 1
        assert msg.tool_calls[0].name == "search"

    def test_to_openai_format_simple(self):
        msg = Message(role=MessageRole.USER, content="hi")
        fmt = msg.to_openai_format()
        assert fmt["role"] == "user"
        assert fmt["content"] == "hi"

    def test_to_openai_format_with_tool_calls(self):
        tc = ToolCall(id="abc", name="test_tool", arguments={"x": 1})
        msg = Message(role=MessageRole.ASSISTANT, content="", tool_calls=[tc])
        fmt = msg.to_openai_format()
        assert len(fmt["tool_calls"]) == 1

    def test_tool_result_message(self):
        tr = ToolResult(call_id="1", name="test", output="done")
        msg = Message(role=MessageRole.TOOL, content="done", tool_result=tr)
        assert msg.tool_result is not None
        assert msg.tool_result.output == "done"

    def test_agent_name_tracking(self):
        msg = Message(role=MessageRole.USER, content="hi", agent_name="bot1")
        assert msg.agent_name == "bot1"


class TestToolResult:
    def test_ok_factory(self):
        r = ToolResult.ok("success", key="val")
        assert r.success is True
        assert r.output == "success"
        assert r.metadata["key"] == "val"

    def test_err_factory(self):
        r = ToolResult.err("bad", code=500)
        assert r.success is False
        assert r.output == "bad"
        assert r.metadata["code"] == 500
