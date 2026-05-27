"""Tests for the memory system."""

import pytest

from nova_agent.core.message import Message, MessageRole
from nova_agent.memory.short_term import ShortTermMemory
from nova_agent.memory.long_term import LongTermMemory


class TestShortTermMemory:
    @pytest.mark.asyncio
    async def test_add_and_search(self):
        mem = ShortTermMemory(max_size=10)
        await mem.add(Message(role=MessageRole.USER, content="hello world"))
        await mem.add(Message(role=MessageRole.ASSISTANT, content="hi there"))

        results = await mem.search("hello")
        assert len(results) == 1
        assert results[0].content == "hello world"

    @pytest.mark.asyncio
    async def test_max_size(self):
        mem = ShortTermMemory(max_size=3)
        for i in range(5):
            await mem.add(Message(role=MessageRole.USER, content=f"msg {i}"))

        count = await mem.count()
        assert count == 3

    @pytest.mark.asyncio
    async def test_clear(self):
        mem = ShortTermMemory(max_size=10)
        await mem.add(Message(role=MessageRole.USER, content="test"))
        await mem.clear()
        assert await mem.count() == 0

    @pytest.mark.asyncio
    async def test_search_no_match(self):
        mem = ShortTermMemory(max_size=10)
        await mem.add(Message(role=MessageRole.USER, content="apple"))
        results = await mem.search("xyz")
        assert len(results) == 0

    @pytest.mark.asyncio
    async def test_get_all(self):
        mem = ShortTermMemory(max_size=10)
        await mem.add(Message(role=MessageRole.USER, content="a"))
        await mem.add(Message(role=MessageRole.USER, content="b"))
        assert len(mem.get_all()) == 2


class TestLongTermMemory:
    @pytest.mark.asyncio
    async def test_add_and_persist(self, tmp_path):
        mem = LongTermMemory(persist_dir=str(tmp_path / "mem"))
        await mem.add(Message(role=MessageRole.USER, content="machine learning is fun"))
        assert await mem.count() == 1

    @pytest.mark.asyncio
    async def test_search_long_term(self, tmp_path):
        mem = LongTermMemory(persist_dir=str(tmp_path / "mem2"))
        await mem.add(Message(role=MessageRole.USER, content="deep learning with neural networks"))
        await mem.add(Message(role=MessageRole.USER, content="baking chocolate chip cookies"))
        results = await mem.search("learning neural")
        assert len(results) >= 1

    @pytest.mark.asyncio
    async def test_clear_long_term(self, tmp_path):
        mem = LongTermMemory(persist_dir=str(tmp_path / "mem3"))
        await mem.add(Message(role=MessageRole.USER, content="test"))
        await mem.clear()
        assert await mem.count() == 0
