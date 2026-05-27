from __future__ import annotations

from collections import deque

from nova_agent.core.message import Message
from nova_agent.memory.base import BaseMemory


class ShortTermMemory(BaseMemory):
    """In-memory short-term storage with a sliding window."""

    def __init__(self, max_size: int = 100) -> None:
        self._messages: deque[Message] = deque(maxlen=max_size)
        self.max_size = max_size

    async def add(self, message: Message) -> None:
        self._messages.append(message)

    async def search(self, query: str, limit: int = 5) -> list[Message]:
        query_lower = query.lower()
        matches = [
            m for m in self._messages
            if query_lower in m.content.lower()
        ]
        return matches[-limit:]

    async def clear(self) -> None:
        self._messages.clear()

    async def count(self) -> int:
        return len(self._messages)

    def get_all(self) -> list[Message]:
        return list(self._messages)
