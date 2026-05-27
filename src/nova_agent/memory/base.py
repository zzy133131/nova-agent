from __future__ import annotations

from abc import ABC, abstractmethod

from nova_agent.core.message import Message


class BaseMemory(ABC):
    """Abstract base for memory backends."""

    @abstractmethod
    async def add(self, message: Message) -> None:
        ...

    @abstractmethod
    async def search(self, query: str, limit: int = 5) -> list[Message]:
        ...

    @abstractmethod
    async def clear(self) -> None:
        ...

    @abstractmethod
    async def count(self) -> int:
        ...
