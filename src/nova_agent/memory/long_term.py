from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


from nova_agent.core.message import Message
from nova_agent.memory.base import BaseMemory


class LongTermMemory(BaseMemory):
    """File-based persistent memory with simple embedding search via keyword matching."""

    def __init__(self, persist_dir: str = "./nova_data/memory") -> None:
        self._persist_dir = Path(persist_dir)
        self._persist_dir.mkdir(parents=True, exist_ok=True)
        self._index: list[dict[str, Any]] = []
        self._load_index()

    def _message_hash(self, content: str) -> str:
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def _store_path(self, msg_hash: str) -> Path:
        return self._persist_dir / f"{msg_hash}.json"

    def _load_index(self) -> None:
        index_path = self._persist_dir / "index.json"
        if index_path.exists():
            try:
                self._index = json.loads(index_path.read_text())
            except json.JSONDecodeError:
                self._index = []

    def _save_index(self) -> None:
        index_path = self._persist_dir / "index.json"
        index_path.write_text(json.dumps(self._index, indent=2))

    async def add(self, message: Message) -> None:
        msg_hash = self._message_hash(message.content)
        entry = {
            "hash": msg_hash,
            "content": message.content,
            "role": message.role.value,
            "agent_name": message.agent_name,
            "timestamp": message.timestamp,
            "keywords": self._extract_keywords(message.content),
        }

        self._store_path(msg_hash).write_text(json.dumps(entry, indent=2))
        self._index.append({"hash": msg_hash, "summary": message.content[:200]})
        self._save_index()

    async def search(self, query: str, limit: int = 5) -> list[Message]:
        query_words = set(query.lower().split())
        scores: list[tuple[int, str]] = []

        for entry_path in self._persist_dir.glob("*.json"):
            if entry_path.name == "index.json":
                continue
            try:
                data = json.loads(entry_path.read_text())
                keywords = set(data.get("keywords", []))
                score = len(query_words & keywords)
                if score > 0:
                    scores.append((score, data.get("content", "")))
            except (json.JSONDecodeError, KeyError):
                continue

        scores.sort(key=lambda x: x[0], reverse=True)
        return [
            Message(role="assistant", content=content)
            for _, content in scores[:limit]
        ]

    async def clear(self) -> None:
        for f in self._persist_dir.glob("*.json"):
            f.unlink()
        self._index = []
        self._save_index()

    async def count(self) -> int:
        return len(list(self._persist_dir.glob("*.json"))) - (
            1 if (self._persist_dir / "index.json").exists() else 0
        )

    @staticmethod
    def _extract_keywords(text: str) -> list[str]:
        import re
        words = re.findall(r"[a-z0-9]+", text.lower())
        stopwords = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been",
            "being", "have", "has", "had", "do", "does", "did", "will",
            "would", "could", "should", "may", "might", "can", "shall",
            "to", "of", "in", "for", "on", "with", "at", "by", "from",
            "this", "that", "it", "its", "and", "or", "but", "not", "as",
        }
        return list(set(w for w in words if w not in stopwords and len(w) > 1))
