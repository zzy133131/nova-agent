from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolResult:
    call_id: str
    name: str
    output: str
    error: bool = False


@dataclass
class Message:
    role: MessageRole
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_result: ToolResult | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    agent_name: str = ""

    def to_openai_format(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": self.role.value}
        if self.content:
            msg["content"] = self.content
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": str(tc.arguments)},
                }
                for tc in self.tool_calls
            ]
        if self.tool_result:
            msg["tool_call_id"] = self.tool_result.call_id
            msg["role"] = "tool"
            msg["content"] = self.tool_result.output
        if self.metadata:
            for k, v in self.metadata.items():
                if k not in msg:
                    msg[k] = v
        return msg

    def to_anthropic_format(self) -> dict[str, Any]:
        role_map = {
            MessageRole.USER: "user",
            MessageRole.ASSISTANT: "assistant",
        }
        role = role_map.get(self.role, "user")
        return {"role": role, "content": self.content}

    def __repr__(self) -> str:
        preview = self.content[:80] + "..." if len(self.content) > 80 else self.content
        return f"Message(role={self.role.value}, content='{preview}')"
