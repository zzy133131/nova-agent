from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from nova_agent.core.message import Message, MessageRole, ToolCall, ToolResult
from nova_agent.llm.base import BaseLLM
from nova_agent.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from nova_agent.memory.base import BaseMemory
    from nova_agent.planning.planner import Plan


@dataclass
class AgentConfig:
    name: str = "nova"
    system_prompt: str = "You are a helpful AI assistant."
    temperature: float = 0.7
    max_tokens: int = 4096
    max_tool_iterations: int = 10
    stream: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class Agent:
    """A single AI agent capable of tool use, memory, and planning."""

    def __init__(
        self,
        llm: BaseLLM,
        config: AgentConfig | None = None,
        tools: ToolRegistry | None = None,
        memory: BaseMemory | None = None,
    ) -> None:
        self.id = str(uuid.uuid4())
        self.llm = llm
        self.config = config or AgentConfig()
        self.tools = tools or ToolRegistry()
        self.memory = memory
        self._history: list[Message] = []
        self._plan: Plan | None = None

    @property
    def name(self) -> str:
        return self.config.name

    def set_plan(self, plan: Plan) -> None:
        self._plan = plan

    def add_message(self, message: Message) -> None:
        message.agent_name = self.name
        self._history.append(message)
        if self.memory:
            self.memory.add(message)

    def get_history(self) -> list[Message]:
        return list(self._history)

    def clear_history(self) -> None:
        self._history.clear()

    def _build_tool_schemas(self) -> list[dict[str, Any]]:
        return self.tools.get_openai_schemas()

    async def run(
        self,
        user_input: str,
        context: dict[str, Any] | None = None,
    ) -> Message:
        """Run the agent with a user input and return the assistant's response."""
        self.add_message(Message(role=MessageRole.USER, content=user_input))

        system_prompt = self.config.system_prompt
        if context:
            ctx_str = "\n".join(f"{k}: {v}" for k, v in context.items())
            system_prompt += f"\n\nAdditional Context:\n{ctx_str}"

        if self.memory:
            relevant = await self.memory.search(user_input, limit=5)
            if relevant:
                mem_str = "\n".join(
                    f"- {m.content}" for m in relevant
                )
                system_prompt += f"\n\nRelevant Memories:\n{mem_str}"

        if self._plan and not self._plan.is_complete():
            plan_tasks = self._plan.get_remaining_tasks()
            plan_str = "\n".join(
                f"{i+1}. [{t.status}] {t.description}" for i, t in enumerate(plan_tasks)
            )
            system_prompt += f"\n\nCurrent Plan:\n{plan_str}"

        messages = [{"role": "system", "content": system_prompt}]
        for msg in self._history:
            messages.append(msg.to_openai_format())

        tool_schemas = self._build_tool_schemas()
        iteration = 0

        while iteration < self.config.max_tool_iterations:
            iteration += 1
            response = await self.llm.chat(
                messages=messages,
                tools=tool_schemas if tool_schemas else None,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )

            assistant_msg = Message(
                role=MessageRole.ASSISTANT,
                content=response.get("content", ""),
            )

            tool_calls_data = response.get("tool_calls", [])
            if not tool_calls_data:
                self.add_message(assistant_msg)
                return assistant_msg

            executed_tools: list[ToolCall] = []
            for tc in tool_calls_data:
                fn = tc.get("function", {})
                tool_call = ToolCall(
                    id=tc.get("id", str(uuid.uuid4())),
                    name=fn.get("name", ""),
                    arguments=fn.get("arguments", {}),
                )
                executed_tools.append(tool_call)

                result = await self.tools.execute(
                    tool_call.name, **self._parse_args(tool_call.arguments)
                )
                tool_result = ToolResult(
                    call_id=tool_call.id,
                    name=tool_call.name,
                    output=str(result.output) if result else "No output",
                    error=not result.success if result else False,
                )
                assistant_msg.tool_calls.append(tool_call)
                self.add_message(
                    Message(
                        role=MessageRole.TOOL,
                        content=str(result.output) if result else "",
                        tool_result=tool_result,
                    )
                )

            self.add_message(assistant_msg)
            messages.append(assistant_msg.to_openai_format())
            for tc in executed_tools:
                tr = next(
                    (m.tool_result for m in self._history if m.tool_result and m.tool_result.call_id == tc.id),
                    None,
                )
                if tr:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tr.output,
                    })

        return Message(
            role=MessageRole.ASSISTANT,
            content="I've reached the maximum number of tool iterations. Let me summarize what I've found so far.",
        )

    def _parse_args(self, arguments: Any) -> dict[str, Any]:
        if isinstance(arguments, dict):
            return arguments
        if isinstance(arguments, str):
            import json
            try:
                return json.loads(arguments)
            except json.JSONDecodeError:
                return {"input": arguments}
        return {"input": str(arguments)}

    def __repr__(self) -> str:
        return f"Agent(name='{self.name}', id='{self.id[:8]}...')"
