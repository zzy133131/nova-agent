from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from nova_agent.core.agent import Agent, AgentConfig
from nova_agent.core.message import Message, MessageRole
from nova_agent.llm.base import BaseLLM
from nova_agent.tools.registry import ToolRegistry


class OrchestrationMode(str, Enum):
    SEQUENTIAL = "sequential"
    PARALLEL = "parallel"
    DEBATE = "debate"
    HIERARCHICAL = "hierarchical"


@dataclass
class OrchestrationResult:
    agent_name: str
    message: Message
    success: bool = True
    error: str | None = None


@dataclass
class TeamConfig:
    mode: OrchestrationMode = OrchestrationMode.SEQUENTIAL
    max_debate_rounds: int = 3
    synthesis_prompt: str = "Synthesize the following responses into a single coherent answer:"


class Orchestrator:
    """Coordinates multiple agents working together."""

    def __init__(
        self,
        llm: BaseLLM,
        tools: ToolRegistry | None = None,
        config: TeamConfig | None = None,
    ) -> None:
        self.llm = llm
        self.shared_tools = tools or ToolRegistry()
        self.config = config or TeamConfig()
        self._agents: dict[str, Agent] = {}

    def add_agent(self, agent: Agent) -> None:
        self._agents[agent.name] = agent

    def create_agent(self, config: AgentConfig) -> Agent:
        agent = Agent(
            llm=self.llm,
            config=config,
            tools=self.shared_tools,
        )
        self.add_agent(agent)
        return agent

    def remove_agent(self, name: str) -> None:
        self._agents.pop(name, None)

    def get_agent(self, name: str) -> Agent | None:
        return self._agents.get(name)

    async def run(
        self,
        task: str,
        mode: OrchestrationMode | None = None,
        agent_names: list[str] | None = None,
    ) -> list[OrchestrationResult]:
        mode = mode or self.config.mode
        agents = (
            [self._agents[n] for n in agent_names if n in self._agents]
            if agent_names
            else list(self._agents.values())
        )

        if not agents:
            return [OrchestrationResult(
                agent_name="system",
                message=Message(role=MessageRole.ASSISTANT, content="No agents available."),
                success=False,
                error="No agents configured",
            )]

        handlers = {
            OrchestrationMode.SEQUENTIAL: self._run_sequential,
            OrchestrationMode.PARALLEL: self._run_parallel,
            OrchestrationMode.DEBATE: self._run_debate,
            OrchestrationMode.HIERARCHICAL: self._run_hierarchical,
        }
        handler = handlers.get(mode, self._run_sequential)
        return await handler(task, agents)

    async def _run_sequential(
        self, task: str, agents: list[Agent]
    ) -> list[OrchestrationResult]:
        results: list[OrchestrationResult] = []
        carry_context: dict[str, Any] = {}

        for agent in agents:
            try:
                msg = await agent.run(task, context=carry_context)
                carry_context[f"{agent.name}_output"] = msg.content
                results.append(OrchestrationResult(
                    agent_name=agent.name, message=msg
                ))
            except Exception as e:
                results.append(OrchestrationResult(
                    agent_name=agent.name,
                    message=Message(role=MessageRole.ASSISTANT, content=""),
                    success=False,
                    error=str(e),
                ))

        return results

    async def _run_parallel(
        self, task: str, agents: list[Agent]
    ) -> list[OrchestrationResult]:
        async def run_one(agent: Agent) -> OrchestrationResult:
            try:
                msg = await agent.run(task)
                return OrchestrationResult(agent_name=agent.name, message=msg)
            except Exception as e:
                return OrchestrationResult(
                    agent_name=agent.name,
                    message=Message(role=MessageRole.ASSISTANT, content=""),
                    success=False,
                    error=str(e),
                )

        return await asyncio.gather(*[run_one(a) for a in agents])

    async def _run_debate(
        self, task: str, agents: list[Agent]
    ) -> list[OrchestrationResult]:
        if len(agents) < 2:
            return await self._run_sequential(task, agents)

        results: list[OrchestrationResult] = []
        debate_history: list[str] = [task]

        for round_num in range(self.config.max_debate_rounds):
            round_results = await self._run_parallel(task, agents)
            for r in round_results:
                r.metadata = {"round": round_num + 1}  # type: ignore[index]
            results.extend(round_results)

            debate_history.extend(
                f"[{r.agent_name}]: {r.message.content}" for r in round_results if r.success
            )

            if round_num < self.config.max_debate_rounds - 1:
                task = (
                    f"Previous round discussion:\n" + "\n".join(debate_history)
                    + "\n\nRefine or counter the other agents' points."
                )

        return results

    async def _run_hierarchical(
        self, task: str, agents: list[Agent]
    ) -> list[OrchestrationResult]:
        if len(agents) < 2:
            return await self._run_sequential(task, agents)

        leader = agents[0]
        workers = agents[1:]

        decomposition_prompt = (
            f"Break down this task into {len(workers)} subtasks:\n\n{task}\n\n"
            "Output one subtask per line, starting with 'SUBTASK:'"
        )
        plan_msg = await leader.run(decomposition_prompt)
        subtasks = [
            line.replace("SUBTASK:", "").strip()
            for line in plan_msg.content.split("\n")
            if line.strip().startswith("SUBTASK:")
        ]

        results: list[OrchestrationResult] = []

        if not subtasks:
            subtasks = [task]

        for i, worker in enumerate(workers):
            if i < len(subtasks):
                r = await worker.run(subtasks[i])
                results.append(OrchestrationResult(agent_name=worker.name, message=r))

        responses = "\n".join(
            f"[{r.agent_name}]: {r.message.content}" for r in results if r.success
        )
        synthesis = await leader.run(
            f"{self.config.synthesis_prompt}\n\nTask: {task}\n\nResponses:\n{responses}"
        )
        results.append(OrchestrationResult(agent_name=leader.name, message=synthesis))

        return results
