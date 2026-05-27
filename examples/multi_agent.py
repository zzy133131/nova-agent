"""Multi-agent orchestration — researcher + coder + analyst team."""

import asyncio
import os

from dotenv import load_dotenv

from nova_agent.core.agent import AgentConfig
from nova_agent.core.orchestrator import Orchestrator, OrchestrationMode
from nova_agent.llm.openai import OpenAILLM
from nova_agent.tools.code_executor import CodeExecutorTool
from nova_agent.tools.http_client import HttpClientTool
from nova_agent.tools.registry import ToolRegistry
from nova_agent.tools.web_search import WebSearchTool

load_dotenv()


async def main():
    llm = OpenAILLM(
        model="gpt-4o",
        api_key=os.getenv("OPENAI_API_KEY", ""),
    )

    tools = ToolRegistry()
    tools.register(WebSearchTool())
    tools.register(CodeExecutorTool())
    tools.register(HttpClientTool())

    orchestrator = Orchestrator(llm=llm, tools=tools)

    # Researcher agent
    orchestrator.create_agent(AgentConfig(
        name="researcher",
        system_prompt=(
            "You are a Research Agent. Find information using web_search and "
            "http_client tools. Report your findings clearly."
        ),
    ))

    # Coder agent
    orchestrator.create_agent(AgentConfig(
        name="coder",
        system_prompt=(
            "You are a Coding Agent. Write and execute Python code using "
            "code_executor. Solve computational problems."
        ),
    ))

    # Analyst agent
    orchestrator.create_agent(AgentConfig(
        name="analyst",
        system_prompt=(
            "You are an Analyst Agent. Synthesize raw information into "
            "actionable insights and clear conclusions."
        ),
    ))

    task = (
        "Compare the population of Tokyo and New York City, "
        "then calculate the population density ratio assuming "
        "Tokyo area is 2,194 km² and NYC area is 778 km²."
    )

    print(f"Task: {task}\n")
    print("Running sequential mode:\n")

    results = await orchestrator.run(task, mode=OrchestrationMode.SEQUENTIAL)

    for r in results:
        status = "OK" if r.success else "ERR"
        print(f"[{status}] {r.agent_name}:")
        print(f"  {r.message.content[:300]}")
        print()


if __name__ == "__main__":
    asyncio.run(main())
