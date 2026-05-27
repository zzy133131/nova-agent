"""Basic single-agent example — demonstrates chat, tool use, and memory."""

import asyncio
import os

from dotenv import load_dotenv

from nova_agent.core.agent import Agent, AgentConfig
from nova_agent.llm.openai import OpenAILLM
from nova_agent.memory.short_term import ShortTermMemory
from nova_agent.tools.code_executor import CodeExecutorTool
from nova_agent.tools.http_client import HttpClientTool
from nova_agent.tools.registry import ToolRegistry
from nova_agent.tools.web_search import WebSearchTool

load_dotenv()


async def main():
    # 1. Set up the LLM provider
    llm = OpenAILLM(
        model="gpt-4o",
        api_key=os.getenv("OPENAI_API_KEY", ""),
    )

    # 2. Register tools
    tools = ToolRegistry()
    tools.register(WebSearchTool())
    tools.register(CodeExecutorTool())
    tools.register(HttpClientTool())

    # 3. Create the agent
    agent = Agent(
        llm=llm,
        config=AgentConfig(
            name="nova",
            system_prompt=(
                "You are a helpful AI assistant with access to tools. "
                "Use tools when they help answer the user's question."
            ),
        ),
        tools=tools,
        memory=ShortTermMemory(max_size=50),
    )

    # 4. Run queries
    queries = [
        "What is 2^20? Use the code executor to compute it.",
        "Search the web for the latest Python version release date.",
    ]

    for q in queries:
        print(f"\n{'='*60}")
        print(f"User: {q}")
        response = await agent.run(q)
        print(f"Agent: {response.content}")

        if response.tool_calls:
            print(f"  Tools used: {[tc.name for tc in response.tool_calls]}")


if __name__ == "__main__":
    asyncio.run(main())
