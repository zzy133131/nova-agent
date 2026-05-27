"""Example: Build and register a custom tool."""

import asyncio
import os
from typing import Any

from dotenv import load_dotenv

from nova_agent.core.agent import Agent, AgentConfig
from nova_agent.llm.openai import OpenAILLM
from nova_agent.tools.base import BaseTool, ToolResult
from nova_agent.tools.registry import ToolRegistry


class WeatherTool(BaseTool):
    """A custom tool that simulates fetching weather data."""

    @property
    def name(self) -> str:
        return "get_weather"

    @property
    def description(self) -> str:
        return "Get the current weather for a given city."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "city": {
                "type": "string",
                "description": "The city name to get weather for.",
            },
        }

    async def execute(self, city: str = "", **kwargs: Any) -> ToolResult:
        if not city:
            return ToolResult.err("City parameter is required.")

        # Simulated weather data
        weather_db = {
            "tokyo": {"temp": 22, "condition": "partly cloudy", "humidity": 65},
            "london": {"temp": 15, "condition": "rainy", "humidity": 80},
            "new york": {"temp": 18, "condition": "sunny", "humidity": 45},
        }

        city_lower = city.lower()
        if city_lower in weather_db:
            w = weather_db[city_lower]
            return ToolResult.ok(
                f"Weather in {city.title()}: {w['temp']}°C, "
                f"{w['condition']}, humidity {w['humidity']}%"
            )
        return ToolResult.ok(f"Weather data not available for '{city}'.")


load_dotenv()


async def main():
    llm = OpenAILLM(
        model="gpt-4o",
        api_key=os.getenv("OPENAI_API_KEY", ""),
    )

    tools = ToolRegistry()
    tools.register(WeatherTool())

    agent = Agent(
        llm=llm,
        config=AgentConfig(
            name="weather-bot",
            system_prompt="You are a weather assistant. Use get_weather to fetch data.",
        ),
        tools=tools,
    )

    queries = [
        "What's the weather in Tokyo?",
        "Compare the weather in London and New York.",
    ]

    for q in queries:
        print(f"\nUser: {q}")
        response = await agent.run(q)
        print(f"Agent: {response.content}")
        if response.tool_calls:
            print(f"  Used: {[tc.name for tc in response.tool_calls]}")


if __name__ == "__main__":
    asyncio.run(main())
