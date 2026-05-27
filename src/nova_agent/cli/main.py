"""CLI entry point for NovaAgent."""

from __future__ import annotations

import asyncio
import os

import click
from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from nova_agent.core.agent import Agent, AgentConfig
from nova_agent.core.orchestrator import Orchestrator, OrchestrationMode
from nova_agent.llm.anthropic import AnthropicLLM
from nova_agent.llm.openai import OpenAILLM
from nova_agent.memory.short_term import ShortTermMemory
from nova_agent.tools.code_executor import CodeExecutorTool
from nova_agent.tools.http_client import HttpClientTool
from nova_agent.tools.registry import ToolRegistry
from nova_agent.tools.web_search import WebSearchTool

console = Console()
load_dotenv()


def _create_llm(provider: str, model: str | None):
    if provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        return AnthropicLLM(model=model or "claude-sonnet-4-6", api_key=api_key)
    api_key = os.getenv("OPENAI_API_KEY", "")
    return OpenAILLM(
        model=model or "gpt-4o",
        api_key=api_key,
        base_url=os.getenv("OPENAI_BASE_URL"),
    )


def _create_tools() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(WebSearchTool())
    registry.register(CodeExecutorTool())
    registry.register(HttpClientTool())
    return registry


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """NovaAgent — Multi-agent AI framework with tools, memory, and planning."""


@cli.command()
@click.option("--provider", default="openai", help="LLM provider (openai / anthropic)")
@click.option("--model", default=None, help="Model name override")
def chat(provider: str, model: str | None):
    """Start an interactive chat session with a single agent."""
    llm = _create_llm(provider, model)
    tools = _create_tools()
    memory = ShortTermMemory(max_size=50)

    agent = Agent(
        llm=llm,
        config=AgentConfig(
            name="nova",
            system_prompt=(
                "You are Nova, a helpful AI assistant with access to tools. "
                "Use tools when they help answer the user's question more accurately."
            ),
        ),
        tools=tools,
        memory=memory,
    )

    console.print(Panel.fit(
        f"[bold green]NovaAgent Chat[/]\n"
        f"Provider: {provider}\nModel: {llm.model}\n"
        f"Tools: {', '.join(tools.list_tools())}\n"
        f"Type /exit to quit, /clear to reset history.",
        title="NovaAgent",
    ))

    while True:
        try:
            user_input = click.prompt("\n[bold blue]You[/]", prompt_suffix=" ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if user_input.lower() == "/exit":
            break
        if user_input.lower() == "/clear":
            agent.clear_history()
            console.print("[dim]History cleared.[/]")
            continue
        if not user_input:
            continue

        with console.status("[bold yellow]Thinking...[/]"):
            response = asyncio.run(agent.run(user_input))

        console.print()
        console.print(Panel(
            Markdown(response.content),
            title="[bold green]Nova[/]",
            border_style="green",
        ))

        if response.tool_calls:
            table = Table(title="Tools Used", border_style="dim")
            table.add_column("Tool", style="cyan")
            for tc in response.tool_calls:
                table.add_row(tc.name)
            console.print(table)

    console.print("\n[dim]Goodbye![/]")


@cli.command()
@click.argument("task")
@click.option("--provider", default="openai", help="LLM provider")
@click.option("--model", default=None, help="Model name override")
@click.option(
    "--mode", default="sequential",
    type=click.Choice(["sequential", "parallel", "debate", "hierarchical"]),
)
def team(task: str, provider: str, model: str | None, mode: str):
    """Run TASK with a team of specialized agents."""
    llm = _create_llm(provider, model)
    tools = _create_tools()

    orchestrator = Orchestrator(llm=llm, tools=tools)

    orchestrator.create_agent(AgentConfig(
        name="researcher",
        system_prompt=(
            "You are a Research Agent. Find and analyze information. "
            "Use web_search and http_client tools."
        ),
    ))
    orchestrator.create_agent(AgentConfig(
        name="coder",
        system_prompt=(
            "You are a Coding Agent. Write and execute Python code. "
            "Use the code_executor tool."
        ),
    ))
    orchestrator.create_agent(AgentConfig(
        name="analyst",
        system_prompt=(
            "You are an Analyst Agent. Synthesize information and "
            "produce clear, well-structured conclusions."
        ),
    ))

    orch_mode = OrchestrationMode(mode)
    console.print(f"[bold]Running team in {mode} mode...[/]\n")

    results = asyncio.run(orchestrator.run(task, mode=orch_mode))

    for r in results:
        icon = "[green]OK[/]" if r.success else "[red]ERR[/]"
        console.print(Panel(
            Markdown(r.message.content or "(no output)"),
            title=f"{icon} [bold]{r.agent_name}[/]",
        ))


@cli.command()
@click.argument("task")
@click.option("--provider", default="openai", help="LLM provider")
@click.option("--model", default=None, help="Model name override")
def plan(task: str, provider: str, model: str | None):
    """Generate a task plan to accomplish TASK."""
    from nova_agent.planning.planner import Planner

    llm = _create_llm(provider, model)
    planner = Planner(llm)

    console.print("[bold]Generating plan...[/]\n")
    plan_obj = asyncio.run(planner.create_plan(task))

    table = Table(title=f"Plan: {plan_obj.goal[:80]}")
    table.add_column("#", style="dim")
    table.add_column("Task", style="white")
    table.add_column("Depends On", style="yellow")

    for i, t in enumerate(plan_obj.tasks, 1):
        deps = ", ".join(
            str(j + 1)
            for j, dt in enumerate(plan_obj.tasks)
            if dt.id in t.depends_on
        ) or "-"
        table.add_row(str(i), t.description, deps)

    console.print(table)


@cli.command()
@click.option("--host", default="0.0.0.0", help="Host to bind")
@click.option("--port", default=8080, help="Port to bind")
def serve(host: str, port: int):
    """Start the NovaAgent web UI."""
    import uvicorn
    console.print(f"[bold green]Starting web UI at http://{host}:{port}[/]")
    uvicorn.run("nova_agent.web.app:app", host=host, port=port, reload=True)


if __name__ == "__main__":
    cli()
