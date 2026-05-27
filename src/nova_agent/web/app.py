"""NovaAgent Web UI — FastAPI + Jinja2."""

from __future__ import annotations

import asyncio
import os
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from nova_agent.core.agent import Agent, AgentConfig
from nova_agent.core.orchestrator import Orchestrator, OrchestrationMode
from nova_agent.llm.openai import OpenAILLM
from nova_agent.memory.short_term import ShortTermMemory
from nova_agent.tools.code_executor import CodeExecutorTool
from nova_agent.tools.http_client import HttpClientTool
from nova_agent.tools.registry import ToolRegistry
from nova_agent.tools.web_search import WebSearchTool

load_dotenv()

app = FastAPI(title="NovaAgent", version="0.1.0")

templates_dir = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(templates_dir))

sessions: dict[str, Agent] = {}


def _build_agent() -> Agent:
    tools = ToolRegistry()
    tools.register(WebSearchTool())
    tools.register(CodeExecutorTool())
    tools.register(HttpClientTool())

    llm = OpenAILLM(
        model=os.getenv("DEFAULT_MODEL", "gpt-4o"),
        api_key=os.getenv("OPENAI_API_KEY", ""),
        base_url=os.getenv("OPENAI_BASE_URL"),
    )

    return Agent(
        llm=llm,
        config=AgentConfig(
            name="nova",
            system_prompt=(
                "You are Nova, a helpful AI assistant with access to tools. "
                "Use tools when they help answer the user's question more accurately. "
                "Format your responses with Markdown."
            ),
        ),
        tools=tools,
        memory=ShortTermMemory(max_size=50),
    )


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class ChatResponse(BaseModel):
    content: str
    session_id: str
    tools_used: list[str]


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())
    agent = sessions.get(session_id)
    if not agent:
        agent = _build_agent()
        sessions[session_id] = agent

    response = await agent.run(req.message)

    tools_used = [tc.name for tc in response.tool_calls]

    return ChatResponse(
        content=response.content,
        session_id=session_id,
        tools_used=tools_used,
    )


@app.post("/api/reset")
async def reset(req: ChatRequest):
    session_id = req.session_id
    if session_id and session_id in sessions:
        sessions[session_id].clear_history()
    return {"status": "ok"}


@app.get("/api/health")
async def health():
    return {"status": "healthy", "sessions": len(sessions)}
