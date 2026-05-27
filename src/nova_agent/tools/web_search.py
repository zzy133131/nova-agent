from __future__ import annotations

from typing import Any

import httpx

from nova_agent.tools.base import BaseTool, ToolResult


class WebSearchTool(BaseTool):
    """Search the web using DuckDuckGo instant answers."""

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return "Search the web for information. Returns relevant results with titles and snippets."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "query": {
                "type": "string",
                "description": "The search query to look up.",
            },
            "num_results": {
                "type": "integer",
                "description": "Number of results to return (default: 5, max: 10).",
            },
        }

    async def execute(self, query: str = "", num_results: int = 5, **kwargs: Any) -> ToolResult:
        if not query:
            return ToolResult.err("Search query is required.")

        num_results = min(max(num_results, 1), 10)

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(
                    "https://api.duckduckgo.com/",
                    params={"q": query, "format": "json", "no_html": 1},
                )
                resp.raise_for_status()
                data = resp.json()

            results = []
            abstract = data.get("AbstractText", "")
            if abstract:
                results.append(f"Summary: {abstract}")

            source = data.get("AbstractURL", "")
            if source:
                results.append(f"Source: {source}")

            for topic in data.get("RelatedTopics", [])[:num_results]:
                if isinstance(topic, dict) and topic.get("Text"):
                    results.append(f"- {topic['Text']}")

            if not results:
                return ToolResult.ok(f"No results found for '{query}'.")

            return ToolResult.ok("\n".join(results))
        except Exception as e:
            return ToolResult.err(f"Search failed: {e}")
