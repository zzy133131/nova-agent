from __future__ import annotations

from typing import Any

import httpx

from nova_agent.tools.base import BaseTool, ToolResult


class HttpClientTool(BaseTool):
    """Make HTTP requests to external APIs."""

    @property
    def name(self) -> str:
        return "http_client"

    @property
    def description(self) -> str:
        return "Make HTTP requests (GET/POST) to external APIs and return the response."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "url": {
                "type": "string",
                "description": "The URL to request.",
            },
            "method": {
                "type": "string",
                "enum": ["GET", "POST"],
                "description": "HTTP method (default: GET).",
            },
            "headers": {
                "type": "string",
                "description": "JSON-encoded headers.",
            },
            "body": {
                "type": "string",
                "description": "Request body for POST requests.",
            },
        }

    async def execute(
        self,
        url: str = "",
        method: str = "GET",
        headers: str = "{}",
        body: str = "",
        **kwargs: Any,
    ) -> ToolResult:
        if not url:
            return ToolResult.err("URL is required.")

        import json

        try:
            parsed_headers = json.loads(headers) if headers else {}
        except json.JSONDecodeError:
            return ToolResult.err("Invalid JSON in headers.")

        try:
            async with httpx.AsyncClient(timeout=30.0, headers=parsed_headers) as client:
                if method.upper() == "POST":
                    resp = await client.post(url, content=body)
                else:
                    resp = await client.get(url)

                resp.raise_for_status()

                try:
                    data = resp.json()
                    output = json.dumps(data, indent=2, ensure_ascii=False)
                except (json.JSONDecodeError, ValueError):
                    output = resp.text[:5000]

                return ToolResult.ok(
                    output,
                    status_code=resp.status_code,
                    content_type=resp.headers.get("content-type", ""),
                )
        except httpx.HTTPStatusError as e:
            return ToolResult.err(f"HTTP {e.response.status_code}: {e.response.text[:500]}")
        except Exception as e:
            return ToolResult.err(f"Request failed: {e}")
