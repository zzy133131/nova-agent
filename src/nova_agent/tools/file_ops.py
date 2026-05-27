from __future__ import annotations

import json
from pathlib import Path
from typing import Any


from nova_agent.tools.base import BaseTool, ToolResult


class FileOpsTool(BaseTool):
    """Read, write, and list files on the local filesystem."""

    def __init__(self, workspace_dir: str = ".") -> None:
        self.workspace = Path(workspace_dir).resolve()

    @property
    def name(self) -> str:
        return "file_ops"

    @property
    def description(self) -> str:
        return "Read, write, list, or delete files within the workspace directory."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "operation": {
                "type": "string",
                "enum": ["read", "write", "list", "delete"],
                "description": "The file operation to perform.",
            },
            "path": {
                "type": "string",
                "description": "File path relative to workspace.",
            },
            "content": {
                "type": "string",
                "description": "Content to write (required for write operation).",
            },
        }

    def _resolve_path(self, rel_path: str) -> Path:
        full = (self.workspace / rel_path).resolve()
        if not str(full).startswith(str(self.workspace)):
            raise ValueError(f"Path traversal detected: {rel_path}")
        return full

    async def execute(
        self,
        operation: str = "read",
        path: str = "",
        content: str = "",
        **kwargs: Any,
    ) -> ToolResult:
        if not path and operation != "list":
            return ToolResult.err("Path is required.")

        try:
            if operation == "list":
                target = self._resolve_path(path) if path else self.workspace
                if not target.exists():
                    return ToolResult.ok("Directory is empty.")
                items = []
                for p in sorted(target.iterdir()):
                    prefix = "[DIR] " if p.is_dir() else "[FILE]"
                    items.append(f"{prefix} {p.name}")
                return ToolResult.ok("\n".join(items) if items else "(empty)")

            resolved = self._resolve_path(path)

            if operation == "read":
                if not resolved.exists():
                    return ToolResult.err(f"File not found: {path}")
                text = resolved.read_text(encoding="utf-8")
                return ToolResult.ok(text, size=len(text))

            elif operation == "write":
                resolved.parent.mkdir(parents=True, exist_ok=True)
                resolved.write_text(content, encoding="utf-8")
                return ToolResult.ok(f"Written {len(content)} bytes to {path}")

            elif operation == "delete":
                if not resolved.exists():
                    return ToolResult.err(f"File not found: {path}")
                resolved.unlink()
                return ToolResult.ok(f"Deleted: {path}")

            else:
                return ToolResult.err(f"Unknown operation: {operation}. Use read/write/list/delete.")

        except ValueError as e:
            return ToolResult.err(str(e))
        except Exception as e:
            return ToolResult.err(f"File operation failed: {e}")
