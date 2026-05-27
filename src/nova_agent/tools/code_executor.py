from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any


from nova_agent.tools.base import BaseTool, ToolResult


class CodeExecutorTool(BaseTool):
    """Execute Python code in a sandboxed temporary environment."""

    @property
    def name(self) -> str:
        return "code_executor"

    @property
    def description(self) -> str:
        return (
            "Execute Python code in an isolated temporary directory. "
            "Use this for calculations, data processing, or testing logic."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "code": {
                "type": "string",
                "description": "The Python code to execute.",
            },
            "timeout": {
                "type": "integer",
                "description": "Execution timeout in seconds (default: 30, max: 120).",
            },
        }

    async def execute(self, code: str = "", timeout: int = 30, **kwargs: Any) -> ToolResult:
        if not code:
            return ToolResult.err("Code is required.")

        timeout = min(max(timeout, 5), 120)

        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "script.py"
            script_path.write_text(code, encoding="utf-8")

            try:
                result = subprocess.run(
                    ["python3", str(script_path)],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    cwd=tmpdir,
                )
                output = result.stdout
                if result.stderr:
                    output += f"\n[stderr]\n{result.stderr}"

                return ToolResult.ok(
                    output.strip() or "(no output)",
                    exit_code=result.returncode,
                )
            except subprocess.TimeoutExpired:
                return ToolResult.err(f"Code execution timed out after {timeout}s.")
            except FileNotFoundError:
                return ToolResult.err("Python3 not found in PATH.")
            except Exception as e:
                return ToolResult.err(f"Execution error: {e}")
