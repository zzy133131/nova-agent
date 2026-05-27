from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from nova_agent.llm.base import BaseLLM


class TaskStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class Task:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    description: str = ""
    status: TaskStatus = TaskStatus.PENDING
    depends_on: list[str] = field(default_factory=list)
    result: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Plan:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    goal: str = ""
    tasks: list[Task] = field(default_factory=list)
    created_at: float = 0.0

    def get_remaining_tasks(self) -> list[Task]:
        return [t for t in self.tasks if t.status in (TaskStatus.PENDING, TaskStatus.IN_PROGRESS)]

    def get_next_task(self) -> Task | None:
        for t in self.tasks:
            if t.status != TaskStatus.PENDING:
                continue
            if all(
                d in [c.id for c in self.tasks if c.status == TaskStatus.COMPLETED]
                for d in t.depends_on
            ):
                return t
        return None

    def is_complete(self) -> bool:
        return all(
            t.status in (TaskStatus.COMPLETED, TaskStatus.SKIPPED, TaskStatus.FAILED)
            for t in self.tasks
        )

    def mark_complete(self, task_id: str, result: str | None = None) -> None:
        for t in self.tasks:
            if t.id == task_id:
                t.status = TaskStatus.COMPLETED
                t.result = result

    def mark_failed(self, task_id: str, error: str) -> None:
        for t in self.tasks:
            if t.id == task_id:
                t.status = TaskStatus.FAILED
                t.result = error

    def summary(self) -> str:
        done = sum(1 for t in self.tasks if t.status == TaskStatus.COMPLETED)
        return f"Plan '{self.goal[:60]}': {done}/{len(self.tasks)} tasks complete"


class Planner:
    """Decomposes a goal into executable tasks using an LLM."""

    PLANNING_PROMPT = """You are a task planner. Break down the following goal into a sequence of concrete, actionable tasks.

Goal: {goal}

Rules:
1. Each task should be a single, self-contained action.
2. Order tasks logically — later tasks can depend on earlier ones.
3. Output each task on a new line starting with "TASK:" followed by the description.
4. If a task depends on a previous task, add "[DEPENDS_ON:<task_number>]" at the end.
5. Keep it to 3-7 tasks max.

Example output:
TASK: Research the current market price of the product
TASK: Compare prices across 3 major competitors [DEPENDS_ON:1]
TASK: Generate a pricing recommendation report [DEPENDS_ON:2]
"""

    def __init__(self, llm: BaseLLM) -> None:
        self.llm = llm

    async def create_plan(self, goal: str) -> Plan:
        import time

        prompt = self.PLANNING_PROMPT.format(goal=goal)
        response = await self.llm.chat(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=1024,
        )

        tasks: list[Task] = []
        task_num = 0
        deps_map: dict[int, list[str]] = {}

        for line in response.content.split("\n"):
            line = line.strip()
            if not line.upper().startswith("TASK:"):
                continue
            task_num += 1
            description = line[5:].strip()

            import re
            dep_match = re.search(r"\[DEPENDS_ON:(.*?)\]", description)
            if dep_match:
                description = re.sub(r"\s*\[DEPENDS_ON:.*?\]", "", description).strip()
                deps = [int(x.strip()) for x in dep_match.group(1).split(",")]
                deps_map[task_num] = deps

            tasks.append(Task(description=description))

        for task_num, dep_indices in deps_map.items():
            if task_num <= len(tasks):
                task = tasks[task_num - 1]
                task.depends_on = [
                    tasks[i - 1].id for i in dep_indices if 0 < i <= len(tasks)
                ]

        return Plan(
            goal=goal,
            tasks=tasks,
            created_at=time.time(),
        )
