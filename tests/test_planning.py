"""Tests for the planning system."""

import pytest

from nova_agent.planning.planner import Plan, Task, TaskStatus


class TestTask:
    def test_create_task(self):
        t = Task(description="Research the topic")
        assert t.description == "Research the topic"
        assert t.status == TaskStatus.PENDING
        assert t.id

    def test_task_dependencies(self):
        t1 = Task(description="Step 1")
        t2 = Task(description="Step 2", depends_on=[t1.id])
        assert t1.id in t2.depends_on


class TestPlan:
    def test_create_plan(self):
        p = Plan(goal="Build a website")
        assert p.goal == "Build a website"
        assert p.tasks == []

    def test_get_remaining_tasks(self):
        t1 = Task(description="Task 1", status=TaskStatus.COMPLETED)
        t2 = Task(description="Task 2", status=TaskStatus.PENDING)
        p = Plan(goal="Test", tasks=[t1, t2])
        remaining = p.get_remaining_tasks()
        assert len(remaining) == 1
        assert remaining[0].description == "Task 2"

    def test_is_complete(self):
        t1 = Task(description="Done", status=TaskStatus.COMPLETED)
        t2 = Task(description="Skipped", status=TaskStatus.SKIPPED)
        p = Plan(goal="Test", tasks=[t1, t2])
        assert p.is_complete()

    def test_is_not_complete(self):
        t1 = Task(description="Done", status=TaskStatus.COMPLETED)
        t2 = Task(description="Pending", status=TaskStatus.PENDING)
        p = Plan(goal="Test", tasks=[t1, t2])
        assert not p.is_complete()

    def test_get_next_task(self):
        t1 = Task(description="First")
        t2 = Task(description="Second", depends_on=[t1.id])
        p = Plan(goal="Test", tasks=[t1, t2])
        next_t = p.get_next_task()
        assert next_t is not None
        assert next_t.description == "First"

    def test_get_next_task_with_deps(self):
        t1 = Task(description="First", status=TaskStatus.COMPLETED)
        t2 = Task(description="Second", depends_on=[t1.id])
        p = Plan(goal="Test", tasks=[t1, t2])
        next_t = p.get_next_task()
        assert next_t is not None
        assert next_t.description == "Second"

    def test_mark_complete(self):
        t = Task(description="Do it")
        p = Plan(goal="Test", tasks=[t])
        p.mark_complete(t.id, "done!")
        assert t.status == TaskStatus.COMPLETED
        assert t.result == "done!"

    def test_mark_failed(self):
        t = Task(description="Do it")
        p = Plan(goal="Test", tasks=[t])
        p.mark_failed(t.id, "error!")
        assert t.status == TaskStatus.FAILED

    def test_summary(self):
        t1 = Task(description="A", status=TaskStatus.COMPLETED)
        t2 = Task(description="B", status=TaskStatus.PENDING)
        p = Plan(goal="Test goal", tasks=[t1, t2])
        assert "1/2" in p.summary()
