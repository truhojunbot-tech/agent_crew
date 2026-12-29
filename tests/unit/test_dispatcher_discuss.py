"""Tests for dispatcher mode handling of discuss tasks.

Bugs caught:
- Dispatcher loop ignored task_type=discuss (tasks stuck in pending forever)
- claude -p --output-format stream-json missing --verbose flag (exit code 2)
"""
import asyncio
import inspect
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import agent_crew.server as srv_module
from agent_crew.queue import TaskQueue, TaskRequest, TaskResult
from agent_crew.server import create_app


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _discuss_payload(task_id: str, agent: str = "claude") -> dict:
    return {
        "task_id": task_id,
        "task_type": "discuss",
        "description": "Discuss: test topic",
        "branch": "main",
        "priority": 3,
        "context": {"agent": agent, "perspective": "analyst", "round": 1},
        "project": "test_project",
    }


# ---------------------------------------------------------------------------
# U-DD01: Dispatcher loop dispatches discuss tasks per agent
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("explicit_tester", [False, True])
def test_u_dd01_dispatcher_loop_picks_up_discuss_tasks(
        tmp_db, tmp_path, unused_tcp_port, explicit_tester):
    """In dispatcher mode, pending discuss tasks must transition to in_progress
    within seconds — not remain stuck as 'pending' forever.

    Root cause of bug: _dispatcher_loop only looped over
    ('implementer','reviewer','tester') and never called
    dequeue_discuss_for_agent, so discuss tasks were never dispatched.
    """
    worktrees = {}
    for agent in ("claude", "codex", "gemini"):
        worktree_dir = tmp_path / agent
        worktree_dir.mkdir()
        (worktree_dir / ".git").mkdir()
        worktrees[agent] = str(worktree_dir)

    state = {
        "worktrees": worktrees,
    }
    if explicit_tester:
            state["role_agents"] = {"implementer": "codex", "reviewer": "claude",
                                    "tester": "script"}
    state_file = tmp_path / "state.json"
    state_file.write_text(json.dumps(state))

    # Track which agents were dispatched
    dispatched_agents: list[str] = []

    async def fake_subprocess(*args, **kwargs):
        # Determine which agent based on command args
        cmd_args = list(args)
        cmd0 = str(cmd_args[0]) if cmd_args else ""
        # gemini role now dispatches via the `agy` binary (Antigravity CLI).
        if "gemini" in cmd0 or cmd0.endswith("/agy") or cmd0 == "agy":
            dispatched_agents.append("gemini")
        elif "codex" in cmd0:
            dispatched_agents.append("codex")
        else:
            dispatched_agents.append("claude")
        assert kwargs["cwd"] == worktrees[dispatched_agents[-1]]
        proc = MagicMock()
        proc.returncode = 0
        proc.kill = MagicMock()
        # Simulate instant success
        future = asyncio.get_event_loop().create_future()
        future.set_result(0)
        proc.wait = AsyncMock(return_value=0)
        return proc

    with patch.dict(os.environ, {
        "AGENT_CREW_DISPATCHER": "1",
        "AGENT_CREW_DISPATCH_INTERVAL": "0.05",
        "AGENT_CREW_WORKTREE_SYNC_DISABLED": "1",
    }):
        with patch("asyncio.create_subprocess_exec", side_effect=fake_subprocess):
            with patch("subprocess.run", return_value=MagicMock(returncode=0, stdout="", stderr="")):
                app = create_app(
                    db_path=tmp_db,
                        project="test_project",
                    pane_map={},
                    port=unused_tcp_port,
                    state_path=str(state_file),
                    watchdog_disabled=True,
                    anomaly_disabled=True,
                )
                with TestClient(app) as client:
                    for agent in ("claude", "codex", "gemini"):
                        resp = client.post("/tasks", json=_discuss_payload(f"t_{agent}", agent),
                                           headers={"X-Agent-Crew-Project": "test_project"})
                        assert resp.status_code == 201

                    # Worktree preparation runs in a worker thread, so a fixed
                    # tick count does not guarantee all three agents spawned.
                    deadline = time.monotonic() + 10
                    while set(dispatched_agents) != {"claude", "codex", "gemini"}:
                        if time.monotonic() >= deadline:
                            break
                        time.sleep(0.02)

    # Verify all 3 agents were dispatched
    assert "claude" in dispatched_agents, f"claude discuss task not dispatched; got {dispatched_agents}"
    assert "codex" in dispatched_agents, f"codex discuss task not dispatched; got {dispatched_agents}"
    assert "gemini" in dispatched_agents, f"gemini discuss task not dispatched; got {dispatched_agents}"


def test_concurrent_protocol_recovery_publishes_only_complete_ports(tmp_path, monkeypatch):
    """Pause the first writer after opening its file, before writing any bytes."""
    port_file = tmp_path / "port"
    opened = threading.Event()
    resume = threading.Event()
    fdopen = os.fdopen

    def pause_first_open(target, *args, **kwargs):
        stream = (fdopen if isinstance(target, int) else open)(target, *args, **kwargs)
        if not opened.is_set():
            opened.set()
            if not resume.wait(5):
                stream.close()
                raise TimeoutError("second protocol writer did not finish")
        return stream

    # Exercise both the original direct open and a staged file descriptor.
    monkeypatch.setattr(srv_module, "open", pause_first_open, raising=False)
    monkeypatch.setattr(os, "fdopen", pause_first_open)

    def recover(agent, role):
        worktree = tmp_path / agent
        worktree.mkdir()
        return srv_module._ensure_role_protocol(
            role, str(worktree), "demo", str(port_file), agent=agent, port=8105)

    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(recover, "codex", "implementer")
        try:
            assert opened.wait(5)
            assert recover("claude", "reviewer")
            assert port_file.read_text() == "8105\n"
        finally:
            resume.set()
        assert first.result(timeout=5)
    assert port_file.read_text() == "8105\n"
    assert (tmp_path / "claude/.claude/CLAUDE.md").is_file()
    assert (tmp_path / "codex/AGENTS.md").is_file()


def test_failed_port_publication_cleans_up(tmp_path, monkeypatch):
    state_dir = tmp_path / "state"
    state_dir.mkdir()

    def fail_replace(source, destination):
        raise OSError("cannot publish port")

    monkeypatch.setattr(os, "replace", fail_replace)
    assert not srv_module._ensure_role_protocol(
        "reviewer", str(tmp_path), "demo", str(state_dir / "port"), agent="claude", port=8105)
    assert not list(state_dir.iterdir())


# ---------------------------------------------------------------------------
# U-DD02: claude dispatch command includes --verbose with stream-json
# ---------------------------------------------------------------------------

def test_u_dd02_claude_dispatch_cmd_includes_verbose():
    """_dispatch_task must pass --verbose when using --output-format stream-json.

    Root cause of bug: without --verbose, claude -p exits with:
      'When using --print, --output-format=stream-json requires --verbose'
    causing every claude discuss/implement task to fail immediately.
    """
    import ast

    tree = ast.parse(inspect.getsource(srv_module))
    claude_commands = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        # Match the command initializer itself, ignoring comments and sibling
        # agy/codex branches. Claude's flags are added by a later cmd += list.
        for index, statement in enumerate(node.body):
            if not (
                isinstance(statement, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "cmd"
                        for target in statement.targets)
                and isinstance(statement.value, ast.List)
                and statement.value.elts
                and isinstance(statement.value.elts[0], ast.Constant)
                and statement.value.elts[0].value == "claude"
            ):
                continue
            args = list(statement.value.elts)
            for addition in node.body[index + 1:]:
                if (isinstance(addition, ast.AugAssign)
                        and isinstance(addition.target, ast.Name)
                        and addition.target.id == "cmd"
                        and isinstance(addition.op, ast.Add)
                        and isinstance(addition.value, ast.List)):
                    args.extend(addition.value.elts)
            claude_commands.append([
                arg.value for arg in args if isinstance(arg, ast.Constant)
            ])

    assert len(claude_commands) == 1, "Expected one Claude dispatch command"
    command = claude_commands[0]
    assert "stream-json" in command, "Claude dispatch must use stream-json"
    assert "--verbose" in command, (
        "claude -p --output-format stream-json requires --verbose flag"
    )


# ---------------------------------------------------------------------------
# U-DD03: discuss tasks dispatched concurrently (not blocked by each other)
# ---------------------------------------------------------------------------

def test_u_dd03_discuss_tasks_dequeue_per_agent_independently(tmp_db):
    """dequeue_discuss_for_agent must allow all three agents to dequeue
    simultaneously without blocking each other (separate in_progress slots)."""
    tq = TaskQueue(tmp_db)
    for agent in ("claude", "codex", "gemini"):
        tq.enqueue(TaskRequest(
            task_id=f"slot_{agent}",
            task_type="discuss",
            description="discuss",
            context={"agent": agent, "perspective": "analyst"},
        ))

    # All three can be dequeued at the same time
    t_claude = tq.dequeue_discuss_for_agent("claude")
    t_codex = tq.dequeue_discuss_for_agent("codex")
    t_gemini = tq.dequeue_discuss_for_agent("gemini")

    assert t_claude is not None, "claude discuss task should be dequeued"
    assert t_codex is not None, "codex discuss task should be dequeued"
    assert t_gemini is not None, "gemini discuss task should be dequeued"

    # All three in_progress — no cross-agent blocking
    assert tq.has_discuss_in_progress_for_agent("claude")
    assert tq.has_discuss_in_progress_for_agent("codex")
    assert tq.has_discuss_in_progress_for_agent("gemini")


# ---------------------------------------------------------------------------
# U-DD04: discuss tasks not mixed with role-based task slots
# ---------------------------------------------------------------------------

def test_u_dd04_discuss_slots_independent_from_role_slots(tmp_db):
    """A discuss task for 'claude' must not block the 'implementer' slot,
    and vice versa — they use different slot keys in the dispatcher."""
    tq = TaskQueue(tmp_db)

    # Enqueue a discuss task for claude and an implement task
    tq.enqueue(TaskRequest(
        task_id="discuss_1",
        task_type="discuss",
        description="discuss",
        context={"agent": "claude", "perspective": "analyst"},
    ))
    tq.enqueue(TaskRequest(
        task_id="impl_1",
        task_type="implement",
        description="implement",
        context={},
    ))

    # Can dequeue both independently
    discuss_task = tq.dequeue_discuss_for_agent("claude")
    impl_task = tq.dequeue(role="implementer")

    assert discuss_task is not None and discuss_task.task_id == "discuss_1"
    assert impl_task is not None and impl_task.task_id == "impl_1"
