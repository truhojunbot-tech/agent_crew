"""Capture the reviewer's stdin on a copy so cascade tests can continue."""
import asyncio
import json
import sqlite3
from contextlib import closing
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from agent_crew import server
from agent_crew.queue import TaskQueue
from tests.dispatch_stdin import CapturedStdin


@pytest.fixture(name="send_pane")
def capture_review(tmp_path, monkeypatch, unused_tcp_port):
    wt = tmp_path / "reviewer"
    wt.mkdir()
    state = tmp_path / "review-state.json"
    state.write_text(json.dumps({"role_agents": {"implementer": "codex",
        "reviewer": "claude", "tester": "script"}, "worktrees": {"claude": str(wt)}}))
    monkeypatch.setattr(server, "_prepare_worktree_for_task",
                        lambda *a, **kw: kw["task_context"].get("reviewed_sha", "a" * 40))

    def send(queue, task_id):
        db = str(wt / "tasks.db")
        with closing(queue._connect()) as source, closing(sqlite3.connect(db)) as dest:
            source.backup(dest)
        captured = []

        async def spawn(*args, **kwargs):
            captured.append(CapturedStdin(kwargs["stdin"]).text())
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.execute("UPDATE tasks SET status='completed' WHERE task_id=?", (task_id,))
            return AsyncMock(pid=1234, returncode=0, stdin=None)

        monkeypatch.setattr(server.asyncio, "create_subprocess_exec", spawn)
        app = server.create_app(db_path=db, state_path=str(state), project="demo",
                                port=unused_tcp_port, watchdog_disabled=True, anomaly_disabled=True)
        with TestClient(app):
            task = TaskQueue(db).dequeue(role="reviewer")
            assert task.task_id == task_id
            asyncio.run(app.state.dispatch_task(task, "reviewer"))
        message, = captured
        events = map(json.loads, (wt / "context_events.jsonl").read_text().splitlines())
        receipt = next((e["review_history"] for e in events if "review_history" in e), {})
        return message, receipt

    return send
