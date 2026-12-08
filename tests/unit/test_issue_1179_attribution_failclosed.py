"""#1179: fail-closed dispatch writes on SQLite lock/error + audited attribution repair."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
from types import SimpleNamespace

from click.testing import CliRunner
from fastapi.testclient import TestClient
import pytest

import agent_crew.chatgpt_review as chatgpt_review
import agent_crew.cli as cli_module
import agent_crew.server as server_module
from agent_crew.attribution_repair import (
    AUDIT_EVENT_NAME,
    AttributionRepairRefused,
    repair_task_attribution,
)
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app


class _FakeProc:
    def __init__(self, pid: int = 42424, returncode: int = 0):
        self.pid = pid
        self.returncode = returncode
        self.killed = False

    async def wait(self):
        return self.returncode

    def kill(self):
        self.killed = True


def _setup_dispatcher_app(tmp_db, tmp_path, monkeypatch, *, role_map=None):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setattr(server_module, "_WORKTREE_SYNC_DISABLED", True)
    monkeypatch.setattr(server_module, "_ensure_role_protocol", lambda *a, **k: True)
    monkeypatch.setattr(server_module, "codex_session_for_cwd", lambda *a: "")
    monkeypatch.setattr(server_module, "codex_context_exceeds_cap", lambda *a, **k: (False, {}))
    monkeypatch.setattr(server_module, "claude_context_exceeds_cap", lambda *a, **k: (False, {}))
    monkeypatch.setattr(server_module, "agy_conversation_size", lambda *a, **k: (0, None))
    state_path = tmp_path / "state.json"
    state_data = {}
    if role_map:
        state_data["role_agents"] = role_map
    state_path.write_text(json.dumps(state_data))
    app = create_app(
        tmp_db,
        project="athena",
        pane_map={},
        worktree_map={"implementer": str(tmp_path), "reviewer": str(tmp_path), "tester": str(tmp_path)},
        state_path=str(state_path),
        watchdog_disabled=True,
        anomaly_disabled=True,
    )
    return app


def _count_attribution_rows(db_path: str, task_id: str) -> int:
    with sqlite3.connect(db_path) as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM task_attribution WHERE task_id = ?", (task_id,)
        ).fetchone()[0]


# ── Part 1: Dispatch & completion fail-closed + bounded retry ────────────


def test_locked_record_attribution_requeues_without_provider_launch(tmp_db, tmp_path, monkeypatch):
    app = _setup_dispatcher_app(tmp_db, tmp_path, monkeypatch)
    spawned = []
    dispatched = []
    attr_calls = 0

    async def fake_spawn(*cmd, **kwargs):
        spawned.append(cmd)
        return _FakeProc()

    real_record_dispatch = TaskQueue.record_dispatch

    def spy_record_dispatch(self, *args, **kwargs):
        dispatched.append(args)
        return real_record_dispatch(self, *args, **kwargs)

    def locked_attr(self, *args, **kwargs):
        nonlocal attr_calls
        attr_calls += 1
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(TaskQueue, "record_dispatch", spy_record_dispatch)
    monkeypatch.setattr(TaskQueue, "record_attribution", locked_attr)

    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(
        task_id="attr-locked-1", task_type="implement", description="work",
        branch="agent/1179", project="athena",
    ))
    claim = queue.dequeue(role="implementer", agent="codex",
                          claimed_via="dispatcher", claim_source="dispatcher")
    assert claim is not None

    with TestClient(app):
        asyncio.run(app.state.dispatch_task(claim, "implementer"))

    assert attr_calls == 3
    assert spawned == []
    assert dispatched == []
    assert queue.get_task_status("attr-locked-1") == "pending"
    assert _count_attribution_rows(tmp_db, "attr-locked-1") == 0
    events = queue.get_exec_state("attr-locked-1")["events"]
    requeued = [e for e in events if e["event"] == "requeued"]
    assert requeued and requeued[-1]["reason"] == "attribution_unrecorded"


def test_real_sqlite_write_lock_at_record_attribution_commit_fails_closed(tmp_db, tmp_path, monkeypatch):
    """Hold an actual SQLite BEGIN IMMEDIATE lock so record_attribution fails at commit."""
    app = _setup_dispatcher_app(tmp_db, tmp_path, monkeypatch)
    spawned = []

    async def fake_spawn(*cmd, **kwargs):
        spawned.append(cmd)
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)

    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(
        task_id="real-lock-attr", task_type="implement", description="work",
        branch="agent/1179", project="athena",
    ))
    claim = queue.dequeue(role="implementer", agent="codex",
                          claimed_via="dispatcher", claim_source="dispatcher")
    assert claim is not None

    # Use a short busy_timeout on record_attribution's connection so the real
    # SQLite lock triggers OperationalError("database is locked") quickly.
    real_record_attr = TaskQueue.record_attribution

    def short_timeout_record_attr(self, *args, **kwargs):
        orig_connect = self._connect

        def fast_connect():
            conn = sqlite3.connect(self._db_path, timeout=0.02, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            return conn

        self._connect = fast_connect
        try:
            return real_record_attr(self, *args, **kwargs)
        finally:
            self._connect = orig_connect

    monkeypatch.setattr(TaskQueue, "record_attribution", short_timeout_record_attr)

    # Pre-create context_state before holding the write lock so the lock hits
    # specifically during record_attribution.
    queue.get_or_create_context(
        project="athena", agent="codex", worktree_path=str(tmp_path),
        role="implementer", task_id="real-lock-attr",
    )
    monkeypatch.setattr(
        TaskQueue, "get_or_create_context",
        lambda self, **kw: {
            "context_key": "k", "context_id": "cid", "context_policy": "fresh",
            "context_generation": 1, "session_task_index": 1,
            "previous_task_id": "", "provider_session_id": "",
        },
    )

    locker = sqlite3.connect(tmp_db, isolation_level=None)
    try:
        real_requeue = TaskQueue.requeue_dispatcher_claim

        def unlock_then_requeue(self, *args, **kwargs):
            if locker.in_transaction:
                locker.execute("ROLLBACK")
            return real_requeue(self, *args, **kwargs)

        monkeypatch.setattr(TaskQueue, "requeue_dispatcher_claim", unlock_then_requeue)
        with TestClient(app):
            locker.execute("BEGIN IMMEDIATE")
            asyncio.run(app.state.dispatch_task(claim, "implementer"))
    finally:
        if locker.in_transaction:
            locker.execute("ROLLBACK")
        locker.close()

    assert spawned == []
    assert _count_attribution_rows(tmp_db, "real-lock-attr") == 0
    assert queue.get_task_status("real-lock-attr") == "pending"


def test_locked_record_attribution_succeeds_after_retry_with_single_row(tmp_db, tmp_path, monkeypatch):
    app = _setup_dispatcher_app(tmp_db, tmp_path, monkeypatch)
    spawned = []
    attr_calls = 0
    real_record_attr = TaskQueue.record_attribution

    def flaky_attr(self, *args, **kwargs):
        nonlocal attr_calls
        attr_calls += 1
        if attr_calls < 3:
            raise sqlite3.OperationalError("database is locked")
        return real_record_attr(self, *args, **kwargs)

    async def fake_spawn(*cmd, **kwargs):
        spawned.append(cmd)
        return _FakeProc()

    monkeypatch.setattr(TaskQueue, "record_attribution", flaky_attr)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)

    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(
        task_id="attr-retry-ok", task_type="implement", description="work",
        branch="agent/1179", project="athena",
    ))
    claim = queue.dequeue(role="implementer", agent="codex",
                          claimed_via="dispatcher", claim_source="dispatcher")
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(claim, "implementer"))

    assert attr_calls == 3
    assert len(spawned) == 1
    assert _count_attribution_rows(tmp_db, "attr-retry-ok") == 1
    row = queue.get_attribution("attr-retry-ok")
    assert row is not None
    assert row["agent"] == "codex"
    assert row["role"] == "implementer"


def test_exception_midway_through_attribution_fields_fails_closed_no_spawn(tmp_db, tmp_path, monkeypatch):
    app = _setup_dispatcher_app(tmp_db, tmp_path, monkeypatch)
    spawned = []
    dispatched = []

    async def fake_spawn(*cmd, **kwargs):
        spawned.append(cmd)
        return _FakeProc()

    real_record_dispatch = TaskQueue.record_dispatch
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(
        TaskQueue, "record_dispatch",
        lambda self, *a, **k: (dispatched.append(a), real_record_dispatch(self, *a, **k))[1],
    )

    real_run = subprocess.run

    def explode_on_git_branch(cmd, *args, **kwargs):
        if isinstance(cmd, list) and "rev-parse" in cmd:
            raise RuntimeError("injected midway attribution field failure")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", explode_on_git_branch)

    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(
        task_id="attr-midway-err", task_type="implement", description="work",
        branch="agent/1179", project="athena",
    ))
    claim = queue.dequeue(role="implementer", agent="codex",
                          claimed_via="dispatcher", claim_source="dispatcher")
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(claim, "implementer"))

    assert spawned == []
    assert dispatched == []
    assert _count_attribution_rows(tmp_db, "attr-midway-err") == 0
    assert queue.get_task_status("attr-midway-err") == "failed"
    res = queue.get_result("attr-midway-err")
    assert res is not None and res.error_info["reason"] == "attribution_unrecorded"


def test_dispatch_record_fails_after_attribution_succeeded_then_retry_leaves_one_row(
    tmp_db, tmp_path, monkeypatch
):
    app = _setup_dispatcher_app(tmp_db, tmp_path, monkeypatch)
    spawned = []
    dispatch_calls = 0
    fail_dispatch = True
    real_record_dispatch = TaskQueue.record_dispatch

    def controlled_record_dispatch(self, *args, **kwargs):
        nonlocal dispatch_calls
        dispatch_calls += 1
        if fail_dispatch:
            raise sqlite3.OperationalError("database is locked")
        return real_record_dispatch(self, *args, **kwargs)

    async def fake_spawn(*cmd, **kwargs):
        spawned.append(cmd)
        return _FakeProc()

    monkeypatch.setattr(TaskQueue, "record_dispatch", controlled_record_dispatch)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)

    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(
        task_id="dispatch-after-attr", task_type="implement", description="work",
        branch="agent/1179", project="athena",
    ))
    claim1 = queue.dequeue(role="implementer", agent="codex",
                           claimed_via="dispatcher", claim_source="dispatcher")
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(claim1, "implementer"))

    assert dispatch_calls == 3
    assert spawned == []
    assert queue.get_task_status("dispatch-after-attr") == "pending"
    assert _count_attribution_rows(tmp_db, "dispatch-after-attr") == 1

    # Now the lock clears and the requeued task is retried.
    fail_dispatch = False
    claim2 = queue.dequeue(role="implementer", agent="codex",
                           claimed_via="dispatcher", claim_source="dispatcher")
    assert claim2 is not None and claim2.task_id == "dispatch-after-attr"
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(claim2, "implementer"))

    assert len(spawned) == 1
    assert _count_attribution_rows(tmp_db, "dispatch-after-attr") == 1


def test_dispatch_record_non_lock_error_not_swallowed_and_no_spawn(tmp_db, tmp_path, monkeypatch):
    app = _setup_dispatcher_app(tmp_db, tmp_path, monkeypatch)
    spawned = []

    async def fake_spawn(*cmd, **kwargs):
        spawned.append(cmd)
        return _FakeProc()

    real_append = TaskQueue._append_exec_event_on

    def boom(conn, task_id, event, at, **fields):
        if event == "dispatched":
            raise sqlite3.DatabaseError("injected exec-state sqlite write failure")
        return real_append(conn, task_id, event, at, **fields)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(TaskQueue, "_append_exec_event_on", staticmethod(boom))

    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(
        task_id="dispatch-nonlock-err", task_type="implement", description="work",
        branch="agent/1179", project="athena",
    ))
    claim = queue.dequeue(role="implementer", agent="codex",
                          claimed_via="dispatcher", claim_source="dispatcher")
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(claim, "implementer"))

    assert spawned == []
    assert queue.get_task_status("dispatch-nonlock-err") == "failed"
    res = queue.get_result("dispatch-nonlock-err")
    assert res is not None and res.error_info["reason"] == "dispatch_record_failed"


def test_bind_dispatch_target_retries_lock_and_fails_closed_when_exhausted(
    tmp_db, tmp_path, monkeypatch
):
    app = _setup_dispatcher_app(tmp_db, tmp_path, monkeypatch)
    real_bind = TaskQueue.bind_dispatch_target

    # Case A: locked twice then succeeds on 3rd attempt -> pid bound, runs normally.
    bind_calls = 0

    def flaky_bind(self, *args, **kwargs):
        nonlocal bind_calls
        bind_calls += 1
        if bind_calls < 3:
            raise sqlite3.OperationalError("database is locked")
        return real_bind(self, *args, **kwargs)

    proc_ok = _FakeProc(pid=55551)

    async def fake_spawn_ok(*cmd, **kwargs):
        return proc_ok

    monkeypatch.setattr(TaskQueue, "bind_dispatch_target", flaky_bind)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn_ok)

    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(
        task_id="bind-retry-ok", task_type="implement", description="work",
        branch="agent/1179", project="athena",
    ))
    claim = queue.dequeue(role="implementer", agent="codex",
                          claimed_via="dispatcher", claim_source="dispatcher")
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(claim, "implementer"))

    assert bind_calls == 3
    assert not proc_ok.killed
    assert queue.get_exec_state("bind-retry-ok")["dispatch_target"] == "pid:55551"

    # Case B: stays locked -> child killed and task fails typed.
    bind_fail_calls = 0

    def always_locked_bind(self, *args, **kwargs):
        nonlocal bind_fail_calls
        bind_fail_calls += 1
        raise sqlite3.OperationalError("database is locked")

    proc_killed = _FakeProc(pid=55552)

    async def fake_spawn_kill(*cmd, **kwargs):
        return proc_killed

    monkeypatch.setattr(TaskQueue, "bind_dispatch_target", always_locked_bind)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn_kill)
    monkeypatch.setattr(server_module.os, "killpg", lambda pid, sig: None)
    monkeypatch.setattr(server_module, "kill_session", lambda pid, sig: [])

    queue.enqueue(TaskRequest(
        task_id="bind-locked-fail", task_type="implement", description="work",
        branch="agent/1179", project="athena",
    ))
    claim2 = queue.dequeue(role="implementer", agent="codex",
                           claimed_via="dispatcher", claim_source="dispatcher")
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(claim2, "implementer"))

    assert bind_fail_calls == 3
    assert proc_killed.killed
    assert queue.get_task_status("bind-locked-fail") == "failed"
    res2 = queue.get_result("bind-locked-fail")
    assert res2 is not None and res2.error_info["reason"] == "dispatch_target_bind_locked"


def test_result_endpoint_retries_transient_sqlite_lock(tmp_db, tmp_path, monkeypatch):
    app = _setup_dispatcher_app(tmp_db, tmp_path, monkeypatch)
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(
        task_id="result-lock-retry", task_type="test", description="run tests",
        branch="agent/1179", project="athena", context={"pr_number": 42},
    ))
    queue.dequeue(role="tester", agent="codex", claimed_via="dispatcher", claim_source="dispatcher")
    queue.record_dispatch("result-lock-retry", channel="codex_exec", agent="codex", target="pid:123")

    calls = 0
    real_submit = TaskQueue.submit_result

    def flaky_submit(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise sqlite3.OperationalError("database is locked")
        return real_submit(self, *args, **kwargs)

    monkeypatch.setattr(TaskQueue, "submit_result", flaky_submit)

    with TestClient(app) as client:
        resp = client.post(
            "/tasks/result-lock-retry/result",
            headers={"X-Agent-Crew-Project": "athena"},
            json={
                "task_id": "result-lock-retry",
                "status": "completed",
                "summary": "all targeted tests passed",
                "pr_number": 42,
            },
        )
    assert resp.status_code == 200, resp.text
    assert calls == 3
    assert queue.get_task_status("result-lock-retry") == "completed"


def test_chatgpt_review_fails_closed_before_posting_when_attribution_locked(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(
        task_id="cgpt-lock", task_type="review", description="review",
        branch="agent/1179", project="athena",
        context={"pr_number": 1147, "repo": "org/athena", "reviewed_sha": "a" * 40,
                 "agent_override": "chatgpt"},
    ))
    posted = []
    fake_gh = SimpleNamespace(
        pull=lambda repo, pr: {
            "head": {"sha": "a" * 40, "ref": "agent/1179"},
            "base": {"sha": "b" * 40, "ref": "main"},
            "title": "t", "body": "",
        },
        pull_files=lambda repo, pr: [],
        post_comment=lambda repo, pr, body: posted.append((repo, pr, body)) or {"id": 1},
    )
    monkeypatch.setattr(chatgpt_review, "request_thread", lambda *a, **k: (("org/athena", 1147), ""))
    monkeypatch.setattr(
        TaskQueue, "record_attribution",
        lambda *a, **k: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")),
    )
    outcome = chatgpt_review.dispatch_chatgpt_review(
        queue, gh=fake_gh, role_to_agent={"reviewer": "chatgpt"},
    )
    assert outcome is not None
    assert outcome.action == "attribution_unrecorded"
    assert posted == []
    assert queue.get_task_status("cgpt-lock") == "pending"


# ── Part 2: Audited attribution repair + CLI ─────────────────────────────


def _seed_completed_task_without_attribution(
    db_path: str,
    task_id: str,
    *,
    project: str = "athena",
    agent: str = "gemini",
    role: str = "implementer",
    task_type: str = "implement",
    branch: str = "agent/athena-878-replyclaims",
    pr_number: int = 1147,
    result_commit: str = "1234567890abcdef1234567890abcdef12345678",
    repo: str = "truhojunbot-tech/athena",
    with_dispatch_record: bool = True,
    with_claim_record: bool = True,
) -> TaskQueue:
    queue = TaskQueue(db_path)
    queue.enqueue(TaskRequest(
        task_id=task_id,
        task_type=task_type,
        description="implement fix",
        branch=branch,
        project=project,
        context={
            "repo": repo,
            "pr_number": pr_number,
            "result_branch": branch,
            "result_commit": result_commit,
            "risk_declaration": {
                "safety_or_live_change": False,
                "broad_architecture_change": False,
                "bounded_routine_fix": True,
                "human_gate_required": False,
                "declaration_source": "explicit",
                "confidence": "high",
            },
        },
    ))
    claimed = queue.dequeue(role=role, agent=agent, claimed_via="dispatcher", claim_source="dispatcher")
    assert claimed is not None
    if with_dispatch_record:
        queue.record_dispatch(
            task_id, channel="gemini_cli" if agent == "gemini" else f"{agent}_cli",
            agent=agent, target=f"{agent}:pending", lease_owner=f"{agent}:pending",
        )
    # Submit result while task_attribution is absent (simulating #1179).
    queue.submit_result(task_id, TaskResult(
        task_id=task_id, status="completed", summary="done",
        branch=branch, commit=result_commit, pr_number=pr_number,
    ))
    if not with_claim_record:
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE tasks SET claimed_by_agent=NULL, claimed_by_role=NULL, "
                "claim_build_commit=NULL WHERE task_id=?", (task_id,),
            )
            conn.execute(
                "DELETE FROM task_exec_events WHERE task_id=? AND event='claimed'", (task_id,),
            )
            conn.commit()
    assert queue.get_attribution(task_id) is None
    return queue


def test_repair_attribution_happy_path_cli_and_idempotency(tmp_db, tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    task_id = "impl-athena878-replyclaims-budget-neon"
    commit_sha = "abcdef1234567890abcdef1234567890abcdef12"
    queue = _seed_completed_task_without_attribution(
        tmp_db, task_id, result_commit=commit_sha,
    )
    server_log = tmp_path / "crew-8114.log"
    server_log.write_text(
        f"2026-12-08 13:46:06 INFO dispatcher: gemini task={task_id} "
        f"role=implementer wt=/worktrees/athena/gemini timeout=1800s\n"
    )

    runner = CliRunner()
    res1 = runner.invoke(
        cli_module.crew,
        [
            "task", "repair-attribution", task_id,
            "--db", tmp_db,
            "--dispatch-log", str(server_log),
            "--pr-head-commit", commit_sha,
        ],
    )
    assert res1.exit_code == 0, res1.output
    receipt1 = json.loads(res1.output)
    assert receipt1["action"] == "repaired"
    assert receipt1["repaired"] is True
    assert isinstance(receipt1["audit_event_id"], int)
    assert receipt1["receipt_sha256"]
    assert receipt1["fields"]["agent"] == "gemini"
    assert receipt1["fields"]["role"] == "implementer"
    assert receipt1["fields"]["project"] == "athena"
    assert receipt1["fields"]["worktree_path"] == "/worktrees/athena/gemini"
    assert receipt1["fields"]["git_branch"] == "agent/athena-878-replyclaims"
    assert receipt1["fields"]["status"] == "completed"
    assert receipt1["fields"]["outcome"] == "completed"
    assert receipt1["fields"]["completed_at"] >= receipt1["fields"]["started_at"] > 0
    # Every field's source is explicitly named in the receipt.
    assert "tasks.dispatch_agent" in receipt1["sources"]["agent"]
    assert any(str(server_log) in s for s in receipt1["sources"]["agent"])
    assert receipt1["sources"]["project"] == ["tasks.project"]
    assert receipt1["sources"]["pr_head_commits"]

    # Row persisted in task_attribution + audit event persisted in task_exec_events.
    assert _count_attribution_rows(tmp_db, task_id) == 1
    row = queue.get_attribution(task_id)
    assert row is not None and row["agent"] == "gemini" and row["status"] == "completed"
    events = queue.get_exec_state(task_id)["events"]
    audit_events = [e for e in events if e["event"] == AUDIT_EVENT_NAME]
    assert len(audit_events) == 1
    assert audit_events[0]["receipt_sha256"] == receipt1["receipt_sha256"]

    # Second run: idempotent no-op receipt, never overwrites existing row, no 2nd audit event.
    res2 = runner.invoke(
        cli_module.crew,
        [
            "task", "repair-attribution", task_id,
            "--db", tmp_db,
            "--dispatch-log", str(server_log),
            "--pr-head-commit", commit_sha,
        ],
    )
    assert res2.exit_code == 0, res2.output
    receipt2 = json.loads(res2.output)
    assert receipt2["action"] == "noop"
    assert receipt2["repaired"] is False
    assert receipt2["reason"] == "attribution_already_exists"
    assert receipt2["audit_event_id"] is None
    assert _count_attribution_rows(tmp_db, task_id) == 1
    events_after = queue.get_exec_state(task_id)["events"]
    assert len([e for e in events_after if e["event"] == AUDIT_EVENT_NAME]) == 1


def test_repair_refuses_when_evidence_disagrees_with_tasks_dispatch_agent(
    tmp_db, tmp_path, monkeypatch
):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    task_id = "impl-contradict-agent"
    queue = _seed_completed_task_without_attribution(tmp_db, task_id, agent="gemini")

    bad_log = tmp_path / "crew-conflict.log"
    bad_log.write_text(
        f"2026-12-08 13:46:06 INFO dispatcher: claude task={task_id} "
        f"role=implementer wt=/worktrees/athena/claude timeout=1800s\n"
    )

    runner = CliRunner()
    res = runner.invoke(
        cli_module.crew,
        [
            "task", "repair-attribution", task_id,
            "--db", tmp_db,
            "--dispatch-log", str(bad_log),
        ],
    )
    assert res.exit_code == 1
    receipt = json.loads(res.output)
    assert receipt["action"] == "refused"
    assert receipt["reason"] == "contradictory_evidence"
    assert any(c["field"] == "agent" for c in receipt["contradictions"])
    assert _count_attribution_rows(tmp_db, task_id) == 0
    assert not [e for e in queue.get_exec_state(task_id)["events"] if e["event"] == AUDIT_EVENT_NAME]


def test_repair_refuses_when_pr_head_commits_contradict_result_commit(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    task_id = "impl-bad-pr-sha"
    queue = _seed_completed_task_without_attribution(
        tmp_db, task_id, result_commit="1111111111111111111111111111111111111111",
    )

    with pytest.raises(AttributionRepairRefused) as exc_info:
        repair_task_attribution(
            queue, task_id,
            pr_head_commits=["2222222222222222222222222222222222222222"],
        )
    assert exc_info.value.reason == "contradictory_evidence"
    assert any(c["field"] == "pr_head_commits" for c in exc_info.value.contradictions)
    assert _count_attribution_rows(tmp_db, task_id) == 0


def test_repair_refuses_when_only_untrusted_context_hints_exist(tmp_db, monkeypatch):
    """agent_override / implementer_agent in context are NOT authenticated execution proof."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(
        task_id="impl-no-auth-agent", task_type="implement", description="work",
        branch="agent/1179", project="athena",
        context={"agent_override": "gemini", "implementer_agent": "gemini"},
    ))
    queue.dequeue(role="implementer", claimed_via="dispatcher", claim_source="dispatcher")
    queue.submit_result("impl-no-auth-agent", TaskResult(
        task_id="impl-no-auth-agent", status="completed", summary="done",
    ))

    runner = CliRunner()
    res = runner.invoke(
        cli_module.crew,
        ["task", "repair-attribution", "impl-no-auth-agent", "--db", tmp_db],
    )
    assert res.exit_code == 1
    receipt = json.loads(res.output)
    assert receipt["action"] == "refused"
    assert receipt["reason"] == "missing_evidence"
    assert "agent" in receipt["missing_fields"]
    assert _count_attribution_rows(tmp_db, "impl-no-auth-agent") == 0


def test_repair_refuses_pending_task_and_missing_task(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(
        task_id="never-dispatched", task_type="implement", description="work",
        branch="agent/1179", project="athena",
    ))
    with pytest.raises(AttributionRepairRefused) as exc_pending:
        repair_task_attribution(queue, "never-dispatched")
    assert exc_pending.value.reason == "missing_evidence"
    assert "execution_proof" in exc_pending.value.missing_fields

    with pytest.raises(AttributionRepairRefused) as exc_missing:
        repair_task_attribution(queue, "does-not-exist")
    assert exc_missing.value.reason == "task_not_found"


def test_repair_existing_row_is_noop_and_never_overwrites(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = _seed_completed_task_without_attribution(tmp_db, "impl-existing", agent="gemini")
    queue.record_attribution(
        task_id="impl-existing", project="athena", agent="gemini", role="implementer",
        task_type="implement", worktree_path="/original/wt", git_branch="agent/orig",
        status="completed", model="gemini-4-neon",
    )
    receipt = repair_task_attribution(queue, "impl-existing")
    assert receipt["action"] == "noop"
    assert receipt["repaired"] is False
    assert receipt["reason"] == "attribution_already_exists"
    row = queue.get_attribution("impl-existing")
    assert row["worktree_path"] == "/original/wt"
    assert row["model"] == "gemini-4-neon"


def test_repair_dry_run_does_not_write_row_or_audit_event(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = _seed_completed_task_without_attribution(tmp_db, "impl-dry-run", agent="gemini")
    receipt = repair_task_attribution(queue, "impl-dry-run", dry_run=True)
    assert receipt["action"] == "dry_run"
    assert receipt["repaired"] is False
    assert receipt["fields"]["agent"] == "gemini"
    assert _count_attribution_rows(tmp_db, "impl-dry-run") == 0
    assert not [e for e in queue.get_exec_state("impl-dry-run")["events"] if e["event"] == AUDIT_EVENT_NAME]
