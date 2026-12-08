"""#1179: fail-closed dispatch/complete writes on SQLite lock/error + audited attribution repair."""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import sqlite3
import subprocess
import threading
import time
from types import SimpleNamespace

from click.testing import CliRunner
from fastapi.testclient import TestClient
import pytest

import agent_crew.chatgpt_review as chatgpt_review
import agent_crew.cli as cli_module
import agent_crew.github as github_module
import agent_crew.server as server_module
from agent_crew.attribution_repair import (
    AUDIT_EVENT_NAME,
    AttributionRepairRefused,
    PrEvidence,
    repair_task_attribution,
)
from agent_crew.mcp_server import build_mcp_server
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import AdmissionRefused, TaskQueue
from agent_crew.server import create_app


class _FakeProc:
    def __init__(self, pid: int = 42424, returncode: int = 0, *, hang_on_wait: bool = False):
        self.pid = pid
        self.returncode = None if hang_on_wait else returncode
        self.killed = False
        self.waited = False
        self._hang_on_wait = hang_on_wait

    async def wait(self):
        self.waited = True
        if self._hang_on_wait:
            await asyncio.sleep(10.0)
        if self.returncode is None:
            self.returncode = -9
        return self.returncode

    def kill(self):
        self.killed = True
        if not self._hang_on_wait:
            self.returncode = -9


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
        coordinator_notify_fn=lambda _: True,
    )
    return app


def _count_attribution_rows(db_path: str, task_id: str) -> int:
    with sqlite3.connect(db_path) as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM task_attribution WHERE task_id = ?", (task_id,)
        ).fetchone()[0]


def _make_gh_pr_subprocess_stub(
    *,
    repo: str = "truhojunbot-tech/athena",
    pr_number: int = 1147,
    head_sha: str,
    head_ref: str = "agent/athena-878-replyclaims",
    commits: list[str] | None = None,
    fail: bool = False,
):
    commit_list = list(commits if commits is not None else [head_sha])
    real_run = subprocess.run

    def _stub(cmd, *args, **kwargs):
        if isinstance(cmd, list) and cmd[:2] == ["gh", "api"]:
            if fail:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="gh api error")
            endpoint = cmd[2]
            if endpoint == f"repos/{repo}/pulls/{pr_number}":
                payload = {
                    "number": pr_number,
                    "head": {"sha": head_sha, "ref": head_ref},
                    "base": {"repo": {"full_name": repo}},
                }
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
            if endpoint == f"repos/{repo}/pulls/{pr_number}/commits":
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="\n".join(commit_list) + "\n", stderr=""
                )
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="not found")
        return real_run(cmd, *args, **kwargs)

    return _stub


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
    assert res is not None
    assert res.error_info["reason"] == "attribution_unrecorded"
    assert res.error_info["launch_state"] == "not_launched"
    assert res.error_info["provider_launched"] is False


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
    assert res is not None
    assert res.error_info["reason"] == "dispatch_record_failed"
    assert res.error_info["launch_state"] == "not_launched"
    assert res.error_info["provider_launched"] is False


def test_bind_dispatch_target_after_spawn_retries_reaps_and_reports_launched_unattributed(
    tmp_db, tmp_path, monkeypatch
):
    """Post-spawn bind failure NEVER claims no-provider-launched: reports launched-unattributed + reap proof."""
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

    # Case B: stays locked after spawn -> child killed AND reaped, reported as launched-unattributed.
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
    monkeypatch.setattr(server_module, "kill_session", lambda pid, sig: [55553])

    queue.enqueue(TaskRequest(
        task_id="bind-locked-reaped", task_type="implement", description="work",
        branch="agent/1179", project="athena",
    ))
    claim2 = queue.dequeue(role="implementer", agent="codex",
                           claimed_via="dispatcher", claim_source="dispatcher")
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(claim2, "implementer"))

    assert bind_fail_calls == 3
    assert proc_killed.killed is True
    assert proc_killed.waited is True
    assert queue.get_task_status("bind-locked-reaped") == "failed"
    res2 = queue.get_result("bind-locked-reaped")
    assert res2 is not None
    assert "launched-unattributed" in res2.summary
    assert res2.error_info["reason"] == "dispatch_target_bind_locked"
    assert res2.error_info["launch_state"] == "launched_unattributed"
    assert res2.error_info["provider_launched"] is True
    assert res2.error_info["reaped"] is True
    assert res2.error_info["termination_status"] == "terminated_and_reaped"
    assert res2.error_info["session_killed"] == [55553]

    # Case C: child cannot be reaped within timeout -> needs_human + termination_unresolved.
    monkeypatch.setenv("AGENT_CREW_CANCEL_KILL_GRACE", "0.05")
    monkeypatch.setattr(server_module, "_BIND_REAP_TIMEOUT_S", 0.05)
    proc_hung = _FakeProc(pid=55554, hang_on_wait=True)

    async def fake_spawn_hung(*cmd, **kwargs):
        return proc_hung

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn_hung)

    queue.enqueue(TaskRequest(
        task_id="bind-locked-unresolved", task_type="implement", description="work",
        branch="agent/1179", project="athena",
    ))
    claim3 = queue.dequeue(role="implementer", agent="codex",
                           claimed_via="dispatcher", claim_source="dispatcher")
    try:
        with TestClient(app):
            asyncio.run(app.state.dispatch_task(claim3, "implementer"))
    finally:
        for timer in list(getattr(app.state, "cancel_kill_timers", {}).values()):
            timer.cancel()
            timer.join(timeout=1.0)
        getattr(app.state, "cancel_kill_timers", {}).clear()

    assert proc_hung.killed is True
    assert proc_hung.waited is True
    assert queue.get_task_status("bind-locked-unresolved") == "needs_human"
    res3 = queue.get_result("bind-locked-unresolved")
    assert res3 is not None
    assert "launched-unattributed" in res3.summary
    assert res3.error_info["reason"] == "dispatch_target_bind_locked_unresolved"
    assert res3.error_info["launch_state"] == "launched_unattributed"
    assert res3.error_info["provider_launched"] is True
    assert res3.error_info["reaped"] is False
    assert res3.error_info["termination_status"] == "termination_unresolved"


def test_http_pull_record_dispatch_lock_and_non_lock_failures_do_not_hand_out_task(
    tmp_db, tmp_path, monkeypatch
):
    """GET /tasks/next fails closed with 503 + bounded recovery on lock and non-lock write failures."""
    app = _setup_dispatcher_app(tmp_db, tmp_path, monkeypatch)
    queue = TaskQueue(tmp_db)
    headers = {"X-Agent-Crew-Project": "athena"}
    real_record_dispatch = TaskQueue.record_dispatch

    # 1. Persistent SQLite lock on record_dispatch -> retries 3x, returns 503, requeues claimed row.
    queue.enqueue(TaskRequest(
        task_id="pull-locked", task_type="implement", description="work",
        branch="agent/1179", project="athena",
    ))
    lock_calls = 0

    def always_locked(self, *args, **kwargs):
        nonlocal lock_calls
        lock_calls += 1
        assert kwargs.get("raise_on_locked") is True
        assert kwargs.get("raise_on_error") is True
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(TaskQueue, "record_dispatch", always_locked)
    with TestClient(app) as client:
        resp = client.get(
            "/tasks/next", params={"role": "implementer", "agent": "codex"}, headers=headers,
        )
    assert resp.status_code == 503, resp.text
    detail = resp.json()["detail"]
    assert detail["error"] == "record_dispatch_locked"
    assert detail["task_id"] == "pull-locked"
    assert detail["recovered"] is True
    assert detail["launch_state"] == "not_launched"
    assert lock_calls == 3
    assert queue.get_task_status("pull-locked") == "pending"

    # 2. Non-lock SQLite write error -> returns 503, no handoff, fails closed (status=failed).
    monkeypatch.setattr(TaskQueue, "record_dispatch", real_record_dispatch)
    real_append = TaskQueue._append_exec_event_on

    def boom_dispatch(conn, task_id, event, at, **fields):
        if event == "dispatched":
            raise sqlite3.DatabaseError("injected pull dispatch write failure")
        return real_append(conn, task_id, event, at, **fields)

    monkeypatch.setattr(TaskQueue, "_append_exec_event_on", staticmethod(boom_dispatch))
    with TestClient(app) as client:
        resp2 = client.get(
            "/tasks/next", params={"role": "implementer", "agent": "codex"}, headers=headers,
        )
    assert resp2.status_code == 503, resp2.text
    detail2 = resp2.json()["detail"]
    assert detail2["error"] == "dispatch_record_failed"
    assert detail2["task_id"] == "pull-locked"
    assert detail2["recovered"] is True
    assert queue.get_task_status("pull-locked") == "failed"
    res2 = queue.get_result("pull-locked")
    assert res2 is not None and res2.error_info["reason"] == "dispatch_record_failed"

    # 3. AdmissionRefused still returns 409 (authority/nonce/STOP gate preserved).
    monkeypatch.setattr(TaskQueue, "_append_exec_event_on", staticmethod(real_append))
    queue.enqueue(TaskRequest(
        task_id="pull-refused", task_type="implement", description="work",
        branch="agent/1179", project="athena",
    ))
    fake_gate = SimpleNamespace(
        proceed=False,
        point=SimpleNamespace(value="dispatch"),
        outcome=SimpleNamespace(value="BLOCK"),
        reason="authority_refused",
        receipt_id="r-1",
    )
    monkeypatch.setattr(
        TaskQueue, "record_dispatch",
        lambda self, *a, **k: (_ for _ in ()).throw(AdmissionRefused(fake_gate)),
    )
    with TestClient(app) as client:
        resp3 = client.get(
            "/tasks/next", params={"role": "implementer", "agent": "codex"}, headers=headers,
        )
    assert resp3.status_code == 409


def test_mcp_pull_record_dispatch_lock_and_non_lock_fail_closed_with_recovery(tmp_db, monkeypatch):
    """MCP get_next_task & get_next_discuss_task fail closed with bounded recovery on dispatch write failure."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = TaskQueue(tmp_db)
    mcp = build_mcp_server(tmp_db)
    get_next = mcp._tool_manager._tools["get_next_task"].fn
    get_next_discuss = mcp._tool_manager._tools["get_next_discuss_task"].fn

    # 1. MCP get_next_task lock exhaustion -> requeues to pending, no worker handoff.
    queue.enqueue(TaskRequest(
        task_id="mcp-pull-locked", task_type="implement", description="work",
        branch="agent/1179", project="athena",
    ))
    lock_calls = 0

    def always_locked(self, *args, **kwargs):
        nonlocal lock_calls
        lock_calls += 1
        assert kwargs.get("raise_on_locked") is True
        assert kwargs.get("raise_on_error") is True
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(TaskQueue, "record_dispatch", always_locked)
    out = get_next(agent="codex", role="implementer")
    assert out["dispatch_refused"] == "record_dispatch_locked"
    assert out["recovered"] is True
    assert "dispatch_nonce" not in out
    assert lock_calls == 3
    assert queue.get_task_status("mcp-pull-locked") == "pending"

    # 2. MCP get_next_discuss_task non-lock error -> fails closed, no worker handoff.
    queue.enqueue(TaskRequest(
        task_id="mcp-discuss-err", task_type="discuss", description="discuss",
        branch="main", project="athena", context={"agent": "codex"},
    ))
    monkeypatch.setattr(
        TaskQueue, "record_dispatch",
        lambda self, *a, **k: (_ for _ in ()).throw(sqlite3.DatabaseError("disk full")),
    )
    out2 = get_next_discuss(agent="codex")
    assert out2["dispatch_refused"] == "dispatch_record_failed"
    assert out2["recovered"] is True
    assert "dispatch_nonce" not in out2
    assert queue.get_task_status("mcp-discuss-err") == "failed"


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


# ── Part 2: Audited attribution repair + CLI + #1147 provenance gate ─────


def _seed_completed_task_without_attribution(
    db_path: str,
    task_id: str,
    *,
    project: str = "athena",
    agent: str = "gemini",
    role: str = "implementer",
    task_type: str = "implement",
    branch: str = "agent/athena-878-replyclaims",
    pr_number: int | None = 1147,
    result_commit: str | None = "1234567890abcdef1234567890abcdef12345678",
    repo: str = "truhojunbot-tech/athena",
    with_dispatch_record: bool = True,
    with_claim_record: bool = True,
) -> TaskQueue:
    queue = TaskQueue(db_path)
    ctx: dict = {
        "result_branch": branch,
        "risk_declaration": {
            "safety_or_live_change": False,
            "broad_architecture_change": False,
            "bounded_routine_fix": True,
            "human_gate_required": False,
            "declaration_source": "explicit",
            "confidence": "high",
        },
    }
    if repo:
        ctx["repo"] = repo
    if pr_number is not None:
        ctx["pr_number"] = pr_number
    if result_commit is not None:
        ctx["result_commit"] = result_commit

    queue.enqueue(TaskRequest(
        task_id=task_id,
        task_type=task_type,
        description="implement fix",
        branch=branch,
        project=project,
        context=ctx,
    ))
    claimed = queue.dequeue(role=role, agent=agent, claimed_via="dispatcher", claim_source="dispatcher")
    assert claimed is not None
    if with_dispatch_record:
        queue.record_dispatch(
            task_id, channel="gemini_cli" if agent == "gemini" else f"{agent}_cli",
            agent=agent, target=f"{agent}:pending", lease_owner=f"{agent}:pending",
        )
    queue.submit_result(task_id, TaskResult(
        task_id=task_id, status="completed", summary="done",
        branch=branch, commit=result_commit or "", pr_number=pr_number,
    ))
    if not with_claim_record:
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE tasks SET claimed_by_agent=NULL, claimed_by_role=NULL, "
                "claim_build_commit=NULL, dispatch_agent=NULL, dispatch_channel=NULL "
                "WHERE task_id=?", (task_id,),
            )
            conn.execute(
                "DELETE FROM task_exec_events WHERE task_id=? AND event IN ('claimed', 'dispatched')",
                (task_id,),
            )
            conn.commit()
    assert queue.get_attribution(task_id) is None
    return queue


def test_repair_attribution_happy_path_cli_fetches_own_evidence_and_is_idempotent(
    tmp_db, monkeypatch
):
    """Repair fetches DB, registered runtime server.log, and gh API PR head itself; idempotent on re-run."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    task_id = "impl-athena878-replyclaims-budget-neon"
    commit_sha = "abcdef1234567890abcdef1234567890abcdef12"
    queue = _seed_completed_task_without_attribution(
        tmp_db, task_id, result_commit=commit_sha,
    )

    # Write registered runtime server.log directly in DB's directory (auto-discovered, not CLI-supplied).
    now_str = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    runtime_log = (
        f"{now_str} INFO dispatcher: gemini task={task_id} "
        f"role=implementer wt=/worktrees/athena/gemini timeout=1800s\n"
    )
    server_log = __import__("pathlib").Path(tmp_db).parent / "server.log"
    server_log.write_text(runtime_log)

    monkeypatch.setattr(
        subprocess, "run",
        _make_gh_pr_subprocess_stub(head_sha=commit_sha),
    )

    runner = CliRunner()
    res1 = runner.invoke(
        cli_module.crew,
        ["task", "repair-attribution", task_id, "--db", tmp_db],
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
    assert "tasks.dispatch_agent" in receipt1["sources"]["agent"]
    assert any(str(server_log) in s for s in receipt1["sources"]["agent"])
    assert any(s.startswith("gh:repos/truhojunbot-tech/athena/pulls/1147") for s in receipt1["sources"]["pr_head_commits"])
    assert receipt1["provenance"]["pr_head_sha"] == commit_sha
    assert receipt1["provenance"]["attempt_id"]["dispatch_attempt"] == 1

    assert _count_attribution_rows(tmp_db, task_id) == 1
    row = queue.get_attribution(task_id)
    assert row is not None and row["agent"] == "gemini" and row["status"] == "completed"
    events = queue.get_exec_state(task_id)["events"]
    audit_events = [e for e in events if e["event"] == AUDIT_EVENT_NAME]
    assert len(audit_events) == 1
    assert audit_events[0]["receipt_sha256"] == receipt1["receipt_sha256"]

    # Second run: idempotent no-op, never overwrites, 0 duplicate audit events.
    res2 = runner.invoke(
        cli_module.crew,
        ["task", "repair-attribution", task_id, "--db", tmp_db],
    )
    assert res2.exit_code == 0, res2.output
    receipt2 = json.loads(res2.output)
    assert receipt2["action"] == "noop"
    assert receipt2["repaired"] is False
    assert receipt2["reason"] == "attribution_already_exists"
    assert receipt2["audit_event_id"] is None
    assert _count_attribution_rows(tmp_db, task_id) == 1
    assert len([e for e in queue.get_exec_state(task_id)["events"] if e["event"] == AUDIT_EVENT_NAME]) == 1


def test_repair_refuses_caller_supplied_only_logs_and_shas(tmp_db, tmp_path, monkeypatch):
    """Negative control: arbitrary caller logs and caller-supplied SHAs NEVER establish proof."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    commit_sha = "abcdef1234567890abcdef1234567890abcdef12"

    # A. Missing DB claim/dispatch agent CANNOT be filled from an arbitrary text file.
    task_id = "impl-forged-log-only"
    queue = _seed_completed_task_without_attribution(
        tmp_db, task_id, result_commit=commit_sha, with_claim_record=False,
    )
    external_dir = tmp_path / "untrusted"
    external_dir.mkdir()
    forged_log = external_dir / "forged.log"
    forged_log.write_text(
        f"{_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} INFO dispatcher: gemini task={task_id} "
        f"role=implementer wt=/worktrees/athena/gemini timeout=1800s\n"
    )
    monkeypatch.setattr(subprocess, "run", _make_gh_pr_subprocess_stub(head_sha=commit_sha))
    with pytest.raises(AttributionRepairRefused) as exc_forged:
        repair_task_attribution(queue, task_id, dispatch_logs=[str(forged_log)])
    assert "agent" in exc_forged.value.missing_fields
    assert any(c["field"] == "dispatch_log" for c in exc_forged.value.contradictions)
    assert _count_attribution_rows(tmp_db, task_id) == 0

    # B. Even a registered runtime server.log in db_dir CANNOT fill a missing DB agent record.
    runtime_log = __import__("pathlib").Path(tmp_db).parent / "server.log"
    runtime_log.write_text(
        f"{_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} INFO dispatcher: gemini task={task_id} "
        f"role=implementer wt=/worktrees/athena/gemini timeout=1800s\n"
    )
    with pytest.raises(AttributionRepairRefused) as exc_db_missing:
        repair_task_attribution(queue, task_id)
    assert exc_db_missing.value.reason == "missing_evidence"
    assert "agent" in exc_db_missing.value.missing_fields
    assert _count_attribution_rows(tmp_db, task_id) == 0

    # C. Caller-supplied --expected-commit SHA CANNOT substitute for missing gh PR evidence.
    task_id_sha = "impl-caller-sha-only"
    _seed_completed_task_without_attribution(tmp_db, task_id_sha, result_commit=commit_sha)
    monkeypatch.setattr(subprocess, "run", _make_gh_pr_subprocess_stub(head_sha=commit_sha, fail=True))
    runner = CliRunner()
    res = runner.invoke(
        cli_module.crew,
        [
            "task", "repair-attribution", task_id_sha,
            "--db", tmp_db,
            "--expected-commit", commit_sha,
        ],
    )
    assert res.exit_code == 1
    receipt = json.loads(res.output)
    assert receipt["action"] == "refused"
    assert receipt["reason"] == "missing_evidence"
    assert "pr_evidence" in receipt["missing_fields"]
    assert _count_attribution_rows(tmp_db, task_id_sha) == 0


def test_repair_refuses_fetched_contradiction_despite_matching_hint(tmp_db, monkeypatch):
    """Matching caller hint NEVER masks a contradictory remote gh PR head."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    task_id = "impl-matching-hint-remote-diff"
    sha_task = "1111111111111111111111111111111111111111"
    sha_remote = "2222222222222222222222222222222222222222"
    _seed_completed_task_without_attribution(tmp_db, task_id, result_commit=sha_task)
    monkeypatch.setattr(subprocess, "run", _make_gh_pr_subprocess_stub(head_sha=sha_remote))

    runner = CliRunner()
    res = runner.invoke(
        cli_module.crew,
        [
            "task", "repair-attribution", task_id,
            "--db", tmp_db,
            "--expected-commit", sha_task,  # matches task row, contradicts fetched PR!
        ],
    )
    assert res.exit_code == 1
    receipt = json.loads(res.output)
    assert receipt["action"] == "refused"
    assert receipt["reason"] == "contradictory_evidence"
    assert any(c["field"] == "pr_head_commits" for c in receipt["contradictions"])
    assert _count_attribution_rows(tmp_db, task_id) == 0


def test_repair_refuses_hint_contradicting_fetched_evidence_and_short_sha(tmp_db, monkeypatch):
    """A caller hint contradicting fetched evidence, or a short/prefix SHA, is always refused."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    task_id = "impl-hint-contradicts-fetched"
    sha_good = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    sha_wrong = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    queue = _seed_completed_task_without_attribution(tmp_db, task_id, result_commit=sha_good)
    monkeypatch.setattr(subprocess, "run", _make_gh_pr_subprocess_stub(head_sha=sha_good))

    # Wrong commit hint.
    with pytest.raises(AttributionRepairRefused) as exc_commit:
        repair_task_attribution(queue, task_id, expected_commits=[sha_wrong])
    assert exc_commit.value.reason == "contradictory_evidence"
    assert any(c["field"] == "pr_head_commits" for c in exc_commit.value.contradictions)

    # Prefix SHA hint (prefix matches are forbidden).
    with pytest.raises(AttributionRepairRefused) as exc_prefix:
        repair_task_attribution(queue, task_id, expected_commits=[sha_good[:12]])
    assert exc_prefix.value.reason == "contradictory_evidence"

    # Wrong branch hint.
    with pytest.raises(AttributionRepairRefused) as exc_branch:
        repair_task_attribution(queue, task_id, expected_branch="agent/wrong-branch")
    assert exc_branch.value.reason == "contradictory_evidence"
    assert any(c["field"] == "git_branch" for c in exc_branch.value.contradictions)

    # Wrong agent hint.
    with pytest.raises(AttributionRepairRefused) as exc_agent:
        repair_task_attribution(queue, task_id, expected_agent="claude")
    assert exc_agent.value.reason == "contradictory_evidence"
    assert any(c["field"] == "agent" for c in exc_agent.value.contradictions)
    assert _count_attribution_rows(tmp_db, task_id) == 0


def test_repair_refuses_absent_pr_evidence_including_dry_run(tmp_db, monkeypatch):
    """Absent PR evidence refuses both real repair and dry-run."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    commit_sha = "cccccccccccccccccccccccccccccccccccccccc"
    queue = _seed_completed_task_without_attribution(
        tmp_db, "impl-no-pr-ev", result_commit=commit_sha,
    )
    monkeypatch.setattr(subprocess, "run", _make_gh_pr_subprocess_stub(head_sha=commit_sha, fail=True))

    for dry in (False, True):
        with pytest.raises(AttributionRepairRefused) as exc_info:
            repair_task_attribution(queue, "impl-no-pr-ev", dry_run=dry)
        assert exc_info.value.reason == "missing_evidence"
        assert "pr_evidence" in exc_info.value.missing_fields
    assert _count_attribution_rows(tmp_db, "impl-no-pr-ev") == 0


def test_repair_refuses_when_registered_log_contradicts_tasks_dispatch_agent(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    task_id = "impl-contradict-agent"
    commit_sha = "dddddddddddddddddddddddddddddddddddddddd"
    queue = _seed_completed_task_without_attribution(
        tmp_db, task_id, agent="gemini", result_commit=commit_sha,
    )
    server_log = __import__("pathlib").Path(tmp_db).parent / "server.log"
    server_log.write_text(
        f"{_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} INFO dispatcher: claude task={task_id} "
        f"role=implementer wt=/worktrees/athena/claude timeout=1800s\n"
    )
    monkeypatch.setattr(subprocess, "run", _make_gh_pr_subprocess_stub(head_sha=commit_sha))

    runner = CliRunner()
    res = runner.invoke(
        cli_module.crew,
        ["task", "repair-attribution", task_id, "--db", tmp_db],
    )
    assert res.exit_code == 1
    receipt = json.loads(res.output)
    assert receipt["action"] == "refused"
    assert receipt["reason"] == "contradictory_evidence"
    assert any(c["field"] == "agent" for c in receipt["contradictions"])
    assert _count_attribution_rows(tmp_db, task_id) == 0
    assert not [e for e in queue.get_exec_state(task_id)["events"] if e["event"] == AUDIT_EVENT_NAME]


def test_repair_refuses_when_only_untrusted_context_hints_exist(tmp_db, monkeypatch):
    """agent_override / implementer_agent in context are NOT authenticated execution proof."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    commit_sha = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(
        task_id="impl-no-auth-agent", task_type="implement", description="work",
        branch="agent/athena-878-replyclaims", project="athena",
        context={
            "agent_override": "gemini",
            "implementer_agent": "gemini",
            "repo": "truhojunbot-tech/athena",
            "pr_number": 1147,
            "result_commit": commit_sha,
        },
    ))
    queue.dequeue(role="implementer", claimed_via="dispatcher", claim_source="dispatcher")
    queue.submit_result("impl-no-auth-agent", TaskResult(
        task_id="impl-no-auth-agent", status="completed", summary="done",
        branch="agent/athena-878-replyclaims", commit=commit_sha, pr_number=1147,
    ))
    monkeypatch.setattr(subprocess, "run", _make_gh_pr_subprocess_stub(head_sha=commit_sha))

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


def test_repair_refuses_deterministic_state_or_attempt_mutation_and_preserves_existing_row(
    tmp_db, monkeypatch
):
    """State/attempt change between collection and BEGIN IMMEDIATE insert refuses & preserves existing row."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    commit_sha = "1212121212121212121212121212121212121212"
    pr_stub = lambda repo, pr: PrEvidence(
        repo=repo, pr_number=pr, head_sha=commit_sha,
        head_ref="agent/athena-878-replyclaims",
        commits=(commit_sha,),
        sources=(f"gh:repos/{repo}/pulls/{pr}", f"gh:repos/{repo}/pulls/{pr}/commits"),
    )

    # Subcase A: attempt_id / dispatch_agent mutates after collection before BEGIN IMMEDIATE.
    task_a = "impl-mutate-attempt"
    queue = _seed_completed_task_without_attribution(tmp_db, task_a, agent="gemini", result_commit=commit_sha)

    def _mutate_attempt():
        with sqlite3.connect(tmp_db) as conn:
            conn.execute(
                "UPDATE tasks SET dispatch_attempt = dispatch_attempt + 1, dispatch_agent = 'claude' "
                "WHERE task_id = ?", (task_a,),
            )
            conn.commit()

    with pytest.raises(AttributionRepairRefused) as exc_a:
        repair_task_attribution(queue, task_a, pr_fetcher=pr_stub, _after_probe_hook=_mutate_attempt)
    assert exc_a.value.reason == "stale_task_snapshot"
    assert _count_attribution_rows(tmp_db, task_a) == 0
    assert not [e for e in queue.get_exec_state(task_a)["events"] if e["event"] == AUDIT_EVENT_NAME]

    # Subcase B: new attempt ALSO wrote its own attribution row -> refuse AND preserve existing row!
    task_b = "impl-mutate-with-existing"
    _seed_completed_task_without_attribution(tmp_db, task_b, agent="gemini", result_commit=commit_sha)

    def _mutate_and_insert_row():
        with sqlite3.connect(tmp_db) as conn:
            conn.execute(
                "UPDATE tasks SET dispatch_attempt = dispatch_attempt + 1 WHERE task_id = ?", (task_b,),
            )
            conn.commit()
        queue.record_attribution(
            task_id=task_b, project="athena", agent="claude", role="implementer",
            task_type="implement", worktree_path="/newer/attempt", git_branch="agent/athena-878-replyclaims",
            status="completed", model="claude-opus",
        )

    with pytest.raises(AttributionRepairRefused) as exc_b:
        repair_task_attribution(queue, task_b, pr_fetcher=pr_stub, _after_probe_hook=_mutate_and_insert_row)
    assert exc_b.value.reason == "stale_task_snapshot"
    assert exc_b.value.receipt["existing_row_preserved"] is True
    preserved = queue.get_attribution(task_b)
    assert preserved is not None
    assert preserved["agent"] == "claude"
    assert preserved["worktree_path"] == "/newer/attempt"
    assert not [e for e in queue.get_exec_state(task_b)["events"] if e["event"] == AUDIT_EVENT_NAME]


def test_repair_concurrent_insert_between_read_and_write_and_concurrent_idempotence(
    tmp_db, monkeypatch
):
    """Concurrent insert on same attempt preserves existing row; concurrent repairs produce 1 row + 1 audit."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    commit_sha = "3434343434343434343434343434343434343434"
    pr_stub = lambda repo, pr: PrEvidence(
        repo=repo, pr_number=pr, head_sha=commit_sha,
        head_ref="agent/athena-878-replyclaims",
        commits=(commit_sha,),
        sources=(f"gh:repos/{repo}/pulls/{pr}", f"gh:repos/{repo}/pulls/{pr}/commits"),
    )

    # Subcase A: another writer inserts task_attribution between read and BEGIN IMMEDIATE on same attempt.
    task_insert = "impl-concurrent-insert"
    queue = _seed_completed_task_without_attribution(tmp_db, task_insert, agent="gemini", result_commit=commit_sha)

    def _concurrent_insert():
        queue.record_attribution(
            task_id=task_insert, project="athena", agent="gemini", role="implementer",
            task_type="implement", worktree_path="/concurrent/winner", git_branch="agent/athena-878-replyclaims",
            status="completed", model="gemini-4-neon",
        )

    receipt = repair_task_attribution(
        queue, task_insert, pr_fetcher=pr_stub, _after_probe_hook=_concurrent_insert,
    )
    assert receipt["action"] == "noop"
    assert receipt["repaired"] is False
    assert receipt["reason"] == "attribution_already_exists"
    row = queue.get_attribution(task_insert)
    assert row is not None and row["worktree_path"] == "/concurrent/winner"
    assert _count_attribution_rows(tmp_db, task_insert) == 1
    assert not [e for e in queue.get_exec_state(task_insert)["events"] if e["event"] == AUDIT_EVENT_NAME]

    # Subcase B: two threads race through repair_task_attribution simultaneously.
    task_race = "impl-concurrent-race"
    _seed_completed_task_without_attribution(tmp_db, task_race, agent="gemini", result_commit=commit_sha)
    barrier = threading.Barrier(2)
    results: list[dict] = []
    errors: list[BaseException] = []

    def _worker():
        try:
            r = repair_task_attribution(
                TaskQueue(tmp_db), task_race, pr_fetcher=pr_stub,
                _after_probe_hook=lambda: barrier.wait(timeout=5.0),
            )
            results.append(r)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=_worker)
    t2 = threading.Thread(target=_worker)
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)

    assert not errors, errors
    assert sorted(r["action"] for r in results) == ["noop", "repaired"]
    assert _count_attribution_rows(tmp_db, task_race) == 1
    audit_events = [
        e for e in queue.get_exec_state(task_race)["events"] if e["event"] == AUDIT_EVENT_NAME
    ]
    assert len(audit_events) == 1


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


def test_repair_dry_run_requires_authenticated_pr_evidence_and_does_not_write(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    commit_sha = "5656565656565656565656565656565656565656"
    queue = _seed_completed_task_without_attribution(
        tmp_db, "impl-dry-run", agent="gemini", result_commit=commit_sha,
    )
    monkeypatch.setattr(subprocess, "run", _make_gh_pr_subprocess_stub(head_sha=commit_sha))
    receipt = repair_task_attribution(queue, "impl-dry-run", dry_run=True)
    assert receipt["action"] == "dry_run"
    assert receipt["repaired"] is False
    assert receipt["fields"]["agent"] == "gemini"
    assert receipt["provenance"]["pr_head_sha"] == commit_sha
    assert _count_attribution_rows(tmp_db, "impl-dry-run") == 0
    assert not [e for e in queue.get_exec_state("impl-dry-run")["events"] if e["event"] == AUDIT_EVENT_NAME]


def test_repair_binds_to_current_attempt_after_requeue(tmp_db, monkeypatch):
    """Prior-attempt claim/dispatch/log for a different agent does not contaminate current attempt."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    task_id = "impl-requeued-attempt2"
    commit_sha = "7878787878787878787878787878787878787878"
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(
        task_id=task_id, task_type="implement", description="work",
        branch="agent/athena-878-replyclaims", project="athena",
        context={
            "repo": "truhojunbot-tech/athena",
            "pr_number": 1147,
            "result_branch": "agent/athena-878-replyclaims",
            "result_commit": commit_sha,
        },
    ))
    # Attempt 1: claude claimed + dispatched, then requeued.
    assert queue.dequeue(role="implementer", agent="claude", claimed_via="dispatcher") is not None
    queue.record_dispatch(task_id, channel="claude_p", agent="claude", target="claude:pending")
    queue.requeue(task_id, reason="attribution_unrecorded")
    # Write a prior-attempt log entry strictly older than requeue.
    old_ts = _dt.datetime.fromtimestamp(time.time() - 600).strftime("%Y-%m-%d %H:%M:%S")
    now_ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    server_log = __import__("pathlib").Path(tmp_db).parent / "server.log"
    server_log.write_text(
        f"{old_ts} INFO dispatcher: claude task={task_id} role=implementer wt=/wt/claude timeout=1800s\n"
        f"{now_ts} INFO dispatcher: gemini task={task_id} role=implementer wt=/wt/gemini timeout=1800s\n"
    )
    # Attempt 2: gemini claimed + dispatched + completed (no attribution row).
    assert queue.dequeue(role="implementer", agent="gemini", claimed_via="dispatcher") is not None
    queue.record_dispatch(task_id, channel="gemini_cli", agent="gemini", target="gemini:pending")
    queue.submit_result(task_id, TaskResult(
        task_id=task_id, status="completed", summary="done",
        branch="agent/athena-878-replyclaims", commit=commit_sha, pr_number=1147,
    ))
    monkeypatch.setattr(subprocess, "run", _make_gh_pr_subprocess_stub(head_sha=commit_sha))

    receipt = repair_task_attribution(queue, task_id)
    assert receipt["action"] == "repaired"
    assert receipt["fields"]["agent"] == "gemini"
    assert receipt["fields"]["worktree_path"] == "/wt/gemini"
    assert receipt["provenance"]["attempt_id"]["dispatch_attempt"] == 2
    assert receipt["provenance"]["attempt_id"]["requeue_count"] == 1


def test_repair_unblocks_actual_1147_provenance_gate_consumer(tmp_db, monkeypatch):
    """End-to-end consumer check: github.independent_review_for_head (#1147 provenance gate)."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    head_sha = "9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a"
    repo = "truhojunbot-tech/athena"
    impl_id = "impl-athena878-replyclaims-budget-neon"
    review_id = "review-athena878-r0"

    queue = _seed_completed_task_without_attribution(
        tmp_db, impl_id, agent="gemini", pr_number=1147, result_commit=head_sha, repo=repo,
    )
    # Seed an independent completed approval review pointing at impl_id.
    queue.enqueue(TaskRequest(
        task_id=review_id, task_type="review", description="review PR #1147",
        branch="agent/athena-878-replyclaims", project="athena",
        context={
            "prev_task_id": impl_id,
            "pr_number": 1147,
            "repo": repo,
            "reviewed_sha": head_sha,
        },
    ))
    assert queue.dequeue(role="reviewer", agent="chatgpt", claimed_via="dispatcher") is not None
    queue.record_dispatch(review_id, channel="chatgpt_review", agent="chatgpt", target="org/repo#1")
    queue.record_attribution(
        task_id=review_id, project="athena", agent="chatgpt", role="reviewer",
        task_type="review", worktree_path="", git_branch="agent/athena-878-replyclaims",
        status="completed", previous_task_id=impl_id,
    )
    queue.submit_result(review_id, TaskResult(
        task_id=review_id, status="completed", summary="LGTM", verdict="approve", pr_number=1147,
    ))

    monkeypatch.setattr(github_module, "pr_head_sha", lambda pr, repo="": head_sha)
    monkeypatch.setattr(subprocess, "run", _make_gh_pr_subprocess_stub(repo=repo, pr_number=1147, head_sha=head_sha))

    # Before repair: #1147 provenance gate refuses because implementer attribution is missing.
    before = github_module.independent_review_for_head(queue, 1147, repo)
    assert before == ("", "", "", "author or reviewer attribution unavailable")

    # Repair implementer attribution from authenticated evidence.
    receipt = repair_task_attribution(queue, impl_id)
    assert receipt["action"] == "repaired"

    # After repair: provenance gate succeeds with independent approval.
    after = github_module.independent_review_for_head(queue, 1147, repo)
    assert after == (head_sha, "chatgpt", review_id, "independent approval")

    # Negative check: same-provider reviewer still fails closed against the repaired row.
    with sqlite3.connect(tmp_db) as conn:
        conn.execute("UPDATE task_attribution SET agent = 'gemini' WHERE task_id = ?", (review_id,))
        conn.commit()
    same_family = github_module.independent_review_for_head(queue, 1147, repo)
    assert same_family[0] == ""
    assert "equals implementer agent" in same_family[3]
