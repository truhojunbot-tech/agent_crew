"""#1179: fail-closed dispatch/complete writes on SQLite lock/error."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
from types import SimpleNamespace

from fastapi.testclient import TestClient

import agent_crew.chatgpt_review as chatgpt_review
import agent_crew.server as server_module
from agent_crew.mcp_server import build_mcp_server
from agent_crew.protocol import TaskRequest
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
