"""Tests for agent_crew#1297 (split from #1253): Gemini capacity accounting.

Invariants covered:
1. Park spends nothing: the Gemini capacity check runs after preparation and
   BEFORE ``record_dispatch``. A park leaves ``dispatch_attempt == 0`` (NULL/0),
   ``dispatch_target is None``, and zero ``dispatched`` events; the same task id
   resumes in place; no Claude fallback.
2. Typed unknown: a null or malformed ``pools.gemini`` (or malformed signal
   shape) in ``pool_signal`` returns typed UNKNOWN and never raises. Ordinary
   Athena work proceeds with a typed ``capacity_unknown`` observation; restricted
   replacements and non-exempt tasks stay held; exhausted holds are not released.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agent_crew import pool_signal, server
from agent_crew.pipeline import auto_enqueue_fix
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue

NEON = "Gemini 4 Neon (High)"
HYDROGEN = "Gemini 4 Hydrogen (High)"
REPO = "truhojunbot-tech/agent_crew"
HEAD_A = "a" * 40


def _iso(delta_s: float = 0.0) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=delta_s)).isoformat().replace("+00:00", "Z")


def _signal_with_bucket_state(
    *,
    account_state: str = "AVAILABLE",
    account_fraction: float = 0.25,
    account_reset_delta_s: float = 3600,
    neon_state: str = "AVAILABLE",
    neon_fraction: float = 0.25,
    neon_reset_delta_s: float = 3600,
    age: float = 10,
    claude_rule: str = "open",
) -> dict[str, Any]:
    fetched = _iso(-age)
    neon_reset = _iso(neon_reset_delta_s)
    acc_reset = _iso(account_reset_delta_s) if account_state != "AVAILABLE" else neon_reset
    return {
        "generated_at": _iso(-age),
        "balance": {
            "action": "reopen_admissions" if claude_rule == "open" else "hold_admissions",
            "numbers": {
                "admissions_rule": claude_rule,
                "admissions_effective": {"claude": claude_rule, "codex": "open"},
            },
        },
        "pools": {
            "gemini": {
                "state": account_state,
                "remaining_fraction": account_fraction,
                "reset_at": acc_reset,
            },
            "agy_buckets": {
                "state": "OK",
                "fetched_at": fetched,
                "buckets": [
                    {
                        "family": "gemini",
                        "state": neon_state,
                        "remaining_fraction": neon_fraction,
                        "reset_at": neon_reset,
                        "fetched_at": fetched,
                        "model_ids": ["gemini-4-neon-high"],
                        "display_names": [NEON],
                    },
                ],
            },
        },
    }


def _write_signal(path: Path, neon_fraction: float, account_fraction: float | None = None,
                  *, claude_rule: str = "open") -> None:
    acc = neon_fraction if account_fraction is None else account_fraction
    path.write_text(json.dumps(_signal_with_bucket_state(
        account_fraction=acc, neon_fraction=neon_fraction, claude_rule=claude_rule,
    )))


class _FakeExitZeroProc:
    pid = 43210
    returncode = 0

    def __init__(self) -> None:
        self.stdout = self._empty_stream()
        self.stderr = self._empty_stream()

    @staticmethod
    async def _empty_stream():
        if False:
            yield b""

    async def wait(self) -> int:
        return 0

    def kill(self) -> None:
        pass


def _make_app(tmp_path: Path, monkeypatch, project: str):
    proj_dir = tmp_path / project
    proj_dir.mkdir(exist_ok=True)
    db = str(proj_dir / "tasks.db")
    wt = tmp_path / f"wt_{project}"
    wt.mkdir(exist_ok=True)
    monkeypatch.setenv("AGENT_CREW_DISABLE_WORKTREE_SYNC", "1")
    monkeypatch.setattr(server, "_ensure_role_protocol", lambda *_a, **_k: True)
    app = server.create_app(
        db_path=db,
        state_path=str(proj_dir / "state.json"),
        pane_map={},
        worktree_map={"implementer": str(wt), "gemini": str(wt), "codex": str(wt)},
        project=project,
        watchdog_disabled=True,
        anomaly_disabled=True,
    )
    return app, db


def _post_task(client: TestClient, project: str, task_id: str, context: dict[str, Any]):
    return client.post(
        "/tasks",
        headers={"X-Agent-Crew-Project": project},
        json={
            "task_id": task_id,
            "task_type": "implement",
            "description": f"task {task_id}",
            "branch": f"agent/{task_id}",
            "project": project,
            "context": {"repo": REPO, "issue": 1297, "risk_tier": 1, **context},
        },
    )


def _assert_zero_dispatch_spend(db_path: str, queue: TaskQueue, task_id: str) -> None:
    """Assert durable SQLite state proves park spent zero dispatch attempts."""
    state = queue.get_exec_state(task_id)
    assert state is not None
    assert (state["dispatch_attempt"] or 0) == 0
    assert state["dispatch_attempt"] is None
    assert state["dispatched_at"] is None
    assert state["dispatch_target"] is None
    assert state["lease_owner"] is None
    assert [e for e in state["events"] if e["event"] == "dispatched"] == []

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT status, dispatch_attempt, dispatch_target, dispatched_at, lease_owner "
            "FROM tasks WHERE task_id=?",
            (task_id,),
        ).fetchone()
        assert row is not None
        assert row["status"] == "waiting_pool"
        assert (row["dispatch_attempt"] or 0) == 0
        assert row["dispatch_attempt"] is None
        assert row["dispatch_target"] is None
        assert row["dispatched_at"] is None
        assert row["lease_owner"] is None
        dispatched_count = conn.execute(
            "SELECT COUNT(*) FROM task_exec_events WHERE task_id=? AND event='dispatched'",
            (task_id,),
        ).fetchone()[0]
        assert dispatched_count == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM dispatch_nonces WHERE receipt_id = "
            "(SELECT receipt_id FROM tasks WHERE task_id=?)", (task_id,),
        ).fetchone()[0] == 0


# ── Invariant 1: Park spends nothing (before record_dispatch) ────────────────


@pytest.mark.parametrize("prep_step", ["_ensure_role_protocol", "_format_task_message", "lock_retry"])
def test_mid_prep_exhaustion_parks_before_record_dispatch_with_zero_attempts_and_resumes_same_id(
    tmp_path, monkeypatch, prep_step,
):
    """Invariant 1 (c7841123323 HIGH): mid-preparation Gemini exhaustion parks
    AFTER preparation and BEFORE record_dispatch -> dispatch_attempt == 0,
    dispatch_target is None, zero dispatched events; resumes same task_id."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    sig_path.write_text(json.dumps(
        _signal_with_bucket_state(account_state="EXHAUSTED", account_reset_delta_s=1800)
    ))

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    app, db = _make_app(tmp_path, monkeypatch, "athena")
    with TestClient(app) as client:
        queue = TaskQueue(db)
        # Stored binding is codex, so admission & codex claim do not park.
        resp = _post_task(client, "athena", "athena-failover", {"agent_override": "codex"})
        assert resp.status_code == 201, resp.text
        claimed = queue.dequeue(agent="codex", role="implementer")
        assert claimed is not None

        # 1. Explicit failover to exhausted Gemini parks at dispatch entry with zero spend.
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))
        assert spawned == []
        _assert_zero_dispatch_spend(db, queue, "athena-failover")
        parked = [
            e for e in queue.get_exec_state("athena-failover")["events"]
            if e["event"] == "pool_hold_parked"
        ][-1]
        assert parked["code"] == pool_signal.PROVIDER_CAPACITY_EXHAUSTED

        # Sweep does not falsely resume via Claude while Gemini stays exhausted.
        assert app.state.apply_pool_signal()["resumed"] == []
        assert queue.get_task_status("athena-failover") == "waiting_pool"

        # 2. Fresh AVAILABLE resumes SAME id; signal degrades to 0.01 DURING preparation.
        _write_signal(sig_path, 0.30, 0.30)
        assert app.state.apply_pool_signal()["resumed"] == ["athena-failover"]
        reclaimed = queue.dequeue(agent="codex", role="implementer")
        assert reclaimed is not None and reclaimed.task_id == "athena-failover"

        degraded = {"done": False}

        def degrade_once():
            if not degraded["done"]:
                degraded["done"] = True
                sig_path.write_text(json.dumps(
                    _signal_with_bucket_state(neon_state="AVAILABLE", neon_fraction=0.01)
                ))

        if prep_step == "lock_retry":
            append_event = TaskQueue._append_exec_event_on

            def fail_first_dispatch(conn, task_id, event, at, **fields):
                if event == "dispatched" and not degraded["done"]:
                    degrade_once()
                    raise sqlite3.OperationalError("database is locked")
                return append_event(conn, task_id, event, at, **fields)

            monkeypatch.setattr(TaskQueue, "_append_exec_event_on", staticmethod(fail_first_dispatch))
        else:
            prepare = getattr(server, prep_step)

            def degrade_mid_prep(*args, **kwargs):
                result = prepare(*args, **kwargs)
                degrade_once()
                return result

            monkeypatch.setattr(server, prep_step, degrade_mid_prep)
        asyncio.run(app.state.dispatch_task(reclaimed, "implementer", dispatch_agent="gemini"))
        assert degraded["done"] is True
        assert spawned == []
        assert "athena-failover" not in app.state.active_dispatch_processes

        # CRITICAL Invariant 1 check BEFORE recovery: zero dispatch attempts,
        # no dispatch_target=gemini:pending, zero dispatched events!
        _assert_zero_dispatch_spend(db, queue, "athena-failover")
        parked_mid = [
            e for e in queue.get_exec_state("athena-failover")["events"]
            if e["event"] == "pool_hold_parked"
        ][-1]
        assert parked_mid["code"] == pool_signal.PROVIDER_CAPACITY_EXHAUSTED
        attr_mid = queue.get_attribution("athena-failover")
        assert attr_mid is not None and attr_mid["status"] == "waiting_pool"

        # 3. Recovery resumes SAME task_id in place and dispatches with attempt == 1.
        _write_signal(sig_path, 0.30, 0.30)
        assert app.state.apply_pool_signal()["resumed"] == ["athena-failover"]
        reclaimed2 = queue.dequeue(agent="codex", role="implementer")
        assert reclaimed2 is not None and reclaimed2.task_id == "athena-failover"
        asyncio.run(app.state.dispatch_task(reclaimed2, "implementer", dispatch_agent="gemini"))

        assert len(spawned) == 1
        assert [t.task_id for t in queue.list_tasks()] == ["athena-failover"]
        final_state = queue.get_exec_state("athena-failover")
        assert final_state["dispatch_attempt"] == 1
        assert len([e for e in final_state["events"] if e["event"] == "dispatched"]) == 1


@pytest.mark.parametrize("project,open_frac", [("athena", 0.30), ("alpha_engine", 0.85)])
def test_mid_worktree_prep_exhaustion_spends_nothing_and_resumes_same_id(
    tmp_path, monkeypatch, project, open_frac,
):
    """Exhaustion during worktree preparation parks before record_dispatch on
    both exempt (athena) and non-exempt (alpha_engine) projects with zero attempts."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    _write_signal(sig_path, open_frac, open_frac)

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    app, db = _make_app(tmp_path, monkeypatch, project)
    # Enable worktree sync with a stub that exhausts Gemini mid-worktree-prep.
    monkeypatch.setenv("AGENT_CREW_DISABLE_WORKTREE_SYNC", "0")
    monkeypatch.setattr(server, "_WORKTREE_SYNC_DISABLED", False, raising=False)

    degraded = {"done": False}

    def exhaust_in_worktree_prep(*_a, **_k):
        if not degraded["done"]:
            degraded["done"] = True
            sig_path.write_text(json.dumps(
                _signal_with_bucket_state(neon_state="EXHAUSTED", neon_fraction=0.0)
            ))
        return HEAD_A

    monkeypatch.setattr(server, "_prepare_worktree_for_task", exhaust_in_worktree_prep)
    monkeypatch.setattr(server, "_restore_task_wip", lambda *_a, **_k: None)
    task_id = f"prep-exh-{project}"
    with TestClient(app) as client:
        queue = TaskQueue(db)
        assert _post_task(client, project, task_id, {"agent_override": "gemini"}).status_code == 201
        claimed = queue.dequeue(agent="gemini", role="implementer")
        assert claimed is not None and claimed.task_id == task_id

        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))
        assert degraded["done"] is True
        assert spawned == []
        _assert_zero_dispatch_spend(db, queue, task_id)

        # Recover and verify same task_id resumes and runs once.
        _write_signal(sig_path, open_frac, open_frac)
        assert app.state.apply_pool_signal()["resumed"] == [task_id]
        reclaimed = queue.dequeue(agent="gemini", role="implementer")
        assert reclaimed is not None and reclaimed.task_id == task_id
        asyncio.run(app.state.dispatch_task(reclaimed, "implementer", dispatch_agent="gemini"))

        assert len(spawned) == 1
        assert [t.task_id for t in queue.list_tasks()] == [task_id]
        assert queue.get_exec_state(task_id)["dispatch_attempt"] == 1


def test_athena_exhausted_auto_fix_parks_with_zero_attempts_and_no_claude_fallback(
    tmp_path, monkeypatch,
):
    """Auto-fix child on Athena parks PROVIDER_CAPACITY_EXHAUSTED with zero
    attempts, never falls back to Claude when Claude is OPEN, never releases on
    elapsed/UNKNOWN, and resumes same id on fresh AVAILABLE."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    monkeypatch.setenv("AGENT_CREW_REVIEW_FIX_MAX_ROUNDS", "2")
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    _write_signal(sig_path, 0.25, 0.25)

    app, db = _make_app(tmp_path, monkeypatch, "athena")
    queue = TaskQueue(db)
    queue.enqueue(TaskRequest(
        task_id="root-1297", task_type="implement", description="root",
        branch="agent/1297", project="athena",
        context={"repo": REPO, "issue": 1297, "pr_number": 1297, "risk_tier": 1,
                 "agent_override": "gemini", "implementer_agent": "gemini"},
    ))
    queue.submit_result("root-1297", TaskResult(task_id="root-1297", status="completed",
                                                summary="done", pr_number=1297))
    queue.enqueue(TaskRequest(
        task_id="rev-1297", task_type="review", description="rev",
        branch="agent/1297", project="athena",
        context={"prev_task_id": "root-1297", "repo": REPO, "issue": 1297,
                 "pr_number": 1297, "risk_tier": 1, "implementer_agent": "gemini"},
    ))
    queue.submit_result("rev-1297", TaskResult(
        task_id="rev-1297", status="completed", summary="rc",
        pr_number=1297, verdict="request_changes",
        findings=["HIGH a.py:1 - fix it"],
    ))

    # Gemini exhausted while Claude is OPEN.
    sig_data = _signal_with_bucket_state(neon_state="EXHAUSTED", neon_fraction=0.0, claude_rule="open")
    sig_path.write_text(json.dumps(sig_data))

    fix_id = auto_enqueue_fix(
        queue, "rev-1297", repo=REPO, pr_state_fn=lambda _: "open",
        comment_fn=lambda *a: None, coordinator_notify_fn=lambda _: True,
    )
    assert fix_id is not None
    _assert_zero_dispatch_spend(db, queue, fix_id)
    assert queue.get_task(fix_id).context["fix_round"] == 1
    parked = [e for e in queue.get_exec_state(fix_id)["events"] if e["event"] == "pool_hold_parked"][-1]
    assert parked["code"] == pool_signal.PROVIDER_CAPACITY_EXHAUSTED
    assert parked["family"] == pool_signal.GEMINI_POOL
    assert parked["reset_at"] == sig_data["pools"]["agy_buckets"]["buckets"][0]["reset_at"]
    assert parked["observed_at"] == sig_data["pools"]["agy_buckets"]["buckets"][0]["fetched_at"]

    with TestClient(app):
        # Claude OPEN does not release Gemini hold.
        assert app.state.apply_pool_signal()["resumed"] == []
        # Elapsed reset_at (UNKNOWN) does not release exhausted hold.
        sig_path.write_text(json.dumps(
            _signal_with_bucket_state(neon_state="EXHAUSTED", neon_fraction=0.0, neon_reset_delta_s=-10)
        ))
        assert app.state.apply_pool_signal()["resumed"] == []
        # Fresh AVAILABLE resumes same fix_id in place.
        _write_signal(sig_path, 0.25, 0.25)
        assert app.state.apply_pool_signal()["resumed"] == [fix_id]
        assert queue.get_task_status(fix_id) == "pending"
        assert queue.get_task(fix_id).context["fix_round"] == 1


# ── Invariant 2: Typed UNKNOWN on null / malformed pools.gemini ──────────────


MALFORMED_POOLS_GEMINI_CASES = [
    pytest.param(None, id="null"),
    pytest.param([], id="list"),
    pytest.param("AVAILABLE", id="str"),
    pytest.param(123, id="int"),
    pytest.param(True, id="bool"),
    pytest.param({}, id="empty_dict"),
    pytest.param({"state": None}, id="state_null"),
    pytest.param({"state": 123}, id="state_int"),
    pytest.param({"state": ["AVAILABLE"]}, id="state_list"),
]


@pytest.mark.parametrize("bucket_state,fraction", [
    ("AVAILABLE", 0.90), ("AVAILABLE", 0.01), ("EXHAUSTED", 0.0),
])
@pytest.mark.parametrize("bad_gemini", MALFORMED_POOLS_GEMINI_CASES + [
    pytest.param({"state": "AVAILABLE"}, id="missing_account_fields"),
    pytest.param({"state": "AVAILABLE", "reset_at": "invalid", "remaining_fraction": 0.5},
                 id="invalid_account_reset"),
    pytest.param({"state": "AVAILABLE", "reset_at": _iso(3600), "remaining_fraction": True},
                 id="invalid_account_fraction"),
])
def test_malformed_pools_gemini_returns_typed_unknown_without_raising(
    tmp_path, monkeypatch, bucket_state, fraction, bad_gemini,
):
    """Invariant 2 (c7841123323 MEDIUM): fresh JSON with pools.gemini set to null
    or wrong type never raises AttributeError/TypeError and returns typed UNKNOWN."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    payload = _signal_with_bucket_state(neon_state=bucket_state, neon_fraction=fraction)
    payload["pools"]["gemini"] = bad_gemini
    sig_path.write_text(json.dumps(payload))

    # 1. Direct capacity reader -> typed UNKNOWN, no exception.
    cap = pool_signal.provider_capacity(pool_signal.GEMINI_POOL, gemini_model=NEON)
    assert cap["state"] == pool_signal.CAPACITY_UNKNOWN
    assert pool_signal.UNKNOWN_REASON in cap["reason"]

    # 2. Share reader -> typed UNKNOWN, no exception.
    sig = pool_signal.read_pool_signal(pool=pool_signal.GEMINI_POOL, gemini_model=NEON)
    assert sig["rule"] == pool_signal.UNKNOWN
    assert sig["code"] == pool_signal.GEMINI_HOLD

    # 3. Ordinary Athena task -> proceeds with record_unknown=True observation.
    dec_athena = pool_signal.evaluate_gemini_gate(project="athena", context={}, gemini_model=NEON)
    assert dec_athena["action"] == "proceed"
    assert dec_athena["record_unknown"] is True
    assert dec_athena["capacity"]["state"] == pool_signal.CAPACITY_UNKNOWN

    # 4. Restricted replacement (even on Athena) -> stays held with POOL_SIGNAL_UNKNOWN.
    dec_rep = pool_signal.evaluate_gemini_gate(
        project="athena", context={"replaces_task_id": "old-child"}, gemini_model=NEON,
    )
    assert dec_rep["action"] == "park"
    assert dec_rep["rule"] == pool_signal.UNKNOWN
    assert dec_rep["code"] == pool_signal.UNKNOWN_REASON

    dec_grant_rep = pool_signal.evaluate_gemini_gate(
        project="athena",
        context={"technical_extra_round": {"replaces_task_id": "old-child"}},
        gemini_model=NEON,
    )
    assert dec_grant_rep["action"] == "park"
    assert dec_grant_rep["rule"] == pool_signal.UNKNOWN
    assert dec_grant_rep["code"] == pool_signal.UNKNOWN_REASON

    # 5. Non-exempt project -> stays held.
    dec_nonexempt = pool_signal.evaluate_gemini_gate(
        project="alpha_engine", context={}, gemini_model=NEON,
    )
    assert dec_nonexempt["action"] == "park"
    assert dec_nonexempt["rule"] == pool_signal.UNKNOWN
    assert dec_nonexempt["code"] == pool_signal.GEMINI_HOLD


@pytest.mark.parametrize("raw_json", [
    "null",
    "[]",
    '"AVAILABLE"',
    json.dumps({"generated_at": _iso(-5), "pools": None}),
    json.dumps({"generated_at": _iso(-5), "pools": []}),
    json.dumps({
        "generated_at": _iso(-5),
        "pools": {
            "gemini": {"state": "AVAILABLE", "remaining_fraction": 0.9, "reset_at": _iso(3600)},
            "agy_buckets": None,
        },
    }),
    json.dumps({
        "generated_at": _iso(-5),
        "pools": {
            "gemini": {"state": "AVAILABLE", "remaining_fraction": 0.9, "reset_at": _iso(3600)},
            "agy_buckets": {"state": "OK", "fetched_at": _iso(-5), "buckets": [None]},
        },
    }),
])
def test_malformed_signal_envelope_shapes_return_typed_unknown(tmp_path, monkeypatch, raw_json):
    """Malformed root, pools, agy_buckets, or null bucket entries return typed
    UNKNOWN without raising."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    sig_path.write_text(raw_json)

    cap = pool_signal.provider_capacity(pool_signal.GEMINI_POOL, gemini_model=NEON)
    assert cap["state"] == pool_signal.CAPACITY_UNKNOWN
    sig = pool_signal.read_pool_signal(pool=pool_signal.GEMINI_POOL, gemini_model=NEON)
    assert sig["rule"] == pool_signal.UNKNOWN
    dec = pool_signal.evaluate_gemini_gate(project="alpha_engine", context={}, gemini_model=NEON)
    assert dec["action"] == "park"


@pytest.mark.parametrize("bad_gemini", [None, [], "AVAILABLE", 42])
def test_end_to_end_malformed_pools_gemini_athena_restricted_nonexempt_and_exhausted_hold(
    tmp_path, monkeypatch, bad_gemini,
):
    """End-to-end verification under null / wrong-type pools.gemini:
    - ordinary Athena work proceeds with a typed capacity_unknown observation;
    - restricted replacements on Athena stay held (waiting_pool, 0 attempts);
    - non-exempt tasks stay held (waiting_pool, 0 attempts);
    - previously parked exhausted holds are NOT released by malformed UNKNOWN."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)

    # First park an Athena task under real exhaustion.
    sig_path.write_text(json.dumps(
        _signal_with_bucket_state(neon_state="AVAILABLE", neon_fraction=0.015)
    ))
    athena_app, athena_db = _make_app(tmp_path, monkeypatch, "athena")
    with TestClient(athena_app) as athena_client:
        athena_q = TaskQueue(athena_db)
        resp_exh = _post_task(athena_client, "athena", "athena-exh", {"agent_override": "gemini"})
        assert resp_exh.status_code == 201, resp_exh.text
        _assert_zero_dispatch_spend(athena_db, athena_q, "athena-exh")

        # Now write fresh JSON with pools.gemini = null / wrong type.
        malformed = _signal_with_bucket_state(neon_state="AVAILABLE", neon_fraction=0.90)
        malformed["pools"]["gemini"] = bad_gemini
        sig_path.write_text(json.dumps(malformed))

        # 1. Exhausted hold MUST NOT be released by malformed UNKNOWN.
        assert athena_app.state.apply_pool_signal()["resumed"] == []
        assert athena_q.get_task_status("athena-exh") == "waiting_pool"

        # 2. Restricted replacement on Athena MUST stay held with zero attempts.
        athena_q.enqueue(TaskRequest(
            task_id="athena-rep",
            task_type="implement",
            description="restricted replacement",
            branch="agent/athena-rep",
            project="athena",
            context={
                "repo": REPO, "issue": 1297, "risk_tier": 1,
                "agent_override": "gemini", "replaces_task_id": "prev-child",
            },
        ))
        _assert_zero_dispatch_spend(athena_db, athena_q, "athena-rep")
        rep_parked = [
            e for e in athena_q.get_exec_state("athena-rep")["events"]
            if e["event"] == "pool_hold_parked"
        ][-1]
        assert rep_parked["code"] == pool_signal.UNKNOWN_REASON
        assert athena_app.state.apply_pool_signal()["resumed"] == []

        # 3. Ordinary Athena task MUST proceed and record capacity_unknown observation.
        resp_ord = _post_task(athena_client, "athena", "athena-ord", {"agent_override": "gemini"})
        assert resp_ord.status_code == 201, resp_ord.text
        assert athena_q.get_task_status("athena-ord") == "pending"
        claimed = athena_q.dequeue(agent="gemini", role="implementer")
        assert claimed is not None and claimed.task_id == "athena-ord"
        asyncio.run(athena_app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))
        assert len(spawned) == 1
        ord_events = athena_q.get_exec_state("athena-ord")["events"]
        unk_events = [e for e in ord_events if e["event"] == pool_signal.CAPACITY_UNKNOWN_EVENT]
        assert unk_events and unk_events[0]["family"] == pool_signal.GEMINI_POOL

        # 4. Fresh AVAILABLE releases both the exhausted hold and restricted replacement.
        _write_signal(sig_path, 0.25, 0.25)
        resumed = set(athena_app.state.apply_pool_signal()["resumed"])
        assert resumed == {"athena-exh", "athena-rep"}
        assert athena_q.get_task_status("athena-exh") == "pending"
        assert athena_q.get_task_status("athena-rep") == "pending"

    # 5. Non-exempt project MUST stay held with zero attempts on malformed pools.gemini.
    malformed = _signal_with_bucket_state(neon_state="AVAILABLE", neon_fraction=0.90)
    malformed["pools"]["gemini"] = bad_gemini
    sig_path.write_text(json.dumps(malformed))

    alpha_app, alpha_db = _make_app(tmp_path, monkeypatch, "alpha_engine")
    with TestClient(alpha_app) as alpha_client:
        alpha_q = TaskQueue(alpha_db)
        resp_alpha = _post_task(alpha_client, "alpha_engine", "alpha-malformed", {"agent_override": "gemini"})
        assert resp_alpha.status_code == 201, resp_alpha.text
        _assert_zero_dispatch_spend(alpha_db, alpha_q, "alpha-malformed")
        alpha_parked = [
            e for e in alpha_q.get_exec_state("alpha-malformed")["events"]
            if e["event"] == "pool_hold_parked"
        ][-1]
        assert alpha_parked["code"] == pool_signal.GEMINI_HOLD
        assert alpha_app.state.apply_pool_signal()["resumed"] == []


@pytest.mark.parametrize("park_pin,release_pin", [
    pytest.param(NEON, None, id="pin-removed"),
    pytest.param(None, NEON, id="pin-added"),
    pytest.param(NEON, NEON, id="pin-unchanged"),
])
def test_exhausted_hold_follows_current_gemini_pin(tmp_path, monkeypatch, park_pin, release_pin):
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")

    def set_pin(pin):
        if pin is None:
            monkeypatch.delenv("AGENT_CREW_GEMINI_MODEL", raising=False)
        else:
            monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", pin)

    set_pin(park_pin)
    sig_path.write_text(json.dumps(_signal_with_bucket_state(account_state="EXHAUSTED")))
    app, db = _make_app(tmp_path, monkeypatch, "athena")
    task_id = "athena-pin-change"
    with TestClient(app) as client:
        queue = TaskQueue(db)
        assert _post_task(client, "athena", task_id, {"agent_override": "gemini"}).status_code == 201
        _assert_zero_dispatch_spend(db, queue, task_id)
        park = queue.waiting_pool_park_info()[task_id]
        assert park["code"] == pool_signal.PROVIDER_CAPACITY_EXHAUSTED
        assert park["family"] == pool_signal.GEMINI_POOL
        assert park["model"] == (park_pin or pool_signal.DEFAULT_GEMINI_MODEL)

        set_pin(release_pin)
        _write_signal(sig_path, 0.90)
        if release_pin is None:
            # Ordinary Athena claims allow UNKNOWN, but an exhausted hold cannot.
            capacity = pool_signal.provider_capacity(pool_signal.GEMINI_POOL)
            assert capacity["state"] == pool_signal.CAPACITY_UNKNOWN
            assert app.state.apply_pool_signal()["resumed"] == []
            _assert_zero_dispatch_spend(db, queue, task_id)
            set_pin(NEON)

        assert app.state.apply_pool_signal()["resumed"] == [task_id]
        assert app.state.apply_pool_signal()["resumed"] == []
        claimed = queue.dequeue(agent="gemini", role="implementer")
        assert claimed is not None and claimed.task_id == task_id
        events = queue.get_exec_state(task_id)["events"]
        assert [e["model"] for e in events if e["event"] == "pool_hold_parked"] == [park["model"]]
        assert sum(e["event"] == "pool_hold_resumed" for e in events) == 1
        assert not any(e["event"] == pool_signal.CAPACITY_UNKNOWN_EVENT for e in events)


@pytest.mark.parametrize("project,held_fractions,recovery", [
    ("athena", (0.01,), 0.30),
    ("alpha_engine", (0.01, 0.30), 0.80),
])
def test_changed_pin_checks_live_capacity_and_share_on_same_window(
    tmp_path, monkeypatch, project, held_fractions, recovery,
):
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    sig_path.write_text(json.dumps(_signal_with_bucket_state(account_state="EXHAUSTED")))
    app, db = _make_app(tmp_path, monkeypatch, project)
    task_id = "hydrogen-pin-change"

    def write_windows(hydrogen_fraction):
        signal = _signal_with_bucket_state(account_fraction=0.90, neon_fraction=0.90)
        buckets = signal["pools"]["agy_buckets"]["buckets"]
        buckets.append({**buckets[0], "model_ids": ["gemini-4-hydrogen-high"],
                        "display_names": [HYDROGEN], "remaining_fraction": hydrogen_fraction})
        sig_path.write_text(json.dumps(signal))

    with TestClient(app) as client:
        queue = TaskQueue(db)
        response = _post_task(client, project, task_id, {"agent_override": "gemini"})
        assert response.status_code == 201, response.text
        assert queue.waiting_pool_park_info()[task_id]["model"] == NEON
        monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", HYDROGEN)
        # Neon is healthy throughout. Only Athena is exempt from the reserve.
        for fraction in held_fractions:
            write_windows(fraction)
            assert app.state.apply_pool_signal()["resumed"] == []
            _assert_zero_dispatch_spend(db, queue, task_id)
        write_windows(recovery)
        assert app.state.apply_pool_signal()["resumed"] == [task_id]


def test_non_exempt_exhausted_precedes_share_hold_and_recovers_only_above_reserve(
    tmp_path, monkeypatch,
):
    """Non-exempt project: exhausted -> PROVIDER_CAPACITY_EXHAUSTED (0 attempts);
    recovers to 0.30 (above floor, below 0.60 reserve) -> stays parked;
    recovers to 0.80 -> resumes same task_id."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    sig_path.write_text(json.dumps(
        _signal_with_bucket_state(neon_state="AVAILABLE", neon_fraction=0.015)
    ))

    app, db = _make_app(tmp_path, monkeypatch, "alpha_engine")
    with TestClient(app) as client:
        queue = TaskQueue(db)
        resp = _post_task(client, "alpha_engine", "nonexempt-exh", {"agent_override": "gemini"})
        assert resp.status_code == 201, resp.text
        _assert_zero_dispatch_spend(db, queue, "nonexempt-exh")
        parked = [
            e for e in queue.get_exec_state("nonexempt-exh")["events"]
            if e["event"] == "pool_hold_parked"
        ][-1]
        assert parked["code"] == pool_signal.PROVIDER_CAPACITY_EXHAUSTED

        # Above floor (0.30) but below reserve (0.60) -> stays parked.
        _write_signal(sig_path, 0.30, 0.30)
        assert app.state.apply_pool_signal()["resumed"] == []
        assert queue.get_task_status("nonexempt-exh") == "waiting_pool"

        # Above reserve (0.80) -> resumes same id.
        _write_signal(sig_path, 0.80, 0.80)
        assert app.state.apply_pool_signal()["resumed"] == ["nonexempt-exh"]
        assert queue.get_task_status("nonexempt-exh") == "pending"
