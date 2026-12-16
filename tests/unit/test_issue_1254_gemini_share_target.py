"""#1171 × #1216 integration regression tests: Gemini share gate target binding.

ChatGPT review c7771950486 on PR #1264: every Gemini share check (receipt
admission, claim via HTTP/MCP/dispatcher, sweep/release, and last dispatch)
must evaluate the exact authorized resolved task model/window that ``server.py``
passes to ``agy --model`` (#1216 task escalation > crew pin > default), failing
closed on absent/ambiguous/stale/unauthorized targets.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from agent_crew import pool_signal, server
from agent_crew.mcp_server import build_mcp_server
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue

pytestmark = pytest.mark.gemini_policy

NEON = "Gemini 4 Neon (High)"
NEON_ID = "gemini-4-neon-high"
HYDROGEN = "Gemini 4 Hydrogen (High)"
HYDROGEN_ID = "gemini-4-hydrogen-high"
ROLES = {"implementer": "codex", "reviewer": "claude", "tester": "script"}


def _rca(model: str) -> dict:
    return {
        "finding": "c7771950486",
        "category": "INTEGRATION",
        "observed": "Crew-pin window differed from escalated task model window",
        "expected": "Share gate checks the resolved task model window",
        "root_cause": "Share gate read crew pin instead of resolved task model",
        "corrective_strategy": f"Escalate gemini to {model} for this task.",
        "evidence_ref": "c7771950486",
        "acceptance": "Gate model equals dispatched argv model on every path",
    }


def _two_bucket_signal(
    neon_fraction: float,
    hydrogen_fraction: float,
    *,
    account_state: str = "AVAILABLE",
    account_fraction: float | None = None,
    age: int = 0,
    generated_age: int = 0,
    include_hydrogen: bool = True,
    duplicate_hydrogen: bool = False,
) -> dict:
    """Build a valid pace_signal.json with two distinct Gemini 4 5h windows."""
    now = datetime.now(timezone.utc)
    generated = (now - timedelta(seconds=generated_age)).isoformat()
    fetched = (now - timedelta(seconds=age)).isoformat()
    neon_reset = (now + timedelta(hours=2)).isoformat()
    hydro_reset = (now + timedelta(hours=4)).isoformat()

    neon_bucket = {
        "family": "gemini",
        "state": "AVAILABLE",
        "remaining_fraction": neon_fraction,
        "reset_at": neon_reset,
        "fetched_at": fetched,
        "reason": "agy_api_quota",
        "model_ids": [NEON_ID],
        "display_name": NEON,
        "display_names": [NEON],
    }
    hydro_bucket = {
        "family": "gemini",
        "state": "AVAILABLE",
        "remaining_fraction": hydrogen_fraction,
        "reset_at": hydro_reset,
        "fetched_at": fetched,
        "reason": "agy_api_quota",
        "model_ids": [HYDROGEN_ID],
        "display_name": HYDROGEN,
        "display_names": [HYDROGEN],
    }
    buckets = [neon_bucket]
    if include_hydrogen:
        buckets.append(hydro_bucket)
    if duplicate_hydrogen:
        buckets.append({**hydro_bucket, "remaining_fraction": 0.85})

    if account_state == "AVAILABLE":
        acct_frac = neon_fraction if account_fraction is None else account_fraction
        acct_reset = (
            hydro_reset
            if include_hydrogen and acct_frac == hydrogen_fraction and acct_frac != neon_fraction
            else neon_reset
        )
        effective = {
            "state": "AVAILABLE",
            "remaining_fraction": acct_frac,
            "reset_at": acct_reset,
            "reason": "agy_api_quota",
            "source": "gemini_monitor/quota_cache.json:agy_api_quota",
        }
    else:
        effective = {
            "state": account_state,
            "remaining_fraction": None,
            "reset_at": None if account_state == "UNKNOWN" else neon_reset,
            "reason": "agy_api_quota_conflict_429_no_reset",
            "source": "quota/limit_state.json",
        }

    return {
        "generated_at": generated,
        "balance": {
            "action": "none",
            "reason": "",
            "numbers": {
                "admissions_rule": "open",
                "admissions_rule_reason": "test",
            },
        },
        "pools": {
            "gemini": effective,
            "agy_buckets": {
                "state": "OK",
                "fetched_at": fetched,
                "buckets": buckets,
            },
        },
    }


def _write_signal(path, *args, **kwargs) -> None:
    path.write_text(json.dumps(_two_bucket_signal(*args, **kwargs)))


class _FakeExitZeroProc:
    pid = 31337
    returncode = 0

    async def communicate(self):
        return b"", b""

    async def wait(self):
        return 0

    def kill(self):
        self.returncode = -9


def _make_app(tmp_path, monkeypatch, project: str = "alpha_engine"):
    base = tmp_path / project
    base.mkdir(exist_ok=True)
    wt = tmp_path / "wt"
    wt.mkdir(exist_ok=True)
    (wt / ".git").mkdir(exist_ok=True)
    state = base / "state.json"
    state.write_text(json.dumps({
        "project": project,
        "role_agents": ROLES,
        "worktrees": {a: str(wt) for a in ("claude", "codex", "gemini")},
    }))
    db_path = str(base / "tasks.db")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_DELIVERY", "both")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setattr(server, "_WORKTREE_SYNC_DISABLED", True)
    monkeypatch.setattr(server, "_ensure_role_protocol", lambda *a, **k: True)
    monkeypatch.setattr(server, "_resolve_pr_head_branch", lambda *a, **k: "agent/1254")
    monkeypatch.setattr(server, "_prepare_worktree_for_task", lambda *a, **k: None)
    monkeypatch.setattr(server, "_stash_dirty_worktree", lambda *a, **k: "")
    monkeypatch.setattr(server, "codex_session_for_cwd", lambda *a, **k: "")
    monkeypatch.setattr(server, "codex_context_exceeds_cap", lambda *a, **k: (False, {}))
    monkeypatch.setattr(server, "claude_context_exceeds_cap", lambda *a, **k: (False, {}))
    monkeypatch.setattr(server, "agy_conversation_size", lambda *a, **k: (0, None))
    app = server.create_app(
        db_path=db_path,
        state_path=str(state),
        pane_map={},
        worktree_map={"implementer": str(wt), "reviewer": str(wt), "tester": str(wt)},
        project=project,
        watchdog_disabled=True,
        anomaly_disabled=True,
        coordinator_notify_fn=lambda _: True,
    )
    return app, db_path


def _post_task(client, project: str, task_id: str, context: dict):
    return client.post(
        "/tasks",
        headers={"X-Agent-Crew-Project": project},
        json={
            "task_id": task_id,
            "task_type": "implement",
            "description": task_id,
            "branch": "agent/1254",
            "project": project,
            "context": {"risk_tier": 1, **context},
        },
    )


def _call_mcp_tool(mcp, tool_name: str, **kwargs):
    tool = mcp._tool_manager._tools[tool_name]
    func = tool.fn
    if asyncio.iscoroutinefunction(func):
        return asyncio.run(func(**kwargs))
    return func(**kwargs)


def _model_from_argv(cmd: list[str]) -> str:
    assert cmd[0] == "agy"
    return cmd[cmd.index("--model") + 1]


def _spy_gemini_reads(monkeypatch):
    """Record every gemini_model evaluated by pool_signal.read_pool_signal."""
    recorded: list[object] = []
    real_read = pool_signal.read_pool_signal

    def spy(*args, **kwargs):
        if kwargs.get("pool") == pool_signal.GEMINI_POOL:
            recorded.append(kwargs.get("gemini_model", pool_signal.GEMINI_MODEL_UNSET))
        return real_read(*args, **kwargs)

    monkeypatch.setattr(pool_signal, "read_pool_signal", spy)
    return recorded


# --- 1. Distinct-window fractions in both directions -------------------------

def test_distinct_window_neon_high_hydrogen_low_holds_every_gate(tmp_path, monkeypatch):
    """Counterexample direction 1: crew pin Neon .90 + escalation Hydrogen .40 -> HOLD."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    _write_signal(sig_path, 0.90, 0.40)

    ctx = {
        "agent_override": "gemini",
        "failure_rca": _rca(HYDROGEN),
        "model_escalation": {"gemini": HYDROGEN},
    }
    resolved = pool_signal.resolve_gemini_task_model(ctx, agent="gemini")
    assert resolved == HYDROGEN
    direct = pool_signal.read_pool_signal(pool=pool_signal.GEMINI_POOL, gemini_model=resolved)
    assert direct["rule"] == pool_signal.HOLD
    assert direct["code"] == pool_signal.GEMINI_HOLD
    assert direct["model"] == HYDROGEN

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    app, db = _make_app(tmp_path, monkeypatch, "alpha_engine")
    with TestClient(app) as client:
        queue = TaskQueue(db)
        resp = _post_task(client, "alpha_engine", "impl-hydro-low", ctx)
        assert resp.status_code == 201, resp.text
        assert queue.get_task_status("impl-hydro-low") == "waiting_pool"
        event = queue.get_exec_state("impl-hydro-low")["events"][-1]
        assert event["code"] == pool_signal.GEMINI_HOLD
        assert HYDROGEN in event["reason"]
        assert app.state.apply_pool_signal()["resumed"] == []
        http_next = client.get(
            "/tasks/next",
            params={"agent": "gemini", "role": "implementer"},
            headers={"X-Agent-Crew-Project": "alpha_engine"},
        )
        assert http_next.status_code == 200 and http_next.json() is None
        mcp = build_mcp_server(db)
        assert _call_mcp_tool(mcp, "get_next_task", agent="gemini", role="implementer") is None
    assert spawned == []


def test_distinct_window_neon_low_hydrogen_high_opens_and_argv_agrees(tmp_path, monkeypatch):
    """Counterexample direction 2: crew pin Neon .40 + escalation Hydrogen .90 -> OPEN."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    _write_signal(sig_path, 0.40, 0.90)

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    gate_models = _spy_gemini_reads(monkeypatch)
    app, db = _make_app(tmp_path, monkeypatch, "alpha_engine")
    ctx = {
        "agent_override": "gemini",
        "failure_rca": _rca(HYDROGEN),
        "model_escalation": {"gemini": HYDROGEN},
    }
    with TestClient(app) as client:
        queue = TaskQueue(db)
        resp = _post_task(client, "alpha_engine", "impl-hydro-high", ctx)
        assert resp.status_code == 201, resp.text
        assert queue.get_task_status("impl-hydro-high") == "pending"
        assert app.state.apply_pool_signal()["parked"] == []
        http_next = client.get(
            "/tasks/next",
            params={"agent": "gemini", "role": "implementer"},
            headers={"X-Agent-Crew-Project": "alpha_engine"},
        )
        assert http_next.status_code == 200
        claimed_payload = http_next.json()
        assert claimed_payload is not None and claimed_payload["task_id"] == "impl-hydro-high"
        claimed = queue.get_task("impl-hydro-high")
        gate_models.clear()
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))
    assert len(spawned) == 1
    dispatched_model = _model_from_argv(spawned[0])
    assert dispatched_model == HYDROGEN
    assert gate_models == [HYDROGEN]


# --- 2. Same-window and unpinned/default controls ----------------------------

@pytest.mark.parametrize("case, neon_frac, hydro_frac, expect_open, expected_model", [
    ("no_escalation_open", 0.90, 0.40, True, NEON),
    ("no_escalation_hold", 0.40, 0.90, False, NEON),
    ("same_window_escalation_open", 0.90, 0.40, True, NEON),
    ("same_window_escalation_hold", 0.40, 0.90, False, NEON),
    ("non_gemini_escalation_uses_pin_open", 0.90, 0.40, True, NEON),
    ("non_gemini_escalation_uses_pin_hold", 0.40, 0.90, False, NEON),
    ("model_id_escalation_open", 0.40, 0.90, True, HYDROGEN_ID),
    ("model_id_escalation_hold", 0.90, 0.40, False, HYDROGEN_ID),
])
def test_same_window_and_control_precedence(
    tmp_path, monkeypatch, case, neon_frac, hydro_frac, expect_open, expected_model,
):
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    _write_signal(sig_path, neon_frac, hydro_frac)

    ctx: dict = {"agent_override": "gemini"}
    if case.startswith("same_window"):
        ctx.update(failure_rca=_rca(NEON), model_escalation={"gemini": NEON})
    elif case.startswith("non_gemini"):
        ctx.update(
            failure_rca=_rca("claude-fable-5-1"),
            model_escalation={"claude": "claude-fable-5-1"},
        )
    elif case.startswith("model_id"):
        ctx.update(failure_rca=_rca(HYDROGEN_ID), model_escalation={"gemini": HYDROGEN_ID})

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    gate_models = _spy_gemini_reads(monkeypatch)
    app, db = _make_app(tmp_path, monkeypatch, "alpha_engine")
    with TestClient(app) as client:
        queue = TaskQueue(db)
        resp = _post_task(client, "alpha_engine", f"impl-{case}", ctx)
        assert resp.status_code == 201, resp.text
        if not expect_open:
            assert queue.get_task_status(f"impl-{case}") == "waiting_pool"
            assert spawned == []
            return
        assert queue.get_task_status(f"impl-{case}") == "pending"
        claimed = queue.dequeue(agent="gemini", role="implementer")
        assert claimed is not None
        gate_models.clear()
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))
    assert len(spawned) == 1
    assert _model_from_argv(spawned[0]) == expected_model
    assert gate_models == [expected_model]


@pytest.mark.parametrize("with_escalation, hydro_frac, expect_open", [
    (False, 0.90, False),
    (True, 0.40, False),
    (True, 0.90, True),
])
def test_unpinned_default_holds_unless_authorized_gemini4_escalation_opens(
    tmp_path, monkeypatch, with_escalation, hydro_frac, expect_open,
):
    """Unpinned crew default (3.8 Flash) fails closed; authorized escalation still resolves."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.delenv("AGENT_CREW_GEMINI_MODEL", raising=False)
    _write_signal(sig_path, 0.90, hydro_frac)

    ctx: dict = {"agent_override": "gemini"}
    if with_escalation:
        ctx.update(failure_rca=_rca(HYDROGEN), model_escalation={"gemini": HYDROGEN})

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    app, db = _make_app(tmp_path, monkeypatch, "alpha_engine")
    with TestClient(app) as client:
        queue = TaskQueue(db)
        resp = _post_task(client, "alpha_engine", "impl-unpinned", ctx)
        assert resp.status_code == 201, resp.text
        if not expect_open:
            assert queue.get_task_status("impl-unpinned") == "waiting_pool"
            assert app.state.apply_pool_signal()["resumed"] == []
            assert queue.dequeue(agent="gemini", role="implementer") is None
            assert spawned == []
            return
        assert queue.get_task_status("impl-unpinned") == "pending"
        claimed = queue.dequeue(agent="gemini", role="implementer")
        assert claimed is not None
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))
    assert len(spawned) == 1
    assert _model_from_argv(spawned[0]) == HYDROGEN


# --- 3. Missing / stale / ambiguous / unauthorized target evidence -----------

@pytest.mark.parametrize("case", [
    "missing_bucket",
    "stale_generated",
    "stale_fetched",
    "ambiguous_buckets",
    "unauthorized_no_rca",
    "malformed_escalation_shape",
    "resolver_returns_none",
])
def test_missing_stale_ambiguous_or_none_target_fails_closed(tmp_path, monkeypatch, case):
    """Absent, stale, ambiguous, unauthorized, or None target MUST HOLD — never open or spawn."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    # Start open for both buckets so we can test claim/sweep/dispatch fail-closed paths too.
    _write_signal(sig_path, 0.90, 0.90)

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    app, db = _make_app(tmp_path, monkeypatch, "alpha_engine")
    ctx = {
        "agent_override": "gemini",
        "failure_rca": _rca(HYDROGEN),
        "model_escalation": {"gemini": HYDROGEN},
    }
    with TestClient(app) as client:
        queue = TaskQueue(db)
        resp = _post_task(client, "alpha_engine", f"impl-{case}", ctx)
        assert resp.status_code == 201, resp.text
        assert queue.get_task_status(f"impl-{case}") == "pending"
        # Claim while healthy so we can also verify last-dispatch fail-closed.
        claimed = queue.dequeue(agent="gemini", role="implementer")
        assert claimed is not None

        if case == "missing_bucket":
            _write_signal(sig_path, 0.90, 0.90, include_hydrogen=False)
        elif case == "stale_generated":
            _write_signal(sig_path, 0.90, 0.90, generated_age=3700)
        elif case == "stale_fetched":
            _write_signal(sig_path, 0.90, 0.90, age=1900)
        elif case == "ambiguous_buckets":
            _write_signal(sig_path, 0.90, 0.90, duplicate_hydrogen=True)
        elif case == "unauthorized_no_rca":
            tampered = {"risk_tier": 1, "agent_override": "gemini",
                        "model_escalation": {"gemini": HYDROGEN}}
            claimed.context = tampered
            with sqlite3.connect(db) as conn:
                conn.execute("UPDATE tasks SET context=? WHERE task_id=?",
                             (json.dumps(tampered), claimed.task_id))
        elif case == "malformed_escalation_shape":
            tampered = {"risk_tier": 1, "agent_override": "gemini",
                        "model_escalation": HYDROGEN}
            claimed.context = tampered
            with sqlite3.connect(db) as conn:
                conn.execute("UPDATE tasks SET context=? WHERE task_id=?",
                             (json.dumps(tampered), claimed.task_id))
        elif case == "resolver_returns_none":
            monkeypatch.setattr(pool_signal, "resolve_gemini_task_model",
                                lambda *_a, **_kw: None)

        # Last dispatch must park and never spawn.
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))
        assert queue.get_task_status(claimed.task_id) == "waiting_pool"
        assert spawned == []
        # Sweep must keep it parked (must not open on Neon .90).
        assert app.state.apply_pool_signal()["resumed"] == []
        assert queue.get_task_status(claimed.task_id) == "waiting_pool"


# --- 4. Explicit retry target ------------------------------------------------

@pytest.mark.parametrize("retry_agent", ["gemini", "agy"])
def test_explicit_retry_target_uses_resolved_model_for_gate_and_argv(
    tmp_path, monkeypatch, retry_agent,
):
    """Explicit retry/failover dispatch_agent differing from queued binding enforces target window."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    _write_signal(sig_path, 0.90, 0.40)

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    gate_models = _spy_gemini_reads(monkeypatch)
    app, db = _make_app(tmp_path, monkeypatch, "alpha_engine")
    # Queued without Gemini agent_override (default implementer is codex),
    # carrying an authorized Gemini escalation.
    ctx = {
        "failure_rca": _rca(HYDROGEN),
        "model_escalation": {"gemini": HYDROGEN},
    }
    with TestClient(app) as client:
        queue = TaskQueue(db)
        resp = _post_task(client, "alpha_engine", f"impl-retry-{retry_agent}", ctx)
        assert resp.status_code == 201, resp.text
        assert queue.get_task_status(f"impl-retry-{retry_agent}") == "pending"
        claimed = queue.dequeue(agent="codex", role="implementer")
        assert claimed is not None

        # Explicit retry onto Gemini while Neon .90 / Hydrogen .40 -> HOLD, no spawn.
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent=retry_agent))
        assert queue.get_task_status(claimed.task_id) == "waiting_pool"
        assert spawned == []
        # Sweep while Neon .90 / Hydrogen .40 keeps it parked.
        assert app.state.apply_pool_signal()["resumed"] == []

        # Reverse fractions (Neon .40 / Hydrogen .90) -> sweep resumes it!
        _write_signal(sig_path, 0.40, 0.90)
        assert app.state.apply_pool_signal()["resumed"] == [claimed.task_id]
        reclaimed = queue.dequeue(agent="codex", role="implementer")
        assert reclaimed is not None
        gate_models.clear()
        asyncio.run(app.state.dispatch_task(reclaimed, "implementer", dispatch_agent=retry_agent))

    assert len(spawned) == 1
    assert _model_from_argv(spawned[0]) == HYDROGEN
    assert gate_models == [HYDROGEN]


# --- 5. Park / resume across distinct windows in the same queue --------------

def test_sweep_parks_and_resumes_each_task_by_its_own_window(tmp_path, monkeypatch):
    """Two co-queued Gemini tasks (Neon vs escalated Hydrogen) park/resume independently."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    _write_signal(sig_path, 0.90, 0.90)

    app, db = _make_app(tmp_path, monkeypatch, "alpha_engine")
    with TestClient(app) as client:
        queue = TaskQueue(db)
        assert _post_task(client, "alpha_engine", "task-neon", {
            "agent_override": "gemini",
        }).status_code == 201
        assert _post_task(client, "alpha_engine", "task-hydro", {
            "agent_override": "gemini",
            "failure_rca": _rca(HYDROGEN),
            "model_escalation": {"gemini": HYDROGEN},
        }).status_code == 201
        assert queue.get_task_status("task-neon") == "pending"
        assert queue.get_task_status("task-hydro") == "pending"

        # Neon .90, Hydrogen .40 -> sweep parks ONLY task-hydro.
        _write_signal(sig_path, 0.90, 0.40)
        sweep1 = app.state.apply_pool_signal()
        assert sweep1["parked"] == ["task-hydro"]
        assert sweep1["resumed"] == []
        assert queue.get_task_status("task-neon") == "pending"
        assert queue.get_task_status("task-hydro") == "waiting_pool"
        # Re-sweep under same fractions must not resume task-hydro.
        assert app.state.apply_pool_signal()["resumed"] == []

        # Flip to Neon .40, Hydrogen .90 -> sweep parks task-neon and resumes task-hydro.
        _write_signal(sig_path, 0.40, 0.90)
        sweep2 = app.state.apply_pool_signal()
        assert sweep2["parked"] == ["task-neon"]
        assert sweep2["resumed"] == ["task-hydro"]
        assert queue.get_task_status("task-neon") == "waiting_pool"
        assert queue.get_task_status("task-hydro") == "pending"

        # Raise Neon to .60, drop Hydrogen to .40 -> resumes task-neon and parks task-hydro.
        _write_signal(sig_path, 0.60, 0.40)
        sweep3 = app.state.apply_pool_signal()
        assert sweep3["parked"] == ["task-hydro"]
        assert sweep3["resumed"] == ["task-neon"]
        assert queue.get_task_status("task-neon") == "pending"
        assert queue.get_task_status("task-hydro") == "waiting_pool"


# --- 6. End-to-end HTTP + MCP admission/claim + dispatch ---------------------

def test_http_and_mcp_admission_claim_dispatch_block_below_reserve_spawn(tmp_path, monkeypatch):
    """Real HTTP POST/GET + real MCP get_next_task + dispatch prove zero below-reserve spawn."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    gate_models = _spy_gemini_reads(monkeypatch)
    app, db = _make_app(tmp_path, monkeypatch, "alpha_engine")
    mcp = build_mcp_server(db)
    headers = {"X-Agent-Crew-Project": "alpha_engine"}
    hydro_ctx = {
        "agent_override": "gemini",
        "failure_rca": _rca(HYDROGEN),
        "model_escalation": {"gemini": HYDROGEN},
    }

    with TestClient(app) as client:
        queue = TaskQueue(db)

        # (a) HTTP claim after Hydrogen drops to .40 (Neon still .90) -> parks, returns None.
        _write_signal(sig_path, 0.90, 0.90)
        assert _post_task(client, "alpha_engine", "http-drop", hydro_ctx).status_code == 201
        assert queue.get_task_status("http-drop") == "pending"
        _write_signal(sig_path, 0.90, 0.40)
        r_http = client.get("/tasks/next", params={"agent": "gemini", "role": "implementer"},
                            headers=headers)
        assert r_http.status_code == 200 and r_http.json() is None
        assert queue.get_task_status("http-drop") == "waiting_pool"

        # (b) MCP claim after Hydrogen drops to .40 (Neon still .90) -> parks, returns None.
        _write_signal(sig_path, 0.90, 0.90)
        assert _post_task(client, "alpha_engine", "mcp-drop", hydro_ctx).status_code == 201
        assert queue.get_task_status("mcp-drop") == "pending"
        _write_signal(sig_path, 0.90, 0.40)
        r_mcp = _call_mcp_tool(mcp, "get_next_task", agent="gemini", role="implementer")
        assert r_mcp is None
        assert queue.get_task_status("mcp-drop") == "waiting_pool"

        # (c) HTTP claim while open, then Hydrogen drops to .40 before dispatch -> zero spawn!
        _write_signal(sig_path, 0.90, 0.90)
        assert _post_task(client, "alpha_engine", "dispatch-drop", hydro_ctx).status_code == 201
        r_claim = client.get("/tasks/next", params={"agent": "gemini", "role": "implementer"},
                             headers=headers)
        assert r_claim.status_code == 200
        claimed_id = r_claim.json()["task_id"]
        assert claimed_id == "dispatch-drop"
        _write_signal(sig_path, 0.90, 0.40)
        claimed_task = queue.get_task(claimed_id)
        asyncio.run(app.state.dispatch_task(claimed_task, "implementer", dispatch_agent="gemini"))
        assert queue.get_task_status(claimed_id) == "waiting_pool"
        assert spawned == []

        # (d) Reverse fractions (Neon .40, Hydrogen .90) -> resume, MCP claim, dispatch agrees!
        _write_signal(sig_path, 0.40, 0.90)
        resumed = app.state.apply_pool_signal()["resumed"]
        assert set(resumed) == {"http-drop", "mcp-drop", "dispatch-drop"}
        mcp_claimed = _call_mcp_tool(mcp, "get_next_task", agent="gemini", role="implementer")
        assert mcp_claimed is not None and mcp_claimed["task_id"] in resumed
        mcp_task = queue.get_task(mcp_claimed["task_id"])
        gate_models.clear()
        asyncio.run(app.state.dispatch_task(mcp_task, "implementer", dispatch_agent="gemini"))

    assert len(spawned) == 1
    assert _model_from_argv(spawned[0]) == HYDROGEN
    assert gate_models == [HYDROGEN]


# --- 7. Controls: account UNKNOWN holds; Athena exemption keeps cooldown -----

@pytest.mark.parametrize("account_state", ["UNKNOWN", "EXHAUSTED"])
def test_account_unknown_or_exhausted_still_holds_escalated_target(
    tmp_path, monkeypatch, account_state,
):
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    _write_signal(sig_path, 0.90, 0.90, account_state=account_state)

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    app, db = _make_app(tmp_path, monkeypatch, "alpha_engine")
    ctx = {
        "agent_override": "gemini",
        "failure_rca": _rca(HYDROGEN),
        "model_escalation": {"gemini": HYDROGEN},
    }
    with TestClient(app) as client:
        queue = TaskQueue(db)
        resp = _post_task(client, "alpha_engine", f"acct-{account_state.lower()}", ctx)
        assert resp.status_code == 201, resp.text
        assert queue.get_task_status(f"acct-{account_state.lower()}") == "waiting_pool"
        assert app.state.apply_pool_signal()["resumed"] == []
    assert spawned == []


def test_athena_exemption_preserves_provider_cooldown_with_escalation(tmp_path, monkeypatch):
    """Athena share exemption still honors provider cooldown and dispatches escalated model after."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    _write_signal(sig_path, 0.10, 0.10)

    cooldown = tmp_path / "cooldown.json"
    cooldown.write_text(json.dumps({
        "gemini": datetime.now(timezone.utc).timestamp() + 600,
    }))
    monkeypatch.setenv("AGENT_CREW_CEA_COOLDOWN_FILE", str(cooldown))

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    app, db = _make_app(tmp_path, monkeypatch, "athena")
    ctx = {
        "agent_override": "gemini",
        "failure_rca": _rca(HYDROGEN),
        "model_escalation": {"gemini": HYDROGEN},
    }
    with TestClient(app) as client:
        queue = TaskQueue(db)
        resp = _post_task(client, "athena", "athena-hydro", ctx)
        assert resp.status_code == 201, resp.text
        # Athena is exempt from the Gemini share hold.
        assert queue.get_task_status("athena-hydro") == "pending"
        claimed = queue.dequeue(agent="gemini", role="implementer")
        assert claimed is not None
        # Cooldown MUST still stop dispatch.
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))
        assert queue.get_task_status("athena-hydro") == "pending"
        assert spawned == []

        # Once cooldown clears, Athena dispatches the escalated model despite .10 share.
        cooldown.unlink()
        reclaimed = queue.dequeue(agent="gemini", role="implementer")
        assert reclaimed is not None
        asyncio.run(app.state.dispatch_task(reclaimed, "implementer", dispatch_agent="gemini"))

    assert len(spawned) == 1
    assert _model_from_argv(spawned[0]) == HYDROGEN


def test_agy_override_pending_sweep_tracks_escalated_window(tmp_path, monkeypatch):
    """Pending task with agent_override='agy' maps to GEMINI_POOL during sweep."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    _write_signal(sig_path, 0.90, 0.90)

    app, db = _make_app(tmp_path, monkeypatch, "alpha_engine")
    with TestClient(app):
        queue = TaskQueue(db)
        queue.enqueue(TaskRequest(
            task_id="agy-hydro",
            task_type="implement",
            description="agy-hydro",
            branch="agent/1254",
            project="alpha_engine",
            context={
                "risk_tier": 1,
                "agent_override": "agy",
                "failure_rca": _rca(HYDROGEN),
                "model_escalation": {"gemini": HYDROGEN},
            },
        ))
        assert queue.get_task_status("agy-hydro") == "pending"

        _write_signal(sig_path, 0.90, 0.40)
        assert app.state.apply_pool_signal()["parked"] == ["agy-hydro"]
        assert queue.get_task_status("agy-hydro") == "waiting_pool"
        assert app.state.apply_pool_signal()["resumed"] == []

        _write_signal(sig_path, 0.40, 0.90)
        assert app.state.apply_pool_signal()["resumed"] == ["agy-hydro"]
        assert queue.get_task_status("agy-hydro") == "pending"


def test_live_dispatcher_loop_blocks_below_reserve_and_spawns_open_target(tmp_path, monkeypatch):
    """Real dispatcher loop (_apply_pool_signal + dequeue + _pool_gate_dispatch + _dispatch_task)."""
    import time as _time

    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    _write_signal(sig_path, 0.90, 0.40)

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    _app, db = _make_app(tmp_path, monkeypatch, "alpha_engine")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_POLL_INTERVAL", "0.05")
    base = tmp_path / "alpha_engine"
    wt = tmp_path / "wt"
    app = server.create_app(
        db_path=db,
        state_path=str(base / "state.json"),
        pane_map={},
        worktree_map={"implementer": str(wt), "reviewer": str(wt), "tester": str(wt)},
        project="alpha_engine",
        watchdog_disabled=True,
        anomaly_disabled=True,
        coordinator_notify_fn=lambda _: True,
    )
    ctx = {
        "agent_override": "gemini",
        "failure_rca": _rca(HYDROGEN),
        "model_escalation": {"gemini": HYDROGEN},
    }
    with TestClient(app) as client:
        queue = TaskQueue(db)
        assert _post_task(client, "alpha_engine", "loop-hydro", ctx).status_code == 201
        assert queue.get_task_status("loop-hydro") == "waiting_pool"
        _time.sleep(0.25)
        assert spawned == []
        assert queue.get_task_status("loop-hydro") == "waiting_pool"

        # Flip to Neon .40, Hydrogen .90 -> dispatcher loop resumes and spawns Hydrogen.
        _write_signal(sig_path, 0.40, 0.90)
        deadline = _time.monotonic() + 5.0
        while not spawned and _time.monotonic() < deadline:
            _time.sleep(0.05)

    assert len(spawned) == 1
    assert _model_from_argv(spawned[0]) == HYDROGEN
