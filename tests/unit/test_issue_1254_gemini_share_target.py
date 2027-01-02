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
import os
import sqlite3
import tempfile
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from agent_crew import pool_signal, server
from agent_crew.cea.engine import EngineConfig
from agent_crew.cea.input_providers.budget import QuotaBudgetProvider
from agent_crew.mcp_server import build_mcp_server
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from tests.unit.sev0_cea_acceptance_helpers import (
    AuthorityState,
    LiveState,
    providers as cea_fixture_providers,
    receipt_for_task,
)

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
    else:
        # #1288: a single gemini-family bucket is agy's shared quota; a missing
        # target window stays fail-closed when 2+ gemini buckets exist.
        buckets.append({
            **hydro_bucket,
            "model_ids": ["gemini-4-argon-high"],
            "display_name": "Gemini 4 Argon (High)",
            "display_names": ["Gemini 4 Argon (High)"],
        })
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


def _write_json_atomic(path, payload: dict) -> None:
    """Atomically replace a JSON file via same-directory temp file + os.replace."""
    parent = os.path.dirname(str(path)) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=parent, prefix=".atomic.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _write_signal(path, *args, **kwargs) -> None:
    _write_json_atomic(path, _two_bucket_signal(*args, **kwargs))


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
    (base / "limits.json").write_text(json.dumps({"gemini_reserve_fraction": 0.6}))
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


def _spy_gemini_reads(monkeypatch, trace: list | None = None):
    """Record every gemini_model evaluated by pool_signal.read_pool_signal."""
    recorded: list[object] = []
    real_read = pool_signal.read_pool_signal

    def spy(*args, **kwargs):
        if kwargs.get("pool") == pool_signal.GEMINI_POOL:
            model = kwargs.get("gemini_model", pool_signal.GEMINI_MODEL_UNSET)
            recorded.append(model)
            if trace is not None:
                trace.append(("read", model))
        return real_read(*args, **kwargs)

    monkeypatch.setattr(pool_signal, "read_pool_signal", spy)
    return recorded


def _install_prep_barrier(monkeypatch, trace: list, on_barrier=None):
    """Install a barrier in real awaited preparation (_ensure_role_protocol)."""
    def _barrier(*_a, **_k):
        trace.append(("barrier", "protocol"))
        if on_barrier is not None:
            on_barrier()
        return True

    monkeypatch.setattr(server, "_ensure_role_protocol", _barrier)


def _assert_reads_match_argv_with_post_barrier_read(
    gate_models: list[object], trace: list, expected_model: str
) -> None:
    assert gate_models, "expected at least one Gemini share read"
    assert all(m == expected_model for m in gate_models), (
        f"every task-specific read must match argv {expected_model!r}: {gate_models!r}"
    )
    barrier_indices = [i for i, ev in enumerate(trace) if ev[0] == "barrier"]
    read_indices = [i for i, ev in enumerate(trace) if ev[0] == "read"]
    assert barrier_indices, f"preparation barrier never ran: {trace!r}"
    assert read_indices and read_indices[-1] > barrier_indices[-1], (
        f"final Gemini share read must occur after preparation barrier: {trace!r}"
    )


def _inject_enforcing_cea(
    monkeypatch,
    live: LiveState,
    *,
    default_max_attempts: int = 3,
    role_agents: dict | None = None,
) -> None:
    """Force every in-process TaskQueue onto enforcing mode='test' with fixture providers."""
    import types
    from agent_crew.cea import wiring as cea_wiring

    orig_init = TaskQueue.__init__
    effective_roles = dict(ROLES if role_agents is None else role_agents)

    def _init(self, db_path, *a, **kw):
        kw["cea_config"] = EngineConfig(
            mode="test",
            default_max_attempts=default_max_attempts,
            role_agents=effective_roles,
        )
        kw["cea_providers"] = cea_fixture_providers(live)
        orig_init(self, db_path, *a, **kw)

    monkeypatch.setattr(TaskQueue, "__init__", _init)
    monkeypatch.setattr(
        cea_wiring,
        "install_from_env",
        lambda *a, **k: types.SimpleNamespace(
            providers=cea_fixture_providers(live),
            authority=None,
            mode="test",
            statuses=(),
        ),
    )


def _is_pending_delivery_patch(updates: object) -> bool:
    return (
        isinstance(updates, dict)
        and isinstance(updates.get("memory_delivery"), dict)
        and updates["memory_delivery"].get("state") == "pending"
    )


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
    (tmp_path / "limits.json").write_text(json.dumps({"gemini_reserve_fraction": 0.6}))
    resolved = pool_signal.resolve_gemini_task_model(ctx, agent="gemini")
    assert resolved == HYDROGEN
    direct = pool_signal.read_pool_signal(
        state_dir=str(tmp_path), pool=pool_signal.GEMINI_POOL, gemini_model=resolved)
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
        parked_events = [
            e
            for e in queue.get_exec_state("impl-hydro-low")["events"]
            if e["event"] == "pool_hold_parked"
        ]
        assert parked_events
        event = parked_events[-1]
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
    trace: list = []
    gate_models = _spy_gemini_reads(monkeypatch, trace)
    app, db = _make_app(tmp_path, monkeypatch, "alpha_engine")
    _install_prep_barrier(monkeypatch, trace)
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
        trace.clear()
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))
    assert len(spawned) == 1
    dispatched_model = _model_from_argv(spawned[0])
    assert dispatched_model == HYDROGEN
    _assert_reads_match_argv_with_post_barrier_read(gate_models, trace, dispatched_model)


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
    trace: list = []
    gate_models = _spy_gemini_reads(monkeypatch, trace)
    app, db = _make_app(tmp_path, monkeypatch, "alpha_engine")
    _install_prep_barrier(monkeypatch, trace)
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
        trace.clear()
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))
    assert len(spawned) == 1
    assert _model_from_argv(spawned[0]) == expected_model
    _assert_reads_match_argv_with_post_barrier_read(gate_models, trace, expected_model)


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
    trace: list = []
    gate_models = _spy_gemini_reads(monkeypatch, trace)
    app, db = _make_app(tmp_path, monkeypatch, "alpha_engine")
    _install_prep_barrier(monkeypatch, trace)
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
        trace.clear()
        asyncio.run(app.state.dispatch_task(reclaimed, "implementer", dispatch_agent=retry_agent))

    assert len(spawned) == 1
    assert _model_from_argv(spawned[0]) == HYDROGEN
    _assert_reads_match_argv_with_post_barrier_read(gate_models, trace, HYDROGEN)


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
    trace: list = []
    gate_models = _spy_gemini_reads(monkeypatch, trace)
    app, db = _make_app(tmp_path, monkeypatch, "alpha_engine")
    _install_prep_barrier(monkeypatch, trace)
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
        trace.clear()
        asyncio.run(app.state.dispatch_task(mcp_task, "implementer", dispatch_agent="gemini"))

    assert len(spawned) == 1
    assert _model_from_argv(spawned[0]) == HYDROGEN
    _assert_reads_match_argv_with_post_barrier_read(gate_models, trace, HYDROGEN)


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


# --- 8. Finding 2: canonical Gemini cooldown on every Gemini-family route ----

def test_budget_provider_canonical_gemini_cooldown_retains_stricter_agent_hold(tmp_path):
    """Canonical gemini cooldown blocks all Gemini aliases; stricter agent hold wins; others unchanged."""
    path = tmp_path / "cooldown.json"
    reader = QuotaBudgetProvider(cooldown_file=str(path), clock=lambda: 100.0, env={})

    # Canonical gemini cooldown blocks gemini and every agy/gemini alias, not codex/claude.
    _write_json_atomic(path, {"gemini": 200.0})
    assert reader.active_cooldown_until("gemini") == 200.0
    assert reader.active_cooldown_until("agy") == 200.0
    assert reader.active_cooldown_until("agy-high") == 200.0
    assert reader.active_cooldown_until("gemini-pro") == 200.0
    assert reader.active_cooldown_until("codex") is None
    assert reader.active_cooldown_until("claude") is None
    assert reader.active_cooldown_until("claude_cloud") is None

    # Agent-specific hold retained when stricter than canonical (or canonical expired/absent).
    _write_json_atomic(path, {"gemini": 200.0, "agy": 350.0})
    assert reader.active_cooldown_until("agy") == 350.0
    assert reader.active_cooldown_until("gemini") == 200.0

    _write_json_atomic(path, {"gemini": 350.0, "agy": 200.0})
    assert reader.active_cooldown_until("agy") == 350.0

    _write_json_atomic(path, {"gemini": 50.0, "agy": 300.0})
    assert reader.active_cooldown_until("agy") == 300.0
    assert reader.active_cooldown_until("gemini") is None

    _write_json_atomic(path, {"agy": 250.0})
    assert reader.active_cooldown_until("agy") == 250.0
    assert reader.active_cooldown_until("gemini") is None

    # Other providers keep exact literal-key semantics (claude does not block claude_cloud).
    _write_json_atomic(path, {"claude": 500.0})
    assert reader.active_cooldown_until("claude") == 500.0
    assert reader.active_cooldown_until("claude_cloud") is None


@pytest.mark.parametrize("project", ["athena", "alpha_engine"])
@pytest.mark.parametrize("retry_agent", ["gemini", "agy"])
def test_gemini_only_cooldown_blocks_gemini_and_agy_retries_on_athena_and_crew(
    tmp_path, monkeypatch, project, retry_agent,
):
    """Finding 2: a gemini-only cooldown stops both gemini and agy retries on Athena and non-exempt crews."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    # On Athena share is low (.10, exempt); on alpha_engine Hydrogen is open (.90).
    _write_signal(sig_path, 0.10, 0.10) if project == "athena" else _write_signal(sig_path, 0.40, 0.90)

    cooldown = tmp_path / "cooldown.json"
    _write_json_atomic(cooldown, {"gemini": datetime.now(timezone.utc).timestamp() + 600})
    monkeypatch.setenv("AGENT_CREW_CEA_COOLDOWN_FILE", str(cooldown))

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    app, db = _make_app(tmp_path, monkeypatch, project)
    # Explicit retry path: queued without gemini agent_override (default implementer codex),
    # carrying an authorized Hydrogen escalation.
    ctx = {
        "failure_rca": _rca(HYDROGEN),
        "model_escalation": {"gemini": HYDROGEN},
    }
    task_id = f"cd-{project}-{retry_agent}"
    with TestClient(app) as client:
        queue = TaskQueue(db)
        assert _post_task(client, project, task_id, ctx).status_code == 201
        claimed = queue.dequeue(agent="codex", role="implementer")
        assert claimed is not None and claimed.task_id == task_id

        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent=retry_agent))
        assert spawned == []
        assert queue.get_task_status(task_id) == "pending"
        assert queue.get_result(task_id) is None

        # Clear canonical cooldown, verify stricter agy-specific hold still blocks agy.
        if retry_agent == "agy":
            _write_json_atomic(
                cooldown,
                {
                    "gemini": datetime.now(timezone.utc).timestamp() - 10,
                    "agy": datetime.now(timezone.utc).timestamp() + 600,
                },
            )
            claimed_agy = queue.dequeue(agent="codex", role="implementer")
            assert claimed_agy is not None
            asyncio.run(app.state.dispatch_task(claimed_agy, "implementer", dispatch_agent="agy"))
            assert spawned == []
            assert queue.get_task_status(task_id) == "pending"

        # Clear cooldown completely -> recovery yields exactly one Hydrogen launch.
        cooldown.unlink()
        reclaimed = queue.dequeue(agent="codex", role="implementer")
        assert reclaimed is not None
        asyncio.run(app.state.dispatch_task(reclaimed, "implementer", dispatch_agent=retry_agent))

    assert len(spawned) == 1
    assert _model_from_argv(spawned[0]) == HYDROGEN
    attr = TaskQueue(db).get_attribution(task_id)
    assert attr is not None and attr["model"] == HYDROGEN


# --- 9. Finding 1: launch-boundary recheck after real awaited preparation ----

@pytest.mark.parametrize("degradation", [
    "hydrogen_drops_to_40",
    "account_unknown",
    "observation_expired",
    "ambiguous_duplicate_bucket",
])
@pytest.mark.parametrize("barrier_stage", ["protocol", "delivery"])
def test_launch_boundary_recheck_blocks_mid_prep_signal_degradation_and_recovers(
    tmp_path, monkeypatch, degradation, barrier_stage,
):
    """Finding 1: signal changes after early gate during real awaited prep must not spawn."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    _write_signal(sig_path, 0.90, 0.90)

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    trace: list = []
    gate_models = _spy_gemini_reads(monkeypatch, trace)
    app, db = _make_app(tmp_path, monkeypatch, "alpha_engine")

    degraded_once = {"done": False}

    def _degrade_signal_atomically():
        if degraded_once["done"]:
            return
        degraded_once["done"] = True
        if degradation == "hydrogen_drops_to_40":
            _write_signal(sig_path, 0.90, 0.40)
        elif degradation == "account_unknown":
            _write_signal(sig_path, 0.90, 0.90, account_state="UNKNOWN")
        elif degradation == "observation_expired":
            _write_signal(sig_path, 0.90, 0.90, age=1900)
        elif degradation == "ambiguous_duplicate_bucket":
            _write_signal(sig_path, 0.90, 0.90, duplicate_hydrogen=True)

    if barrier_stage == "protocol":
        _install_prep_barrier(monkeypatch, trace, on_barrier=_degrade_signal_atomically)
    else:
        _install_prep_barrier(monkeypatch, trace)
        orig_patch = TaskQueue.patch_context

        def _delivery_barrier(self, task_id, updates):
            res = orig_patch(self, task_id, updates)
            if _is_pending_delivery_patch(updates):
                trace.append(("barrier", "delivery"))
                _degrade_signal_atomically()
            return res

        monkeypatch.setattr(TaskQueue, "patch_context", _delivery_barrier)

    ctx = {
        "agent_override": "gemini",
        "failure_rca": _rca(HYDROGEN),
        "model_escalation": {"gemini": HYDROGEN},
    }
    task_id = f"late-sig-{degradation}-{barrier_stage}"
    with TestClient(app) as client:
        queue = TaskQueue(db)
        assert _post_task(client, "alpha_engine", task_id, ctx).status_code == 201
        claimed = queue.dequeue(agent="gemini", role="implementer")
        assert claimed is not None and claimed.task_id == task_id

        gate_models.clear()
        trace.clear()
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))

        # Zero fake launches, typed park, lease ended, unspawned attempt accounted for.
        assert spawned == []
        assert task_id not in app.state.active_dispatch_processes
        assert queue.get_task_status(task_id) == "waiting_pool"
        assert queue.get_result(task_id) is None
        exec_state = queue.get_exec_state(task_id)
        assert exec_state["lease_owner"] is None
        assert exec_state["lease_expires_at"] is None
        assert exec_state["result_posted_at"] is None
        assert not str(exec_state["dispatch_target"] or "").startswith("pid:")
        requeued_events = [e for e in exec_state["events"] if e["event"] == "requeued"]
        assert requeued_events
        assert requeued_events[-1].get("launch_state") == "not_launched"
        assert requeued_events[-1].get("provider_launched") is False
        parked_events = [e for e in exec_state["events"] if e["event"] == "pool_hold_parked"]
        assert parked_events and parked_events[-1]["code"] == pool_signal.GEMINI_HOLD
        md = (queue.get_task_context(task_id) or {}).get("memory_delivery") or {}
        assert md.get("state") != "delivered"
        attr_mid = queue.get_attribution(task_id)
        assert attr_mid is not None and attr_mid["status"] == "waiting_pool"
        assert attr_mid["outcome"] == ""
        _assert_reads_match_argv_with_post_barrier_read(gate_models, trace, HYDROGEN)

        # Sweep under degraded signal keeps row parked.
        assert app.state.apply_pool_signal()["resumed"] == []
        assert queue.get_task_status(task_id) == "waiting_pool"

        # Valid recovery (Neon .40, Hydrogen .90) -> exactly one Hydrogen launch.
        _write_signal(sig_path, 0.40, 0.90)
        assert app.state.apply_pool_signal()["resumed"] == [task_id]
        reclaimed = queue.dequeue(agent="gemini", role="implementer")
        assert reclaimed is not None and reclaimed.task_id == task_id
        gate_models.clear()
        trace.clear()
        asyncio.run(app.state.dispatch_task(reclaimed, "implementer", dispatch_agent="gemini"))

    assert len(spawned) == 1
    assert _model_from_argv(spawned[0]) == HYDROGEN
    _assert_reads_match_argv_with_post_barrier_read(gate_models, trace, HYDROGEN)
    attr_final = TaskQueue(db).get_attribution(task_id)
    assert attr_final is not None and attr_final["model"] == HYDROGEN


@pytest.mark.parametrize("project", ["athena", "alpha_engine"])
@pytest.mark.parametrize("retry_agent", ["gemini", "agy"])
def test_launch_boundary_recheck_blocks_late_provider_cooldown_and_recovers(
    tmp_path, monkeypatch, project, retry_agent,
):
    """Finding 1 + 2: provider cooldown starting during awaited delivery stops spawn even on Athena."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    _write_signal(sig_path, 0.10, 0.10) if project == "athena" else _write_signal(sig_path, 0.40, 0.90)

    cooldown = tmp_path / "cooldown.json"
    monkeypatch.setenv("AGENT_CREW_CEA_COOLDOWN_FILE", str(cooldown))

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    app, db = _make_app(tmp_path, monkeypatch, project)

    # Inject cooldown atomically at the final awaited delivery step (after record_dispatch).
    injected = {"done": False}
    orig_patch = TaskQueue.patch_context

    def _delivery_cooldown_barrier(self, task_id, updates):
        res = orig_patch(self, task_id, updates)
        if not injected["done"] and _is_pending_delivery_patch(updates):
            injected["done"] = True
            _write_json_atomic(
                cooldown, {"gemini": datetime.now(timezone.utc).timestamp() + 600}
            )
        return res

    monkeypatch.setattr(TaskQueue, "patch_context", _delivery_cooldown_barrier)

    ctx = {
        "failure_rca": _rca(HYDROGEN),
        "model_escalation": {"gemini": HYDROGEN},
    }
    task_id = f"late-cd-{project}-{retry_agent}"
    with TestClient(app) as client:
        queue = TaskQueue(db)
        assert _post_task(client, project, task_id, ctx).status_code == 201
        claimed = queue.dequeue(agent="codex", role="implementer")
        assert claimed is not None

        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent=retry_agent))

        assert injected["done"] is True
        assert spawned == []
        assert task_id not in app.state.active_dispatch_processes
        assert queue.get_task_status(task_id) == "pending"
        assert queue.get_result(task_id) is None
        exec_state = queue.get_exec_state(task_id)
        assert exec_state["lease_owner"] is None
        assert exec_state["lease_expires_at"] is None
        assert exec_state["result_posted_at"] is None
        assert not str(exec_state["dispatch_target"] or "").startswith("pid:")
        requeued_events = [e for e in exec_state["events"] if e["event"] == "requeued"]
        assert requeued_events
        assert requeued_events[-1].get("reason") == "provider_cooldown"
        assert requeued_events[-1].get("launch_state") == "not_launched"
        assert requeued_events[-1].get("provider_launched") is False
        attr_mid = queue.get_attribution(task_id)
        assert attr_mid is not None and attr_mid["status"] == "pending"
        assert attr_mid["outcome"] == ""

        # Clear cooldown -> recovery yields exactly one Hydrogen launch.
        cooldown.unlink()
        reclaimed = queue.dequeue(agent="codex", role="implementer")
        assert reclaimed is not None
        asyncio.run(app.state.dispatch_task(reclaimed, "implementer", dispatch_agent=retry_agent))

    assert len(spawned) == 1
    assert _model_from_argv(spawned[0]) == HYDROGEN
    attr_final = TaskQueue(db).get_attribution(task_id)
    assert attr_final is not None and attr_final["model"] == HYDROGEN


# --- 10. Recovery, STOP, and §8 refusal under CEA enforcement ----------------

def test_launch_boundary_park_stop_and_recovery_under_cea_enforcement(tmp_path, monkeypatch):
    """Under CEA enforcement (max_attempts=3): mid-prep drop parks HELD(attempt=2), honors STOP, recovers."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    _write_signal(sig_path, 0.90, 0.90)

    live = LiveState(AuthorityState("active"))
    _inject_enforcing_cea(
        monkeypatch, live, default_max_attempts=3,
        role_agents={**ROLES, "implementer": "gemini"},
    )

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    trace: list = []
    gate_models = _spy_gemini_reads(monkeypatch, trace)
    app, db = _make_app(tmp_path, monkeypatch, "alpha_engine")

    dropped = {"done": False}
    orig_patch = TaskQueue.patch_context

    def _delivery_barrier(self, task_id, updates):
        res = orig_patch(self, task_id, updates)
        if _is_pending_delivery_patch(updates):
            trace.append(("barrier", "delivery"))
            if not dropped["done"]:
                dropped["done"] = True
                _write_signal(sig_path, 0.90, 0.40)
        return res

    monkeypatch.setattr(TaskQueue, "patch_context", _delivery_barrier)

    stop_active = {"on": False}
    orig_stop = TaskQueue._stop_active_in_txn
    monkeypatch.setattr(
        TaskQueue,
        "_stop_active_in_txn",
        lambda self, conn, point=None: True if stop_active["on"] else orig_stop(self, conn, point=point),
    )

    ctx = {
        "agent_override": "gemini",
        "authority_decision_ids": ["T0-1234"],
        "failure_rca": _rca(HYDROGEN),
        "model_escalation": {"gemini": HYDROGEN},
    }
    task_id = "cea-enforce-recover"
    with TestClient(app) as client:
        queue = TaskQueue(db)
        resp = _post_task(client, "alpha_engine", task_id, ctx)
        assert resp.status_code == 201, resp.text
        before_receipt = receipt_for_task(queue, task_id)
        assert before_receipt is not None
        assert (before_receipt["state"], before_receipt["attempt"]) == ("QUEUED", 1)

        claimed = queue.dequeue(agent="gemini", role="implementer")
        assert claimed is not None and claimed.task_id == task_id
        assert receipt_for_task(queue, task_id)["state"] == "CLAIMED"

        gate_models.clear()
        trace.clear()
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))

        assert dropped["done"] is True
        assert spawned == []
        assert task_id not in app.state.active_dispatch_processes
        assert queue.get_task_status(task_id) == "waiting_pool"
        assert queue.get_result(task_id) is None
        exec_state = queue.get_exec_state(task_id)
        assert exec_state["lease_owner"] is None
        assert exec_state["lease_expires_at"] is None
        assert not str(exec_state["dispatch_target"] or "").startswith("pid:")
        held_receipt = receipt_for_task(queue, task_id)
        assert held_receipt["receipt_id"] == before_receipt["receipt_id"]
        assert (held_receipt["state"], held_receipt["attempt"]) == ("HELD", 2)
        _assert_reads_match_argv_with_post_barrier_read(gate_models, trace, HYDROGEN)

        # STOP keeps the parked row parked even after signal recovers.
        _write_signal(sig_path, 0.40, 0.90)
        stop_active["on"] = True
        assert app.state.apply_pool_signal()["resumed"] == []
        assert queue.get_task_status(task_id) == "waiting_pool"

        # Clear STOP -> resume, reclaim on attempt 2, mint attempt-2 nonce, spawn Hydrogen once.
        stop_active["on"] = False
        assert app.state.apply_pool_signal()["resumed"] == [task_id]
        assert queue.get_task_status(task_id) == "pending"
        reclaimed = queue.dequeue(agent="gemini", role="implementer")
        assert reclaimed is not None and reclaimed.task_id == task_id
        reclaimed_receipt = receipt_for_task(queue, task_id)
        assert reclaimed_receipt["receipt_id"] == before_receipt["receipt_id"]
        assert (reclaimed_receipt["state"], reclaimed_receipt["attempt"]) == ("CLAIMED", 2)

        gate_models.clear()
        trace.clear()
        asyncio.run(app.state.dispatch_task(reclaimed, "implementer", dispatch_agent="gemini"))

    assert len(spawned) == 1
    assert _model_from_argv(spawned[0]) == HYDROGEN
    _assert_reads_match_argv_with_post_barrier_read(gate_models, trace, HYDROGEN)
    attr = TaskQueue(db).get_attribution(task_id)
    assert attr is not None and attr["model"] == HYDROGEN


def test_launch_boundary_park_honors_section_8_refusal_when_attempt_budget_spent(
    tmp_path, monkeypatch,
):
    """Under CEA enforcement (max_attempts=1): §8 RE_ADMIT supersedes receipt, does not park or spawn."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    _write_signal(sig_path, 0.90, 0.90)

    live = LiveState(AuthorityState("active"))
    _inject_enforcing_cea(
        monkeypatch, live, default_max_attempts=1,
        role_agents={**ROLES, "implementer": "gemini"},
    )

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    app, db = _make_app(tmp_path, monkeypatch, "alpha_engine")

    dropped = {"done": False}
    orig_patch = TaskQueue.patch_context

    def _delivery_barrier(self, task_id, updates):
        res = orig_patch(self, task_id, updates)
        if not dropped["done"] and _is_pending_delivery_patch(updates):
            dropped["done"] = True
            _write_signal(sig_path, 0.90, 0.40)
        return res

    monkeypatch.setattr(TaskQueue, "patch_context", _delivery_barrier)

    ctx = {
        "agent_override": "gemini",
        "authority_decision_ids": ["T0-1234"],
        "failure_rca": _rca(HYDROGEN),
        "model_escalation": {"gemini": HYDROGEN},
    }
    task_id = "cea-enforce-spent"
    with TestClient(app) as client:
        queue = TaskQueue(db)
        resp = _post_task(client, "alpha_engine", task_id, ctx)
        assert resp.status_code == 201, resp.text
        claimed = queue.dequeue(agent="gemini", role="implementer")
        assert claimed is not None and claimed.task_id == task_id

        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))

        assert dropped["done"] is True
        assert spawned == []
        assert task_id not in app.state.active_dispatch_processes
        # §8 refused park on spent attempt budget: receipt SUPERSEDED, row stays in_progress.
        assert queue.get_task_status(task_id) == "in_progress"
        assert queue.get_result(task_id) is None
        after_receipt = receipt_for_task(queue, task_id)
        assert after_receipt is not None and after_receipt["state"] == "SUPERSEDED"
        exec_state = queue.get_exec_state(task_id)
        assert not str(exec_state["dispatch_target"] or "").startswith("pid:")
        assert exec_state["result_posted_at"] is None
        unspawned_events = [
            e for e in exec_state["events"] if e["event"] == "dispatch_unspawned"
        ]
        assert unspawned_events
        assert unspawned_events[-1]["launch_state"] == "not_launched"
        assert unspawned_events[-1]["provider_launched"] is False


def test_launch_boundary_late_cooldown_under_cea_enforcement_recovers_on_athena_agy(
    tmp_path, monkeypatch,
):
    """Under CEA enforcement (max_attempts=3): late gemini cooldown stops agy on Athena and recovers."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    _write_signal(sig_path, 0.10, 0.10)

    cooldown = tmp_path / "cooldown.json"
    monkeypatch.setenv("AGENT_CREW_CEA_COOLDOWN_FILE", str(cooldown))

    live = LiveState(AuthorityState("active"))
    _inject_enforcing_cea(monkeypatch, live, default_max_attempts=3)

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    app, db = _make_app(tmp_path, monkeypatch, "athena")

    injected = {"done": False}
    orig_patch = TaskQueue.patch_context

    def _delivery_barrier(self, task_id, updates):
        res = orig_patch(self, task_id, updates)
        if not injected["done"] and _is_pending_delivery_patch(updates):
            injected["done"] = True
            _write_json_atomic(
                cooldown, {"gemini": datetime.now(timezone.utc).timestamp() + 600}
            )
        return res

    monkeypatch.setattr(TaskQueue, "patch_context", _delivery_barrier)

    ctx = {
        "authority_decision_ids": ["T0-1234"],
        "failure_rca": _rca(HYDROGEN),
        "model_escalation": {"gemini": HYDROGEN},
    }
    task_id = "cea-enforce-athena-agy-cd"
    with TestClient(app) as client:
        queue = TaskQueue(db)
        resp = _post_task(client, "athena", task_id, ctx)
        assert resp.status_code == 201, resp.text
        before_receipt = receipt_for_task(queue, task_id)
        assert before_receipt is not None

        claimed = queue.dequeue(agent="codex", role="implementer")
        assert claimed is not None and claimed.task_id == task_id

        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="agy"))

        assert injected["done"] is True
        assert spawned == []
        assert task_id not in app.state.active_dispatch_processes
        assert queue.get_task_status(task_id) == "pending"
        assert queue.get_result(task_id) is None
        exec_state = queue.get_exec_state(task_id)
        assert exec_state["lease_owner"] is None
        assert exec_state["lease_expires_at"] is None
        assert not str(exec_state["dispatch_target"] or "").startswith("pid:")
        held_receipt = receipt_for_task(queue, task_id)
        assert held_receipt["receipt_id"] == before_receipt["receipt_id"]
        assert (held_receipt["state"], held_receipt["attempt"]) == ("HELD", 2)

        # Clear cooldown -> recover on attempt 2 -> exactly one Hydrogen launch.
        cooldown.unlink()
        reclaimed = queue.dequeue(agent="codex", role="implementer")
        assert reclaimed is not None and reclaimed.task_id == task_id
        asyncio.run(app.state.dispatch_task(reclaimed, "implementer", dispatch_agent="agy"))

    assert len(spawned) == 1
    assert _model_from_argv(spawned[0]) == HYDROGEN
    attr = TaskQueue(db).get_attribution(task_id)
    assert attr is not None and attr["model"] == HYDROGEN


def test_carried_gemini_mcp_lease_survives_restart_under_pool_hold(
    tmp_path, monkeypatch,
):
    """#1254 × #1274: MCP Gemini implement pull needs explicit binding, and a
    carried Gemini MCP lease survives restart/_requeue_orphans/_apply_pool_signal
    even when the Gemini share signal drops below the 60% reserve.
    """
    sig_path = tmp_path / "pace_signal.json"
    _write_signal(sig_path, 0.85, 0.85)
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)

    _, db = _make_app(tmp_path, monkeypatch, "demo")
    queue = TaskQueue(db)
    queue.enqueue(TaskRequest(
        task_id="unbound-impl", task_type="implement", description="unbound",
        branch="agent/unbound", project="demo", context={"risk_tier": 1},
    ))
    queue.enqueue(TaskRequest(
        task_id="bound-mcp-impl", task_type="implement", description="bound mcp",
        branch="agent/bound-mcp", project="demo",
        context={"risk_tier": 1, "agent_override": "gemini"},
    ))
    queue.enqueue(TaskRequest(
        task_id="pending-gemini-impl", task_type="implement", description="pending gemini",
        branch="agent/pending-gemini", project="demo",
        context={"risk_tier": 1, "agent_override": "gemini"},
    ))
    queue.enqueue(TaskRequest(
        task_id="disp-orphan", task_type="implement", description="dispatcher orphan",
        branch="agent/disp-orphan", project="demo", context={"risk_tier": 1},
    ))

    # Stage 1 claims the bound Gemini task over MCP; Stage 2 never claims unbound implement work.
    claimed_mcp = queue.dequeue(agent="gemini", role="implementer", claimed_via="mcp")
    assert claimed_mcp is not None and claimed_mcp.task_id == "bound-mcp-impl"
    assert queue.get_task_claim_source("bound-mcp-impl") == "mcp"
    # Mark disp-orphan as a local dispatcher claim so restart _requeue_orphans() resets only it.
    with sqlite3.connect(db) as conn:
        conn.execute(
            "UPDATE tasks SET status = 'in_progress', claim_source = 'dispatcher' "
            "WHERE task_id = 'disp-orphan'"
        )

    # Drop Gemini share below the 60% reserve before simulated restart.
    _write_signal(sig_path, 0.40, 0.40)
    assert queue.dequeue(agent="gemini", role="implementer", claimed_via="mcp") is None
    assert queue.get_task_status("pending-gemini-impl") == "waiting_pool"
    assert queue.get_task_status("unbound-impl") == "pending"

    # Pause for swap and restart with dispatcher enabled: _requeue_orphans() + _apply_pool_signal() run.
    queue.set_stop_epoch(True, incident="swap-test", note="pause for restart")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "60")
    app_restarted = server.create_app(
        db_path=db,
        state_path=str(tmp_path / "demo" / "state.json"),
        pane_map={},
        worktree_map={},
        project="demo",
        watchdog_disabled=True,
        anomaly_disabled=True,
    )
    with TestClient(app_restarted):
        sweep = app_restarted.state.apply_pool_signal()
        assert sweep["resumed"] == []
        # Carried Gemini MCP lease stays untouched; dispatcher orphan is reset to pending.
        assert queue.get_task_status("bound-mcp-impl") == "in_progress"
        assert queue.get_task_claim_source("bound-mcp-impl") == "mcp"
        assert queue.get_task_status("disp-orphan") == "pending"
        assert queue.get_task_claim_source("disp-orphan") == ""
        assert queue.get_task_status("pending-gemini-impl") == "waiting_pool"
        assert queue.get_task_status("unbound-impl") == "pending"
