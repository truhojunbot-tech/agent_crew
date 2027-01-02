"""#1584: Keep using Gemini until it blocks; park on Gemini provider_limit until reset."""

from __future__ import annotations

import ast
import asyncio
import json
import os
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from agent_crew import limits, pool_signal, server
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from tests.dispatch_stdin import CapturedStdin
from tests.unit.test_issue_1033_pool_hold import _events

pytestmark = pytest.mark.gemini_policy

ROLES = {"implementer": "codex", "reviewer": "claude", "tester": "script"}
NEON = "Gemini 4 Neon (High)"
NEON_ID = "gemini-4-neon-high"
ARGON = "Gemini 4 Argon (High)"
ARGON_ID = "gemini-4-argon-high"


def _write_signal(path: Path, fraction: float, *, age: int = 0, generated_age: int = 0,
                  account_state: str = "AVAILABLE", claude: str = "open",
                  codex: str = "open", extra_bucket_fraction: float | None = None,
                  now_ts: float | None = None) -> None:
    now = (datetime.fromtimestamp(now_ts, timezone.utc) if now_ts is not None
           else datetime.now(timezone.utc))
    generated = (now - timedelta(seconds=generated_age)).isoformat()
    fetched = (now - timedelta(seconds=age)).isoformat()
    reset = (now + timedelta(hours=2)).isoformat()
    neon_bucket = {
        "family": "gemini",
        "state": "AVAILABLE",
        "remaining_fraction": fraction,
        "reset_at": reset,
        "fetched_at": fetched,
        "reason": "agy_api_quota",
        "model_ids": [NEON_ID],
        "display_name": NEON,
        "display_names": [NEON],
    }
    buckets = [neon_bucket]
    eff_fraction = fraction
    if extra_bucket_fraction is not None:
        buckets.append({
            **neon_bucket,
            "model_ids": [ARGON_ID],
            "display_name": ARGON,
            "display_names": [ARGON],
            "remaining_fraction": extra_bucket_fraction,
        })
        eff_fraction = extra_bucket_fraction
    if account_state == "AVAILABLE":
        effective = {
            "state": "AVAILABLE",
            "remaining_fraction": eff_fraction,
            "reset_at": reset,
            "reason": "agy_api_quota",
            "source": "gemini_monitor/quota_cache.json:agy_api_quota",
        }
    else:
        effective = {
            "state": account_state,
            "remaining_fraction": None,
            "reset_at": reset if account_state == "EXHAUSTED" else None,
            "reason": "agy_api_quota",
            "source": "quota/limit_state.json",
        }
    payload = {
        "generated_at": generated,
        "balance": {
            "action": "none",
            "reason": "",
            "numbers": {
                "admissions_effective": {"claude": claude, "codex": codex},
                "admissions_rule": "open",
                "admissions_rule_reason": "test",
            },
        },
        "pools": {
            "gemini": effective,
            "agy_buckets": {"state": "OK", "fetched_at": fetched, "buckets": buckets},
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_crew(tmp_path: Path, monkeypatch, project: str = "agent_crew", *,
               real_git: bool = False):
    base = tmp_path / project
    base.mkdir(parents=True, exist_ok=True)
    wt = tmp_path / f"wt-{project}"
    wt.mkdir(parents=True, exist_ok=True)
    if real_git:
        if not (wt / ".git").exists():
            subprocess.run(["git", "init", "-q", "-b", "main", str(wt)], check=True)
            subprocess.run(["git", "-C", str(wt), "config", "user.email", "test@example.com"], check=True)
            subprocess.run(["git", "-C", str(wt), "config", "user.name", "Test"], check=True)
            (wt / "base.txt").write_text("base\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(wt), "add", "base.txt"], check=True)
            subprocess.run(["git", "-C", str(wt), "commit", "-q", "-m", "init"], check=True)
    else:
        (wt / ".git").mkdir(exist_ok=True)
    state = base / "state.json"
    state.write_text(json.dumps({
        "project": project,
        "role_agents": ROLES,
        "worktrees": {a: str(wt) for a in ("claude", "codex", "gemini")},
    }), encoding="utf-8")
    db = str(base / "tasks.db")
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setattr(server, "_WORKTREE_SYNC_DISABLED", True)
    monkeypatch.setattr(server, "_ensure_role_protocol", lambda *a, **k: True)
    monkeypatch.setattr(server, "_resolve_pr_head_branch", lambda *a, **k: "agent/1584")
    monkeypatch.setattr(server, "_prepare_worktree_for_task", lambda *a, **k: None)
    if not real_git:
        monkeypatch.setattr(server, "_stash_dirty_worktree", lambda *a, **k: "")
    monkeypatch.setattr(server, "codex_session_for_cwd", lambda *a, **k: "")
    monkeypatch.setattr(server, "codex_context_exceeds_cap", lambda *a, **k: (False, {}))
    monkeypatch.setattr(server, "claude_context_exceeds_cap", lambda *a, **k: (False, {}))
    monkeypatch.setattr(server, "agy_conversation_size", lambda *a, **k: (0, None))
    app = _create_app(db, state, wt, project)
    return app, db, base, wt


def _create_app(db: str, state: Path, wt: Path, project: str):
    return server.create_app(
        db_path=db,
        state_path=str(state),
        pane_map={},
        worktree_map={"implementer": str(wt), "reviewer": str(wt), "tester": str(wt)},
        project=project,
        watchdog_disabled=True,
        anomaly_disabled=True,
        coordinator_notify_fn=lambda _: True,
    )


def _fake_provider(lines: list[str], *, returncode: int = 1,
                   on_spawn=None):
    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **kwargs):
        spawned.append(list(cmd))
        if on_spawn is not None:
            on_spawn(list(cmd))
        stdout = kwargs.get("stdout")
        if stdout is not None and lines:
            stdout.write(("\n".join(lines) + "\n").encode("utf-8"))
            stdout.flush()
        proc = MagicMock(returncode=returncode, pid=os.getpid())
        proc.stdin = CapturedStdin(kwargs.get("stdin"))
        proc.wait = AsyncMock(return_value=returncode)
        return proc

    return fake_exec, spawned


def _enqueue_gemini(queue: TaskQueue, task_id: str, *, project: str = "agent_crew",
                    task_type: str = "implement", agent: str = "gemini",
                    fix_round: bool = False, **extra_ctx):
    ctx = {
        "risk_tier": 1,
        "agent_override": agent,
        "implementer_agent": agent,
        "reviewer_agent": "codex",
        **extra_ctx,
    }
    if fix_round:
        ctx.setdefault("fix_round", 1)
        ctx.setdefault("prev_task_id", "review-1584")
    if task_type in ("review", "test"):
        ctx["pr_number"] = 1584
        ctx["reviewed_sha"] = "a" * 40
        ctx["implementer_agent"] = "codex"
    queue.enqueue(TaskRequest(
        task_id=task_id, task_type=task_type, description=task_id,
        branch="agent/1584", project=project,
        pr_number=1584 if task_type in ("review", "test") else None,
        context=ctx,
    ))


# --- Failure case 1: 59%, 20%, 1% remaining must NOT park with no limits file -

@pytest.mark.parametrize("fraction", [0.59, 0.20, 0.01])
@pytest.mark.parametrize("fix_round", [False, True])
def test_fc1_positive_fraction_below_old_reserve_dispatches_without_limits_file(
    tmp_path, monkeypatch, fraction, fix_round,
):
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    _write_signal(sig_path, fraction)
    app, db, base, _wt = _make_crew(tmp_path, monkeypatch)
    assert not (base / "limits.json").exists()

    fake_exec, spawned = _fake_provider([], returncode=0)
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)

    with TestClient(app):
        queue = TaskQueue(db)
        task_id = f"fc1-{'fix' if fix_round else 'impl'}-{int(fraction * 100)}"
        _enqueue_gemini(queue, task_id, fix_round=fix_round)
        assert queue.get_task_status(task_id) == "pending"
        assert app.state.apply_pool_signal()["parked"] == []
        claimed = queue.dequeue(agent="gemini", role="implementer")
        assert claimed is not None and claimed.task_id == task_id
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))
    assert len(spawned) == 1
    assert spawned[0][0] == "agy"
    assert _events(TaskQueue(db), task_id, "pool_hold_parked") == []


# --- Failure case 2: 0% remaining, EXHAUSTED, or stale must NOT dispatch ------

@pytest.mark.parametrize("case", [
    "zero_single_bucket",
    "zero_target_bucket_other_positive",
    "exhausted",
    "stale_generated",
    "stale_fetched",
])
def test_fc2_zero_exhausted_or_stale_signal_parks_and_never_dispatches(
    tmp_path, monkeypatch, case,
):
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    _write_signal(sig_path, 0.50)
    app, db, base, _wt = _make_crew(tmp_path, monkeypatch)
    assert not (base / "limits.json").exists()

    fake_exec, spawned = _fake_provider([], returncode=0)
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)

    def apply_bad_signal():
        if case == "zero_single_bucket":
            _write_signal(sig_path, 0.0, claude="hold", codex="hold")
        elif case == "zero_target_bucket_other_positive":
            _write_signal(sig_path, 0.0, extra_bucket_fraction=0.95, claude="hold", codex="hold")
        elif case == "exhausted":
            _write_signal(sig_path, 0.50, account_state="EXHAUSTED", claude="hold", codex="hold")
        elif case == "stale_generated":
            _write_signal(sig_path, 0.50, generated_age=3700, claude="hold", codex="hold")
        elif case == "stale_fetched":
            _write_signal(sig_path, 0.50, age=1900, claude="hold", codex="hold")

    with TestClient(app):
        queue = TaskQueue(db)
        # Enqueue while open, claim, then degrade before dispatch.
        _enqueue_gemini(queue, "fc2-dispatch")
        claimed = queue.dequeue(agent="gemini", role="implementer")
        assert claimed is not None
        apply_bad_signal()
        # Enqueue path (_park_gemini_if_held) also parks immediately.
        _enqueue_gemini(queue, "fc2-enqueue")
        assert queue.get_task_status("fc2-enqueue") == "waiting_pool"
        # Dispatch path parks claimed row without spawning.
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))
        assert queue.get_task_status("fc2-dispatch") == "waiting_pool"
        # Sweep keeps both parked.
        assert app.state.apply_pool_signal()["resumed"] == []
    assert spawned == []


# --- Failure case 3: limits.json edit takes effect without restart ------------

def test_fc3_limits_json_reserve_and_wait_reload_live_without_restart(tmp_path, monkeypatch):
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    app, db, base, _wt = _make_crew(tmp_path, monkeypatch)
    limits_path = base / "limits.json"
    clock = [time.time()]
    monkeypatch.setattr(server.time, "time", lambda: clock[0])
    _write_signal(sig_path, 0.40, claude="hold", codex="hold", now_ts=clock[0])

    quota_no_reset = [json.dumps({
        "event": "result",
        "result": {"status": "ERROR", "error": "Individual quota reached."},
    })]
    fake_exec, spawned = _fake_provider(quota_no_reset, returncode=1)
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)

    with TestClient(app):
        queue = TaskQueue(db)
        # Read 1: no limits.json -> reserve=0, so 0.40 is OPEN.
        _enqueue_gemini(queue, "live-1")
        assert queue.get_task_status("live-1") == "pending"
        assert app.state.apply_pool_signal()["parked"] == []

        # Change limits.json in the SAME process: reserve=0.6 -> 0.40 is now HOLD.
        limits_path.write_text(json.dumps({
            "gemini_reserve_fraction": 0.6,
            "gemini_limit_wait_seconds": 120,
        }), encoding="utf-8")
        # Both queue._park_gemini_if_held (enqueue) and server._apply_pool_signal see 0.6 live!
        _enqueue_gemini(queue, "live-2")
        assert queue.get_task_status("live-2") == "waiting_pool"
        assert app.state.apply_pool_signal()["parked"] == ["live-1"]
        assert queue.get_task_status("live-1") == "waiting_pool"

        # Lower reserve to 0.3 in the SAME process -> both resume without restart!
        limits_path.write_text(json.dumps({
            "gemini_reserve_fraction": 0.3,
            "gemini_limit_wait_seconds": 120,
        }), encoding="utf-8")
        assert set(app.state.apply_pool_signal()["resumed"]) == {"live-1", "live-2"}

        # Verify gemini_limit_wait_seconds also reloads live between two failures in one process.
        t1 = queue.dequeue(agent="gemini", role="implementer")
        assert t1 is not None and t1.task_id == "live-1"
        asyncio.run(app.state.dispatch_task(t1, "implementer", dispatch_agent="gemini"))
        e1 = _events(queue, "live-1", "pool_hold_parked")[-1]
        assert e1["not_before"] == pytest.approx(clock[0] + 120)

        limits_path.write_text(json.dumps({
            "gemini_reserve_fraction": 0.3,
            "gemini_limit_wait_seconds": 600,
        }), encoding="utf-8")
        t2 = queue.dequeue(agent="gemini", role="implementer")
        assert t2 is not None and t2.task_id == "live-2"
        asyncio.run(app.state.dispatch_task(t2, "implementer", dispatch_agent="gemini"))
        e2 = _events(queue, "live-2", "pool_hold_parked")[-1]
        assert e2["not_before"] == pytest.approx(clock[0] + 600)
    assert len(spawned) == 2


# --- Failure case 4: limits live ONLY in limits.py table, no duplicated literals

def test_fc4_limits_table_entries_bounds_and_no_literals_elsewhere(tmp_path):
    assert not hasattr(pool_signal, "GEMINI_RESERVE")
    assert limits._LIMITS["gemini_reserve_fraction"] == (0, 0, 1)
    assert limits._LIMITS["gemini_limit_wait_seconds"] == (1800, 60, 21600)

    # Defaults and range enforcement through limits.get_limit.
    assert limits.get_limit(tmp_path, "gemini_reserve_fraction") == 0
    assert limits.get_limit(tmp_path, "gemini_limit_wait_seconds") == 1800
    assert limits.get_limit(None, "gemini_reserve_fraction") == 0
    assert limits.get_limit(None, "gemini_limit_wait_seconds") == 1800

    path = tmp_path / "limits.json"
    for valid in (0, 0.25, 0.6, 1):
        path.write_text(json.dumps({"gemini_reserve_fraction": valid}), encoding="utf-8")
        assert limits.get_limit(tmp_path, "gemini_reserve_fraction") == valid
    for bad in (-0.01, 1.01, True, False, "0.6", None):
        path.write_text(json.dumps({"gemini_reserve_fraction": bad}), encoding="utf-8")
        assert limits.get_limit(tmp_path, "gemini_reserve_fraction") == 0

    for valid in (60, 900, 1800, 21600):
        path.write_text(json.dumps({"gemini_limit_wait_seconds": valid}), encoding="utf-8")
        assert limits.get_limit(tmp_path, "gemini_limit_wait_seconds") == valid
    for bad in (59, 21601, True, False, "1800", None):
        path.write_text(json.dumps({"gemini_limit_wait_seconds": bad}), encoding="utf-8")
        assert limits.get_limit(tmp_path, "gemini_limit_wait_seconds") == 1800

    # Neither 0.6 nor 1800/21600 may appear as literals in pool_signal._gemini_window
    # or the Gemini provider_limit park in server.py.
    ps_tree = ast.parse(Path(pool_signal.__file__).read_text(encoding="utf-8"))
    ps_nums = {
        node.value for node in ast.walk(ps_tree)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float)
    }
    assert 0.6 not in ps_nums and 0.60 not in ps_nums

    srv_src = Path(server.__file__).read_text(encoding="utf-8")
    assert "gemini_limit_wait_seconds" in srv_src
    srv_tree = ast.parse(srv_src)
    park_fns = [
        node for node in ast.walk(srv_tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "_park_gemini_limit"
    ]
    assert len(park_fns) == 1
    park_nums = {
        node.value for node in ast.walk(park_fns[0])
        if isinstance(node, ast.Constant) and type(node.value) in (int, float)
    }
    assert not ({1800, 60, 21600} & park_nums)


# --- Failure case 5: Gemini provider_limit parks on same row, no second row ---

@pytest.mark.parametrize("failure_mode,agent,fix_round,expected_wait", [
    ("structured_retry_delay", "gemini", False, 300.0),
    ("individual_quota_no_reset", "agy", True, 1800.0),
    ("exhausted_429_with_retry_after", "gemini", False, 420.0),
    ("exhausted_429_no_retry_after", "agy", True, 1800.0),
])
def test_fc5_gemini_provider_limit_and_429_park_without_failing_or_second_row(
    tmp_path, monkeypatch, failure_mode, agent, fix_round, expected_wait,
):
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_TRANSIENT_RETRY_MAX", "1")
    app, db, _base, _wt = _make_crew(tmp_path, monkeypatch)

    clock = [time.time()]
    monkeypatch.setattr(server.time, "time", lambda: clock[0])
    _write_signal(sig_path, 0.40, now_ts=clock[0])

    if failure_mode == "structured_retry_delay":
        lines = ["AGY_ERROR: " + json.dumps({
            "status": "RESOURCE_EXHAUSTED", "error_code": 429, "retry_delay": 300,
        })]
        dispatches = 1
    elif failure_mode == "individual_quota_no_reset":
        lines = [json.dumps({
            "event": "result",
            "result": {"status": "ERROR", "error": "Individual quota reached."},
        })]
        dispatches = 1
    elif failure_mode == "exhausted_429_with_retry_after":
        lines = [json.dumps({
            "event": "result",
            "result": {"status": "ERROR", "http_status": 429, "retry_after": 420},
        })]
        dispatches = 2
    else:
        lines = [json.dumps({
            "event": "result",
            "result": {"status": "ERROR", "http_status": 429},
        })]
        dispatches = 2

    fake_exec, spawned = _fake_provider(lines, returncode=1)
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)

    with TestClient(app):
        queue = TaskQueue(db)
        task_id = f"fc5-{failure_mode}"
        _enqueue_gemini(queue, task_id, fix_round=fix_round, agent=agent)
        for attempt in range(dispatches):
            claimed = queue.dequeue(agent=agent, role="implementer")
            assert claimed is not None and claimed.task_id == task_id
            asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent=agent))
            if attempt + 1 < dispatches:
                assert queue.get_task_status(task_id) == "pending"

        assert queue.get_task_status(task_id) == "waiting_pool"
        assert queue.get_result(task_id) is None
        assert [t.task_id for t in queue.list_tasks()] == [task_id]
        parked = _events(queue, task_id, "pool_hold_parked")
        assert len(parked) == 1
        assert parked[0]["code"] == pool_signal.GEMINI_HOLD
        assert parked[0]["pool"] == pool_signal.GEMINI_POOL
        assert parked[0]["not_before"] == pytest.approx(clock[0] + expected_wait)
    assert len(spawned) == dispatches


def test_fc5_refused_park_athena_and_review_still_fail_as_today(tmp_path, monkeypatch):
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    _write_signal(sig_path, 0.40)
    quota_lines = ["AGY_ERROR: " + json.dumps({
        "status": "RESOURCE_EXHAUSTED", "error_code": 429, "retry_delay": 300,
    })]

    # 1. Park refused -> fails as today.
    app, db, _base, _wt = _make_crew(tmp_path / "refused", monkeypatch, "agent_crew")
    fake_exec, _ = _fake_provider(quota_lines, returncode=1)
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    with TestClient(app):
        queue = TaskQueue(db)
        _enqueue_gemini(queue, "park-refused")
        claimed = queue.dequeue(agent="gemini", role="implementer")
        monkeypatch.setattr(TaskQueue, "park_pool_hold", lambda *a, **kw: False)
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))
        assert queue.get_task_status("park-refused") == "failed"
        assert queue.get_task("park-refused").error_info["kind"] == "provider_limit"

    # 2. Exempt project (athena) -> fails as today.
    monkeypatch.undo()
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    app_a, db_a, _b, _w = _make_crew(tmp_path / "exempt", monkeypatch, "athena")
    fake_exec_a, _ = _fake_provider(quota_lines, returncode=1)
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec_a)
    with TestClient(app_a):
        q_a = TaskQueue(db_a)
        _enqueue_gemini(q_a, "athena-limit", project="athena")
        claimed_a = q_a.dequeue(agent="gemini", role="implementer")
        asyncio.run(app_a.state.dispatch_task(claimed_a, "implementer", dispatch_agent="gemini"))
        assert q_a.get_task_status("athena-limit") == "failed"

    # 3. Review row on Gemini -> fails as today (only implement/fix park).
    app_r, db_r, _b, _w = _make_crew(tmp_path / "review", monkeypatch, "agent_crew")
    fake_exec_r, _ = _fake_provider(quota_lines, returncode=1)
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec_r)
    with TestClient(app_r):
        q_r = TaskQueue(db_r)
        _enqueue_gemini(q_r, "review-limit", task_type="review")
        claimed_r = q_r.dequeue(agent="gemini", role="reviewer")
        asyncio.run(app_r.state.dispatch_task(claimed_r, "reviewer", dispatch_agent="gemini"))
        assert q_r.get_task_status("review-limit") == "failed"


def test_fc5_preserves_committed_and_stashes_uncommitted_work_on_park(tmp_path, monkeypatch):
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    _write_signal(sig_path, 0.40)
    app, db, _base, wt = _make_crew(tmp_path, monkeypatch, real_git=True)

    quota_lines = ["AGY_ERROR: " + json.dumps({
        "status": "RESOURCE_EXHAUSTED", "error_code": 429, "retry_delay": 300,
    })]
    committed_sha: list[str] = []

    def make_work(_cmd):
        (wt / "committed.txt").write_text("saved commit\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(wt), "add", "committed.txt"], check=True)
        subprocess.run(["git", "-C", str(wt), "commit", "-q", "-m", "wip commit"], check=True)
        sha = subprocess.run(
            ["git", "-C", str(wt), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        committed_sha.append(sha)
        (wt / "uncommitted.txt").write_text("dirty wip\n", encoding="utf-8")

    fake_exec, _ = _fake_provider(quota_lines, returncode=1, on_spawn=make_work)
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)

    with TestClient(app):
        queue = TaskQueue(db)
        _enqueue_gemini(queue, "fc5-wip")
        claimed = queue.dequeue(agent="gemini", role="implementer")
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))
        assert queue.get_task_status("fc5-wip") == "waiting_pool"
        head = subprocess.run(
            ["git", "-C", str(wt), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        assert head == committed_sha[0]
        assert (wt / "committed.txt").read_text(encoding="utf-8") == "saved commit\n"
        wip_stash = (queue.get_task("fc5-wip").error_info or {}).get("wip_stash")
        assert wip_stash
        stashed = subprocess.run(
            ["git", "-C", str(wt), "show", f"{wip_stash}^3:uncommitted.txt"],
            capture_output=True, text=True, check=True,
        ).stdout
        assert stashed == "dirty wip\n"


# --- Failure cases 6, 7 & 8: Wait gate, open+elapsed resume, and restart ------

def test_fc6_fc7_fc8_waits_until_reset_survives_restart_then_resumes_when_open(
    tmp_path, monkeypatch,
):
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    app1, db, base, wt = _make_crew(tmp_path, monkeypatch)
    state = base / "state.json"

    t0 = time.time()
    clock = [t0]
    monkeypatch.setattr(server.time, "time", lambda: clock[0])
    _write_signal(sig_path, 0.40, claude="hold", codex="hold", now_ts=clock[0])

    quota_lines = ["AGY_ERROR: " + json.dumps({
        "status": "RESOURCE_EXHAUSTED", "error_code": 429, "retry_delay": 600,
    })]
    fake_exec, spawned = _fake_provider(quota_lines, returncode=1)
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)

    # Process 1: runs, hits provider_limit, parks with not_before = t0 + 600.
    with TestClient(app1):
        queue = TaskQueue(db)
        _enqueue_gemini(queue, "fc678-limit")
        # Also park a second row for a normal reserve hold (no not_before) to verify
        # rows parked for another reason still resume as today.
        (base / "limits.json").write_text(json.dumps({"gemini_reserve_fraction": 0.6}), encoding="utf-8")
        _enqueue_gemini(queue, "other-reason-park")
        assert queue.get_task_status("other-reason-park") == "waiting_pool"
        (base / "limits.json").unlink()

        claimed = queue.dequeue(agent="gemini", role="implementer")
        assert claimed is not None and claimed.task_id == "fc678-limit"
        asyncio.run(app1.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))
        assert queue.get_task_status("fc678-limit") == "waiting_pool"

        # FC6: signal STILL says AVAILABLE (0.40), before reset -> limit row stays parked;
        # the reserve-parked row resumes immediately!
        clock[0] = t0 + 300
        _write_signal(sig_path, 0.40, claude="hold", codex="hold", now_ts=clock[0])
        sweep_before = app1.state.apply_pool_signal()
        assert sweep_before["resumed"] == ["other-reason-park"]
        assert queue.get_task_status("fc678-limit") == "waiting_pool"

    # FC8: Restart the server (brand-new app2 on same tasks.db).
    app2 = _create_app(db, state, wt, "agent_crew")
    fake_ok, ok_spawned = _fake_provider([], returncode=0)
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_ok)

    with TestClient(app2):
        queue = TaskQueue(db)
        # Still 1 second before reset_at -> wait survived restart!
        clock[0] = t0 + 599
        _write_signal(sig_path, 0.40, claude="hold", codex="hold", now_ts=clock[0])
        assert app2.state.apply_pool_signal()["resumed"] == []
        assert queue.get_task_status("fc678-limit") == "waiting_pool"

        # Past reset_at, BUT signal is EXHAUSTED -> must stay parked until signal opens.
        clock[0] = t0 + 600
        _write_signal(sig_path, 0.40, account_state="EXHAUSTED", claude="hold", codex="hold", now_ts=clock[0])
        assert app2.state.apply_pool_signal()["resumed"] == []
        assert queue.get_task_status("fc678-limit") == "waiting_pool"

        # FC7: Past reset_at AND signal open -> resumes and dispatches on same row!
        _write_signal(sig_path, 0.40, claude="hold", codex="hold", now_ts=clock[0])
        assert set(app2.state.apply_pool_signal()["resumed"]) == {"fc678-limit", "other-reason-park"}
        assert queue.get_task_status("fc678-limit") == "pending"
        reclaimed = queue.dequeue(agent="gemini", role="implementer")
        assert reclaimed is not None and reclaimed.task_id == "fc678-limit"
        asyncio.run(app2.state.dispatch_task(reclaimed, "implementer", dispatch_agent="gemini"))
    assert len(spawned) == 1
    assert len(ok_spawned) == 1


# --- Failure case 9: Claude and Codex rows unchanged --------------------------

def test_fc9_claude_and_codex_behaviour_unchanged(tmp_path, monkeypatch):
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    _write_signal(sig_path, 0.40, claude="open", codex="open")
    app, db, _base, _wt = _make_crew(tmp_path, monkeypatch)

    with TestClient(app):
        queue = TaskQueue(db)

        # 1. Claude PROVIDER_LIMIT still fails (never parks as waiting_pool).
        claude_limit = [json.dumps({
            "type": "result", "is_error": True, "code": "QUOTA_EXHAUSTED",
        })]
        fake_claude, _ = _fake_provider(claude_limit, returncode=1)
        monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_claude)
        queue.enqueue(TaskRequest(
            "fc9-claude", "implement", "claude work", branch="agent/1584",
            project="agent_crew", context={"risk_tier": 1, "agent_override": "claude"},
        ))
        c_task = queue.dequeue(agent="claude", role="implementer")
        asyncio.run(app.state.dispatch_task(c_task, "implementer", dispatch_agent="claude"))
        assert queue.get_task_status("fc9-claude") == "failed"
        assert queue.get_task("fc9-claude").error_info["kind"] == "provider_limit"
        assert _events(queue, "fc9-claude", "pool_hold_parked") == []

        # 2. Codex PROVIDER_LIMIT still parks as 'blocked' via park_codex_quota.
        codex_msg = "You've hit your usage limit. Try again at 3:10 PM."
        codex_limit = [json.dumps({"type": "turn.failed", "error": {"message": codex_msg}})]
        fake_codex, _ = _fake_provider(codex_limit, returncode=1)
        monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_codex)
        queue.enqueue(TaskRequest(
            "fc9-codex", "implement", "codex work", branch="agent/1584",
            project="agent_crew", context={"risk_tier": 1, "agent_override": "codex"},
        ))
        x_task = queue.dequeue(agent="codex", role="implementer")
        asyncio.run(app.state.dispatch_task(x_task, "implementer", dispatch_agent="codex"))
        assert queue.get_task_status("fc9-codex") == "blocked"
        assert "codex_quota_hold" in (queue.get_task("fc9-codex").error_info or {})
        assert _events(queue, "fc9-codex", "pool_hold_parked") == []

        # 3. Claude and Codex pool holds still park and resume independently of Gemini.
        _write_signal(sig_path, 0.40, claude="hold", codex="hold")
        queue.enqueue(TaskRequest(
            "fc9-claude-hold", "implement", "c-hold", branch="agent/1584",
            project="agent_crew",
            context={"risk_tier": 1, "agent_override": "claude", "provider_pin": "claude"},
        ))
        queue.enqueue(TaskRequest(
            "fc9-codex-hold", "implement", "x-hold", branch="agent/1584",
            project="agent_crew",
            context={"risk_tier": 1, "agent_override": "codex", "provider_pin": "codex"},
        ))
        parked = app.state.apply_pool_signal()["parked"]
        assert set(parked) == {"fc9-claude-hold", "fc9-codex-hold"}
        _write_signal(sig_path, 0.40, claude="open", codex="open")
        resumed = app.state.apply_pool_signal()["resumed"]
        assert set(resumed) == {"fc9-claude-hold", "fc9-codex-hold"}


# --- Requirement 4: _pool_route / reroute_stale_provider_bindings -------------

def test_reroute_never_moves_gemini_row_that_already_ran(tmp_path, monkeypatch):
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    app, db, base, _wt = _make_crew(tmp_path, monkeypatch)

    t0 = time.time()
    clock = [t0]
    monkeypatch.setattr(server.time, "time", lambda: clock[0])
    _write_signal(sig_path, 0.40, claude="open", codex="open", now_ts=clock[0])

    quota_lines = ["AGY_ERROR: " + json.dumps({
        "status": "RESOURCE_EXHAUSTED", "error_code": 429, "retry_delay": 300,
    })]
    fake_exec, _ = _fake_provider(quota_lines, returncode=1)
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)

    with TestClient(app):
        queue = TaskQueue(db)
        _enqueue_gemini(queue, "already-ran")
        claimed = queue.dequeue(agent="gemini", role="implementer")
        assert claimed is not None
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))
        assert queue.get_task_status("already-ran") == "waiting_pool"

        # Put Gemini on explicit HOLD (reserve 0.6 > 0.40) while Codex and Claude are OPEN.
        (base / "limits.json").write_text(json.dumps({"gemini_reserve_fraction": 0.6}), encoding="utf-8")
        # Control: a never-run row enqueued under the same hold DOES reroute off Gemini.
        _enqueue_gemini(queue, "never-ran")
        assert app.state.apply_pool_signal()["resumed"] == ["never-ran"]
        assert queue.get_task("never-ran").context["agent_override"] in ("codex", "claude")

        # Both BEFORE and AFTER not_before, the already-ran row must NEVER be rerouted.
        for offset in (10, 305):
            clock[0] = t0 + offset
            _write_signal(sig_path, 0.40, claude="open", codex="open", now_ts=clock[0])
            assert app.state.apply_pool_signal()["resumed"] == []
            assert queue.reroute_stale_provider_bindings(
                pool_signal.GEMINI_POOL, (), parked_task_id="already-ran",
            ) == []
            row = queue.get_task("already-ran")
            assert row.status == "waiting_pool"
            assert row.context["agent_override"] == "gemini"
            assert _events(queue, "already-ran", "provider_rerouted") == []
