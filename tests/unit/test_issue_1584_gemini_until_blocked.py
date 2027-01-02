"""#1584: Keep using Gemini until it blocks; the reserve is a live limits.json setting."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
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

def test_fc3_limits_json_reserve_reloads_live_without_restart(tmp_path, monkeypatch):
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    app, db, base, _wt = _make_crew(tmp_path, monkeypatch)
    limits_path = base / "limits.json"
    _write_signal(sig_path, 0.40, claude="hold", codex="hold")

    with TestClient(app):
        queue = TaskQueue(db)
        # No limits.json: reserve 0, so 0.40 is open.
        _enqueue_gemini(queue, "live-1")
        assert queue.get_task_status("live-1") == "pending"
        assert app.state.apply_pool_signal()["parked"] == []

        # Same process, reserve 0.6: both the enqueue and the sweep now hold.
        limits_path.write_text(json.dumps({"gemini_reserve_fraction": 0.6}), encoding="utf-8")
        _enqueue_gemini(queue, "live-2")
        assert queue.get_task_status("live-2") == "waiting_pool"
        assert app.state.apply_pool_signal()["parked"] == ["live-1"]

        # Same process, reserve 0.3: both resume.
        limits_path.write_text(json.dumps({"gemini_reserve_fraction": 0.3}), encoding="utf-8")
        assert set(app.state.apply_pool_signal()["resumed"]) == {"live-1", "live-2"}


# --- Failure case 4: the number lives only in the limits.py table ------------

def test_fc4_limits_table_entry_and_bounds(tmp_path):
    assert not hasattr(pool_signal, "GEMINI_RESERVE")
    assert limits._LIMITS["gemini_reserve_fraction"] == (0, 0, 1)
    assert limits.get_limit(tmp_path, "gemini_reserve_fraction") == 0
    assert limits.get_limit(None, "gemini_reserve_fraction") == 0

    path = tmp_path / "limits.json"
    for valid in (0, 0.25, 0.6, 1):
        path.write_text(json.dumps({"gemini_reserve_fraction": valid}), encoding="utf-8")
        assert limits.get_limit(tmp_path, "gemini_reserve_fraction") == valid
    for bad in (-0.01, 1.01, True, False, "0.6", None):
        path.write_text(json.dumps({"gemini_reserve_fraction": bad}), encoding="utf-8")
        assert limits.get_limit(tmp_path, "gemini_reserve_fraction") == 0


# --- Failure case 9: Claude and Codex pool holds unchanged --------------------

def test_fc9_claude_and_codex_pool_holds_unchanged(tmp_path, monkeypatch):
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    _write_signal(sig_path, 0.40, claude="hold", codex="hold")
    app, db, _base, _wt = _make_crew(tmp_path, monkeypatch)

    with TestClient(app):
        queue = TaskQueue(db)
        for agent in ("claude", "codex"):
            queue.enqueue(TaskRequest(
                f"fc9-{agent}-hold", "implement", "hold", branch="agent/1584",
                project="agent_crew",
                context={"risk_tier": 1, "agent_override": agent, "provider_pin": agent},
            ))
        rows = {"fc9-claude-hold", "fc9-codex-hold"}
        assert set(app.state.apply_pool_signal()["parked"]) == rows
        _write_signal(sig_path, 0.40, claude="open", codex="open")
        assert set(app.state.apply_pool_signal()["resumed"]) == rows
