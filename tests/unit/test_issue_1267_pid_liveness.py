"""#1267: Watchdog process liveness for headless ``pid:<n>`` dispatcher workers.

Attack surface & invariants verified here:
1. Alive PID (exists, non-zombie, matching recorded start_time & pgid) gets
   ``alive_timeout_multiplier`` and is NEVER timed out before ``lease_expires_at``.
2. Dead PID (missing in readable /proc, or zombie Z/X/x) gets NO multiplier
   and is NOT protected by ``lease_expires_at`` — times out at base timeout.
3. Reused PID (start_time mismatch, pgid mismatch, unrecorded/malformed identity,
   or different-uid hidepid process) is treated as dead — NEVER gets multiplier
   or lease protection.
4. Unreadable /proc -> ``unknown`` -> conservative multiplier + warning log,
   still bounded by ``alive_timeout_multiplier * timeout_seconds``.
5. Hung live worker -> still bounded by ``max(multiplier * timeout, lease)``.
6. Pane worker path and script-test path are unchanged.
7. Dispatcher spawn records ``dispatch_pid_identity`` atomically with
   ``dispatch_target='pid:<n>'``; retry clears it; HTTP admission rejects
   client-forged ``dispatch_pid_identity``.
"""

import asyncio
import json
import os
import sqlite3
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

import agent_crew.server as server_module
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from agent_crew.server import (
    _capture_pid_identity,
    _parse_pid_target,
    _pid_liveness,
    create_app,
)


def _write_fake_stat(proc_root, pid: int, *, comm: str = "agy", state: str = "S",
                     ppid: int = 1, pgid: int | None = None,
                     start_time: int = 500000) -> None:
    """Create a realistic Linux ``<proc_root>/<pid>/stat`` file."""
    pgrp = pid if pgid is None else pgid
    # Fields after '(comm)':
    # 0:state 1:ppid 2:pgrp 3:session 4..18:15 zeros 19:starttime 20..22:extra
    tail = [state, str(ppid), str(pgrp), str(pgrp)] + ["0"] * 15 + [str(start_time), "0", "0"]
    proc_dir = proc_root / str(pid)
    proc_dir.mkdir(parents=True, exist_ok=True)
    (proc_dir / "stat").write_text(f"{pid} ({comm}) " + " ".join(tail) + "\n")


def _insert_dispatcher_row(
    queue: TaskQueue,
    task_id: str,
    *,
    dispatched_at: float = 1000.0,
    heartbeat_at: float | None = None,
    lease_expires_at: float | None = 4600.0,
    dispatch_target: str = "pid:4242",
    dispatch_agent: str = "gemini",
    task_type: str = "implement",
    pid_identity: dict | None = None,
) -> None:
    queue.enqueue(TaskRequest(
        task_id=task_id, task_type=task_type,
        description="headless worker task", branch="main",
    ))
    ctx = {}
    if pid_identity is not None:
        ctx["dispatch_pid_identity"] = pid_identity
    with sqlite3.connect(queue._db_path) as conn:
        conn.execute(
            "UPDATE tasks SET status='in_progress', claim_source='dispatcher', "
            "last_activity_at=?, dispatched_at=?, last_heartbeat_at=?, "
            "dispatch_agent=?, dispatch_channel='gemini_cli', "
            "dispatch_target=?, lease_owner=?, lease_expires_at=?, context=? "
            "WHERE task_id=?",
            (
                dispatched_at, dispatched_at, heartbeat_at,
                dispatch_agent, dispatch_target,
                f"{dispatch_agent}:{dispatch_target}",
                lease_expires_at, json.dumps(ctx), task_id,
            ),
        )


# ── Unit tests for the pid-liveness predicate directly ─────────────────────


def test_parse_pid_target_strict():
    assert _parse_pid_target("pid:12345") == 12345
    assert _parse_pid_target("pid:1") == 1
    for bad in ("", None, 123, "%1", "script_tester", "gemini:pending",
                "pid:", "pid:0", "pid:-5", "pid:12a", "pid:12 3", "pid:123:456"):
        assert _parse_pid_target(bad) is None


def test_pid_liveness_predicate_alive_dead_reused_zombie_comm(tmp_path):
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    _write_fake_stat(proc_root, 4242, comm="agy (worker ) v2", state="S", pgid=4242, start_time=987654)
    _write_fake_stat(proc_root, 4243, comm="agy", state="Z", pgid=4243, start_time=111111)
    _write_fake_stat(proc_root, 4244, comm="agy", state="X", pgid=4244, start_time=222222)

    # Matching pid + pgid + start_time (even with tricky comm containing parens/spaces) -> alive
    assert _pid_liveness(4242, expected_pgid=4242, expected_start_time=987654,
                         proc_root=str(proc_root)) == "alive"
    # Dead: process not present in readable procfs
    assert _pid_liveness(9999, expected_pgid=9999, expected_start_time=987654,
                         proc_root=str(proc_root)) == "dead"
    # Dead: zombie ('Z') or dead ('X') process even when pgid & start_time still match
    assert _pid_liveness(4243, expected_pgid=4243, expected_start_time=111111,
                         proc_root=str(proc_root)) == "dead"
    assert _pid_liveness(4244, expected_pgid=4244, expected_start_time=222222,
                         proc_root=str(proc_root)) == "dead"
    # Reused PID: start_time mismatch -> dead
    assert _pid_liveness(4242, expected_pgid=4242, expected_start_time=987655,
                         proc_root=str(proc_root)) == "dead"
    # Reused PID: pgid mismatch -> dead
    assert _pid_liveness(4242, expected_pgid=9999, expected_start_time=987654,
                         proc_root=str(proc_root)) == "dead"
    # Unrecorded start_time -> fail closed as dead (cannot rule out PID reuse)
    assert _pid_liveness(4242, expected_pgid=4242, expected_start_time=None,
                         proc_root=str(proc_root)) == "dead"
    assert _pid_liveness(4242, expected_pgid=None, expected_start_time=None,
                         proc_root=str(proc_root)) == "dead"
    # Boolean values must never pass int checks (True == 1 in Python)
    _write_fake_stat(proc_root, 1, comm="init", state="S", pgid=1, start_time=1)
    assert _pid_liveness(1, expected_pgid=True, expected_start_time=True,  # type: ignore[arg-type]
                         proc_root=str(proc_root)) == "dead"
    assert _pid_liveness(True, expected_pgid=1, expected_start_time=1,  # type: ignore[arg-type]
                         proc_root=str(proc_root)) == "dead"
    # Invalid PIDs -> dead
    assert _pid_liveness(0, expected_pgid=1, expected_start_time=1,
                         proc_root=str(proc_root)) == "dead"
    assert _pid_liveness(-1, expected_pgid=1, expected_start_time=1,
                         proc_root=str(proc_root)) == "dead"


def test_pid_liveness_unreadable_proc_returns_unknown(tmp_path, monkeypatch):
    # Missing /proc mount -> unknown
    missing_root = tmp_path / "no_proc"
    assert _pid_liveness(4242, expected_pgid=4242, expected_start_time=987654,
                         proc_root=str(missing_root)) == "unknown"

    # Malformed stat file -> unknown
    proc_root = tmp_path / "proc"
    (proc_root / "4242").mkdir(parents=True)
    (proc_root / "4242" / "stat").write_text("corrupted-without-parens")
    assert _pid_liveness(4242, expected_pgid=4242, expected_start_time=987654,
                         proc_root=str(proc_root)) == "unknown"

    # PermissionError reading /proc/<pid>/stat -> unknown (even if expected_start_time is None)
    def deny_open(*args, **kwargs):
        raise PermissionError("EACCES")

    monkeypatch.setattr("builtins.open", deny_open)
    assert _pid_liveness(4242, expected_pgid=None, expected_start_time=None,
                         proc_root=str(proc_root)) == "unknown"


@pytest.mark.skipif(sys.platform != "linux", reason="/proc is Linux-specific")
def test_real_subprocess_capture_and_liveness():
    """End-to-end against real Linux /proc: alive -> reused-mismatch -> dead."""
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    try:
        ident = _capture_pid_identity(proc.pid)
        assert ident is not None
        assert ident["pid"] == proc.pid
        assert ident["pgid"] == proc.pid
        assert isinstance(ident["start_time"], int) and ident["start_time"] >= 0

        # Live process matches its captured identity
        assert _pid_liveness(
            proc.pid,
            expected_pgid=ident["pgid"],
            expected_start_time=ident["start_time"],
        ) == "alive"
        # Simulated PID reuse (wrong start_time) -> dead
        assert _pid_liveness(
            proc.pid,
            expected_pgid=ident["pgid"],
            expected_start_time=ident["start_time"] + 1,
        ) == "dead"
        # Simulated pgid mismatch -> dead
        assert _pid_liveness(
            proc.pid,
            expected_pgid=ident["pgid"] + 1,
            expected_start_time=ident["start_time"],
        ) == "dead"
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    # After exit + reap -> dead
    assert _pid_liveness(
        proc.pid,
        expected_pgid=ident["pgid"],
        expected_start_time=ident["start_time"],
    ) == "dead"


# ── Watchdog integration tests (Done criteria 1a, 1b, 1c, 1d + lease + /proc) ─


def test_1a_live_case_alive_pid_idle_922s_not_timed_out(tmp_db, tmp_path, monkeypatch):
    """Done criterion 1(a) & live 8114 case: pid alive, idle 922s, base 900 -> not timed out."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    proc_root = tmp_path / "proc"
    _write_fake_stat(proc_root, 7777, comm="agy", state="S", pgid=7777, start_time=123456)

    queue = TaskQueue(tmp_db)
    # Mirror live case: dispatched 10:48:49 (0), lease 3600s, heartbeat at 2341, tick at 3263 (idle 922s)
    _insert_dispatcher_row(
        queue, "live-8114",
        dispatched_at=1000.0,
        heartbeat_at=3341.0,
        lease_expires_at=4600.0,
        dispatch_target="pid:7777",
        pid_identity={"pid": 7777, "pgid": 7777, "start_time": 123456},
    )
    app = create_app(
        tmp_db, pane_map={}, timeout_seconds=900, alive_timeout_multiplier=3,
        pid_liveness_fn=lambda pid, expected_pgid=None, expected_start_time=None: _pid_liveness(
            pid, expected_pgid=expected_pgid, expected_start_time=expected_start_time,
            proc_root=str(proc_root),
        ),
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app):
        actions = app.state.watchdog_tick(now=3341.0 + 922.0)

    assert actions["timed_out"] == []
    assert queue.get_task_status("live-8114") == "in_progress"


def test_alive_pid_never_timed_out_before_lease_expires_at_but_bounded_after(
    tmp_db, tmp_path, monkeypatch
):
    """Alive pid is never timed out before lease_expires_at, even past multiplier*timeout;
    once lease expires AND idle >= multiplier*timeout, a hung worker is timed out."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    proc_root = tmp_path / "proc"
    _write_fake_stat(proc_root, 7778, comm="agy", state="S", pgid=7778, start_time=222222)

    queue = TaskQueue(tmp_db)
    # base=900, mult=3 -> effective=2700; lease_expires_at = 1000 + 3600 = 4600
    _insert_dispatcher_row(
        queue, "hung-alive",
        dispatched_at=1000.0,
        heartbeat_at=None,
        lease_expires_at=4600.0,
        dispatch_target="pid:7778",
        pid_identity={"pid": 7778, "pgid": 7778, "start_time": 222222},
    )
    app = create_app(
        tmp_db, pane_map={}, timeout_seconds=900, alive_timeout_multiplier=3,
        pid_liveness_fn=lambda pid, expected_pgid=None, expected_start_time=None: _pid_liveness(
            pid, expected_pgid=expected_pgid, expected_start_time=expected_start_time,
            proc_root=str(proc_root),
        ),
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app):
        # idle = 2800 >= 2700, but now (3800) < lease_expires_at (4600) -> NOT timed out!
        before_lease = app.state.watchdog_tick(now=3800.0)
        assert before_lease["timed_out"] == []
        assert queue.get_task_status("hung-alive") == "in_progress"

        # 1s before lease end: still NOT timed out!
        just_before = app.state.watchdog_tick(now=4599.0)
        assert just_before["timed_out"] == []
        assert queue.get_task_status("hung-alive") == "in_progress"

        # At lease end (4600 >= 4600) and idle (3600) >= effective_timeout (2700) -> TIMED OUT!
        at_lease = app.state.watchdog_tick(now=4600.0)
        assert at_lease["timed_out"] == ["hung-alive"]
        assert queue.get_task_status("hung-alive") == "timed_out"
        assert queue.get_task("hung-alive").error_info["reason"] == "watchdog_dispatcher_idle"


def test_1b_dead_pid_idle_922s_timed_out_even_before_lease_end(tmp_db, tmp_path, monkeypatch):
    """Done criterion 1(b): pid dead, idle 922s, base 900 -> timed_out watchdog_dispatcher_idle."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    proc_root = tmp_path / "proc"
    proc_root.mkdir()  # readable procfs, pid 8888 does not exist

    queue = TaskQueue(tmp_db)
    _insert_dispatcher_row(
        queue, "dead-pid",
        dispatched_at=1000.0,
        heartbeat_at=None,
        lease_expires_at=4600.0,  # lease still in future, must NOT protect dead process
        dispatch_target="pid:8888",
        pid_identity={"pid": 8888, "pgid": 8888, "start_time": 333333},
    )
    app = create_app(
        tmp_db, pane_map={}, timeout_seconds=900, alive_timeout_multiplier=3,
        pid_liveness_fn=lambda pid, expected_pgid=None, expected_start_time=None: _pid_liveness(
            pid, expected_pgid=expected_pgid, expected_start_time=expected_start_time,
            proc_root=str(proc_root),
        ),
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app):
        actions = app.state.watchdog_tick(now=1922.0)

    assert actions["timed_out"] == ["dead-pid"]
    assert queue.get_task_status("dead-pid") == "timed_out"
    assert queue.get_task("dead-pid").error_info["reason"] == "watchdog_dispatcher_idle"
    assert app.state.watchdog_expiry_counts["dispatcher_idle"] == 1


@pytest.mark.parametrize("case", [
    "start_time_mismatch",
    "pgid_mismatch",
    "zombie_process",
    "missing_identity",
    "corrupted_pgid",
])
def test_1c_reused_or_unverified_pid_never_gets_multiplier_or_lease_protection(
    tmp_db, tmp_path, monkeypatch, case
):
    """Done criterion 1(c): pid reused (start_time/pgid mismatch, zombie, unrecorded) -> dead."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    proc_root = tmp_path / "proc"
    if case == "zombie_process":
        _write_fake_stat(proc_root, 9001, comm="agy", state="Z", pgid=9001, start_time=444444)
        ident = {"pid": 9001, "pgid": 9001, "start_time": 444444}
    elif case == "start_time_mismatch":
        _write_fake_stat(proc_root, 9001, comm="other", state="S", pgid=9001, start_time=999999)
        ident = {"pid": 9001, "pgid": 9001, "start_time": 444444}
    elif case == "pgid_mismatch":
        _write_fake_stat(proc_root, 9001, comm="other", state="S", pgid=5555, start_time=444444)
        ident = {"pid": 9001, "pgid": 9001, "start_time": 444444}
    elif case == "missing_identity":
        _write_fake_stat(proc_root, 9001, comm="other", state="S", pgid=9001, start_time=444444)
        ident = None
    else:  # corrupted_pgid
        _write_fake_stat(proc_root, 9001, comm="other", state="S", pgid=9001, start_time=444444)
        ident = {"pid": 9001, "pgid": "not-an-int", "start_time": 444444}

    queue = TaskQueue(tmp_db)
    _insert_dispatcher_row(
        queue, f"reused-{case}",
        dispatched_at=1000.0,
        heartbeat_at=None,
        lease_expires_at=4600.0,
        dispatch_target="pid:9001",
        pid_identity=ident,
    )
    app = create_app(
        tmp_db, pane_map={}, timeout_seconds=900, alive_timeout_multiplier=3,
        pid_liveness_fn=lambda pid, expected_pgid=None, expected_start_time=None: _pid_liveness(
            pid, expected_pgid=expected_pgid, expected_start_time=expected_start_time,
            proc_root=str(proc_root),
        ),
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app):
        actions = app.state.watchdog_tick(now=1922.0)

    assert actions["timed_out"] == [f"reused-{case}"]
    assert queue.get_task_status(f"reused-{case}") == "timed_out"
    assert queue.get_task(f"reused-{case}").error_info["reason"] == "watchdog_dispatcher_idle"


def test_unreadable_proc_applies_multiplier_with_warning_and_stays_bounded(
    tmp_db, tmp_path, monkeypatch, caplog
):
    """Failure case: /proc unreadable -> unknown -> multiplier + warning, never instant timeout."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    missing_proc = tmp_path / "unmounted_proc"

    queue = TaskQueue(tmp_db)
    _insert_dispatcher_row(
        queue, "proc-unreadable",
        dispatched_at=1000.0,
        heartbeat_at=None,
        lease_expires_at=4600.0,
        dispatch_target="pid:7779",
        pid_identity={"pid": 7779, "pgid": 7779, "start_time": 123456},
    )
    app = create_app(
        tmp_db, pane_map={}, timeout_seconds=900, alive_timeout_multiplier=3,
        pid_liveness_fn=lambda pid, expected_pgid=None, expected_start_time=None: _pid_liveness(
            pid, expected_pgid=expected_pgid, expected_start_time=expected_start_time,
            proc_root=str(missing_proc),
        ),
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app):
        # At 922s: unknown gets multiplier (2700s) + warning, not timed out
        first = app.state.watchdog_tick(now=1922.0)
        assert first["timed_out"] == []
        assert queue.get_task_status("proc-unreadable") == "in_progress"
        assert "pid liveness unknown" in caplog.text

        # At 2700s: still bounded by multiplier * timeout (unknown does not claim lease immunity)
        second = app.state.watchdog_tick(now=3700.0)
        assert second["timed_out"] == ["proc-unreadable"]
        assert queue.get_task_status("proc-unreadable") == "timed_out"


def test_1d_pane_path_unchanged_and_never_calls_pid_liveness(tmp_db, monkeypatch):
    """Done criterion 1(d): pane workers use pane_liveness_fn identically and ignore pid_liveness_fn."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    pid_calls = []
    pane_calls = []

    def fail_if_pid_called(*args, **kwargs):
        pid_calls.append((args, kwargs))
        return "alive"

    def pane_fn(pane_id):
        pane_calls.append(pane_id)
        return "alive"

    queue = TaskQueue(tmp_db)
    # Even when lease_expires_at is in the future (4600) and dispatch_target starts with pid:,
    # a pane-mapped worker stays on the exact existing pane path (times out at 2700).
    _insert_dispatcher_row(
        queue, "pane-worker",
        dispatched_at=1000.0,
        heartbeat_at=None,
        lease_expires_at=4600.0,
        dispatch_target="pid:4242",
        task_type="implement",
        pid_identity={"pid": 4242, "pgid": 4242, "start_time": 123456},
    )
    app = create_app(
        tmp_db, pane_map={"implementer": "%55"},
        pane_liveness_fn=pane_fn,
        pid_liveness_fn=fail_if_pid_called,
        timeout_seconds=900, alive_timeout_multiplier=3,
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app):
        # At 922s: pane alive -> multiplier (2700s) -> not timed out
        early = app.state.watchdog_tick(now=1922.0)
        assert early["timed_out"] == []
        # At 2700s: pane path times out at effective_timeout=2700 (lease does not alter pane path)
        at_mult = app.state.watchdog_tick(now=3700.0)
        assert at_mult["timed_out"] == ["pane-worker"]

    assert pane_calls == ["%55", "%55"]
    assert pid_calls == []


def test_bind_dispatch_target_persists_and_record_dispatch_clears_pid_identity(tmp_db, monkeypatch):
    """Queue persists pid_identity with bind_dispatch_target and clears it on retry."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(task_id="t-ident", task_type="implement",
                              description="work", branch="main"))
    queue.dequeue(role="implementer", claim_source="dispatcher")
    queue.record_dispatch("t-ident", channel="gemini_cli", agent="gemini",
                          target="gemini:pending", lease_owner="gemini:pending",
                          lease_seconds=3600)
    queue.bind_dispatch_target(
        "t-ident", target="pid:54321", lease_owner="gemini:pid:54321",
        pid_identity={"pid": 54321, "pgid": 54321, "start_time": 777888},
    )
    rows = queue.list_in_progress_with_activity()
    assert len(rows) == 1
    assert rows[0]["context"]["dispatch_pid_identity"] == {
        "pid": 54321, "pgid": 54321, "start_time": 777888,
    }

    # Re-dispatch (attempt 2) clears prior attempt's pid identity
    queue.record_dispatch("t-ident", channel="gemini_cli", agent="gemini",
                          target="gemini:pending", lease_owner="gemini:pending",
                          lease_seconds=3600)
    rows2 = queue.list_in_progress_with_activity()
    assert "dispatch_pid_identity" not in rows2[0]["context"]


def test_dispatch_pid_identity_reserved_at_http_admission(tmp_db, monkeypatch):
    """Clients cannot forge server-owned dispatch_pid_identity at HTTP enqueue."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    app = create_app(tmp_db, pane_map={}, watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app) as client:
        resp = client.post("/tasks", json={
            "task_id": "forged-pid-ident",
            "task_type": "implement",
            "description": "work",
            "branch": "main",
            "context": {
                "dispatch_pid_identity": {"pid": 1, "pgid": 1, "start_time": 0},
            },
        })
    assert resp.status_code == 422
    assert resp.json()["detail"] == "reserved_context_key:dispatch_pid_identity"


def test_script_test_path_unchanged_and_never_calls_pid_liveness(tmp_db, tmp_path, monkeypatch):
    """Script-test path stays byte-identical and never consults pid_liveness_fn."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    pid_calls = []

    def spy_pid(*args, **kwargs):
        pid_calls.append((args, kwargs))
        return "alive"

    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(task_id="script-1267", task_type="test",
                              description="script test", branch="main"))
    with sqlite3.connect(tmp_db) as conn:
        conn.execute(
            "UPDATE tasks SET status='in_progress', claim_source='dispatcher', "
            "last_activity_at=1000, dispatched_at=1000, lease_expires_at=99999, "
            "dispatch_agent='script', dispatch_target='script_tester' "
            "WHERE task_id='script-1267'"
        )
    queue.patch_context("script-1267", {
        "script_test_timeout_s": 1200, "script_test_rerun_budget_s": 900,
    })
    app = create_app(
        tmp_db, pane_map={}, timeout_seconds=900, pid_liveness_fn=spy_pid,
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app):
        assert app.state.watchdog_tick(now=1000 + 3001)["timed_out"] == []
        assert app.state.watchdog_tick(now=1000 + 3901)["timed_out"] == ["script-1267"]
    assert pid_calls == []


def test_pid_liveness_hidepid_different_uid_treated_as_dead(monkeypatch):
    """On Linux hidepid=1, a PID reused by another UID raises PermissionError on stat
    while /proc/<pid> is owned by another UID — must be treated as dead, not unknown."""
    real_open = open

    def fake_open(path, *args, **kwargs):
        if path == "/proc/4242/stat":
            raise PermissionError("EACCES")
        return real_open(path, *args, **kwargs)

    class _FakeStat:
        st_uid = os.getuid() + 1

    real_stat = os.stat

    def fake_stat(path, *args, **kwargs):
        if path == "/proc/4242":
            return _FakeStat()
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)
    monkeypatch.setattr(os, "stat", fake_stat)
    monkeypatch.setattr(server_module, "_proc_root_readable", lambda _root="/proc": True)
    assert _pid_liveness(4242, expected_pgid=4242, expected_start_time=123456) == "dead"


def test_pid_liveness_exception_falls_back_to_multiplier_without_lease_immunity(
    tmp_db, monkeypatch, caplog
):
    """An exception from pid_liveness_fn logs and applies the conservative multiplier
    (matching pane_liveness_fn), without granting indefinite lease immunity."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")

    def boom(*args, **kwargs):
        raise RuntimeError("proc probe crashed")

    queue = TaskQueue(tmp_db)
    _insert_dispatcher_row(
        queue, "pid-boom",
        dispatched_at=1000.0,
        heartbeat_at=None,
        lease_expires_at=4600.0,
        dispatch_target="pid:7780",
        pid_identity={"pid": 7780, "pgid": 7780, "start_time": 123456},
    )
    app = create_app(
        tmp_db, pane_map={}, timeout_seconds=900, alive_timeout_multiplier=3,
        pid_liveness_fn=boom,
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app):
        assert app.state.watchdog_tick(now=1922.0)["timed_out"] == []
        assert "dispatcher pid liveness failed" in caplog.text
        assert app.state.watchdog_tick(now=3700.0)["timed_out"] == ["pid-boom"]


def test_dispatcher_spawn_captures_and_binds_pid_identity(tmp_db, tmp_path, monkeypatch):
    """Dispatcher spawn captures /proc/<pid>/stat identity and persists it via bind_dispatch_target."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setattr(server_module, "_WORKTREE_SYNC_DISABLED", True)
    monkeypatch.setattr(server_module, "_ensure_role_protocol", lambda *a, **k: True)
    monkeypatch.setattr(server_module, "codex_session_for_cwd", lambda *a: "")
    monkeypatch.setattr(server_module, "codex_context_exceeds_cap", lambda *a, **k: (False, {}))
    monkeypatch.setattr(server_module, "claude_context_exceeds_cap", lambda *a, **k: (False, {}))
    monkeypatch.setattr(server_module, "agy_conversation_size", lambda *a, **k: (0, None))
    state_path = tmp_path / "state.json"
    state_path.write_text(json.dumps({}))

    proc_root = tmp_path / "proc"
    _write_fake_stat(proc_root, 61234, comm="codex", state="S", pgid=61234, start_time=888777)
    monkeypatch.setattr(server_module, "_PROC_ROOT", str(proc_root))

    bound_identities = []
    real_bind = TaskQueue.bind_dispatch_target

    def spy_bind(self, *args, **kwargs):
        bound_identities.append(kwargs.get("pid_identity"))
        return real_bind(self, *args, **kwargs)

    class _FakeProc:
        pid = 61234
        returncode = None
        stdin = None

        async def wait(self):
            self.returncode = 0
            return 0

        def kill(self):
            self.returncode = -9

    async def fake_spawn(*cmd, **kwargs):
        return _FakeProc()

    monkeypatch.setattr(TaskQueue, "bind_dispatch_target", spy_bind)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr("agent_crew.memory_delivery.prove_delivery", lambda *a, **k: {"state": "ok"})

    app = create_app(
        tmp_db, project="athena", pane_map={},
        worktree_map={"implementer": str(tmp_path), "reviewer": str(tmp_path), "tester": str(tmp_path)},
        state_path=str(state_path),
        watchdog_disabled=True, anomaly_disabled=True,
        coordinator_notify_fn=lambda _: True,
    )
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(
        task_id="spawn-ident", task_type="implement", description="work",
        branch="agent/1267", project="athena",
    ))
    claim = queue.dequeue(role="implementer", agent="codex",
                          claimed_via="dispatcher", claim_source="dispatcher")
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(claim, "implementer"))

    assert bound_identities == [{"pid": 61234, "pgid": 61234, "start_time": 888777}]
    assert queue.get_task("spawn-ident").context["dispatch_pid_identity"] == {
        "pid": 61234, "pgid": 61234, "start_time": 888777,
    }

