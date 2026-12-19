"""#1267: Watchdog process liveness for headless ``pid:<n>`` dispatcher workers.

Attack surface & invariants verified here:
1. Alive PID (exists, non-zombie, matching recorded start_time, pgid, boot_id,
   pid_ns, and dispatch_attempt) gets ``alive_timeout_multiplier`` and is NEVER
   timed out before ``lease_expires_at``.
2. Dead PID (missing in readable /proc, zombie Z/X/x, captured dead state, or
   exited child handle) gets NO multiplier and is NOT protected by
   ``lease_expires_at`` — times out at base timeout.
3. Reused / rebooted / cross-namespace PID (start_time mismatch, pgid mismatch,
   boot_id mismatch after reboot, pid_ns mismatch, or different-uid hidepid
   process) is proven dead — NEVER gets multiplier or lease protection.
4. Actual bound target precedence (Finding 1): explicit ``pid:<n>`` targets
   ALWAYS use PID identity/lease even when ``pane_map`` maps the same role,
   never inherit unrelated dead/alive pane status, and parallel headless rows
   never supersede each other by role alone. Genuine pane rows retain
   byte-identical pane liveness & same-pane supersession, and script-test path
   remains unchanged.
5. Unproven identity / transient capture failure (Finding 2): distinguishes
   proven dead/mismatch from unproven identity; spawn capture failure persists
   ``state="unreadable"`` instead of erasing identity; recovers verified
   identity ONLY from a trusted live current-attempt child handle (never learns
   ownership from an arbitrary PID); across restart or with partial/stale
   identity stays strictly bounded as ``unknown`` (multiplier + warning, NO
   lease immunity, NO DB mutation).
6. Dispatcher spawn records attempt- and namespace-bound ``dispatch_pid_identity``
   atomically with ``dispatch_target='pid:<n>'``; retry clears it; HTTP
   admission rejects client-forged ``dispatch_pid_identity``.
"""

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
from functools import partial
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import agent_crew.server as server_module
from agent_crew.protocol import TaskRequest
from agent_crew.queue import DispatchChanged, TaskQueue
from agent_crew.server import (
    _DispatchSlot,
    _capture_pid_identity,
    _parse_pid_target,
    _pid_liveness,
    create_app,
)

DEFAULT_BOOT_ID = "11111111-2222-3333-4444-555555555555"
DEFAULT_PID_NS = "pid:[4026531836]"


def _init_fake_proc(
    proc_root,
    *,
    boot_id: str | None = DEFAULT_BOOT_ID,
    pid_ns: str | None = DEFAULT_PID_NS,
) -> None:
    """Create a fake Linux procfs root with optional boot_id and pid namespace."""
    proc_root.mkdir(parents=True, exist_ok=True)
    if boot_id is not None:
        boot_path = proc_root / "sys" / "kernel" / "random" / "boot_id"
        boot_path.parent.mkdir(parents=True, exist_ok=True)
        boot_path.write_text(f"{boot_id}\n")
    if pid_ns is not None:
        ns_path = proc_root / "self" / "ns" / "pid"
        ns_path.parent.mkdir(parents=True, exist_ok=True)
        ns_path.write_text(f"{pid_ns}\n")


def _write_fake_stat(
    proc_root,
    pid: int,
    *,
    comm: str = "agy",
    state: str = "S",
    ppid: int = 1,
    pgid: int | None = None,
    start_time: int = 500000,
    boot_id: str | None = DEFAULT_BOOT_ID,
    pid_ns: str | None = DEFAULT_PID_NS,
) -> None:
    """Create a realistic Linux ``<proc_root>/<pid>/stat`` file (and boot/ns)."""
    _init_fake_proc(proc_root, boot_id=boot_id, pid_ns=pid_ns)
    pgrp = pid if pgid is None else pgid
    # Fields after '(comm)':
    # 0:state 1:ppid 2:pgrp 3:session 4..18:15 zeros 19:starttime 20..22:extra
    tail = [state, str(ppid), str(pgrp), str(pgrp)] + ["0"] * 15 + [str(start_time), "0", "0"]
    proc_dir = proc_root / str(pid)
    proc_dir.mkdir(parents=True, exist_ok=True)
    (proc_dir / "stat").write_text(f"{pid} ({comm}) " + " ".join(tail) + "\n")


def _verified_identity(
    pid: int,
    *,
    pgid: int | None = None,
    start_time: int = 123456,
    boot_id: str = DEFAULT_BOOT_ID,
    pid_ns: str = DEFAULT_PID_NS,
    attempt: int = 1,
) -> dict:
    return {
        "pid": pid,
        "pgid": pid if pgid is None else pgid,
        "start_time": start_time,
        "boot_id": boot_id,
        "pid_ns": pid_ns,
        "attempt": attempt,
        "state": "verified",
    }


def _insert_dispatcher_row(
    queue: TaskQueue,
    task_id: str,
    *,
    dispatched_at: float = 1000.0,
    heartbeat_at: float | None = None,
    lease_expires_at: float | None = 4600.0,
    dispatch_target: str = "pid:4242",
    dispatch_pane_id: str = "",
    dispatch_agent: str = "gemini",
    dispatch_attempt: int | None = 1,
    task_type: str = "implement",
    pid_identity: dict | None = None,
    extra_context: dict | None = None,
) -> None:
    queue.enqueue(TaskRequest(
        task_id=task_id, task_type=task_type,
        description="headless worker task", branch="main",
    ))
    ctx = dict(extra_context or {})
    if pid_identity is not None:
        ctx["dispatch_pid_identity"] = pid_identity
    with sqlite3.connect(queue._db_path) as conn:
        conn.execute(
            "UPDATE tasks SET status='in_progress', claim_source='dispatcher', "
            "last_activity_at=?, dispatched_at=?, last_heartbeat_at=?, "
            "dispatch_agent=?, dispatch_channel='gemini_cli', "
            "dispatch_target=?, dispatch_pane_id=?, dispatch_attempt=?, "
            "lease_owner=?, lease_expires_at=?, context=? "
            "WHERE task_id=?",
            (
                dispatched_at, dispatched_at, heartbeat_at,
                dispatch_agent, dispatch_target, dispatch_pane_id, dispatch_attempt,
                f"{dispatch_agent}:{dispatch_target}",
                lease_expires_at, json.dumps(ctx), task_id,
            ),
        )


def _proc_pid_liveness(proc_root):
    def _fn(
        pid,
        *,
        expected_pgid=None,
        expected_start_time=None,
        expected_boot_id=None,
        expected_pid_ns=None,
        identity_state=None,
    ):
        return _pid_liveness(
            pid,
            expected_pgid=expected_pgid,
            expected_start_time=expected_start_time,
            expected_boot_id=expected_boot_id,
            expected_pid_ns=expected_pid_ns,
            identity_state=identity_state,
            proc_root=str(proc_root),
        )

    return _fn


# ── Unit tests for the pid-liveness predicate directly ─────────────────────


def test_parse_pid_target_strict():
    assert _parse_pid_target("pid:12345") == 12345
    assert _parse_pid_target("pid:1") == 1
    for bad in ("", None, 123, "%1", "script_tester", "gemini:pending",
                "pid:", "pid:0", "pid:-5", "pid:12a", "pid:12 3", "pid:123:456"):
        assert _parse_pid_target(bad) is None


def test_pid_liveness_predicate_alive_dead_reused_zombie_boot_ns_unproven(tmp_path):
    proc_root = tmp_path / "proc"
    _write_fake_stat(proc_root, 4242, comm="agy (worker ) v2", state="S", pgid=4242, start_time=987654)
    _write_fake_stat(proc_root, 4243, comm="agy", state="Z", pgid=4243, start_time=111111)
    _write_fake_stat(proc_root, 4244, comm="agy", state="X", pgid=4244, start_time=222222)

    # Full matching identity (even with tricky comm containing parens/spaces) -> alive
    assert _pid_liveness(
        4242,
        expected_pgid=4242,
        expected_start_time=987654,
        expected_boot_id=DEFAULT_BOOT_ID,
        expected_pid_ns=DEFAULT_PID_NS,
        identity_state="verified",
        proc_root=str(proc_root),
    ) == "alive"
    # Dead: process not present in readable procfs
    assert _pid_liveness(
        9999,
        expected_pgid=9999,
        expected_start_time=987654,
        expected_boot_id=DEFAULT_BOOT_ID,
        expected_pid_ns=DEFAULT_PID_NS,
        proc_root=str(proc_root),
    ) == "dead"
    # Dead: zombie ('Z') or dead ('X') process even when all fields match
    assert _pid_liveness(
        4243,
        expected_pgid=4243,
        expected_start_time=111111,
        expected_boot_id=DEFAULT_BOOT_ID,
        expected_pid_ns=DEFAULT_PID_NS,
        proc_root=str(proc_root),
    ) == "dead"
    assert _pid_liveness(
        4244,
        expected_pgid=4244,
        expected_start_time=222222,
        expected_boot_id=DEFAULT_BOOT_ID,
        expected_pid_ns=DEFAULT_PID_NS,
        proc_root=str(proc_root),
    ) == "dead"
    # Reused PID: start_time mismatch -> dead
    assert _pid_liveness(
        4242,
        expected_pgid=4242,
        expected_start_time=987655,
        expected_boot_id=DEFAULT_BOOT_ID,
        expected_pid_ns=DEFAULT_PID_NS,
        proc_root=str(proc_root),
    ) == "dead"
    # Reused PID: pgid mismatch -> dead
    assert _pid_liveness(
        4242,
        expected_pgid=9999,
        expected_start_time=987654,
        expected_boot_id=DEFAULT_BOOT_ID,
        expected_pid_ns=DEFAULT_PID_NS,
        proc_root=str(proc_root),
    ) == "dead"
    # Reboot: boot_id mismatch even with identical pid/pgid/start_time -> dead
    assert _pid_liveness(
        4242,
        expected_pgid=4242,
        expected_start_time=987654,
        expected_boot_id="99999999-aaaa-bbbb-cccc-dddddddddddd",
        expected_pid_ns=DEFAULT_PID_NS,
        proc_root=str(proc_root),
    ) == "dead"
    # PID namespace change: pid_ns mismatch -> dead
    assert _pid_liveness(
        4242,
        expected_pgid=4242,
        expected_start_time=987654,
        expected_boot_id=DEFAULT_BOOT_ID,
        expected_pid_ns="pid:[9999999999]",
        proc_root=str(proc_root),
    ) == "dead"
    # Unproven / partial identity (no mismatch proven, process exists) -> unknown, NEVER alive
    assert _pid_liveness(
        4242,
        expected_pgid=4242,
        expected_start_time=None,
        expected_boot_id=DEFAULT_BOOT_ID,
        expected_pid_ns=DEFAULT_PID_NS,
        proc_root=str(proc_root),
    ) == "unknown"
    assert _pid_liveness(
        4242,
        expected_pgid=4242,
        expected_start_time=987654,
        expected_boot_id=None,
        expected_pid_ns=None,
        proc_root=str(proc_root),
    ) == "unknown"
    assert _pid_liveness(
        4242,
        expected_pgid=None,
        expected_start_time=None,
        identity_state="unreadable",
        proc_root=str(proc_root),
    ) == "unknown"
    # Captured dead state -> dead even if PID exists now
    assert _pid_liveness(
        4242,
        identity_state="dead",
        proc_root=str(proc_root),
    ) == "dead"
    # Boolean values must never pass int checks (True == 1 in Python)
    _write_fake_stat(proc_root, 1, comm="init", state="S", pgid=1, start_time=1)
    assert _pid_liveness(
        1,
        expected_pgid=True,  # type: ignore[arg-type]
        expected_start_time=True,  # type: ignore[arg-type]
        expected_boot_id=DEFAULT_BOOT_ID,
        expected_pid_ns=DEFAULT_PID_NS,
        proc_root=str(proc_root),
    ) == "unknown"
    assert _pid_liveness(
        True,  # type: ignore[arg-type]
        expected_pgid=1,
        expected_start_time=1,
        expected_boot_id=DEFAULT_BOOT_ID,
        expected_pid_ns=DEFAULT_PID_NS,
        proc_root=str(proc_root),
    ) == "dead"
    # Invalid PIDs -> dead
    assert _pid_liveness(0, expected_pgid=1, expected_start_time=1,
                         proc_root=str(proc_root)) == "dead"
    assert _pid_liveness(-1, expected_pgid=1, expected_start_time=1,
                         proc_root=str(proc_root)) == "dead"


def test_pid_liveness_unreadable_proc_returns_unknown(tmp_path, monkeypatch):
    # Missing /proc mount -> unknown
    missing_root = tmp_path / "no_proc"
    assert _pid_liveness(
        4242,
        expected_pgid=4242,
        expected_start_time=987654,
        expected_boot_id=DEFAULT_BOOT_ID,
        expected_pid_ns=DEFAULT_PID_NS,
        proc_root=str(missing_root),
    ) == "unknown"

    # Malformed stat file -> unknown
    proc_root = tmp_path / "proc"
    _init_fake_proc(proc_root)
    (proc_root / "4242").mkdir(parents=True)
    (proc_root / "4242" / "stat").write_text("corrupted-without-parens")
    assert _pid_liveness(
        4242,
        expected_pgid=4242,
        expected_start_time=987654,
        expected_boot_id=DEFAULT_BOOT_ID,
        expected_pid_ns=DEFAULT_PID_NS,
        proc_root=str(proc_root),
    ) == "unknown"

    # PermissionError reading /proc/<pid>/stat -> unknown (even if expected_start_time is None)
    def deny_open(*args, **kwargs):
        raise PermissionError("EACCES")

    monkeypatch.setattr("builtins.open", deny_open)
    assert _pid_liveness(4242, expected_pgid=None, expected_start_time=None,
                         proc_root=str(proc_root)) == "unknown"


@pytest.mark.skipif(sys.platform != "linux", reason="/proc is Linux-specific")
def test_real_subprocess_capture_and_liveness():
    """End-to-end against real Linux /proc: alive -> reused/reboot mismatch -> dead."""
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    try:
        ident = _capture_pid_identity(proc.pid, attempt=1)
        assert ident is not None
        assert ident["state"] == "verified"
        assert ident["pid"] == proc.pid
        assert ident["pgid"] == proc.pid
        assert isinstance(ident["start_time"], int) and ident["start_time"] >= 0
        assert isinstance(ident["boot_id"], str) and len(ident["boot_id"]) > 0
        assert isinstance(ident["pid_ns"], str) and ident["pid_ns"].startswith("pid:")
        assert ident["attempt"] == 1

        # Live process matches its captured identity
        assert _pid_liveness(
            proc.pid,
            expected_pgid=ident["pgid"],
            expected_start_time=ident["start_time"],
            expected_boot_id=ident["boot_id"],
            expected_pid_ns=ident["pid_ns"],
            identity_state=ident["state"],
        ) == "alive"
        # Simulated PID reuse (wrong start_time) -> dead
        assert _pid_liveness(
            proc.pid,
            expected_pgid=ident["pgid"],
            expected_start_time=ident["start_time"] + 1,
            expected_boot_id=ident["boot_id"],
            expected_pid_ns=ident["pid_ns"],
        ) == "dead"
        # Simulated pgid mismatch -> dead
        assert _pid_liveness(
            proc.pid,
            expected_pgid=ident["pgid"] + 1,
            expected_start_time=ident["start_time"],
            expected_boot_id=ident["boot_id"],
            expected_pid_ns=ident["pid_ns"],
        ) == "dead"
        # Simulated reboot (wrong boot_id) -> dead
        assert _pid_liveness(
            proc.pid,
            expected_pgid=ident["pgid"],
            expected_start_time=ident["start_time"],
            expected_boot_id="00000000-0000-0000-0000-000000000000",
            expected_pid_ns=ident["pid_ns"],
        ) == "dead"
        # Simulated PID namespace mismatch -> dead
        assert _pid_liveness(
            proc.pid,
            expected_pgid=ident["pgid"],
            expected_start_time=ident["start_time"],
            expected_boot_id=ident["boot_id"],
            expected_pid_ns="pid:[0]",
        ) == "dead"
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    # After exit + reap -> dead
    assert _pid_liveness(
        proc.pid,
        expected_pgid=ident["pgid"],
        expected_start_time=ident["start_time"],
        expected_boot_id=ident["boot_id"],
        expected_pid_ns=ident["pid_ns"],
    ) == "dead"


# ── Watchdog integration tests (Done criteria 1a, 1b, 1c, 1d + lease + /proc) ─


def test_1a_live_case_alive_pid_idle_922s_not_timed_out(tmp_db, tmp_path, monkeypatch):
    """Done criterion 1(a) & live 8114 case: pid alive, idle 922s, base 900 -> not timed out."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    proc_root = tmp_path / "proc"
    _write_fake_stat(proc_root, 7777, comm="agy", state="S", pgid=7777, start_time=123456)

    queue = TaskQueue(tmp_db)
    _insert_dispatcher_row(
        queue, "live-8114",
        dispatched_at=1000.0,
        heartbeat_at=3341.0,
        lease_expires_at=4600.0,
        dispatch_target="pid:7777",
        pid_identity=_verified_identity(7777, start_time=123456),
    )
    app = create_app(
        tmp_db, pane_map={}, timeout_seconds=900, alive_timeout_multiplier=3,
        pid_liveness_fn=_proc_pid_liveness(proc_root),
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
    _insert_dispatcher_row(
        queue, "hung-alive",
        dispatched_at=1000.0,
        heartbeat_at=None,
        lease_expires_at=4600.0,
        dispatch_target="pid:7778",
        pid_identity=_verified_identity(7778, start_time=222222),
    )
    app = create_app(
        tmp_db, pane_map={}, timeout_seconds=900, alive_timeout_multiplier=3,
        pid_liveness_fn=_proc_pid_liveness(proc_root),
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
    _init_fake_proc(proc_root)  # readable procfs, pid 8888 does not exist

    queue = TaskQueue(tmp_db)
    _insert_dispatcher_row(
        queue, "dead-pid",
        dispatched_at=1000.0,
        heartbeat_at=None,
        lease_expires_at=4600.0,  # lease still in future, must NOT protect dead process
        dispatch_target="pid:8888",
        pid_identity=_verified_identity(8888, start_time=333333),
    )
    app = create_app(
        tmp_db, pane_map={}, timeout_seconds=900, alive_timeout_multiplier=3,
        pid_liveness_fn=_proc_pid_liveness(proc_root),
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
    "boot_id_mismatch",
    "pid_ns_mismatch",
    "captured_dead_state",
    "partial_with_start_time_mismatch",
])
def test_1c_proven_reused_or_dead_pid_never_gets_multiplier_or_lease_protection(
    tmp_db, tmp_path, monkeypatch, case
):
    """Done criterion 1(c): proven dead/reused/rebooted PID -> dead at base timeout 900s."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    proc_root = tmp_path / "proc"
    if case == "zombie_process":
        _write_fake_stat(proc_root, 9001, comm="agy", state="Z", pgid=9001, start_time=444444)
        ident = _verified_identity(9001, start_time=444444)
    elif case == "start_time_mismatch":
        _write_fake_stat(proc_root, 9001, comm="other", state="S", pgid=9001, start_time=999999)
        ident = _verified_identity(9001, start_time=444444)
    elif case == "pgid_mismatch":
        _write_fake_stat(proc_root, 9001, comm="other", state="S", pgid=5555, start_time=444444)
        ident = _verified_identity(9001, start_time=444444)
    elif case == "boot_id_mismatch":
        _write_fake_stat(proc_root, 9001, comm="other", state="S", pgid=9001, start_time=444444,
                         boot_id="aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
        ident = _verified_identity(9001, start_time=444444, boot_id=DEFAULT_BOOT_ID)
    elif case == "pid_ns_mismatch":
        _write_fake_stat(proc_root, 9001, comm="other", state="S", pgid=9001, start_time=444444,
                         pid_ns="pid:[9999999999]")
        ident = _verified_identity(9001, start_time=444444, pid_ns=DEFAULT_PID_NS)
    elif case == "captured_dead_state":
        _write_fake_stat(proc_root, 9001, comm="reused", state="S", pgid=9001, start_time=444444)
        ident = {"pid": 9001, "attempt": 1, "state": "dead",
                 "boot_id": DEFAULT_BOOT_ID, "pid_ns": DEFAULT_PID_NS}
    else:  # partial_with_start_time_mismatch
        _write_fake_stat(proc_root, 9001, comm="other", state="S", pgid=9001, start_time=999999)
        ident = {"pid": 9001, "start_time": 444444, "attempt": 1}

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
        pid_liveness_fn=_proc_pid_liveness(proc_root),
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
        pid_identity=_verified_identity(7779, start_time=123456),
    )
    app = create_app(
        tmp_db, pane_map={}, timeout_seconds=900, alive_timeout_multiplier=3,
        pid_liveness_fn=_proc_pid_liveness(missing_proc),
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


@pytest.mark.parametrize("binding", [
    ("explicit_target", "%55", ""),
    ("explicit_pane_id", "", "%55"),
    ("inferred_unbound", "", ""),
])
def test_1d_genuine_pane_path_unchanged_and_never_calls_pid_liveness(
    tmp_db, monkeypatch, binding
):
    """Done criterion 1(d): genuine pane rows use pane_liveness_fn identically and
    never consult pid_liveness_fn (lease does not alter pane timeout)."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    label, target, pane_col = binding
    pid_calls = []
    pane_calls = []

    def fail_if_pid_called(*args, **kwargs):
        pid_calls.append((args, kwargs))
        return "alive"

    def pane_fn(pane_id):
        pane_calls.append(pane_id)
        return "alive"

    queue = TaskQueue(tmp_db)
    _insert_dispatcher_row(
        queue, f"pane-{label}",
        dispatched_at=1000.0,
        heartbeat_at=None,
        lease_expires_at=4600.0,
        dispatch_target=target,
        dispatch_pane_id=pane_col,
        task_type="implement",
        pid_identity=None,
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
        assert at_mult["timed_out"] == [f"pane-{label}"]

    assert pane_calls == ["%55", "%55"]
    assert pid_calls == []


# ── Finding 1: actual bound target precedence & mixed pane/headless config ───


def test_finding1_mixed_dead_unrelated_pane_does_not_timeout_live_pid(
    tmp_db, tmp_path, monkeypatch
):
    """Counterexample 1: live pid:<n> with pane_map implementer=%55 pointing to
    an unrelated dead pane MUST use PID liveness, not base timeout from the dead pane."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    proc_root = tmp_path / "proc"
    _write_fake_stat(proc_root, 4242, comm="agy", state="S", pgid=4242, start_time=123456)
    pane_calls = []

    def dead_pane(pane_id):
        pane_calls.append(pane_id)
        return "dead"

    queue = TaskQueue(tmp_db)
    _insert_dispatcher_row(
        queue, "mixed-dead-pane",
        dispatched_at=1000.0,
        heartbeat_at=None,
        lease_expires_at=4600.0,
        dispatch_target="pid:4242",
        dispatch_pane_id="%55",  # even a stale dispatch_pane_id must not override pid:4242
        task_type="implement",
        pid_identity=_verified_identity(4242, start_time=123456),
    )
    app = create_app(
        tmp_db, pane_map={"implementer": "%55"},
        pane_liveness_fn=dead_pane,
        pid_liveness_fn=_proc_pid_liveness(proc_root),
        timeout_seconds=900, alive_timeout_multiplier=3,
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app):
        actions = app.state.watchdog_tick(now=1922.0)

    assert actions["timed_out"] == []
    assert queue.get_task_status("mixed-dead-pane") == "in_progress"
    assert pane_calls == []


def test_finding1_mixed_alive_unrelated_pane_does_not_bypass_pid_lease(
    tmp_db, tmp_path, monkeypatch
):
    """Counterexample 2: live pid:<n> with pane_map implementer=%55 pointing to
    an alive pane MUST still get PID lease protection past idle=2700 until lease=4600."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    proc_root = tmp_path / "proc"
    _write_fake_stat(proc_root, 4242, comm="agy", state="S", pgid=4242, start_time=123456)
    pane_calls = []

    def alive_pane(pane_id):
        pane_calls.append(pane_id)
        return "alive"

    queue = TaskQueue(tmp_db)
    _insert_dispatcher_row(
        queue, "mixed-alive-pane",
        dispatched_at=1000.0,
        heartbeat_at=None,
        lease_expires_at=4600.0,
        dispatch_target="pid:4242",
        task_type="implement",
        pid_identity=_verified_identity(4242, start_time=123456),
    )
    app = create_app(
        tmp_db, pane_map={"implementer": "%55"},
        pane_liveness_fn=alive_pane,
        pid_liveness_fn=_proc_pid_liveness(proc_root),
        timeout_seconds=900, alive_timeout_multiplier=3,
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app):
        # At idle=2700 (now=3700 < lease=4600): protected by live PID lease!
        before_lease = app.state.watchdog_tick(now=3700.0)
        assert before_lease["timed_out"] == []
        assert queue.get_task_status("mixed-alive-pane") == "in_progress"

        # At lease end (4600): bounded and timed out
        at_lease = app.state.watchdog_tick(now=4600.0)
        assert at_lease["timed_out"] == ["mixed-alive-pane"]

    assert pane_calls == []


def test_finding1_parallel_headless_tasks_same_role_never_supersede_each_other(
    tmp_db, tmp_path, monkeypatch
):
    """Counterexample 3: unrelated parallel headless tasks on the same role/agent
    with pane_map configured MUST NEVER supersede each other by role alone."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    proc_root = tmp_path / "proc"
    _write_fake_stat(proc_root, 4242, comm="agy", state="S", pgid=4242, start_time=123456)
    _write_fake_stat(proc_root, 4243, comm="agy", state="S", pgid=4243, start_time=123999)

    queue = TaskQueue(tmp_db)
    _insert_dispatcher_row(
        queue, "slot-1",
        dispatched_at=1000.0,
        lease_expires_at=4600.0,
        dispatch_target="pid:4242",
        dispatch_agent="gemini",
        task_type="implement",
        pid_identity=_verified_identity(4242, start_time=123456),
    )
    _insert_dispatcher_row(
        queue, "slot-2",
        dispatched_at=1100.0,
        lease_expires_at=4700.0,
        dispatch_target="pid:4243",
        dispatch_agent="gemini",
        task_type="implement",
        pid_identity=_verified_identity(4243, start_time=123999),
    )
    app = create_app(
        tmp_db, pane_map={"implementer": "%55"},
        pane_liveness_fn=lambda _: "alive",
        pid_liveness_fn=_proc_pid_liveness(proc_root),
        timeout_seconds=900, alive_timeout_multiplier=3,
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app):
        actions = app.state.watchdog_tick(now=1922.0)

    assert actions["timed_out"] == []
    assert queue.get_task_status("slot-1") == "in_progress"
    assert queue.get_task_status("slot-2") == "in_progress"
    assert queue.later_dispatcher_tasks_same_role("slot-1") == []


def test_finding1_pane_supersession_ignores_headless_and_other_pane_but_reaps_same_pane(
    tmp_db, tmp_path, monkeypatch
):
    """Mixed pane + headless: a newer headless pid:<n> or another pane NEVER
    supersedes a genuine pane task; a newer task on the SAME pane still does."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    proc_root = tmp_path / "proc"
    _write_fake_stat(proc_root, 5001, comm="agy", state="S", pgid=5001, start_time=111111)

    queue = TaskQueue(tmp_db)
    _insert_dispatcher_row(
        queue, "pane-old",
        dispatched_at=1000.0,
        lease_expires_at=4600.0,
        dispatch_target="%55",
        dispatch_agent="gemini",
        task_type="implement",
        pid_identity=None,
    )
    _insert_dispatcher_row(
        queue, "headless-later",
        dispatched_at=1100.0,
        lease_expires_at=4700.0,
        dispatch_target="pid:5001",
        dispatch_agent="gemini",
        task_type="implement",
        pid_identity=_verified_identity(5001, start_time=111111),
    )
    _insert_dispatcher_row(
        queue, "other-pane-later",
        dispatched_at=1150.0,
        lease_expires_at=4750.0,
        dispatch_target="%99",
        dispatch_agent="gemini",
        task_type="implement",
        pid_identity=None,
    )
    app = create_app(
        tmp_db, pane_map={"implementer": "%55"},
        pane_liveness_fn=lambda _: "alive",
        pid_liveness_fn=_proc_pid_liveness(proc_root),
        timeout_seconds=900, alive_timeout_multiplier=3,
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app):
        first = app.state.watchdog_tick(now=1200.0)
        assert first["timed_out"] == []
        assert queue.get_task_status("pane-old") == "in_progress"

        # Now launch a genuine successor on the SAME pane %55 -> supersedes pane-old only
        _insert_dispatcher_row(
            queue, "same-pane-later",
            dispatched_at=1250.0,
            lease_expires_at=4850.0,
            dispatch_target="%55",
            dispatch_agent="gemini",
            task_type="implement",
            pid_identity=None,
        )
        second = app.state.watchdog_tick(now=1300.0)

    assert second["timed_out"] == ["pane-old"]
    assert queue.get_task("pane-old").error_info["reason"] == "watchdog_dispatcher_superseded"
    assert queue.get_task("pane-old").error_info["later_task_id"] == "same-pane-later"
    assert queue.get_task_status("headless-later") == "in_progress"
    assert queue.get_task_status("same-pane-later") == "in_progress"


# ── Finding 2: capture failure recovery, partial/stale/reboot/restart ────────


def test_finding2_spawn_capture_failure_then_readable_same_child_recovers_via_trusted_handle(
    tmp_db, tmp_path, monkeypatch
):
    """Transient unreadable /proc at spawn persists state='unreadable' (not removed);
    when /proc becomes readable while the exact same child is still running in
    active_dispatch_processes, watchdog recovers verified identity, restores lease
    protection, and persists it for future restarts."""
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

    # Start with unreadable/missing /proc during spawn
    proc_root = tmp_path / "proc"
    monkeypatch.setattr(server_module, "_PROC_ROOT", str(proc_root))

    class _FakeProc:
        pid = 61235
        returncode = None
        stdin = None

        def __init__(self, release_ev):
            self._release_ev = release_ev

        async def wait(self):
            await self._release_ev.wait()
            self.returncode = 0
            return 0

        def kill(self):
            self.returncode = -9

    app = create_app(
        tmp_db, project="athena", pane_map={},
        worktree_map={"implementer": str(tmp_path), "reviewer": str(tmp_path), "tester": str(tmp_path)},
        state_path=str(state_path),
        timeout_seconds=900, alive_timeout_multiplier=3,
        watchdog_disabled=True, anomaly_disabled=True,
        coordinator_notify_fn=lambda _: True,
    )
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(
        task_id="recover-child", task_type="implement", description="work",
        branch="agent/1267", project="athena",
    ))
    claim = queue.dequeue(role="implementer", agent="codex",
                          claimed_via="dispatcher", claim_source="dispatcher")

    async def _run_scenario():
        bound_ev = asyncio.Event()
        release_ev = asyncio.Event()

        async def fake_spawn(*cmd, **kwargs):
            return _FakeProc(release_ev)

        async def fake_wait_activity(proc, *a, **k):
            bound_ev.set()
            await release_ev.wait()
            return ("", 0.0)

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
        monkeypatch.setattr(server_module, "_wait_for_dispatch_activity", fake_wait_activity)
        monkeypatch.setattr("agent_crew.memory_delivery.prove_delivery", lambda *a, **k: {"state": "ok"})

        dispatch_coro = asyncio.create_task(app.state.dispatch_task(claim, "implementer"))
        await asyncio.wait_for(bound_ev.wait(), timeout=5.0)
        try:
            # 1. Capture failed at spawn -> state='unreadable' persisted (NOT deleted!)
            ident_at_spawn = queue.get_task("recover-child").context["dispatch_pid_identity"]
            assert ident_at_spawn == {
                "pid": 61235,
                "boot_id": None,
                "pid_ns": None,
                "state": "unreadable",
                "attempt": 1,
            }
            slot = app.state.active_dispatch_processes["recover-child"]
            assert isinstance(slot, _DispatchSlot)
            assert slot.pid == 61235
            assert slot.attempt == 1

            # Fix deterministic timestamps/lease so we can tick at idle=922s and idle=2800s
            with sqlite3.connect(tmp_db) as conn:
                conn.execute(
                    "UPDATE tasks SET last_activity_at=1000, dispatched_at=1000, "
                    "last_heartbeat_at=NULL, lease_expires_at=4600 WHERE task_id='recover-child'"
                )

            # 2. Now /proc becomes readable with the exact same live child
            _write_fake_stat(proc_root, 61235, comm="codex", state="S", pgid=61235, start_time=555666)

            # At idle=922s: recovers verified identity from trusted handle -> alive
            tick1 = app.state.watchdog_tick(now=1922.0)
            assert tick1["timed_out"] == []
            recovered = queue.get_task("recover-child").context["dispatch_pid_identity"]
            assert recovered == _verified_identity(61235, start_time=555666, attempt=1)

            # At idle=2800s (< lease=4600s): full lease protection works
            tick2 = app.state.watchdog_tick(now=3800.0)
            assert tick2["timed_out"] == []
            assert queue.get_task_status("recover-child") == "in_progress"
        finally:
            release_ev.set()
            await asyncio.wait_for(dispatch_coro, timeout=5.0)

    with TestClient(app):
        asyncio.run(_run_scenario())

    # 3. Simulated server restart (fresh app, empty active_dispatch_processes):
    # persisted recovered verified identity keeps the live child protected!
    with sqlite3.connect(tmp_db) as conn:
        conn.execute(
            "UPDATE tasks SET status='in_progress', last_activity_at=1000, dispatched_at=1000, "
            "last_heartbeat_at=NULL, lease_expires_at=4600 WHERE task_id='recover-child'"
        )
    restarted_app = create_app(
        tmp_db, project="athena", pane_map={},
        timeout_seconds=900, alive_timeout_multiplier=3,
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(restarted_app):
        assert restarted_app.state.watchdog_tick(now=3800.0)["timed_out"] == []
        assert restarted_app.state.watchdog_tick(now=4600.0)["timed_out"] == ["recover-child"]


def test_finding2_spawn_capture_failure_across_restart_uses_bounded_unknown_and_never_learns(
    tmp_db, tmp_path, monkeypatch, caplog
):
    """After restart with state='unreadable' (no trusted handle), readable /proc
    MUST NOT learn ownership from an arbitrary current PID; uses bounded unknown
    (multiplier + warning at 922s, timed out at 2700s before lease=4600s)."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    proc_root = tmp_path / "proc"
    _write_fake_stat(proc_root, 7781, comm="arbitrary", state="S", pgid=7781, start_time=999111)
    monkeypatch.setattr(server_module, "_PROC_ROOT", str(proc_root))

    unreadable_ident = {
        "pid": 7781,
        "boot_id": DEFAULT_BOOT_ID,
        "pid_ns": DEFAULT_PID_NS,
        "state": "unreadable",
        "attempt": 1,
    }
    queue = TaskQueue(tmp_db)
    _insert_dispatcher_row(
        queue, "restart-unproven",
        dispatched_at=1000.0,
        heartbeat_at=None,
        lease_expires_at=4600.0,
        dispatch_target="pid:7781",
        pid_identity=unreadable_ident,
    )
    # Fresh app (empty active_dispatch_processes -> no trusted handle)
    app = create_app(
        tmp_db, pane_map={}, timeout_seconds=900, alive_timeout_multiplier=3,
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app):
        # At idle=922s: bounded unknown gets multiplier + warning (not instant base timeout)
        first = app.state.watchdog_tick(now=1922.0)
        assert first["timed_out"] == []
        assert "pid liveness unknown" in caplog.text
        # Must NEVER learn ownership from arbitrary current PID
        assert queue.get_task("restart-unproven").context["dispatch_pid_identity"] == unreadable_ident

        # At idle=2700s (now=3700 < lease=4600): bounded unknown does NOT grant lease immunity
        second = app.state.watchdog_tick(now=3700.0)
        assert second["timed_out"] == ["restart-unproven"]
        assert queue.get_task_status("restart-unproven") == "timed_out"


def test_finding2_trusted_handle_already_exited_treated_as_dead(tmp_db, tmp_path, monkeypatch):
    """If the trusted current-attempt child handle already has returncode set,
    watchdog treats it as proven dead at base timeout (never recovers or multiplies)."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    proc_root = tmp_path / "proc"
    _write_fake_stat(proc_root, 7782, comm="reused", state="S", pgid=7782, start_time=999222)
    monkeypatch.setattr(server_module, "_PROC_ROOT", str(proc_root))

    queue = TaskQueue(tmp_db)
    _insert_dispatcher_row(
        queue, "exited-handle",
        dispatched_at=1000.0,
        heartbeat_at=None,
        lease_expires_at=4600.0,
        dispatch_target="pid:7782",
        pid_identity={"pid": 7782, "boot_id": None, "pid_ns": None, "state": "unreadable", "attempt": 1},
    )
    app = create_app(
        tmp_db, pane_map={}, timeout_seconds=900, alive_timeout_multiplier=3,
        watchdog_disabled=True, anomaly_disabled=True,
    )

    class _ExitedProc:
        pid = 7782
        returncode = 1

    slot = _DispatchSlot("exited-handle", attempt=1)
    slot.proc = _ExitedProc()
    app.state.active_dispatch_processes["exited-handle"] = slot

    with TestClient(app):
        actions = app.state.watchdog_tick(now=1922.0)

    assert actions["timed_out"] == ["exited-handle"]
    assert queue.get_task_status("exited-handle") == "timed_out"


@pytest.mark.parametrize("case,ident", [
    ("missing_identity", None),
    ("missing_boot_id", {"pid": 9010, "pgid": 9010, "start_time": 444444,
                         "pid_ns": DEFAULT_PID_NS, "attempt": 1}),
    ("missing_pid_ns", {"pid": 9010, "pgid": 9010, "start_time": 444444,
                        "boot_id": DEFAULT_BOOT_ID, "attempt": 1}),
    ("missing_attempt", {"pid": 9010, "pgid": 9010, "start_time": 444444,
                         "boot_id": DEFAULT_BOOT_ID, "pid_ns": DEFAULT_PID_NS}),
    ("missing_start_time", {"pid": 9010, "pgid": 9010,
                            "boot_id": DEFAULT_BOOT_ID, "pid_ns": DEFAULT_PID_NS, "attempt": 1}),
    ("missing_pgid", {"pid": 9010, "start_time": 444444,
                      "boot_id": DEFAULT_BOOT_ID, "pid_ns": DEFAULT_PID_NS, "attempt": 1}),
    ("corrupted_pgid", {"pid": 9010, "pgid": "not-an-int", "start_time": 444444,
                        "boot_id": DEFAULT_BOOT_ID, "pid_ns": DEFAULT_PID_NS, "attempt": 1}),
])
def test_finding2_partial_or_missing_identity_is_bounded_unknown_and_dead_when_gone(
    tmp_db, tmp_path, monkeypatch, caplog, case, ident
):
    """Partial/missing identity with no mismatch: bounded unknown when PID runs
    (no lease immunity, no DB learning), and proven dead at 900s when PID is gone."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    proc_root = tmp_path / "proc"
    _write_fake_stat(proc_root, 9010, comm="agy", state="S", pgid=9010, start_time=444444)
    monkeypatch.setattr(server_module, "_PROC_ROOT", str(proc_root))

    queue = TaskQueue(tmp_db)
    tid = f"partial-{case}"
    _insert_dispatcher_row(
        queue, tid,
        dispatched_at=1000.0,
        heartbeat_at=None,
        lease_expires_at=4600.0,
        dispatch_target="pid:9010",
        pid_identity=ident,
    )
    app = create_app(
        tmp_db, pane_map={}, timeout_seconds=900, alive_timeout_multiplier=3,
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app):
        # Running PID with unproven/partial identity -> bounded unknown (not base timeout)
        early = app.state.watchdog_tick(now=1922.0)
        assert early["timed_out"] == []
        assert "pid liveness unknown" in caplog.text
        assert queue.get_task(tid).context.get("dispatch_pid_identity") == ident

        # At 2700s (< lease 4600s) -> timed out (never gets lease immunity)
        at_mult = app.state.watchdog_tick(now=3700.0)
        assert at_mult["timed_out"] == [tid]

    # When PID is actually missing in readable /proc, partial/missing identity is STILL proven dead at 900s
    tid_gone = f"partial-gone-{case}"
    _insert_dispatcher_row(
        queue, tid_gone,
        dispatched_at=1000.0,
        heartbeat_at=None,
        lease_expires_at=4600.0,
        dispatch_target="pid:9999",
        pid_identity=(dict(ident, pid=9999) if isinstance(ident, dict) else None),
    )
    with TestClient(app):
        gone = app.state.watchdog_tick(now=1922.0)
    assert gone["timed_out"] == [tid_gone]


def test_finding2_restart_same_boot_survives_but_boot_or_ns_change_is_dead(
    tmp_db, tmp_path, monkeypatch
):
    """Persisted verified identity survives server restart in the same boot & pid_ns,
    but matching pid/pgid/start_time after reboot or pid_ns change is proven dead."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    proc_root = tmp_path / "proc"
    _write_fake_stat(proc_root, 7790, comm="agy", state="S", pgid=7790, start_time=314159,
                     boot_id="boot-A", pid_ns="pid:[100]")
    monkeypatch.setattr(server_module, "_PROC_ROOT", str(proc_root))

    queue = TaskQueue(tmp_db)
    _insert_dispatcher_row(
        queue, "reboot-check",
        dispatched_at=1000.0,
        heartbeat_at=None,
        lease_expires_at=4600.0,
        dispatch_target="pid:7790",
        pid_identity=_verified_identity(7790, start_time=314159, boot_id="boot-A", pid_ns="pid:[100]"),
    )
    # 1. Server restart in same boot & pid_ns -> alive + lease protected
    app1 = create_app(
        tmp_db, pane_map={}, timeout_seconds=900, alive_timeout_multiplier=3,
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app1):
        assert app1.state.watchdog_tick(now=3800.0)["timed_out"] == []

    # 2. Host reboot: boot_id changes to boot-B while pid/pgid/start_time happen to match!
    _write_fake_stat(proc_root, 7790, comm="other", state="S", pgid=7790, start_time=314159,
                     boot_id="boot-B", pid_ns="pid:[100]")
    app2 = create_app(
        tmp_db, pane_map={}, timeout_seconds=900, alive_timeout_multiplier=3,
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app2):
        assert app2.state.watchdog_tick(now=1922.0)["timed_out"] == ["reboot-check"]
    assert queue.get_task_status("reboot-check") == "timed_out"


@pytest.mark.parametrize("stale_kind", ["stale_attempt", "stale_pid"])
def test_finding2_stale_binding_never_proves_alive_and_cas_refuses_stale_recovery(
    tmp_db, tmp_path, monkeypatch, caplog, stale_kind
):
    """A stale identity (wrong attempt or wrong pid) never proves liveness or grants
    lease protection; CAS update refuses stale attempt/target/status writes."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    proc_root = tmp_path / "proc"
    _write_fake_stat(proc_root, 9020, comm="agy", state="S", pgid=9020, start_time=654321)
    monkeypatch.setattr(server_module, "_PROC_ROOT", str(proc_root))

    if stale_kind == "stale_attempt":
        stale_ident = _verified_identity(9020, start_time=654321, attempt=1)
        row_attempt = 2
    else:
        stale_ident = _verified_identity(8888, start_time=654321, attempt=2)
        row_attempt = 2

    queue = TaskQueue(tmp_db)
    tid = f"stale-{stale_kind}"
    _insert_dispatcher_row(
        queue, tid,
        dispatched_at=1000.0,
        heartbeat_at=None,
        lease_expires_at=4600.0,
        dispatch_target="pid:9020",
        dispatch_attempt=row_attempt,
        pid_identity=stale_ident,
    )
    # CAS recovery refuses wrong attempt, wrong target, and non-in_progress rows
    assert queue.update_pid_identity_if_active(
        tid, attempt=1, target="pid:9020",
        pid_identity=_verified_identity(9020, start_time=654321, attempt=1),
    ) is False
    assert queue.update_pid_identity_if_active(
        tid, attempt=2, target="pid:9999",
        pid_identity=_verified_identity(9999, start_time=654321, attempt=2),
    ) is False

    app = create_app(
        tmp_db, pane_map={}, timeout_seconds=900, alive_timeout_multiplier=3,
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app):
        # Never treated as alive -> warning logged, no lease protection at 2700s (< 4600s)
        assert app.state.watchdog_tick(now=1922.0)["timed_out"] == []
        assert "pid liveness unknown" in caplog.text
        assert queue.get_task(tid).context["dispatch_pid_identity"] == stale_ident
        assert app.state.watchdog_tick(now=3700.0)["timed_out"] == [tid]

    # Terminal row refuses CAS recovery
    assert queue.update_pid_identity_if_active(
        tid, attempt=2, target="pid:9020",
        pid_identity=_verified_identity(9020, start_time=654321, attempt=2),
    ) is False


def test_bind_dispatch_target_persists_attempt_and_record_dispatch_clears_pid_identity(
    tmp_db, monkeypatch
):
    """Queue persists pid_identity bound to dispatch_attempt and clears it on retry."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(task_id="t-ident", task_type="implement",
                              description="work", branch="main"))
    queue.dequeue(role="implementer", claim_source="dispatcher")
    queue.record_dispatch("t-ident", channel="gemini_cli", agent="gemini",
                          target="gemini:pending", lease_owner="gemini:pending",
                          lease_seconds=3600)
    bound_attempt = queue.bind_dispatch_target(
        "t-ident", expected_attempt=1, expected_pending="gemini:pending",
        target="pid:54321", lease_owner="gemini:pid:54321",
        pid_identity={
            "pid": 54321, "pgid": 54321, "start_time": 777888,
            "boot_id": DEFAULT_BOOT_ID, "pid_ns": DEFAULT_PID_NS, "state": "verified",
        },
    )
    assert bound_attempt == 1
    rows = queue.list_in_progress_with_activity()
    assert len(rows) == 1
    assert rows[0]["dispatch_attempt"] == 1
    assert rows[0]["context"]["dispatch_pid_identity"] == _verified_identity(
        54321, start_time=777888, attempt=1
    )

    # Re-dispatch (attempt 2) clears prior attempt's pid identity
    queue.record_dispatch("t-ident", channel="gemini_cli", agent="gemini",
                          target="gemini:pending", lease_owner="gemini:pending",
                          lease_seconds=3600)
    rows2 = queue.list_in_progress_with_activity()
    assert rows2[0]["dispatch_attempt"] == 2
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
                "dispatch_pid_identity": _verified_identity(1, start_time=0),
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
        tmp_db, pane_map={"tester": "%55"}, timeout_seconds=900, pid_liveness_fn=spy_pid,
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
    assert _pid_liveness(
        4242,
        expected_pgid=4242,
        expected_start_time=123456,
        expected_boot_id=DEFAULT_BOOT_ID,
        expected_pid_ns=DEFAULT_PID_NS,
    ) == "dead"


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
        pid_identity=_verified_identity(7780, start_time=123456),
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


@pytest.fixture
def spawn_case(tmp_db, tmp_path, monkeypatch):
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

    class _FakeProc:
        pid = 61234
        returncode = None
        stdin = None
        killed = waited = False

        async def wait(self):
            self.waited = True
            self.returncode = self.returncode or 0
            return self.returncode

        def kill(self):
            self.killed = True
            self.returncode = -9

    proc = _FakeProc()
    proc.signalled = []
    monkeypatch.setattr(os, "killpg", lambda pid, sig: proc.signalled.append(pid))
    monkeypatch.setattr(server_module, "kill_session", lambda pid, sig: [])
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
    return app, claim, proc


def _binding(db, tid):
    with sqlite3.connect(db) as conn:
        return conn.execute(
            "SELECT status, dispatch_attempt, dispatch_target, lease_owner, "
            "json_extract(context, '$.dispatch_pid_identity') FROM tasks WHERE task_id=?",
            (tid,),
        ).fetchone()


def _replace_worker(app, db, tid, *, attempt=2, pid=456):
    slot = _DispatchSlot(tid, attempt=attempt)
    slot.proc = SimpleNamespace(pid=pid, returncode=None)
    app.state.active_dispatch_processes[tid] = slot
    with sqlite3.connect(db) as conn:
        conn.execute(
            "UPDATE tasks SET dispatch_attempt=?, dispatch_target=?, lease_owner=?, "
            "context=json_set(context, '$.dispatch_pid_identity', json(?)), "
            "last_activity_at=1000, dispatched_at=1000, last_heartbeat_at=NULL, "
            "lease_expires_at=4600 WHERE task_id=?",
            (attempt, f"pid:{pid}", f"codex:pid:{pid}",
             json.dumps(_verified_identity(pid, attempt=attempt)), tid),
        )
    return slot


@pytest.mark.parametrize("change", ["bound", "pending", "owner", "target"])
def test_late_bind_after_reassignment(spawn_case, tmp_db, tmp_path, monkeypatch, change):
    app, claim, proc = spawn_case
    tid = claim.task_id
    registry = app.state.active_dispatch_processes
    observed = {}

    async def delayed_spawn(*args, **kwargs):
        observed["attempt"] = registry[tid].attempt
        if change == "bound":
            observed["slot"] = _replace_worker(app, tmp_db, tid)
        else:
            # Change one guard at a time, leaving the other pending fields intact.
            assignment = {"pending": "dispatch_attempt=2", "owner": "lease_owner='other'",
                          "target": "dispatch_target='other'"}[change]
            with sqlite3.connect(tmp_db) as conn:
                conn.execute(f"UPDATE tasks SET {assignment} WHERE task_id=?", (tid,))
            observed["slot"] = registry[tid] = _DispatchSlot(tid, attempt=2)
        observed["binding"] = _binding(tmp_db, tid)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed_spawn)
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(claim, "implementer"))
        assert _binding(tmp_db, tid) == observed["binding"]
        assert observed["attempt"] == 1
        assert registry[tid] is observed["slot"]
        assert not registry[tid].cancel_requested
        assert proc.killed and proc.waited
        assert proc.signalled == [proc.pid]
        if change == "bound":
            # Reuse of the old PID cannot expire 456, and a live old PID
            # cannot protect 456 once the new worker is dead.
            root = tmp_path / "proc"
            _write_fake_stat(root, proc.pid, start_time=222)
            _write_fake_stat(root, 456, start_time=123456)
            assert app.state.watchdog_tick(now=1922)["timed_out"] == []
            _write_fake_stat(root, proc.pid, start_time=888777)
            _write_fake_stat(root, 456, state="Z")
            registry[tid].proc.returncode = 1
            assert app.state.watchdog_tick(now=3700)["timed_out"] == [tid]


def test_late_bind_after_completion(spawn_case, tmp_db, monkeypatch):
    app, claim, proc = spawn_case
    tid = claim.task_id
    before = []

    async def delayed_spawn(*args, **kwargs):
        with sqlite3.connect(tmp_db) as conn:
            conn.execute("UPDATE tasks SET status='completed' WHERE task_id=?", (tid,))
        before.append(_binding(tmp_db, tid))
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed_spawn)
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(claim, "implementer"))
    assert _binding(tmp_db, tid) == before[0]
    assert tid not in app.state.active_dispatch_processes
    assert proc.killed and proc.waited


def test_rejected_recovery_discards_verdict(tmp_db, tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    tid = "recovery-race"
    _insert_dispatcher_row(TaskQueue(tmp_db), tid, dispatch_target="pid:123")
    _write_fake_stat(tmp_path / "proc", 123)
    monkeypatch.setattr(server_module, "_PROC_ROOT", str(tmp_path / "proc"))
    probes = []
    real_probe = server_module._pid_liveness

    def probe(pid, **kwargs):
        probes.append(pid)
        return real_probe(pid, **kwargs)

    monkeypatch.setattr(server_module, "_pid_liveness", probe)
    app = create_app(tmp_db, pane_map={}, watchdog_disabled=True, anomaly_disabled=True)
    old = _DispatchSlot(tid, attempt=1)
    old.proc = SimpleNamespace(pid=123, returncode=None)
    app.state.active_dispatch_processes[tid] = old
    successor = []

    def lose_recovery(self, task_id, **kwargs):
        successor.append((_replace_worker(app, tmp_db, tid), _binding(tmp_db, tid)))
        return False

    monkeypatch.setattr(TaskQueue, "update_pid_identity_if_active", lose_recovery)
    with TestClient(app):
        assert app.state.watchdog_tick(now=3700)["timed_out"] == []
    assert probes == []
    assert _binding(tmp_db, tid) == successor[0][1]
    assert app.state.active_dispatch_processes[tid] is successor[0][0]


@pytest.mark.parametrize("attempt,pid", [(2, 456), (2, 123), (1, 456)])
def test_timeout_reassignment_before_terminal_write(tmp_db, monkeypatch, attempt, pid):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    tid = "timeout-race"
    _insert_dispatcher_row(TaskQueue(tmp_db), tid, dispatch_target="pid:123")
    app = create_app(tmp_db, pane_map={}, timeout_seconds=900, pid_liveness_fn=lambda *a, **k: "dead",
                     watchdog_disabled=True, anomaly_disabled=True)
    submit = TaskQueue.submit_result
    successor = []

    def race(self, task_id, result, **kwargs):
        slot = _replace_worker(app, tmp_db, tid, attempt=attempt, pid=pid)
        successor.append((slot, _binding(tmp_db, tid)))
        return submit(self, task_id, result, **kwargs)

    def unexpected_signal(pid, sig):
        pytest.fail(f"stale timeout signalled pid {pid}")

    monkeypatch.setattr(TaskQueue, "submit_result", race)
    monkeypatch.setattr(os, "killpg", unexpected_signal)
    with TestClient(app):
        assert app.state.watchdog_tick(now=1922)["timed_out"] == []
    slot, binding = successor[0]
    assert _binding(tmp_db, tid) == binding
    assert app.state.active_dispatch_processes[tid] is slot
    assert not slot.cancel_requested


@pytest.mark.parametrize("bound", [False, True], ids=["pending", "bound"])
def test_reclaim_refuses_old_null_pending_bind(tmp_db, monkeypatch, bound):
    """A delayed bind must not restore the old PID while the attempt is unchanged."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    tid = "reclaim-null-pending"
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(task_id=tid, task_type="implement", description="work", branch="main"))
    assert queue.dequeue(role="implementer", claim_source="dispatcher").task_id == tid

    # A dispatch with no explicit target permits binding from (NULL, NULL).
    def dispatch():
        _, attempt = queue.record_dispatch(tid, channel="codex_exec", agent="codex",
                                           return_attempt=True)
        return attempt

    def bind(attempt, pid):
        return queue.bind_dispatch_target(
            tid, expected_attempt=attempt, expected_pending=None, target=f"pid:{pid}",
            lease_owner=f"codex:pid:{pid}", pid_identity=_verified_identity(pid),
        )

    assert dispatch() == 1
    if bound:
        assert bind(1, 123) == 1
    queue.requeue(tid)
    assert queue.dequeue(role="implementer", claim_source="dispatcher").task_id == tid
    before = _binding(tmp_db, tid)
    assert before[:2] == ("in_progress", 1)
    assert bind(1, 123) is None
    assert _binding(tmp_db, tid) == before
    assert queue.outbox_get(tid) is None

    assert dispatch() == 2
    assert bind(2, 456) == 2
    assert _binding(tmp_db, tid)[:4] == ("in_progress", 2, "pid:456", "codex:pid:456")


def test_pid_recovery_checks_generation_even_with_matching_dispatch(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    tid = "pid-recovery-generation"
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(task_id=tid, task_type="implement", description="work", branch="main"))
    assert queue.dequeue(role="implementer", claim_source="dispatcher").task_id == tid
    queue.record_dispatch(tid, channel="codex_exec", agent="codex", target="pid:123")
    row, = queue.list_in_progress_with_activity()
    recover = partial(queue.update_pid_identity_if_active, tid, attempt=1, target="pid:123",
                      pid_identity=_verified_identity(123, attempt=1))
    assert not recover(expected_claim_generation=row["claim_generation"] - 1)
    assert _binding(tmp_db, tid)[4] is None
    assert recover(expected_claim_generation=row["claim_generation"])
    assert json.loads(_binding(tmp_db, tid)[4]) == _verified_identity(123, attempt=1)


@pytest.mark.parametrize("successor", [None, "fresh", "same-time", "redispatched"])
def test_unstarted_reclaim_during_watchdog_tick(tmp_db, monkeypatch, successor):
    """#1311: two claims before dispatch can have identical attempts, targets and times."""
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_CLAIM_RECOVER_SECONDS", "900")
    tid = "unstarted-reclaim"
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(task_id=tid, task_type="implement", description="work", branch="main"))
    claim = queue.claim_through_gate

    def claim_at(at):
        monkeypatch.setattr(queue, "claim_through_gate", partial(claim, now=at))
        assert queue.dequeue(role="implementer", claim_source="dispatcher").task_id == tid

    claim_at(1)
    queue.record_dispatch(tid, channel="codex_exec", agent="codex", target="pid:123",
                          lease_owner="codex:pid:123", ts=2,
                          context_patch={"dispatch_pid_identity": _verified_identity(123, attempt=1)})
    queue.requeue(tid)
    claim_at(10)
    snapshot = queue.list_in_progress_with_activity()
    assert _binding(tmp_db, tid)[:4] == ("in_progress", 1, "", None)
    if successor:
        assert queue.requeue_dispatcher_claim(tid)
        claim_at(10 if successor == "same-time" else 933)
        if successor == "redispatched":
            queue.record_dispatch(tid, channel="codex_exec", agent="codex", target="pid:456",
                                  lease_owner="codex:pid:456", ts=934,
                                  context_patch={"dispatch_pid_identity": _verified_identity(456, attempt=2)})
    before = _binding(tmp_db, tid)
    generation = queue.get_exec_state(tid)["claim_generation"]
    monkeypatch.setattr(TaskQueue, "list_in_progress_with_activity", lambda self: snapshot)
    submitted = []
    submit = TaskQueue.submit_result

    def observe_submit(self, task_id, result, **kwargs):
        submitted.append(result.status)
        return submit(self, task_id, result, **kwargs)

    monkeypatch.setattr(TaskQueue, "submit_result", observe_submit)
    monkeypatch.setattr(os, "killpg", lambda pid, sig: pytest.fail(f"signalled {pid}"))
    app = create_app(tmp_db, pane_map={}, timeout_seconds=900, watchdog_disabled=True,
                     anomaly_disabled=True, coordinator_notify_fn=lambda _: True)
    slot = _DispatchSlot(tid, attempt=before[1])
    slot.proc = SimpleNamespace(pid=456, returncode=None)
    app.state.active_dispatch_processes[tid] = slot
    with TestClient(app):
        actions = app.state.watchdog_tick(now=932)
    assert actions["timed_out"] == []
    assert submitted == []
    assert queue.outbox_get(tid) is None
    assert not slot.cancel_requested
    if successor:
        assert not actions.get("recovered")
        assert _binding(tmp_db, tid) == before
        assert generation != snapshot[0]["claim_generation"]
        assert queue.get_exec_state(tid)["claim_generation"] == generation
    else:
        assert actions["recovered"] == [tid]
        assert queue.get_task_status(tid) == "pending"


def test_current_dispatch_without_target_still_expires(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    tid = "targetless-expiry"
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(task_id=tid, task_type="implement", description="work", branch="main"))
    assert queue.dequeue(role="implementer", claim_source="dispatcher").task_id == tid
    queue.record_dispatch(tid, channel="codex_exec", agent="codex")
    row, = queue.list_in_progress_with_activity()
    app = create_app(tmp_db, pane_map={}, timeout_seconds=900, watchdog_disabled=True,
                     anomaly_disabled=True, coordinator_notify_fn=lambda _: True)
    with TestClient(app):
        actions = app.state.watchdog_tick(now=row["dispatched_at"] + 922)
    assert actions["timed_out"] == [tid]
    assert queue.get_task_status(tid) == "timed_out"
    assert queue.outbox_get(tid) is not None


@pytest.mark.parametrize("redispatched", [False, True], ids=["before-dispatch", "after-dispatch"])
@pytest.mark.parametrize("operation,target", [
    ("recovery", "pid:123"),
    ("timeout", "pid:123"),
    ("timeout", "codex:pending"),
    ("timeout", None),
])
def test_stale_pid_observation_after_reclaim(
    tmp_db, tmp_path, monkeypatch, operation, target, redispatched,
):
    """#1311: resume a watchdog tick that read attempt 1 before a real requeue."""
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    tid = "reclaim-race"
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(task_id=tid, task_type="implement", description="work", branch="main"))
    assert queue.dequeue(role="implementer", claim_source="dispatcher").task_id == tid

    def dispatch():
        queue.record_dispatch(tid, channel="codex_exec", agent="codex", target="codex:pending",
                              lease_owner="codex:pending", lease_seconds=3600)

    if target is None:
        queue.record_dispatch(tid, channel="codex_exec", agent="codex")
        assert _binding(tmp_db, tid)[1:4] == (1, None, None)
    else:
        dispatch()
    if target == "pid:123":
        assert queue.bind_dispatch_target(
            tid, expected_attempt=1, expected_pending="codex:pending",
            target=target, lease_owner="codex:pid:123",
            pid_identity={"pid": 123, "state": "unreadable"},
        ) == 1
    snapshot = queue.list_in_progress_with_activity()
    row, = snapshot
    assert (row["dispatch_attempt"], row["dispatch_target"]) == (1, target or "")
    old_identity = _binding(tmp_db, tid)[4]

    queue.requeue(tid)
    assert queue.dequeue(role="implementer", claim_source="dispatcher").task_id == tid
    # Reclaim invalidates ownership without advancing the attempt or erasing
    # the identity evidence before the next dispatch.
    assert _binding(tmp_db, tid) == ("in_progress", 1, "", None, old_identity)
    if redispatched:
        dispatch()
        assert queue.bind_dispatch_target(
            tid, expected_attempt=2, expected_pending="codex:pending",
            target="pid:456", lease_owner="codex:pid:456", pid_identity=_verified_identity(456),
        ) == 2
    before = _binding(tmp_db, tid)
    assert before[:2] == ("in_progress", 2 if redispatched else 1)
    assert queue.outbox_get(tid) is None

    monkeypatch.setattr(TaskQueue, "list_in_progress_with_activity", lambda self: snapshot)
    refused = []
    if operation == "recovery":
        _write_fake_stat(tmp_path / "proc", 123)
        monkeypatch.setattr(server_module, "_PROC_ROOT", str(tmp_path / "proc"))
        recover = TaskQueue.update_pid_identity_if_active

        def observe_recovery(self, task_id, **kwargs):
            accepted = recover(self, task_id, **kwargs)
            refused.append(accepted is False)
            return accepted

        monkeypatch.setattr(TaskQueue, "update_pid_identity_if_active", observe_recovery)
    else:
        submit = TaskQueue.submit_result

        def observe_timeout(self, task_id, result, **kwargs):
            try:
                return submit(self, task_id, result, **kwargs)
            except DispatchChanged:
                refused.append(result.status == "timed_out")
                raise

        monkeypatch.setattr(TaskQueue, "submit_result", observe_timeout)

    signals = []

    def unexpected_signal(pid, sig):
        signals.append((pid, sig))
        raise ProcessLookupError

    monkeypatch.setattr(os, "killpg", unexpected_signal)
    app = create_app(tmp_db, pane_map={}, timeout_seconds=900, watchdog_disabled=True,
                     anomaly_disabled=True, coordinator_notify_fn=lambda _: True,
                     pid_liveness_fn=None if operation == "recovery" else lambda *a, **k: "dead")
    # Retain the old handle so recovery can run and a stale timeout could signal it.
    slot = _DispatchSlot(tid, attempt=1)
    slot.proc = SimpleNamespace(pid=123, returncode=None)
    app.state.active_dispatch_processes[tid] = slot
    with TestClient(app):
        actions = app.state.watchdog_tick(now=row["dispatched_at"] + 922)
    assert refused == [True]
    assert actions["timed_out"] == []
    assert _binding(tmp_db, tid) == before
    assert queue.outbox_get(tid) is None
    assert not slot.cancel_requested
    assert signals == []


def test_dispatcher_spawn_captures_and_binds_pid_identity(spawn_case, tmp_db, monkeypatch):
    app, claim, proc = spawn_case
    queue = TaskQueue(tmp_db)
    bound_identities = []
    real_bind = TaskQueue.bind_dispatch_target

    def spy_bind(self, *args, **kwargs):
        bound_identities.append(kwargs.get("pid_identity"))
        return real_bind(self, *args, **kwargs)

    async def fake_spawn(*cmd, **kwargs):
        return proc

    monkeypatch.setattr(TaskQueue, "bind_dispatch_target", spy_bind)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(claim, "implementer"))

    assert bound_identities == [{
        "pid": 61234,
        "pgid": 61234,
        "start_time": 888777,
        "boot_id": DEFAULT_BOOT_ID,
        "pid_ns": DEFAULT_PID_NS,
        "state": "verified",
    }]
    assert queue.get_task("spawn-ident").context["dispatch_pid_identity"] == _verified_identity(
        61234, start_time=888777, attempt=1
    )


# ── Fix round 2 (c7787686793): an unavailable probe never hides a hard negative ──
#
# Swept sites of this class (each has a counterexample below):
#   S1 _capture_pid_identity: a missing boot_id / pid_ns probe discarded the
#      readable start_time / pgid, so a later contradiction was unprovable.
#   S2 _pid_liveness: a missing current boot_id / pid_ns returned "unknown"
#      before the readable start_time / pgid were compared.
#   S3 _pid_liveness: an unreadable <pid>/stat returned "unknown" before a
#      readable, contradicting boot_id / pid_ns was compared.
#   S4 watchdog tick: the actual timeout decision must reach "dead" (base
#      timeout, no lease) for S1-S3, and bounded unknown only without a
#      contradiction.

_R2_PID = 123


def _remove_probe(proc_root, probe: str) -> None:
    if probe in ("boot_id", "both"):
        (proc_root / "sys" / "kernel" / "random" / "boot_id").unlink()
    if probe in ("pid_ns", "both"):
        (proc_root / "self" / "ns" / "pid").unlink()


@pytest.mark.parametrize("probe", ["boot_id", "pid_ns", "both"])
@pytest.mark.parametrize("change", ["start_time", "pgid", "none"])
def test_r2_s2_tick_missing_probe_still_compares_start_and_pgid(tmp_path, probe, change):
    """S2: missing current boot_id/pid_ns never hides a start_time/pgid mismatch;
    with no mismatch the answer is bounded unknown, never alive."""
    proc_root = tmp_path / "proc"
    _write_fake_stat(
        proc_root, _R2_PID, pgid=(999 if change == "pgid" else _R2_PID),
        start_time=(222 if change == "start_time" else 111),
    )
    _remove_probe(proc_root, probe)
    got = _pid_liveness(
        _R2_PID,
        expected_pgid=_R2_PID,
        expected_start_time=111,
        expected_boot_id=DEFAULT_BOOT_ID,
        expected_pid_ns=DEFAULT_PID_NS,
        identity_state="verified",
        proc_root=str(proc_root),
    )
    assert got == ("unknown" if change == "none" else "dead")


@pytest.mark.parametrize("mismatch", ["boot_id", "pid_ns"])
def test_r2_s3_unreadable_stat_still_compares_boot_and_ns(tmp_path, mismatch):
    """S3: an unreadable stat never hides a readable boot_id/pid_ns mismatch."""
    proc_root = tmp_path / "proc"
    _init_fake_proc(
        proc_root,
        boot_id=("boot-B" if mismatch == "boot_id" else DEFAULT_BOOT_ID),
        pid_ns=("pid:[2]" if mismatch == "pid_ns" else DEFAULT_PID_NS),
    )
    (proc_root / str(_R2_PID)).mkdir()
    (proc_root / str(_R2_PID) / "stat").write_text("garbage-without-paren\n")
    kwargs = dict(
        expected_pgid=_R2_PID, expected_start_time=111,
        expected_boot_id=DEFAULT_BOOT_ID, expected_pid_ns=DEFAULT_PID_NS,
        identity_state="verified", proc_root=str(proc_root),
    )
    assert _pid_liveness(_R2_PID, **kwargs) == "dead"
    # Control: same unreadable stat, no contradiction -> bounded unknown.
    _init_fake_proc(proc_root)
    assert _pid_liveness(_R2_PID, **kwargs) == "unknown"


@pytest.mark.parametrize("probe", ["boot_id", "pid_ns", "both"])
def test_r2_s1_capture_missing_probe_keeps_readable_start_and_pgid(tmp_path, probe):
    """S1: capture keeps each readable observation; only complete identity is verified."""
    proc_root = tmp_path / "proc"
    _write_fake_stat(proc_root, _R2_PID, pgid=_R2_PID, start_time=111)
    _remove_probe(proc_root, probe)
    ident = _capture_pid_identity(_R2_PID, attempt=1, proc_root=str(proc_root))
    assert ident["pgid"] == _R2_PID
    assert ident["start_time"] == 111
    assert ident["state"] != "verified"
    assert ident["boot_id"] == (None if probe in ("boot_id", "both") else DEFAULT_BOOT_ID)
    assert ident["pid_ns"] == (None if probe in ("pid_ns", "both") else DEFAULT_PID_NS)
    # Control: complete probes -> verified, unchanged shape.
    _init_fake_proc(proc_root)
    assert _capture_pid_identity(_R2_PID, attempt=1, proc_root=str(proc_root)) == (
        _verified_identity(_R2_PID, start_time=111, attempt=1)
    )


def _r2_app(tmp_db, proc_root):
    return create_app(
        tmp_db, pane_map={}, timeout_seconds=900, alive_timeout_multiplier=3,
        pid_liveness_fn=_proc_pid_liveness(proc_root),
        watchdog_disabled=True, anomaly_disabled=True,
    )


@pytest.mark.parametrize("probe", ["boot_id", "pid_ns"])
@pytest.mark.parametrize("change", ["start_time", "pgid"])
def test_r2_s4_watchdog_tick_missing_probe_with_contradiction_times_out_at_base(
    tmp_db, tmp_path, monkeypatch, probe, change
):
    """Reviewer repro (a)/(b): PID=PGID=123, attempt 1, start 111->222 (or PGID
    changed), idle 922s / base 900s, one probe missing at tick -> timed_out."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    proc_root = tmp_path / "proc"
    _write_fake_stat(
        proc_root, _R2_PID, pgid=(999 if change == "pgid" else _R2_PID),
        start_time=(222 if change == "start_time" else 111),
    )
    _remove_probe(proc_root, probe)
    queue = TaskQueue(tmp_db)
    _insert_dispatcher_row(
        queue, "r2-tick", lease_expires_at=4600.0, dispatch_target=f"pid:{_R2_PID}",
        pid_identity=_verified_identity(_R2_PID, start_time=111),
    )
    app = _r2_app(tmp_db, proc_root)
    with TestClient(app):
        actions = app.state.watchdog_tick(now=1922.0)
    assert actions["timed_out"] == ["r2-tick"]
    assert queue.get_task("r2-tick").error_info["reason"] == "watchdog_dispatcher_idle"


@pytest.mark.parametrize("probe", ["boot_id", "pid_ns"])
def test_r2_s4_watchdog_tick_missing_probe_without_contradiction_is_bounded_unknown(
    tmp_db, tmp_path, monkeypatch, caplog, probe
):
    """No hard negative + unavailable probe -> multiplier + warning, no lease immunity."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    proc_root = tmp_path / "proc"
    _write_fake_stat(proc_root, _R2_PID, pgid=_R2_PID, start_time=111)
    _remove_probe(proc_root, probe)
    queue = TaskQueue(tmp_db)
    _insert_dispatcher_row(
        queue, "r2-unknown", lease_expires_at=4600.0, dispatch_target=f"pid:{_R2_PID}",
        pid_identity=_verified_identity(_R2_PID, start_time=111),
    )
    app = _r2_app(tmp_db, proc_root)
    with TestClient(app):
        assert app.state.watchdog_tick(now=1922.0)["timed_out"] == []
        assert "pid liveness unknown" in caplog.text
        assert app.state.watchdog_tick(now=3700.0)["timed_out"] == ["r2-unknown"]


@pytest.mark.parametrize("probe", ["boot_id", "pid_ns"])
@pytest.mark.parametrize("change", ["start_time", "pgid", "none"])
def test_r2_s1_s4_capture_missing_probe_then_restored_and_reused_times_out(
    tmp_db, tmp_path, monkeypatch, caplog, probe, change
):
    """Reviewer repro (c): boot/ns missing at capture, persisted through the real
    bind, probe restored after restart and the PID reused (start or PGID changed)
    -> dead at base timeout. No change -> bounded unknown (never learns ownership
    from the post-restart probe, never gets lease immunity)."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    proc_root = tmp_path / "proc"
    _write_fake_stat(proc_root, _R2_PID, pgid=_R2_PID, start_time=111)
    _remove_probe(proc_root, probe)
    captured = _capture_pid_identity(_R2_PID, proc_root=str(proc_root))

    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(task_id="r2-cap", task_type="implement",
                              description="work", branch="main"))
    queue.dequeue(role="implementer", claim_source="dispatcher")
    queue.record_dispatch("r2-cap", channel="gemini_cli", agent="gemini",
                          target="gemini:pending", lease_owner="gemini:pending",
                          lease_seconds=3600)
    assert queue.bind_dispatch_target(
        "r2-cap", expected_attempt=1, expected_pending="gemini:pending",
        target=f"pid:{_R2_PID}", lease_owner=f"gemini:pid:{_R2_PID}",
        pid_identity=captured,
    ) == 1
    with sqlite3.connect(tmp_db) as conn:
        conn.execute(
            "UPDATE tasks SET last_activity_at=1000, dispatched_at=1000, "
            "last_heartbeat_at=NULL, lease_expires_at=4600 WHERE task_id='r2-cap'"
        )
    stored = queue.get_task("r2-cap").context["dispatch_pid_identity"]

    # Probe restored; PID now belongs to a different process (or is unchanged).
    _write_fake_stat(
        proc_root, _R2_PID, pgid=(999 if change == "pgid" else _R2_PID),
        start_time=(222 if change == "start_time" else 111),
    )
    monkeypatch.setattr(server_module, "_PROC_ROOT", str(proc_root))
    app = create_app(
        tmp_db, pane_map={}, timeout_seconds=900, alive_timeout_multiplier=3,
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app):
        first = app.state.watchdog_tick(now=1922.0)
        if change == "none":
            assert first["timed_out"] == []
            assert "pid liveness unknown" in caplog.text
            assert queue.get_task("r2-cap").context["dispatch_pid_identity"] == stored
            assert app.state.watchdog_tick(now=3700.0)["timed_out"] == ["r2-cap"]
        else:
            assert first["timed_out"] == ["r2-cap"]
    assert queue.get_task("r2-cap").error_info["reason"] == "watchdog_dispatcher_idle"


@pytest.mark.parametrize("failure", ["locked", "error", "retry"])
def test_delayed_prep_cannot_recover_or_fail_new_claim(
    spawn_case, tmp_db, tmp_path, monkeypatch, failure,
):
    _, claim, _ = spawn_case
    tid = claim.task_id
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"codex_session_mode": "renew_rehydrate"}))
    app = create_app(tmp_db, pane_map={}, worktree_map={"implementer": str(tmp_path)},
                     state_path=str(state), watchdog_disabled=True, anomaly_disabled=True)
    monkeypatch.setattr(server_module, "codex_session_for_cwd", lambda *a: "previous")
    monkeypatch.setattr(server_module, "codex_latest_compaction_summary", lambda *a: "")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", lambda *a, **k: pytest.fail("stale spawn"))
    queue = TaskQueue(tmp_db)
    original = TaskQueue.patch_context
    attempts = []
    snapshot = []

    def delayed(self, task_id, extra):
        if "context_renewal" in extra:
            if not attempts:
                assert queue.get_dispatch_target(tid) == "codex:pending"
                queue.requeue(tid)
                assert queue.dequeue(role="implementer", claim_source="dispatcher")
                snapshot.append((queue.get_exec_state(tid), queue.get_task_context(tid)))
            attempts.append(task_id)
            if failure == "error":
                raise ValueError("prep failed")
            if failure == "locked" or len(attempts) == 1:
                raise sqlite3.OperationalError("database is locked")
        return original(self, task_id, extra)

    monkeypatch.setattr(TaskQueue, "patch_context", delayed)
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(claim, "implementer", dispatch_agent="codex"))
    assert len(attempts) == {"locked": 3, "error": 1, "retry": 2}[failure]
    assert snapshot == [(queue.get_exec_state(tid), queue.get_task_context(tid))]
    assert queue.get_task_status(tid) == "in_progress"
    assert queue.outbox_get(tid) is None
    assert tid not in app.state.active_dispatch_processes


def test_progress_heartbeat_rejects_previous_claim(spawn_case, tmp_db, monkeypatch):
    app, claim, proc = spawn_case
    queue = TaskQueue(tmp_db)
    tid = claim.task_id
    observed = []

    async def spawn(*args, **kwargs):
        return proc

    async def wait(*args, on_progress, **kwargs):
        on_progress()
        observed.append(queue.get_exec_state(tid)["last_heartbeat_source"])
        queue.requeue(tid)
        replacement = queue.dequeue(role="implementer", claim_source="dispatcher")
        before = queue.get_exec_state(tid)
        observed.append(on_progress())
        observed.append(before == queue.get_exec_state(tid))
        observed.append(queue.for_dispatch(replacement).record_heartbeat(tid, source="new", ts=123))
        proc.returncode = 0
        return None, 0

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(server_module, "_wait_for_dispatch_activity", wait)
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(claim, "implementer"))
    assert observed == ["output_progress", False, True, True]
    assert queue.get_exec_state(tid)["last_heartbeat_at"] == 123
    assert queue.get_task_status(tid) == "in_progress"


def test_retry_rolls_back_error_count_and_lease_as_one(spawn_case, tmp_db, monkeypatch):
    _, claim, _ = spawn_case
    queue = TaskQueue(tmp_db).for_dispatch(claim)
    tid = claim.task_id
    before = queue.get_task(tid)
    execution = queue.get_exec_state(tid)

    def abort(*args, **kwargs):
        raise sqlite3.OperationalError("injected after retry bookkeeping")

    monkeypatch.setattr(queue, "requeue_through_gate", abort)
    with pytest.raises(sqlite3.OperationalError, match="injected"):
        queue.requeue(tid, provider_failure={"kind": "timeout"}, retry_limit=3)
    assert queue.get_task(tid) == before
    assert queue.get_exec_state(tid) == execution


def test_stale_dispatch_queue_refuses_every_write_after_reclaim(spawn_case, tmp_db):
    _, claim, _ = spawn_case
    queue = TaskQueue(tmp_db)
    tid = claim.task_id
    old = queue.for_dispatch(claim)
    queue.requeue(tid)
    assert queue.dequeue(role="implementer", claim_source="dispatcher")
    # Both claims have (NULL, empty target). Only the generation distinguishes them.
    before = queue.get_task(tid)
    execution = queue.get_exec_state(tid)
    for write in (
        lambda: old.record_dispatch(tid, channel="codex_exec", raise_on_error=True),
        lambda: old.patch_context(tid, {"memory_delivery": {"state": "old"}}),
        lambda: old.annotate_error_info(tid, {"wip_stash": "old"}),
        lambda: old.requeue(tid, provider_failure={"kind": "transient"}, retry_limit=3),
        lambda: old.park_codex_quota(tid, failed_at=1, reset_at=2, account_fingerprint=None),
        lambda: old.defer_provider_capacity(tid, delay_s=1, blocked_after_s=2),
        lambda: old.cancel(tid, reason="provider_capacity_readmitted:old"),
        lambda: old.enqueue(TaskRequest("retry-stale", "implement", "stale", branch="main")),
    ):
        with pytest.raises(DispatchChanged):
            write()
    assert not old.record_heartbeat(tid, source="old")
    assert queue.get_task(tid) == before
    assert queue.get_exec_state(tid) == execution
    assert queue.get_task("retry-stale") is None
    assert queue.outbox_get(tid) is None
