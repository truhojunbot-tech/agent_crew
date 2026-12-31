"""Best-effort cleanup of Linux subprocess sessions."""
from __future__ import annotations

import ctypes
import hashlib
import os
import signal
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Optional

SCRIPT_SUITE_MARKER_ENV = "AGENT_CREW_SCRIPT_SUITE"

_SCRIPT_SUITE_LEADER = (
    "import os, signal, subprocess, sys\n"
    "def _stop(_s, _f):\n"
    "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "    try:\n"
    "        os.killpg(os.getpgrp(), signal.SIGTERM)\n"
    "    except OSError:\n"
    "        pass\n"
    "signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})\n"
    "signal.signal(signal.SIGTERM, _stop)\n"
    "if signal.SIGTERM in signal.sigpending():\n"
    "    sys.exit(128 + signal.SIGTERM)\n"
    "proc = subprocess.Popen(\n"
    "    ['/bin/sh', '-c', sys.argv[1]],\n"
    "    preexec_fn=lambda: signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM}),\n"
    ")\n"
    "signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})\n"
    "rc = proc.wait()\n"
    "sys.exit(128 - rc if rc < 0 else rc)\n"
)


def script_suite_db_hash(db_path: str | os.PathLike[str]) -> str:
    """Short stable hash of the resolved tasks.db path for suite ownership."""
    resolved = os.path.realpath(os.fspath(db_path))
    return hashlib.sha256(resolved.encode()).hexdigest()[:16]


def script_suite_marker(db_path: str | os.PathLike[str], task_id: str) -> str:
    return f"{script_suite_db_hash(db_path)}:{task_id}"


def script_suite_leader_argv(command: str) -> list[str]:
    """Launch ``/bin/sh -c command`` under a tiny Python leader that forwards SIGTERM."""
    return [sys.executable, "-I", "-S", "-c", _SCRIPT_SUITE_LEADER, command]


def process_stat(pid):
    """Linux stat fields 3 and 22, after the (possibly parenthesized) comm."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b") ", 1)[1].split()
        return fields[0], int(fields[19])
    except (OSError, IndexError, ValueError):
        return None, None


def parent_death_preexec(sig: int = signal.SIGTERM):
    """Return a preexec_fn asking Linux to signal the child if its parent dies."""
    if sys.platform != "linux":
        return None
    try:
        prctl = ctypes.CDLL("libc.so.6", use_errno=True).prctl
        prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    except OSError:
        return None
    parent_pid = os.getpid()
    def _set_pdeathsig() -> None:
        prctl(1, sig, 0, 0, 0)  # PR_SET_PDEATHSIG
        if os.getppid() != parent_pid:
            os.kill(os.getpid(), sig)
    return _set_pdeathsig


def session_members(sid: int):
    """Yield (pid, start ticks) from one stat read per process in the session."""
    if sys.platform != "linux":
        return
    own_pid = os.getpid()
    try:
        entries = sorted(Path("/proc").iterdir(), key=lambda path: path.name)
    except OSError:
        return
    for entry in entries:
        if not entry.name.isdecimal():
            continue
        pid = int(entry.name)
        if pid == own_pid:
            continue
        try:
            # comm (field 2) may contain spaces and parentheses. Fields after
            # its final ')' start with state, ppid, pgrp, session.
            fields = (entry / "stat").read_bytes().rsplit(b")", 1)[1].split()
            if int(fields[3]) != sid:
                continue
            yield pid, int(fields[19]) if len(fields) > 19 else None
        except (OSError, ValueError, IndexError):
            continue


def kill_session(sid: int, sig: int) -> list[int]:
    """Signal members of an owned, live or just-signalled child session.

    Call only on the child's kill path, never in a later sweep: its PID/session
    ID can be reused. Descendants that call setsid() leave the session and are
    intentionally out of scope; setpgid() alone does not escape this cleanup.
    """
    signalled = []
    for pid, _ in session_members(sid):
        try:
            os.kill(pid, sig)
        except OSError:
            continue
        signalled.append(pid)
    return signalled


def _proc_snapshot() -> dict[int, tuple[int, int, int]]:
    """Read live (non-zombie) Linux processes as ``{pid: (ppid, sid, start_ticks)}``."""
    if sys.platform != "linux":
        return {}
    try:
        entries = sorted(Path("/proc").iterdir(), key=lambda path: path.name)
    except OSError:
        return {}
    snap: dict[int, tuple[int, int, int]] = {}
    for entry in entries:
        if not entry.name.isdecimal():
            continue
        pid = int(entry.name)
        try:
            fields = (entry / "stat").read_bytes().rsplit(b")", 1)[1].split()
            if fields[0] in (b"Z", b"X"):
                continue
            snap[pid] = (int(fields[1]), int(fields[3]), int(fields[19]))
        except (OSError, ValueError, IndexError):
            continue
    return snap


def _self_protected_pids(snap: Mapping[int, tuple[int, int, int]]) -> tuple[set[int], int]:
    """Return this process plus its ancestors, and its session ID."""
    own_pid = os.getpid()
    own_sid = os.getsid(0)
    protected: set[int] = set()
    cur = own_pid
    while cur > 1 and cur not in protected:
        protected.add(cur)
        info = snap.get(cur)
        if info is None:
            break
        cur = info[0]
    return protected, own_sid


def _read_suite_marker(pid: int, prefix: bytes) -> Optional[str]:
    try:
        raw = Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        return None
    for item in raw.split(b"\x00"):
        if item.startswith(prefix):
            task_id = item[len(prefix):].decode("utf-8", errors="replace")
            if task_id:
                return task_id
    return None


def find_script_suite_processes(
    db_hash: str,
    *,
    only_tasks: Optional[set[str]] = None,
    prior_sessions: Optional[Mapping[int, tuple[str, Mapping[int, int]]]] = None,
) -> dict[str, dict[int, tuple[int, int]]]:
    """Find live processes carrying ``db_hash`` and all members of their sessions.

    Returns ``{task_id: {pid: (start_ticks, sid)}}``. When ``prior_sessions``
    is provided, a previously verified session stays owned as long as at least
    one original ``(pid, start_ticks)`` member is still live in that session.
    """
    if sys.platform != "linux" or not db_hash:
        return {}
    snap = _proc_snapshot()
    if not snap:
        return {}
    protected, own_sid = _self_protected_pids(snap)
    prefix = f"{SCRIPT_SUITE_MARKER_ENV}={db_hash}:".encode()

    by_task: dict[str, dict[int, tuple[int, int]]] = {}
    marked_sids: dict[int, str] = {}
    for pid, (_ppid, sid, ticks) in snap.items():
        if pid in protected:
            continue
        tid = _read_suite_marker(pid, prefix)
        if tid is None:
            continue
        if only_tasks is not None and tid not in only_tasks:
            continue
        by_task.setdefault(tid, {})[pid] = (ticks, sid)
        if sid > 1 and sid != own_sid:
            marked_sids.setdefault(sid, tid)

    if prior_sessions:
        for sid, (tid, orig_members) in prior_sessions.items():
            if sid in marked_sids or sid <= 1 or sid == own_sid:
                continue
            if only_tasks is not None and tid not in only_tasks:
                continue
            if any(
                (info := snap.get(p)) is not None and info[1] == sid and info[2] == t
                for p, t in orig_members.items()
            ):
                marked_sids[sid] = tid

    if marked_sids:
        for pid, (_ppid, sid, ticks) in snap.items():
            if pid in protected:
                continue
            tid = marked_sids.get(sid)
            if tid is not None:
                by_task.setdefault(tid, {})[pid] = (ticks, sid)

    return by_task


def _signal_verified(targets: Mapping[str, Mapping[int, tuple[int, int]]], sig: int) -> int:
    """Signal each target only if it is still live with the exact recorded start_ticks."""
    sent = 0
    seen: set[int] = set()
    for members in targets.values():
        for pid, (start_ticks, _sid) in members.items():
            if pid in seen:
                continue
            seen.add(pid)
            state, current_ticks = process_stat(pid)
            if state in (None, b"Z", b"X") or current_ticks != start_ticks:
                continue
            try:
                os.kill(pid, sig)
                sent += 1
            except OSError:
                continue
    return sent


def _merge_prior_sessions(
    prior: dict[int, tuple[str, dict[int, int]]],
    found: Mapping[str, Mapping[int, tuple[int, int]]],
    own_sid: int,
) -> None:
    for tid, members in found.items():
        for pid, (ticks, sid) in members.items():
            if sid > 1 and sid != own_sid:
                entry = prior.setdefault(sid, (tid, {}))
                entry[1][pid] = ticks


def stop_script_suites(
    db_hash: str,
    grace_s: float,
    *,
    only_tasks: Optional[set[str]] = None,
) -> dict[str, dict[str, list[int]]]:
    """Stop all suites carrying ``db_hash`` and their session members.

    SIGTERM, wait up to ``grace_s``, read again, SIGKILL if needed, read again.
    Returns ``{task_id: {"pids": [...], "alive": [...]}}`` for every task with
    at least one process found. ``alive == []`` proves nothing is left.
    """
    if sys.platform != "linux" or not db_hash:
        return {}
    own_sid = os.getsid(0)
    found = find_script_suite_processes(db_hash, only_tasks=only_tasks)
    if not found:
        return {}

    all_pids: dict[str, set[int]] = {tid: set(members) for tid, members in found.items()}
    prior: dict[int, tuple[str, dict[int, int]]] = {}
    _merge_prior_sessions(prior, found, own_sid)

    _signal_verified(found, signal.SIGTERM)

    deadline = time.monotonic() + max(0.0, grace_s)
    while True:
        remaining = find_script_suite_processes(db_hash, only_tasks=only_tasks, prior_sessions=prior)
        for tid, members in remaining.items():
            all_pids.setdefault(tid, set()).update(members)
        _merge_prior_sessions(prior, remaining, own_sid)
        if not remaining:
            break
        left = deadline - time.monotonic()
        if left <= 0:
            break
        time.sleep(min(0.05, left))

    if remaining:
        sent = _signal_verified(remaining, signal.SIGKILL)
        settle_deadline = time.monotonic() + (0.5 if sent else 0.0)
        while True:
            survivors = find_script_suite_processes(
                db_hash, only_tasks=only_tasks, prior_sessions=prior)
            if not survivors:
                break
            left = settle_deadline - time.monotonic()
            if left <= 0:
                break
            time.sleep(min(0.02, left))
    else:
        survivors = {}

    for tid, members in survivors.items():
        all_pids.setdefault(tid, set()).update(members)

    return {
        tid: {"pids": sorted(pids), "alive": sorted(survivors.get(tid, ()))}
        for tid, pids in all_pids.items()
    }
