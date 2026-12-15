"""Best-effort cleanup and quiescence verification of Linux subprocess sessions."""
import os
from pathlib import Path
import signal
import sys
import time


def _session_live_pids(
    sid: int,
    *,
    env_marker: bytes | None = None,
) -> list[int]:
    """Return live (non-zombie/dead) PIDs belonging to session/pgrp ``sid``.

    Raises OSError if ``/proc`` cannot be listed.
    """
    own_pid = os.getpid()
    entries = sorted(Path("/proc").iterdir(), key=lambda path: path.name)
    live: list[int] = []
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
            state = fields[0]
            ppid = int(fields[1])
            pgrp = int(fields[2])
            session = int(fields[3])
        except (OSError, ValueError, IndexError):
            continue
        if state in (b"Z", b"X", b"x"):
            continue
        matched = (pid == sid or pgrp == sid or session == sid or ppid == sid)
        if not matched and env_marker:
            try:
                environ = (entry / "environ").read_bytes()
            except OSError:
                environ = b""
            if env_marker in environ.split(b"\0"):
                matched = True
        if matched:
            live.append(pid)
    return live


def kill_session(sid: int, sig: int) -> list[int]:
    """Signal members of an owned, live or just-signalled child session.

    Call only on the child's kill path, never in a later sweep: its PID/session
    ID can be reused. Descendants that call setsid() leave the session and are
    intentionally out of scope; setpgid() alone does not escape this cleanup.
    """
    if sys.platform != "linux":
        return []
    signalled = []
    own_pid = os.getpid()
    try:
        entries = sorted(Path("/proc").iterdir(), key=lambda path: path.name)
    except OSError:
        return []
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
            os.kill(pid, sig)
        except (OSError, ValueError, IndexError):
            continue
        signalled.append(pid)
    return signalled


def quiesce_session(
    sid: int,
    *,
    timeout_s: float = 5.0,
    poll_interval_s: float = 0.02,
    env_marker: bytes | None = None,
) -> dict[str, object]:
    """Fence and confirm quiescence of a spawned child's process group/session.

    Sends SIGKILL to process group ``sid`` and any live member found in
    ``/proc`` (by pid, pgrp, session, ppid, or optional ``env_marker`` for
    descendants that called ``setsid()`` while inheriting the attempt env),
    then polls until a clean scan confirms zero live members remain.

    Never claims quiescence when ``/proc`` inspection is unavailable, ``sid``
    is invalid/unsafe, signalling is denied, or any live member survives past
    ``timeout_s``.
    """
    if sys.platform != "linux":
        return {
            "quiescent": False,
            "reason": "session_inspection_unavailable",
            "sid": sid,
            "killed_pids": [],
            "surviving_pids": [],
        }
    if not isinstance(sid, int) or isinstance(sid, bool) or sid <= 0:
        return {
            "quiescent": False,
            "reason": "invalid_session_id",
            "sid": sid,
            "killed_pids": [],
            "surviving_pids": [],
        }
    own_pid = os.getpid()
    try:
        own_pgrp = os.getpgrp()
        own_sid = os.getsid(0)
    except OSError:
        own_pgrp = own_pid
        own_sid = own_pid
    if sid in (own_pid, own_pgrp, own_sid):
        return {
            "quiescent": False,
            "reason": "unsafe_session_id",
            "sid": sid,
            "killed_pids": [],
            "surviving_pids": [],
        }

    deadline = time.monotonic() + max(0.0, timeout_s)
    killed: set[int] = set()
    kill_errors: dict[str, str] = {}
    post_kill_clean_scan = False
    while True:
        try:
            live = _session_live_pids(sid, env_marker=env_marker)
        except OSError as exc:
            return {
                "quiescent": False,
                "reason": "proc_scan_failed",
                "sid": sid,
                "killed_pids": sorted(killed),
                "surviving_pids": [],
                "error": type(exc).__name__,
            }
        killpg_alive = False
        killpg_denied = False
        try:
            os.killpg(sid, signal.SIGKILL)
            killpg_alive = True
        except ProcessLookupError:
            pass
        except PermissionError as exc:
            killpg_denied = True
            kill_errors[str(sid)] = type(exc).__name__

        for pid in live:
            try:
                os.kill(pid, signal.SIGKILL)
                killed.add(pid)
            except ProcessLookupError:
                if killpg_alive:
                    killed.add(pid)
            except OSError as exc:
                kill_errors[str(pid)] = type(exc).__name__

        if not live and not killpg_denied:
            if not killpg_alive or post_kill_clean_scan:
                return {
                    "quiescent": True,
                    "reason": "quiescent",
                    "sid": sid,
                    "killed_pids": sorted(killed),
                    "surviving_pids": [],
                    "method": "proc_session_scan",
                }
            post_kill_clean_scan = True
        else:
            post_kill_clean_scan = False

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            result: dict[str, object] = {
                "quiescent": False,
                "reason": (
                    "session_signal_denied" if (killpg_denied or kill_errors)
                    else "session_not_quiescent"
                ),
                "sid": sid,
                "killed_pids": sorted(killed),
                "surviving_pids": sorted(live),
                "method": "proc_session_scan",
            }
            if kill_errors:
                result["kill_errors"] = kill_errors
            return result
        time.sleep(min(poll_interval_s, remaining))
