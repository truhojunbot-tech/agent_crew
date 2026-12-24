"""Best-effort cleanup of Linux subprocess sessions."""
import os
import sys
from pathlib import Path


def process_stat(pid):
    """Linux stat fields 3 and 22, after the (possibly parenthesized) comm."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b") ", 1)[1].split()
        return fields[0], int(fields[19])
    except (OSError, IndexError, ValueError):
        return None, None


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
