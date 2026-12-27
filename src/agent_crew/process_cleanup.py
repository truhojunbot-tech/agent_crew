"""Best-effort cleanup of Linux subprocess sessions."""
import os
from pathlib import Path
import sys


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
