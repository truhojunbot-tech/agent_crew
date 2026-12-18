"""One advisory full-suite slot shared by every dispatcher on this host (#1082)."""

import fcntl
import json
import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

logger = logging.getLogger(__name__)


class HostSuiteDeferred(RuntimeError):
    """Slot deadline expired; no suite was launched."""
    reason = "host_suite_contended"

    def __init__(self, receipt):
        super().__init__(self.reason)
        self.receipt = {**receipt, "outcome": "DEFERRED", "reason": self.reason}


def _project_weight(project):
    for entry in os.getenv("AGENT_CREW_HOST_SUITE_PROJECT_WEIGHT", "").split(","):
        name, _, value = entry.partition("=")
        if project and name.strip() == project:
            try:
                return int(value)
            except ValueError:
                logger.warning("Ignoring invalid suite weight %r", entry)
    return 0


def _live_ticket(ticket):
    if (not isinstance(ticket, dict)
            or not {"project", "port", "task_id"} <= ticket.keys()
            or not isinstance(ticket.get("id"), str)
            or type(ticket.get("priority")) is not int
            or type(ticket.get("enqueued_at")) is not int
            or type(ticket.get("pid")) is not int or ticket["pid"] <= 0):
        return False
    try:
        os.kill(ticket["pid"], 0)
    except (ProcessLookupError, OverflowError):
        return False
    except PermissionError:
        pass  # A different user's process is still alive.
    return True


@contextmanager
def _locked_queue(path):
    """Serialize ticket updates and the head's nonblocking flock attempt only."""
    with path.open("a+", encoding="utf-8") as queue:
        fcntl.flock(queue, fcntl.LOCK_EX)
        queue.seek(0)
        try:
            rows = json.load(queue)
        except (ValueError, RecursionError):
            rows = None  # New or damaged file. Waiters re-register on every check.
        tickets = [row for row in rows if _live_ticket(row)] if isinstance(rows, list) else []
        yield tickets
        if tickets != rows:
            data = json.dumps(tickets)
            queue.seek(0)
            queue.truncate()
            queue.write(data)


def _try_lock(handle):
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


@contextmanager
def host_suite_slot(*, kind, port=None, project=None, task_id=None, priority=None,
                    clock=time.monotonic, sleep=time.sleep, on_check=None):
    """Hold the slot until the suite exits, or defer after one hour.

    Never unlink the file: all contenders must flock the same inode. Only the
    owner writes metadata; a deferred attempt must not overwrite its holder.
    ``holder`` is the last owner observed while waiting, not stale idle metadata.
    ``ticket_position`` is one-based among waiters. Lower numbers go first,
    adjusted by AGENT_CREW_HOST_SUITE_PROJECT_WEIGHT (e.g. athena=-1,other=1).
    """
    path = Path(os.environ.get("AGENT_CREW_HOST_SUITE_LOCK",
                               "~/.agent_crew/host_full_suite.lock")).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    started = clock()
    queue_path = path.with_name(path.name + ".queue.json")
    project = project or os.getenv("AGENT_CREW_PROJECT", "")
    port = port if port is not None else os.getenv("AGENT_CREW_PORT")
    ticket = {"id": uuid4().hex, "pid": os.getpid(), "project": project,
              "port": port, "task_id": task_id,
              "priority": (priority if priority is not None else 3) + _project_weight(project)}
    holder = None
    acquired = False
    with path.open("a+") as handle:
        try:
            while True:
                with _locked_queue(queue_path) as tickets:
                    ticket.setdefault("enqueued_at", time.monotonic_ns())
                    if ticket not in tickets:
                        tickets.append(ticket)
                    tickets.sort(key=lambda t: (t["priority"], t["enqueued_at"]))
                    position = tickets.index(ticket) + 1
                    acquired = position == 1 and _try_lock(handle)
                    if acquired:
                        tickets.pop(0)
                        handle.seek(0)
                        handle.truncate()
                        json.dump({"pid": os.getpid(), "port": port, "kind": kind}, handle)
                        handle.flush()
                if not acquired:
                    handle.seek(0)
                    try:
                        holder = json.load(handle)
                    except (ValueError, OSError):
                        pass  # Between owners, retain the last observed holder.
                waited = max(0.0, clock() - started)
                receipt = {"queue_wait_s": round(waited, 3), "holder": holder,
                           "host_suite_contended": not acquired, "ticket_position": position}
                if on_check and not acquired:
                    on_check(receipt)
                if acquired or waited >= 3600.0:
                    break
                logger.info("host suite slot busy: %s", receipt)
                sleep(min(120.0, 3600.0 - waited))
            if not acquired:
                raise HostSuiteDeferred(receipt)
            yield receipt
        finally:
            if acquired:
                # Non-head waiters can read the owner without probing the flock.
                handle.truncate(0)
                fcntl.flock(handle, fcntl.LOCK_UN)
            else:
                with _locked_queue(queue_path) as tickets:
                    if ticket in tickets:
                        tickets.remove(ticket)
