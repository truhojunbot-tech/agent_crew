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

_POLL_S = 120.0
_QUEUE_RETRY_S = 1.0
_WAIT_S = 3600.0
_LEASE_S = 3 * _POLL_S  # Renew after one poll, leaving two polls of slack.


class HostSuiteAbandoned(RuntimeError):
    """The waiting dispatch no longer owns the task. Do not submit a result."""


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


def _process_stat(pid):
    """Linux stat fields 3 and 22, after the (possibly parenthesized) comm."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b") ", 1)[1].split()
        return fields[0], int(fields[19])
    except (OSError, IndexError, ValueError):
        return None, None


def _live_ticket(ticket, now):
    if (not isinstance(ticket, dict)
            or not {"project", "port", "task_id"} <= ticket.keys()
            or not isinstance(ticket.get("id"), str)
            or type(ticket.get("priority")) is not int
            or type(ticket.get("enqueued_at")) is not int
            or type(ticket.get("expires_at")) not in (int, float)
            or not now < ticket["expires_at"] <= now + _LEASE_S
            or type(ticket.get("pid")) is not int or ticket["pid"] <= 0):
        return False
    state, start = _process_stat(ticket["pid"])
    if state is not None:
        return state not in (b"Z", b"X", b"x") and ticket.get("pid_start") in (None, start)
    # Without readable procfs, the lease also bounds stale or recycled PIDs.
    try:
        os.kill(ticket["pid"], 0)
    except (ProcessLookupError, OverflowError):
        return False
    except PermissionError:
        pass  # A different user's process is still alive.
    return True


@contextmanager
def _locked_queue(path, clock):
    """Yield None on contention so even cleanup never waits on a queue writer."""
    with path.open("a+", encoding="utf-8") as queue:
        if not _try_lock(queue):
            yield None
            return
        queue.seek(0)
        try:
            rows = json.load(queue)
        except (ValueError, RecursionError):
            rows = None  # New or damaged file. Waiters re-register on every check.
        now = clock()
        tickets = [row for row in rows if _live_ticket(row, now)] if isinstance(rows, list) else []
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


def _register(tickets, ticket, now, deadline):
    """Renew the lease by ID without changing the original FIFO position."""
    ticket.setdefault("enqueued_at", time.monotonic_ns())
    ticket["expires_at"] = min(deadline, now + _LEASE_S)
    for index, row in enumerate(tickets):
        if row["id"] == ticket["id"]:
            tickets[index] = ticket
            break
    else:
        tickets.append(ticket)
    tickets.sort(key=lambda t: (t["priority"], t["enqueued_at"]))
    return tickets.index(ticket) + 1


def _withdraw_ticket(path, clock, ticket_id, *, abandoned):
    try:
        for attempt in range(2 if abandoned else 1):
            if attempt:
                # Retry a writer collision once. The cancelled waiter's own
                # sleep would wake immediately because its event is set.
                time.sleep(_QUEUE_RETRY_S)
            with _locked_queue(path, clock) as tickets:
                if tickets is not None:
                    tickets[:] = [t for t in tickets if t["id"] != ticket_id]
                    return
        logger.warning("Queue busy removing suite ticket %s", ticket_id)
    except OSError:
        logger.warning("Could not remove suite ticket %s", ticket_id, exc_info=True)


@contextmanager
def host_suite_slot(*, kind, port=None, project=None, task_id=None, priority=None,
                    clock=time.monotonic, sleep=time.sleep, on_check=None,
                    check_active=None):
    """Hold the slot until the suite exits, or defer after one hour.

    Never unlink the file: all contenders must flock the same inode. Only the
    owner writes metadata; a deferred attempt must not overwrite its holder.
    ``holder`` is the last owner observed while waiting, not stale idle metadata.
    ``ticket_position`` is the last observed one-based rank, or None before
    registration. Lower priority numbers go first after applying the weights in
    AGENT_CREW_HOST_SUITE_PROJECT_WEIGHT (e.g. athena=-1,other=1).
    ``check_active`` may raise to withdraw before any registration or flock
    attempt. It runs outside the queue lock, including on metadata retries.
    """
    path = Path(os.environ.get("AGENT_CREW_HOST_SUITE_LOCK",
                               "~/.agent_crew/host_full_suite.lock")).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    started = clock()
    deadline = started + _WAIT_S
    queue_path = path.with_name(path.name + ".queue.json")
    project = project or os.getenv("AGENT_CREW_PROJECT", "")
    port = port if port is not None else os.getenv("AGENT_CREW_PORT")
    ticket = {"id": uuid4().hex, "pid": os.getpid(), "project": project,
              "pid_start": _process_stat(os.getpid())[1],
              "port": port, "task_id": task_id,
              "priority": (priority if priority is not None else 3) + _project_weight(project)}
    holder = None
    position = None
    acquired = False
    admitted = False
    abandoned = False
    next_check = started
    retrying_queue = False
    with path.open("a+") as handle:
        try:
            while True:
                if check_active:
                    check_active()
                with _locked_queue(queue_path, clock) as tickets:
                    checked_at = clock()
                    if tickets is not None and checked_at < deadline:
                        position = _register(tickets, ticket, checked_at, deadline)
                        acquired = position == 1 and clock() < deadline and _try_lock(handle)
                        if acquired:
                            tickets.pop(0)
                if acquired:
                    # Commit the dequeue before publishing fallible holder metadata.
                    handle.seek(0)
                    handle.truncate()
                    json.dump({"pid": os.getpid(), "port": port, "kind": kind}, handle)
                    handle.flush()
                elif tickets is not None or checked_at >= next_check:
                    handle.seek(0)
                    try:
                        holder = json.load(handle)
                    except (ValueError, OSError):
                        pass  # Between owners, retain the last observed holder.
                now = clock()
                waited = max(0.0, now - started)
                admitted = acquired and now < deadline
                receipt = {"queue_wait_s": round(waited, 3), "holder": holder,
                           "host_suite_contended": not admitted, "ticket_position": position}
                if admitted:
                    break
                if not retrying_queue or now >= next_check:
                    if on_check:
                        on_check(receipt)
                    if now >= deadline:
                        raise HostSuiteDeferred(receipt)
                    logger.info("host suite slot busy: %s", receipt)
                    next_check = min(deadline, checked_at + _POLL_S)

                # A busy metadata writer didn't renew our lease. Retry without
                # moving the next suite poll or sending extra heartbeats.
                retrying_queue = tickets is None
                delay = max(0.0, next_check - clock())
                sleep(min(_QUEUE_RETRY_S, delay) if retrying_queue else delay)
            yield receipt
        except HostSuiteAbandoned:
            abandoned = True
            raise
        finally:
            if not admitted and position is not None:
                # A failed queue commit can leave a registered winner on disk
                # even if it already holds the suite flock.
                _withdraw_ticket(queue_path, clock, ticket["id"], abandoned=abandoned)
            if acquired:
                # Non-head waiters can read the owner without probing the flock.
                handle.truncate(0)
                fcntl.flock(handle, fcntl.LOCK_UN)
