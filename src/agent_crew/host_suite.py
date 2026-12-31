"""Advisory full-suite slots shared by every dispatcher on this host (#1082, #1386)."""

import fcntl
import json
import logging
import math
import os
import time
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from agent_crew.process_cleanup import process_stat as _process_stat

logger = logging.getLogger(__name__)

# The current command can publish its actual lock path without inferring
# ownership from metadata left by another process or an earlier suite.
held_suite_slot: ContextVar[str | None] = ContextVar("held_suite_slot", default=None)

_POLL_S = 120.0
_QUEUE_RETRY_S = 1.0
_WAIT_S = 3600.0
_AGE_STEP_S = 3600.0
_LEASE_S = 3 * _POLL_S  # Renew after one poll, leaving two polls of slack.
_MEMINFO_PATH = Path("/proc/meminfo")
_BOOT_ID_PATH = Path("/proc/sys/kernel/random/boot_id")
_REAL_MONOTONIC = time.monotonic
_REAL_TIME = time.time


def _slot_count():
    try:
        return max(1, min(4, int(os.getenv("AGENT_CREW_HOST_SUITE_SLOTS", "1"))))
    except ValueError:
        return 1


def _has_extra_memory():
    """Linux reports MemAvailable in KiB. Missing or invalid data permits only slot 0."""
    try:
        minimum = float(os.getenv("AGENT_CREW_HOST_SUITE_MIN_MEM_GB", "8"))
        for line in _MEMINFO_PATH.read_bytes().splitlines():
            key, _, value = line.partition(b":")
            if key == b"MemAvailable":
                available, unit = value.split()
                return (unit == b"kB" and available.isdigit()
                        and 0 <= minimum * 1024**2 <= int(available))
    except (OSError, ValueError):
        pass
    return False


class HostSuiteAbandoned(RuntimeError):
    """The waiting dispatch no longer owns the task. Do not submit a result."""
    unresolved_ticket_id: str | None = None


@dataclass(frozen=True)
class HostSuiteResume:
    """The FIFO identity of a previously registered suite waiter."""
    ticket_id: str
    enqueued_at: int
    enqueued_wall: float | None = None
    boot_id: str | None = None


class HostSuiteDeferred(RuntimeError):
    """Slot deadline expired; no suite was launched."""
    reason = "host_suite_contended"

    def __init__(self, receipt, *, resume: HostSuiteResume | None = None):
        super().__init__(self.reason)
        self.resume = resume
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


def _boot_id() -> str | None:
    try:
        return _BOOT_ID_PATH.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _ticket_sort_key(ticket, now_mono: float, now_wall: float):
    wall = ticket.get("enqueued_wall")
    age_s = (max(0.0, now_wall - wall) if type(wall) in (int, float) and math.isfinite(wall)
             else max(0.0, now_mono - ticket["enqueued_at"] / 1_000_000_000))
    prio = ticket["priority"]
    eff = prio if prio <= 0 else max(0, prio - int(age_s // _AGE_STEP_S))
    return (eff, -age_s, ticket["enqueued_at"])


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
    """Yield None on contention so each caller can bound its own retries."""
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


def _try_slot(handles, position, clock, deadline):
    """Only the first N tickets may compete, shrinking to the head under memory pressure."""
    if position > len(handles):
        return None
    if position == 1 and clock() < deadline and _try_lock(handles[0]):
        return 0
    if len(handles) == 1 or not _has_extra_memory():
        return None
    # Reserve slot 0 for the FIFO head, which may be a single-slot build.
    for slot in range(1, len(handles)):
        if clock() < deadline and _try_lock(handles[slot]):
            return slot
    return None


def _release_slot(handle):
    # Non-head waiters can read the owner without probing the flock.
    handle.truncate(0)
    fcntl.flock(handle, fcntl.LOCK_UN)


def _register(tickets, ticket, now, deadline, *, now_wall=None, cap_to_deadline=True):
    """Renew the lease by ID without changing the original FIFO position."""
    ticket.setdefault("enqueued_at", time.monotonic_ns())
    if now_wall is not None:
        ticket.setdefault("enqueued_wall", now_wall)
    ticket["expires_at"] = min(deadline, now + _LEASE_S) if cap_to_deadline else now + _LEASE_S
    for index, row in enumerate(tickets):
        if row["id"] == ticket["id"]:
            tickets[index] = ticket
            break
    else:
        tickets.append(ticket)
    wall_ref = now_wall if now_wall is not None else now
    tickets.sort(key=lambda t: _ticket_sort_key(t, now, wall_ref))
    return tickets.index(ticket) + 1


def _withdraw_ticket(path, clock, ticket_id, *, abandoned):
    deadline = clock() + _POLL_S if abandoned else None
    try:
        while True:
            with _locked_queue(path, clock) as tickets:
                if tickets is not None:
                    tickets[:] = [t for t in tickets if t["id"] != ticket_id]
                    return
            if deadline is None or (remaining := deadline - clock()) <= 0:
                break
            # The waiter's normal sleep returns immediately once DELETE has
            # set its event. Retry outside both locks on an independent timer.
            time.sleep(min(_QUEUE_RETRY_S, remaining))
        logger.warning("Queue busy removing suite ticket %s", ticket_id)
    except OSError:
        logger.warning("Could not remove suite ticket %s", ticket_id, exc_info=True)
    if abandoned:
        abandoned.unresolved_ticket_id = ticket_id


@contextmanager
def host_suite_slot(*, kind, port=None, project=None, task_id=None, priority=None,
                    clock=time.monotonic, sleep=time.sleep, on_check=None,
                    check_active=None, confirm_launch=None, resume: HostSuiteResume | None = None,
                    wall_clock=None, on_registered=None, keep_queued: bool = False,
                    on_wait_limit=None):
    """Hold the slot until the suite exits, or defer after one hour.

    AGENT_CREW_HOST_SUITE_SLOTS defaults to 1 and is capped at 4. Multi-slot
    receipts include the zero-based slot on admission. Extra slots require
    AGENT_CREW_HOST_SUITE_MIN_MEM_GB (default 8 GiB) of available memory.
    Never unlink a file: all contenders must flock the same inode. Only the
    owner writes metadata; a deferred attempt must not overwrite its holder.
    ``holder`` is the last owner observed while waiting, not stale idle metadata.
    ``ticket_position`` is the last observed one-based rank, or None before
    registration. Lower priority numbers go first after applying the weights in
    AGENT_CREW_HOST_SUITE_PROJECT_WEIGHT (e.g. athena=-1,other=1), then ageing
    lowers positive priorities by 1 per full hour waited (never below 0).
    After catching HostSuiteDeferred as exc, pass ``resume=exc.resume`` when
    retrying the same job to retain its FIFO position with a fresh lease.
    A job that has never registered has no position and returns None for resume.
    Both claim checks run outside the queue lock. False means ownership is
    unknown, so renew the ticket and wait. HostSuiteAbandoned withdraws it.
    """
    path = Path(os.environ.get("AGENT_CREW_HOST_SUITE_LOCK",
                               "~/.agent_crew/host_full_suite.lock")).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    is_real_clock = clock is _REAL_MONOTONIC
    if wall_clock is None:
        wall_clock = getattr(time, "time", _REAL_TIME) if is_real_clock else clock
    queue_path = path.with_name(path.name + ".queue.json")
    project = project or os.getenv("AGENT_CREW_PROJECT", "")
    port = port if port is not None else os.getenv("AGENT_CREW_PORT")
    current_boot = _boot_id()
    ticket = {"id": resume.ticket_id if (resume is not None and resume.ticket_id) else uuid4().hex,
              "pid": os.getpid(), "project": project,
              "pid_start": _process_stat(os.getpid())[1],
              "port": port, "task_id": task_id,
              "priority": (priority if priority is not None else 3) + _project_weight(project)}
    if resume is not None:
        rebooted = (resume.enqueued_wall is not None and (
            (resume.boot_id and current_boot and resume.boot_id != current_boot)
            or (is_real_clock and resume.enqueued_at > time.monotonic_ns())))
        ticket["enqueued_at"] = (
            (time.monotonic_ns() if is_real_clock else int(clock() * 1_000_000_000))
            - int(max(0.0, wall_clock() - resume.enqueued_wall) * 1_000_000_000)
            if rebooted else resume.enqueued_at)
        if resume.enqueued_wall is not None:
            ticket["enqueued_wall"] = resume.enqueued_wall
    holder = position = slot = abandoned = None
    queued = registered_notified = retrying_queue = slept = False
    with ExitStack() as stack:
        handles = [stack.enter_context(path.open("a+"))]
        for index in range(1, _slot_count()):
            handles.append(stack.enter_context(path.with_name(f"{path.name}.{index}").open("a+")))
        started = clock()
        deadline = started + _WAIT_S
        next_check = started
        try:
            while True:
                verified = check_active is None or check_active()
                with _locked_queue(queue_path, clock) as tickets:
                    checked_at = clock()
                    if tickets is not None and (keep_queued or checked_at < deadline):
                        queued = True
                        position = _register(tickets, ticket, checked_at, deadline,
                                             now_wall=wall_clock(), cap_to_deadline=not keep_queued)
                        if verified:
                            slot = _try_slot(handles, position, clock, float("inf") if keep_queued else deadline)
                        if slot is not None:
                            tickets.pop(position - 1)
                if queued and not registered_notified and "enqueued_at" in ticket:
                    registered_notified = True
                    if on_registered:
                        on_registered(HostSuiteResume(
                            ticket["id"], ticket["enqueued_at"], ticket.get("enqueued_wall"), current_boot))
                if slot is not None:
                    # Commit the dequeue before publishing fallible holder metadata.
                    queued = False
                    handle = handles[slot]
                    handle.seek(0)
                    handle.truncate()
                    json.dump({"pid": os.getpid(), "port": port, "kind": kind}, handle)
                    handle.flush()
                    if confirm_launch and (keep_queued or clock() < deadline) and not confirm_launch():
                        # Restore the same UUID and FIFO timestamp before making
                        # the slot available. Never wait here on a queue writer.
                        with _locked_queue(queue_path, clock) as tickets:
                            checked_at = clock()
                            if tickets is not None and (keep_queued or checked_at < deadline):
                                queued = True
                                position = _register(tickets, ticket, checked_at, deadline,
                                                     now_wall=wall_clock(), cap_to_deadline=not keep_queued)
                        _release_slot(handle)
                        slot = None
                elif tickets is not None or checked_at >= next_check:
                    handle = handles[0]
                    handle.seek(0)
                    try:
                        holder = json.load(handle)
                    except (ValueError, OSError):
                        pass  # Between owners, retain the last observed holder.
                now = clock()
                admitted = slot is not None and (keep_queued or now < deadline)
                waited = 0.0 if (admitted and not slept) else max(0.0, now - started)
                receipt = {"queue_wait_s": round(waited, 3), "holder": holder,
                           "host_suite_contended": not admitted, "ticket_position": position}
                if admitted:
                    if len(handles) > 1:
                        receipt["slot"] = slot
                    break
                if not retrying_queue or now >= next_check:
                    if on_check:
                        on_check(receipt)
                    if now >= deadline:
                        if "enqueued_at" in ticket:
                            resume = HostSuiteResume(ticket["id"], ticket["enqueued_at"],
                                                     ticket.get("enqueued_wall"), current_boot)
                        if keep_queued:
                            if on_wait_limit:
                                on_wait_limit(receipt, resume)
                            deadline, next_check, retrying_queue = now + _WAIT_S, now, False
                            continue
                        raise HostSuiteDeferred(receipt, resume=resume)
                    logger.info("host suite slot busy: %s", receipt)
                    next_check = min(deadline, checked_at + _POLL_S)

                # A busy metadata writer didn't renew our lease. Retry without
                # moving the next suite poll or sending extra heartbeats.
                retrying_queue = tickets is None
                delay = max(0.0, next_check - clock())
                slept = True
                sleep(min(_QUEUE_RETRY_S, delay) if retrying_queue else delay)
            token = held_suite_slot.set(handles[slot].name)
            try:
                yield receipt
            finally:
                held_suite_slot.reset(token)
        except HostSuiteAbandoned as exc:
            abandoned = exc
            raise
        finally:
            if slot is not None:
                _release_slot(handles[slot])
            if queued:
                # A failed queue commit can leave a registered winner on disk.
                _withdraw_ticket(queue_path, clock, ticket["id"], abandoned=abandoned)
