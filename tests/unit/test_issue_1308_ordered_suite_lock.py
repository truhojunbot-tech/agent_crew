"""Ordered host suite admission with real flocks and controlled wakeups."""
import fcntl
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import pytest

from agent_crew import script_tester as st
from agent_crew.host_suite import HostSuiteDeferred, host_suite_slot
from agent_crew.protocol import TaskRequest


@pytest.fixture
def tickets(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(tmp_path / "suite.lock"))
    monkeypatch.delenv("AGENT_CREW_HOST_SUITE_PROJECT_WEIGHT", raising=False)
    return tmp_path / "suite.lock.queue.json"


@pytest.mark.parametrize("first,second,weight,order", [
    (3, 1, "", "BAC"),
    (3, 3, "", "ABC"),
    (None, 2, "", "BAC"),
    (3, 3, "other=2,athena=-1", "BAC"),
    (3, 3, "athena=bad", "ABC"),
])
def test_only_head_can_take_free_slot(tickets, monkeypatch, first, second, weight, order):
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_PROJECT_WEIGHT", weight)
    wake = {name: Queue() for name in "ABC"}
    events = Queue()

    def waiter(name, priority):
        options = {} if priority is None else {"priority": priority}
        with host_suite_slot(
            kind="script_test", task_id=name, project="athena" if name == "B" else "crew",
            sleep=lambda _: wake[name].get(timeout=5),
            on_check=lambda r: events.put((name, r)), **options,
        ) as receipt:
            return receipt["ticket_position"]

    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {}
        with host_suite_slot(kind="holder"):
            for name, priority in (("A", first), ("B", second), ("C", 3)):
                jobs[name] = pool.submit(waiter, name, priority)
                waiting, receipt = events.get(timeout=5)
                assert waiting == name
                assert receipt["holder"]["kind"] == "holder"
            if first is None:
                assert next(t for t in json.loads(tickets.read_text())
                            if t["task_id"] == "A")["priority"] == 3

        # Even though the slot is free, later tickets poll first and must wait.
        for position in (3, 2):
            name = order[position - 1]
            wake[name].put(True)
            waiting, receipt = events.get(timeout=5)
            assert waiting == name
            assert receipt["ticket_position"] == position
            assert receipt["host_suite_contended"]
        for name in order:
            wake[name].put(True)
            assert jobs[name].result(timeout=5) == 1
    assert json.loads(tickets.read_text()) == []


@pytest.mark.parametrize("reap", [True, False])
def test_dead_head_does_not_stall_queue(tickets, reap):
    if not reap and not Path("/proc/self/stat").exists():
        pytest.skip("immediate zombie detection requires Linux procfs")
    script = """
import os
from agent_crew.host_suite import host_suite_slot
with host_suite_slot(kind="script_test", priority=1, sleep=lambda _: os._exit(0)):
    raise AssertionError("entered while held")
"""
    env = {**os.environ, "PYTHONPATH": str(Path(st.__file__).parents[1])}
    with ExitStack() as stack:
        with host_suite_slot(kind="holder"):
            child = stack.enter_context(subprocess.Popen([sys.executable, "-c", script], env=env))
            if reap:
                assert child.wait(timeout=10) == 0
            else:
                status = os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
                assert status.si_status == 0
            assert len(json.loads(tickets.read_text())) == 1
        with host_suite_slot(kind="next", sleep=lambda _: pytest.fail("dead head")) as receipt:
            assert receipt["ticket_position"] == 1
    assert json.loads(tickets.read_text()) == []


@pytest.mark.parametrize("operation", ["dump", "dumps"], ids=["holder", "dequeue"])
def test_winner_write_failure_does_not_leave_live_head(tickets, monkeypatch, operation):
    original = getattr(json, operation)

    def fail_once(*args, **kwargs):
        monkeypatch.setattr(json, operation, original)
        if operation == "dump":
            assert json.loads(tickets.read_text()) == []
        raise OSError("transient write failure")

    with ExitStack() as holder:
        holder.enter_context(host_suite_slot(kind="holder"))

        def release(_):
            assert len(json.loads(tickets.read_text())) == 1
            holder.close()
            monkeypatch.setattr(json, operation, fail_once)

        with (pytest.raises(OSError, match="transient write failure"),
              host_suite_slot(kind="winner", priority=1, sleep=release)):
            pytest.fail("entered after failed write")
    with host_suite_slot(kind="next", priority=1, sleep=lambda _: pytest.fail("stale winner")):
        assert json.loads(tickets.read_text()) == []


@pytest.fixture
def busy_queue(tickets, monkeypatch):
    flock = fcntl.flock

    def no_blocking_lock(handle, operation):
        # Fail promptly if a regression would deadlock this process on itself.
        assert operation != fcntl.LOCK_EX
        return flock(handle, operation)

    monkeypatch.setattr(fcntl, "flock", no_blocking_lock)
    with tickets.open("a+") as queue:
        yield queue


@pytest.mark.parametrize("crew_priority", [3, 1], ids=["priority", "fifo"])
@pytest.mark.parametrize("misses", [0, 1, 2])
def test_queue_collisions_preserve_live_head(tickets, busy_queue, crew_priority, misses):
    now = 0
    wake = {"athena": Queue(), "crew": Queue()}
    events = Queue()

    def waiter(project, priority):
        def sleep(seconds):
            events.put(now + seconds)
            if not wake[project].get(timeout=5):
                raise InterruptedError

        gate = st.HostLoadGate(clock=lambda: now, sleep=sleep)
        record = {"project": project, "task_id": project, "priority": priority}
        with st._full_suite_slot(gate, record):
            events.put(None)  # Entered instead of sleeping.

    def poll(project, at):
        nonlocal now
        now = at
        wake[project].put(True)
        return events.get(timeout=5)

    with ThreadPoolExecutor(max_workers=2) as pool, ExitStack() as cleanup:
        for queue in wake.values():
            cleanup.callback(queue.put, False)
        with host_suite_slot(kind="holder", clock=lambda: now):
            athena = pool.submit(waiter, "athena", 1)
            assert events.get(timeout=5) == 120
            original, = json.loads(tickets.read_text())
            now = 1
            crew = pool.submit(waiter, "crew", crew_priority)
            assert events.get(timeout=5) == 121

            for index, check in enumerate((120, 240)):
                if index < misses:
                    fcntl.flock(busy_queue, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    retry_at = poll("athena", check)
                    fcntl.flock(busy_queue, fcntl.LOCK_UN)
                    assert check < retry_at <= check + 1
                else:
                    retry_at = check
                assert poll("athena", retry_at) == check + 120
                head, _ = json.loads(tickets.read_text())
                assert head["expires_at"] >= check + 240
                assert poll("crew", check + 1) == check + 121
            now = 300

        # Delay Athena's t=360 wake so Crew gets the first chance to prune it.
        assert poll("crew", 361) is not None, "Crew overtook the live head"
        head, _ = json.loads(tickets.read_text())
        assert (head["id"], head["enqueued_at"]) == (original["id"], original["enqueued_at"])
        assert poll("athena", 361.01) is None
        athena.result(timeout=5)
        assert poll("crew", 481) is None
        crew.result(timeout=5)
    assert json.loads(tickets.read_text()) == []


@pytest.mark.parametrize("registered", [False, True])
def test_busy_queue_cannot_block_heartbeat_deferral_or_cleanup(tickets, busy_queue, registered):
    now = 0
    checks = []
    lock = Path(os.environ["AGENT_CREW_HOST_SUITE_LOCK"])
    with ExitStack() as holder:
        holder.enter_context(host_suite_slot(kind="holder"))
        inode = lock.stat().st_ino
        metadata = lock.read_text()
        if not registered:
            fcntl.flock(busy_queue, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def advance(seconds):
            nonlocal now
            if registered and not now:
                assert len(json.loads(tickets.read_text())) == 1
                fcntl.flock(busy_queue, fcntl.LOCK_EX | fcntl.LOCK_NB)
                holder.close()
            now += seconds

        with (pytest.raises(HostSuiteDeferred) as exc,
              host_suite_slot(kind="waiter", priority=1, clock=lambda: now,
                              sleep=advance, on_check=checks.append)):
            pytest.fail("launched through busy queue")
        assert exc.value.receipt["queue_wait_s"] == 3600
        assert exc.value.receipt["ticket_position"] == (1 if registered else None)
        assert [r["queue_wait_s"] for r in checks] == list(range(0, 3601, 120))
        assert lock.stat().st_ino == inode
        assert lock.read_text() == ("" if registered else metadata)
    busy_queue.close()
    with host_suite_slot(kind="next", clock=lambda: now, sleep=lambda _: pytest.fail("stale head")):
        assert lock.stat().st_ino == inode
        assert json.loads(tickets.read_text()) == []


@pytest.mark.parametrize("recycled", [False, True], ids=["lease-expiry", "pid-reuse"])
def test_interrupted_waiter_missing_cleanup(tickets, busy_queue, recycled):
    now = 0

    def interrupt(seconds):
        nonlocal now
        now += seconds
        if now >= 480:
            fcntl.flock(busy_queue, fcntl.LOCK_EX | fcntl.LOCK_NB)
            raise InterruptedError

    with (host_suite_slot(kind="holder"), pytest.raises(InterruptedError),
          host_suite_slot(kind="waiter", priority=1, clock=lambda: now, sleep=interrupt)):
        pytest.fail("entered while held")
    busy_queue.close()
    row, = json.loads(tickets.read_text())
    assert now < row["expires_at"] < 3600
    if recycled:
        if row["pid_start"] is None:
            pytest.skip("process start time requires procfs")
        row["pid_start"] -= 1
        tickets.write_text(json.dumps([row]))
    else:
        now = row["expires_at"]
    with host_suite_slot(kind="next", clock=lambda: now, sleep=lambda _: pytest.fail("stale pid")):
        assert json.loads(tickets.read_text()) == []


def test_queue_read_crossing_deadline_cannot_launch(tickets, monkeypatch):
    now = 0
    load = json.load
    flock = fcntl.flock
    checks = []

    def queue_only(handle, operation):
        assert Path(handle.name) == tickets
        return flock(handle, operation)

    def slow_read(handle):
        nonlocal now
        now = 3660
        return load(handle)

    monkeypatch.setattr(json, "load", slow_read)
    monkeypatch.setattr(fcntl, "flock", queue_only)
    with (pytest.raises(HostSuiteDeferred) as exc,
          host_suite_slot(kind="waiter", clock=lambda: now, on_check=checks.append)):
        pytest.fail("launched after deadline")
    assert checks[-1]["queue_wait_s"] == exc.value.receipt["queue_wait_s"] == 3660
    assert json.loads(tickets.read_text()) == []


def test_deadline_removes_live_head_and_preserves_lock(tickets):
    now = 0

    def advance(seconds):
        nonlocal now
        now += seconds

    lock = Path(os.environ["AGENT_CREW_HOST_SUITE_LOCK"])
    with host_suite_slot(kind="holder"):
        inode = lock.stat().st_ino
        with (pytest.raises(HostSuiteDeferred) as exc,
              host_suite_slot(kind="waiter", priority=1, clock=lambda: now, sleep=advance)):
            pytest.fail("entered while held")
        assert exc.value.receipt["queue_wait_s"] == 3600
        assert exc.value.receipt["ticket_position"] == 1
        assert json.loads(tickets.read_text()) == []
    with host_suite_slot(kind="next", sleep=lambda _: pytest.fail("orphan ticket")):
        assert lock.stat().st_ino == inode


@pytest.mark.parametrize("damage", [None, b"{", b"\xff", b"{}", b'[null, {"pid": []}]'])
def test_rebuild_and_cleanup_on_interruption(tickets, damage):
    if damage is not None:
        tickets.write_bytes(damage)

    def interrupt(_):
        assert len(json.loads(tickets.read_text())) == 1
        raise InterruptedError

    with host_suite_slot(kind="holder"):
        with pytest.raises(InterruptedError), host_suite_slot(kind="waiter", sleep=interrupt):
            pytest.fail("entered while held")
        assert json.loads(tickets.read_text()) == []


def test_script_task_registers_dispatcher_identity_and_priority(tickets, tmp_path, monkeypatch):
    monkeypatch.setattr(st, "resolve_refs", lambda *a, **kw: ("base", "head"))
    monkeypatch.setattr(st, "Checkout", lambda *a: nullcontext(str(tmp_path)))
    monkeypatch.setattr(st, "_git", lambda *a: SimpleNamespace(stdout="tree"))
    monkeypatch.setattr(st, "head_has_workflows", lambda *a: False)
    task = TaskRequest("trade", "test", "test", priority=1)
    seen = []
    holder = host_suite_slot(kind="holder")
    holder.__enter__()

    def release(_):
        seen.extend(json.loads(tickets.read_text()))
        holder.__exit__(None, None, None)

    gate = st.HostLoadGate(port=19799, sleep=release)
    result = st.execute_test_task(
        task, repo=str(tmp_path), state={"test_command": "make test"},
        cache_dir=str(tmp_path / "cache"), project="athena", load_gate=gate,
        runner=lambda *a, **kw: st.RunOutcome(0))
    assert result.status == "completed"
    ticket, = seen
    assert ticket.items() >= {"project": "athena", "port": 19799, "task_id": "trade",
                              "priority": 1, "pid": os.getpid()}.items()
    assert ticket["enqueued_at"] > 0
