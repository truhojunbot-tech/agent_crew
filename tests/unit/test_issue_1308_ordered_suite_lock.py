"""Ordered host suite admission with real flocks and controlled wakeups."""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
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


def test_dead_head_does_not_stall_queue(tickets):
    with host_suite_slot(kind="holder"):
        subprocess.run(
            [sys.executable, "-c", """
import os
from agent_crew.host_suite import host_suite_slot
with host_suite_slot(kind="script_test", priority=1, sleep=lambda _: os._exit(0)):
    raise AssertionError("entered while held")
"""], env={**os.environ, "PYTHONPATH": str(Path(st.__file__).parents[1])},
            check=True, timeout=10)
        assert len(json.loads(tickets.read_text())) == 1
    with host_suite_slot(kind="next", sleep=lambda _: pytest.fail("dead head")) as receipt:
        assert receipt["ticket_position"] == 1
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
