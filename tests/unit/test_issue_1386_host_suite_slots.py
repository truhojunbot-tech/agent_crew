"""Multi-slot suite admission with real flocks and controlled MemAvailable."""
import fcntl
import json
from contextlib import ExitStack

import pytest

from agent_crew import host_suite, script_tester


@pytest.fixture
def lock(tmp_path, monkeypatch):
    path = tmp_path / "suite.lock"
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(path))
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_SLOTS", "2")
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: 32000000 kB\nMemAvailable: {10 * 1024**2} kB\n")
    monkeypatch.setattr(host_suite, "_MEMINFO_PATH", meminfo)
    return path


def no_wait(_):
    pytest.fail("expected immediate admission")


def slot(name, **kwargs):
    kwargs.setdefault("sleep", no_wait)
    return host_suite.host_suite_slot(kind=name, task_id=name, **kwargs)


def assert_locked(path):
    with path.open() as handle, pytest.raises(BlockingIOError):
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_concurrent_holders_and_script_receipt(lock):
    extra = lock.with_name("suite.lock.1")
    record = {"task_id": "B"}
    gate = script_tester.HostLoadGate(sleep=no_wait)
    with slot("A") as first:
        with script_tester._full_suite_slot(gate, record) as second:
            assert (first["slot"], second["slot"]) == (0, 1)
            assert record["host_suite"] == [second]
            assert_locked(lock)
            assert_locked(extra)
            assert json.loads(lock.read_text())["kind"] == "A"
            assert json.loads(extra.read_text())["kind"] == "script_test"
        assert extra.read_text() == ""
        assert_locked(lock)
    assert lock.read_text() == ""


@pytest.mark.parametrize("value", ["1", "0", "-1", "invalid"])
def test_single_slot_preserves_receipt(lock, monkeypatch, value):
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_SLOTS", value)
    with slot("A") as receipt:
        assert "slot" not in receipt
        assert not lock.with_name("suite.lock.1").exists()


@pytest.mark.parametrize("meminfo", [
    f"MemAvailable: {6 * 1024**2} kB", None, "MemFree: 12345678 kB",
    "MemAvailable: unknown kB", "MemAvailable: 12345678 B",
])
def test_wait_for_memory_then_admit_at_threshold(lock, meminfo):
    path = host_suite._MEMINFO_PATH
    if meminfo is None:
        path.unlink()
    else:
        path.write_text(meminfo)
    checks = []

    def recover(_):
        assert len(checks) == 1
        assert checks[0]["host_suite_contended"]
        path.write_text(f"MemAvailable: {8 * 1024**2} kB")

    with slot("A"), slot("B", sleep=recover, on_check=checks.append) as second:
        assert len(checks) == 1
        assert second["slot"] == 1


def test_custom_threshold_does_not_block_slot_zero(lock, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_MIN_MEM_GB", "11")
    with ExitStack() as stack:
        stack.enter_context(slot("A"))
        with slot("B", sleep=lambda _: stack.close()) as receipt:
            assert receipt["slot"] == 0
            assert receipt["holder"]["kind"] == "A"


def test_unreadable_meminfo_restores_single_slot_fifo(lock):
    host_suite._MEMINFO_PATH.unlink()

    def interrupt(_):
        raise InterruptedError

    def try_second(_):
        with pytest.raises(InterruptedError), slot("B", sleep=interrupt):
            pytest.fail("later ticket acquired slot zero ahead of the head")

    verified = iter([False, True])
    with slot("A", check_active=lambda: next(verified), sleep=try_second) as receipt:
        assert receipt["slot"] == 0


def test_abandon_during_confirmation_releases_only_extra_slot(lock):
    def abandon():
        assert_locked(lock.with_name("suite.lock.1"))
        raise host_suite.HostSuiteAbandoned

    with slot("A"):
        with pytest.raises(host_suite.HostSuiteAbandoned), slot("B", confirm_launch=abandon):
            pytest.fail("abandoned suite launched")
        assert_locked(lock)
        assert json.loads(lock.read_text())["kind"] == "A"
        with slot("C") as receipt:
            assert receipt["slot"] == 1


def test_max_four_and_first_free_slot(lock, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_SLOTS", "9")
    with ExitStack() as stack, ExitStack() as middle:
        for index, owner in enumerate((stack, middle, stack, stack)):
            assert owner.enter_context(slot(str(index)))["slot"] == index
        with slot("next", sleep=lambda _: middle.close()) as receipt:
            assert receipt["slot"] == 1


def test_second_ticket_leaves_slot_zero_for_waiting_single_slot_head(lock, monkeypatch):
    # A single-slot waiter can only use the original lock, like an older build.
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_SLOTS", "1")
    with ExitStack() as holder, ExitStack() as newcomer:
        holder.enter_context(slot("holder"))

        def poll_second_first(_):
            holder.close()
            monkeypatch.setenv("AGENT_CREW_HOST_SUITE_SLOTS", "2")
            second = newcomer.enter_context(slot("new"))
            assert (second["ticket_position"], second["slot"]) == (2, 1)

        with slot("old", sleep=poll_second_first) as head:
            assert head["ticket_position"] == 1
            assert json.loads(lock.read_text())["kind"] == "old"
            assert_locked(lock)
            assert_locked(lock.with_name("suite.lock.1"))


def test_old_holder_and_first_two_tickets_share_one_fifo(lock):
    queue = lock.with_name("suite.lock.queue.json")

    def check_third(_):
        assert [t["task_id"] for t in json.loads(queue.read_text())] == ["A", "B", "C"]
        raise InterruptedError

    def try_third(_):
        with pytest.raises(InterruptedError), slot("C", sleep=check_third):
            pytest.fail("third ticket skipped the FIFO")

    def try_second(_):
        verified = iter([False, True])
        with slot("B", check_active=lambda: next(verified), sleep=try_third) as second:
            assert (second["ticket_position"], second["slot"]) == (2, 1)
            assert [t["task_id"] for t in json.loads(queue.read_text())] == ["A"]
            assert_locked(lock)
            assert_locked(lock.with_name("suite.lock.1"))

    with lock.open("a+") as old:
        fcntl.flock(old, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verified = iter([False, True])
        with slot("A", check_active=lambda: next(verified), sleep=try_second) as first:
            assert (first["ticket_position"], first["slot"]) == (1, 1)
            assert json.loads(queue.read_text()) == []


def test_resume_keeps_rank_and_failed_confirmation_releases_extra_slot(lock):
    now = 0

    def advance(seconds):
        nonlocal now
        now += seconds

    def retry(_):
        confirmed = iter([False, True])

        def recheck(_):
            assert lock.with_name("suite.lock.1").read_text() == ""
            rows = json.loads(lock.with_name("suite.lock.queue.json").read_text())
            assert [row["task_id"] for row in rows] == ["A", "B"]
            assert rows[0]["id"] == deferred.value.resume.ticket_id

        with slot("A", resume=deferred.value.resume, clock=lambda: now,
                  confirm_launch=lambda: next(confirmed), sleep=recheck) as receipt:
            assert (receipt["ticket_position"], receipt["slot"]) == (1, 1)

    with slot("holder"):
        with (slot("other"), pytest.raises(host_suite.HostSuiteDeferred) as deferred,
              slot("A", clock=lambda: now, sleep=advance)):
            pytest.fail("over capacity")
        assert now == 3600
        verified = iter([False, True])
        with slot("B", clock=lambda: now, check_active=lambda: next(verified), sleep=retry):
            pass
