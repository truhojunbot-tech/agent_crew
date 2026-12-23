"""FIFO continuity across host-suite wait deadlines (#1367)."""
import json

import pytest

from agent_crew import host_suite, script_tester


class Clock:
    now = 0

    def sleep(self, seconds):
        self.now += seconds

    def slot(self, task_id, *, sleep=None, **kwargs):
        return host_suite.host_suite_slot(
            kind="script_test", task_id=task_id, clock=lambda: self.now,
            sleep=sleep or self.sleep, **kwargs,
        )


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def queue(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(tmp_path / "suite.lock"))
    monkeypatch.delenv("AGENT_CREW_HOST_SUITE_PROJECT_WEIGHT", raising=False)
    return tmp_path / "suite.lock.queue.json"


@pytest.fixture
def deferred(clock, queue):
    with (clock.slot("holder"), pytest.raises(host_suite.HostSuiteDeferred) as exc,
          clock.slot("A")):
        pytest.fail("entered while held")
    assert clock.now == 3600
    assert json.loads(queue.read_text()) == []
    return exc.value


def test_script_tester_keeps_original_identity_through_both_deadlines(clock, queue):
    identities = set()

    def observe(seconds):
        row, = json.loads(queue.read_text())
        identities.add((row["id"], row["enqueued_at"]))
        clock.sleep(seconds)

    gate = script_tester.HostLoadGate(clock=lambda: clock.now, sleep=observe)
    with (clock.slot("holder"), pytest.raises(host_suite.HostSuiteDeferred) as exc,
          script_tester._full_suite_slot(gate, {"task_id": "A"})):
        pytest.fail("entered while held")
    assert clock.now == 7200
    assert identities == {(exc.value.resume.ticket_id, exc.value.resume.enqueued_at)}


def test_deadline_before_registration_preserves_only_existing_position(clock, queue, deferred):
    def slow_check():
        clock.sleep(3600)
        return True

    for resume in (None, deferred.resume):
        with (pytest.raises(host_suite.HostSuiteDeferred) as exc,
              clock.slot("A", resume=resume, check_active=slow_check)):
            pytest.fail("entered after deadline")
        assert exc.value.resume == resume
        assert json.loads(queue.read_text()) == []


def test_resumed_waiter_runs_before_later_waiter(clock, queue, deferred):
    served = []

    def retry_a(seconds):
        assert not served
        with clock.slot("A", resume=deferred.resume) as receipt:
            assert receipt["queue_wait_s"] == 0
            served.append("A")
        clock.sleep(seconds)

    # B is already queued when A retries, and the slot is available.
    active = iter([False, True])
    with clock.slot("B", check_active=lambda: next(active), sleep=retry_a):
        served.append("B")
    assert served == ["A", "B"]
    assert json.loads(queue.read_text()) == []


@pytest.mark.parametrize("resume,priority", [(False, 3), (True, 0)],
                         ids=["fresh-fifo", "priority-wins"])
def test_later_waiter_keeps_lead_over_fresh_or_lower_priority_a(
        clock, queue, deferred, resume, priority):
    def check_order(_):
        b, a = json.loads(queue.read_text())
        assert (b["task_id"], a["task_id"]) == ("B", "A")
        if resume:
            assert a["enqueued_at"] < b["enqueued_at"]
        else:
            assert a["id"] != deferred.resume.ticket_id
            assert a["enqueued_at"] > b["enqueued_at"]
        raise InterruptedError

    def retry_a(seconds):
        options = {"resume": deferred.resume} if resume else {}
        with pytest.raises(InterruptedError), clock.slot("A", sleep=check_order, **options):
            pytest.fail("A overtook B")
        clock.sleep(seconds)

    active = iter([False, True])
    with clock.slot("B", priority=priority, check_active=lambda: next(active), sleep=retry_a):
        assert json.loads(queue.read_text()) == []


def test_resuming_twice_renews_one_ticket(clock, queue, deferred):
    def retry_again(seconds):
        first, = json.loads(queue.read_text())
        clock.sleep(seconds)

        def check_renewal(_):
            renewed, = json.loads(queue.read_text())
            assert renewed["id"] == first["id"] == deferred.resume.ticket_id
            assert renewed["enqueued_at"] == first["enqueued_at"] == deferred.resume.enqueued_at
            assert renewed["expires_at"] > first["expires_at"]
            raise InterruptedError

        with clock.slot("A", resume=deferred.resume, sleep=check_renewal):
            pytest.fail("entered while held")

    with (clock.slot("holder"), pytest.raises(InterruptedError),
          clock.slot("A", resume=deferred.resume, sleep=retry_again)):
        pytest.fail("entered while held")
    assert json.loads(queue.read_text()) == []


@pytest.mark.parametrize("stale", ["dead", "recycled", "expired"])
def test_stale_resumed_head_is_reaped(clock, queue, deferred, stale, monkeypatch):
    def lose_owner(_):
        row, = json.loads(queue.read_text())
        assert row["id"] == deferred.resume.ticket_id
        if stale == "dead":
            row["pid"] = 1 << 60  # Out of range for a live PID.
        elif stale == "recycled":
            row["pid_start"] = -1
            monkeypatch.setattr(host_suite, "_process_stat", lambda pid: (b"R", 123))
        else:
            clock.now = row["expires_at"]
        queue.write_text(json.dumps([row]))
        with clock.slot("B", sleep=lambda _: pytest.fail("stale head blocked B")):
            assert json.loads(queue.read_text()) == []
        raise InterruptedError

    with (pytest.raises(InterruptedError),
          clock.slot("A", resume=deferred.resume, check_active=lambda: False, sleep=lose_owner)):
        pytest.fail("stale waiter entered")
