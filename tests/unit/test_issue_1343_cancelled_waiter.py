"""Script test admission across cancellation, re-dispatch and transient DB errors."""
import fcntl
import json
import sqlite3
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent_crew import auto_batch, host_suite
from agent_crew import script_tester as st
from agent_crew.queue import TaskQueue
from tests.unit.test_issue_772_script_test_stage import GREEN, _task, project, server  # noqa: F401

pytestmark = pytest.mark.usefixtures("admit_crew_run")


@pytest.fixture
def waiter(server, project, tmp_path, monkeypatch):  # noqa: F811 — shared fixtures
    build, *_ = server
    repo, head = project(GREEN, {"README": "change"})
    app, queue = build(repo, {"test_command": "make test"}, notices=[])
    task = _task(head)
    queue.enqueue(task)
    lock = tmp_path / "suite.lock"
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(lock))
    runs, acquired = [], []
    execute = st.execute_test_task

    def runner(*args, **kwargs):
        runs.append(json.loads(lock.read_text())["kind"])
        return st.RunOutcome(0)

    monkeypatch.setattr(st, "execute_test_task",
                        lambda *a, **kw: execute(*a, runner=runner, **kw))
    try_lock = host_suite._try_lock

    def observe(handle):
        ok = try_lock(handle)
        if ok and handle.name == str(lock):
            acquired.append(True)
        return ok

    monkeypatch.setattr(host_suite, "_try_lock", observe)
    with TestClient(app) as client:
        w = SimpleNamespace(queue=queue, task_id=task.task_id, client=client, runs=runs,
                            acquired=acquired, drain=app.state.drain_script_tests,
                            tickets=lambda: json.loads((tmp_path / "suite.lock.queue.json").read_text()),
                            now=0, load=0, on_sleep=None)
        from_env = st.HostLoadGate.from_env

        def sleep(seconds):
            w.now += seconds
            if w.on_sleep is None or w.now > 3600:
                pytest.fail("unexpected extra wait")
            w.on_sleep()

        monkeypatch.setattr(st.HostLoadGate, "from_env", classmethod(
            lambda cls, **kw: from_env(clock=lambda: w.now, sleep=sleep,
                                      read_load=lambda: w.load, **kw)))
        yield w


def assert_abandoned(w, reason, status="cancelled"):
    assert w.runs == []
    assert w.queue.get_task_status(w.task_id) == status
    assert "script_test" not in w.queue.get_task_context(w.task_id)
    events = w.queue.get_exec_state(w.task_id)["events"]
    assert [e["reason"] for e in events if e["event"] == "host_suite_abandoned"] == [reason]


@pytest.mark.parametrize("waiting_for", ["slot", "load"])
def test_delete_stops_waiter_before_next_db_read(waiter, monkeypatch, waiting_for):
    w = waiter
    with ExitStack() as holder:
        if waiting_for == "slot":
            holder.enter_context(host_suite.host_suite_slot(kind="holder"))
        else:
            w.load = 100

        def cancel():
            if waiting_for == "slot":
                assert [t["task_id"] for t in w.tickets()] == [w.task_id]
            response = w.client.delete(f"/tasks/{w.task_id}")
            assert response.status_code == 200
            monkeypatch.setattr(TaskQueue, "get_task_status_and_lease",
                                lambda *a: pytest.fail("cancel flag must win"))
            holder.close()
            w.load = 0
            w.acquired.clear()

        w.on_sleep = cancel
        w.drain()
    assert w.now == 120 and not w.acquired
    if waiting_for == "slot":
        assert w.tickets() == []
    assert_abandoned(w, "cancelled")


def test_cancel_after_deferral_before_resume(waiter, monkeypatch):
    w = waiter
    record = TaskQueue.record_exec_event
    with ExitStack() as holder:
        holder.enter_context(host_suite.host_suite_slot(kind="holder"))
        w.on_sleep = lambda: None

        def cancel_on_defer(self, task_id, event, **fields):
            record(self, task_id, event, **fields)
            if event == "host_suite_deferred":
                assert fields["will_resume"]
                assert w.queue.cancel(task_id)
                holder.close()
                w.acquired.clear()

        monkeypatch.setattr(TaskQueue, "record_exec_event", cancel_on_defer)
        w.drain()
    assert w.now == 3600 and not w.acquired and w.tickets() == []
    assert_abandoned(w, "cancelled")


def test_withdrawal_retries_a_busy_queue_writer(waiter, tmp_path, monkeypatch):
    w = waiter
    with (host_suite.host_suite_slot(kind="holder"),
          (tmp_path / "suite.lock.queue.json").open() as writer):
        def cancel():
            assert len(w.tickets()) == 1
            assert w.queue.cancel(w.task_id)
            fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def finish_write(seconds):
            assert seconds == host_suite._QUEUE_RETRY_S
            fcntl.flock(writer, fcntl.LOCK_UN)

        w.on_sleep = cancel
        monkeypatch.setattr(host_suite, "time", SimpleNamespace(
            sleep=finish_write, monotonic_ns=host_suite.time.monotonic_ns))
        w.drain()
        assert w.tickets() == []
    assert_abandoned(w, "cancelled")


def test_delete_during_timed_out_read_prevents_lock(waiter, monkeypatch):
    w = waiter
    read = TaskQueue.get_task_status_and_lease
    with ExitStack() as holder:
        holder.enter_context(host_suite.host_suite_slot(kind="holder"))

        def timeout(self, task_id):
            if w.now == 120:
                assert w.client.delete(f"/tasks/{task_id}").status_code == 200
                raise TimeoutError("read overlapped DELETE")
            return read(self, task_id)

        monkeypatch.setattr(TaskQueue, "get_task_status_and_lease", timeout)
        w.acquired.clear()
        w.on_sleep = holder.close
        w.drain()
    assert not w.acquired and w.tickets() == []
    assert_abandoned(w, "cancelled")


def test_old_waiter_does_not_launch_for_reclaimed_id(waiter):
    w = waiter
    with ExitStack() as holder:
        holder.enter_context(host_suite.host_suite_slot(kind="holder"))

        def replace():
            assert w.queue.cancel(w.task_id)
            # Model another dispatcher's replacement claim without a local DELETE.
            with sqlite3.connect(w.queue._db_path) as db:
                db.execute("UPDATE tasks SET status='in_progress', lease_owner='replacement' "
                           "WHERE task_id=?", (w.task_id,))
            holder.close()
            w.acquired.clear()

        w.on_sleep = replace
        w.drain()
    assert not w.acquired and w.tickets() == []
    assert_abandoned(w, "lease_changed", status="in_progress")


@pytest.mark.parametrize("stage", ["flock", "hook"])
def test_cancel_during_acquisition_releases_lock_without_launch(waiter, monkeypatch, stage):
    w = waiter
    observe = host_suite._try_lock

    def cancel_after_flock(handle):
        ok = observe(handle)
        if w.acquired and stage == "flock":
            assert w.queue.cancel(w.task_id)
        return ok

    def on_acquired(*args):
        if stage == "flock":
            pytest.fail("stale owner")
        assert w.queue.cancel(w.task_id)

    with monkeypatch.context() as patch:
        patch.setattr(host_suite, "_try_lock", cancel_after_flock)
        patch.setattr(auto_batch, "at_acquire", on_acquired)
        w.drain()
    assert w.acquired and w.tickets() == []
    assert_abandoned(w, "cancelled")
    with host_suite.host_suite_slot(kind="next", sleep=lambda _: pytest.fail("lock leaked")):
        pass


@pytest.mark.parametrize("error", [sqlite3.OperationalError, TimeoutError])
def test_failed_read_preserves_ticket_and_retries(waiter, monkeypatch, caplog, error):
    w = waiter
    read = TaskQueue.get_task_status_and_lease
    seen = []
    with ExitStack() as holder:
        holder.enter_context(host_suite.host_suite_slot(kind="holder"))

        def transient(self, task_id):
            if w.now == 120:
                raise error("transient read error")
            return read(self, task_id)

        def inspect():
            ticket, = w.tickets()
            seen.append(ticket["id"])
            if len(seen) == 2:
                holder.close()

        monkeypatch.setattr(TaskQueue, "get_task_status_and_lease", transient)
        w.on_sleep = inspect
        w.drain()
    assert "transient read error" in caplog.text
    assert len(seen) == 2 and seen[0] == seen[1]
    assert w.runs == ["script_test"] and w.tickets() == []
    assert w.queue.get_task_status(w.task_id) == "completed"
