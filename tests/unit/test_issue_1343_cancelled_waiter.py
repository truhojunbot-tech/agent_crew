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
from tests.unit.test_issue_1100_suite_receipt import run_case  # noqa: F401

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


@pytest.mark.parametrize("release_after", [3, None])
def test_withdrawal_retries_a_busy_queue_writer(waiter, tmp_path, monkeypatch, release_after):
    w = waiter
    path = tmp_path / "suite.lock.queue.json"
    with ExitStack() as holder:
        holder.enter_context(host_suite.host_suite_slot(kind="holder"))
        with path.open("r+") as writer:
            def cancel():
                w.original, = w.tickets()
                # Even a second ticket for the same task ID must survive.
                w.other = dict(w.original, id="other", priority=5)
                path.write_text(json.dumps([w.original, w.other]))
                assert w.client.delete(f"/tasks/{w.task_id}").status_code == 200
                holder.close()
                fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def finish_write(seconds):
                assert 0 < seconds <= host_suite._QUEUE_RETRY_S
                w.now += seconds
                assert w.now <= 240
                if release_after and w.now >= 120 + release_after:
                    fcntl.flock(writer, fcntl.LOCK_UN)

            w.on_sleep = cancel
            monkeypatch.setattr(host_suite, "time", SimpleNamespace(
                sleep=finish_write, monotonic_ns=host_suite.time.monotonic_ns))
            w.drain()
    assert_abandoned(w, "cancelled")
    if release_after:
        assert w.tickets() == [w.other]
        with host_suite.host_suite_slot(kind="next", priority=4, clock=lambda: w.now,
                                        sleep=lambda _: pytest.fail("cancelled ticket blocks head")):
            assert w.tickets() == [w.other]
    else:
        assert w.now == 240
        events = w.queue.get_exec_state(w.task_id)["events"]
        event, = [e for e in events if e["event"] == "host_suite_abandoned"]
        assert event["unresolved_ticket_id"] == w.original["id"]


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


@pytest.mark.parametrize("recovery", ["unchanged", "replaced", "cancelled"])
def test_unknown_lease_waits_despite_free_lock(waiter, monkeypatch, recovery):
    w = waiter
    read = TaskQueue.get_task_status_and_lease
    heartbeats = []
    heartbeat = TaskQueue.record_heartbeat

    def beat(*args, **kwargs):
        heartbeats.append(w.now)
        return heartbeat(*args, **kwargs)

    def unreadable(self, task_id):
        if w.now == 120:
            raise sqlite3.OperationalError("read unavailable")
        return read(self, task_id)

    with ExitStack() as holder:
        holder.enter_context(host_suite.host_suite_slot(kind="holder"))
        w.acquired.clear()

        def advance():
            ticket, = w.tickets()
            if w.now == 120:
                w.original = ticket
                holder.close()
                if recovery == "cancelled":
                    assert w.queue.cancel(w.task_id)
                if recovery == "replaced":
                    with sqlite3.connect(w.queue._db_path) as db:
                        db.execute("UPDATE tasks SET lease_owner='other' WHERE task_id=?", (w.task_id,))
            else:
                assert ticket["id"] == w.original["id"]
                assert ticket["enqueued_at"] == w.original["enqueued_at"]
                assert ticket["expires_at"] > w.original["expires_at"]
                assert not w.acquired and not w.runs

        monkeypatch.setattr(TaskQueue, "record_heartbeat", beat)
        monkeypatch.setattr(TaskQueue, "get_task_status_and_lease", unreadable)
        w.on_sleep = advance
        w.drain()
    assert w.now == 240 and 120 in heartbeats
    assert w.tickets() == []
    if recovery == "unchanged":
        assert w.runs == ["script_test"] and len(w.acquired) == 1
    elif recovery == "replaced":
        assert not w.acquired
        assert_abandoned(w, "lease_changed", "in_progress")
    else:
        assert not w.acquired
        assert_abandoned(w, "cancelled")


@pytest.mark.parametrize("failure", ["before_hook", "after_hook"])
def test_unknown_after_acquisition_releases_until_verified(waiter, monkeypatch, tmp_path, failure):
    w = waiter
    read = TaskQueue.get_task_status_and_lease
    hooks = []

    def unreadable(self, task_id):
        if w.now == 120 and w.acquired and (failure == "before_hook" or hooks):
            raise TimeoutError("post-acquire timeout")
        return read(self, task_id)

    def verify_released():
        ticket, = w.tickets()
        if w.now == 120:
            w.original = ticket
            holder.close()
            return
        assert not w.runs
        assert ticket["id"] == w.original["id"]
        assert ticket["enqueued_at"] == w.original["enqueued_at"]
        with (tmp_path / "suite.lock").open() as probe:
            assert not probe.read()
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)

    monkeypatch.setattr(TaskQueue, "get_task_status_and_lease", unreadable)
    monkeypatch.setattr(auto_batch, "at_acquire", lambda *a: hooks.append(w.now))
    with ExitStack() as holder:
        holder.enter_context(host_suite.host_suite_slot(kind="holder"))
        w.acquired.clear()
        w.on_sleep = verify_released
        w.drain()
    assert w.now == 240 and w.runs == ["script_test"]
    assert hooks == [240 if failure == "before_hook" else 120]
    assert w.tickets() == []


@pytest.mark.parametrize("cancel_after", [0, 1])
def test_cancel_before_isolated_rerun_with_cached_base(run_case, monkeypatch, cancel_after):  # noqa: F811
    node = "tests/test_a.py::test_a"
    monkeypatch.setattr(st, "pr_test_paths", lambda *a: ({"tests/test_a.py"}, set()))
    calls = []

    def runner(command, *args, **kwargs):
        calls.append(command)
        failed = len(calls) == 1 or command != "pytest tests"
        return st.RunOutcome(1 if failed else 0, counts={"failed": int(failed)},
                             node_outcomes={node: "failed" if failed else "passed"})

    def active():
        if len(calls) > cancel_after:
            raise host_suite.HostSuiteAbandoned("cancelled")
        return True

    # Warm the real baseline cache so no base admission can catch the cancel.
    assert run_case(runner)["base"]["cached"] is False
    calls.clear()
    with pytest.raises(host_suite.HostSuiteAbandoned, match="cancelled"):
        run_case(runner, load_gate=st.HostLoadGate(check_active=active))
    assert calls == ["pytest tests"] + ["pytest " + node] * cancel_after


@pytest.mark.parametrize("recovers", [True, False])
def test_unverified_rerun_waits_within_existing_budget(run_case, monkeypatch, recovers):  # noqa: F811
    monkeypatch.setattr(st, "pr_test_paths", lambda *a: ({"tests/test_a.py"}, set()))
    monkeypatch.setenv("AGENT_CREW_SCRIPT_TEST_RERUN_BUDGET_S", "150")
    node = "tests/test_a.py::test_a"
    now = 0
    calls, heartbeats = [], []

    def runner(command, cwd, timeout_s, **kwargs):
        calls.append((command, timeout_s))
        failed = len(calls) == 1
        return st.RunOutcome(1 if failed else 0, counts={"failed": int(failed)},
                             node_outcomes={node: "failed" if failed else "passed"})

    def sleep(seconds):
        nonlocal now
        now += seconds
        assert now <= 150

    gate = st.HostLoadGate(clock=lambda: now, sleep=sleep,
                           on_check=lambda fields: heartbeats.append(now),
                           check_active=lambda: len(calls) < 2 or (recovers and now >= 120))
    result = run_case(runner, load_gate=gate)
    if recovers:
        assert calls[2:] == [("pytest " + node, 30)]
        assert result["outcome"] == st.PASSED
    else:
        assert now == 150 and 120 in heartbeats
        assert len(calls) == 2 and result["reason"] == "script_test_timeout"
