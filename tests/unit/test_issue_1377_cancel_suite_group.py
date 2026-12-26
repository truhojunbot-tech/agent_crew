"""DELETE after admission must stop the active command, including serial reruns."""
import fcntl
import json
import os
import signal
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from agent_crew import host_suite, script_tester
from agent_crew.queue import TaskQueue
from tests.unit.test_issue_772_script_test_stage import (  # noqa: F401
    GREEN,
    PYTEST,
    _task,
    project,
    server,
)

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux process identity")


def _stat(pid):
    return Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()


def _live_group(pgid):
    live = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            fields = _stat(entry.name)
        except OSError:
            continue
        if int(fields[2]) == pgid and fields[0] != b"Z":
            live.append(entry.name)
    return live


@pytest.mark.parametrize("stage,slot", [("head", 0), ("base", 0), ("rerun", 0), ("head", 1)])
def test_delete_running_script(stage, slot, server, project, tmp_path, monkeypatch):  # noqa: F811
    # A failure in an unchanged test, green on base, reaches the real isolated
    # rerun. The child inherits the shell's stdout and refuses TERM.
    address = f"\0suite-{os.getpid()}-{stage}"
    test = f"""
import os, signal, socket, sys, time
from pathlib import Path

def test_one():
    if not Path('head').exists():
        if {stage!r} != 'base':
            return
    elif {stage!r} != 'head' and not any('::test_one' in arg for arg in sys.argv):
        assert False
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
        sock.sendto(str(os.getpgrp()).encode(), {address!r})
    time.sleep(30)
"""
    repo, head = project({"tests/test_a.py": test}, {"head": "changed"})
    monkeypatch.setenv("AGENT_CREW_CANCEL_KILL_GRACE", "0.1")
    app, queue = server[0](repo, {"test_command": PYTEST}, notices=[])
    task = _task(head)
    queue.enqueue(task)
    primary = tmp_path / "host_full_suite.lock"
    lock = primary
    other_job = nullcontext()
    if slot == 1:
        monkeypatch.setenv("AGENT_CREW_HOST_SUITE_SLOTS", "2")
        monkeypatch.setattr(host_suite, "_has_extra_memory", lambda: True)
        other_job = host_suite.host_suite_slot(kind="other_job")
        lock = tmp_path / "host_full_suite.lock.1"
    submit = Mock(side_effect=AssertionError("cancelled executor submitted a result"))
    monkeypatch.setattr(TaskQueue, "submit_result", submit)
    kill = Mock(wraps=os.killpg)
    monkeypatch.setattr(os, "killpg", kill)
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock, TestClient(app) as client, \
            ThreadPoolExecutor(1) as pool, other_job:
        sock.bind(address)
        sock.settimeout(75)
        run = pool.submit(app.state.drain_script_tests)
        pgid = int(sock.recv(64))
        try:
            if stage != "rerun":
                assert json.loads(lock.read_text())["kind"] == "script_test"
            else:
                assert not lock.read_text()
            state = queue.get_exec_state(task.task_id)
            assert state["script_suite_slot"] == (str(lock) if stage != "rerun" else None)
            assert state["script_pgid"] == pgid
            assert state["script_start_ticks"] == int(_stat(pgid)[19])
            start = time.monotonic()
            response = client.delete(f"/tasks/{task.task_id}")
            assert response.status_code == 200
            assert response.json()["worker_termination"] == "script_group_terminated"
            run.result(timeout=10)
            assert not _live_group(pgid)
            with lock.open() as probe:
                assert not probe.read()
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if slot == 1:
                assert json.loads(primary.read_text())["kind"] == "other_job"
                with primary.open() as probe, pytest.raises(BlockingIOError):
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            elapsed = time.monotonic() - start
            assert elapsed < 10
            assert kill.call_args_list == [((pgid, signal.SIGTERM),), ((pgid, signal.SIGKILL),)]
        finally:
            if not run.done() and _live_group(pgid):
                os.killpg(pgid, signal.SIGKILL)
    assert queue.get_task_status(task.task_id) == "cancelled"
    state = queue.get_exec_state(task.task_id)
    assert state["script_pgid"] is state["script_start_ticks"] is state["script_suite_slot"] is None
    assert state["result_posted_at"] is None
    if stage == "base":
        assert not list((tmp_path / "script_test_cache").glob("*.json"))
    assert "script_test" not in queue.get_task_context(task.task_id)
    submit.assert_not_called()


def test_delete_finished_script_never_signals(server, project, monkeypatch):  # noqa: F811
    repo, head = project(GREEN, {"head": "changed"})
    app, queue = server[0](repo, {"test_command": "true"}, notices=[])
    task = _task(head)
    queue.enqueue(task)
    with TestClient(app) as client:
        app.state.drain_script_tests()
        assert queue.get_task_status(task.task_id) == "completed"
        kill = Mock()
        monkeypatch.setattr(os, "killpg", kill)
        assert client.delete(f"/tasks/{task.task_id}").status_code == 409
        kill.assert_not_called()


def test_delete_recycled_group_never_signals(server, tmp_path, monkeypatch):  # noqa: F811
    import subprocess

    app, queue = server[0](str(tmp_path), {}, notices=[])
    task = _task("abc")
    queue.enqueue(task)
    queue.dequeue(agent="script", role="tester")
    queue.record_dispatch(task.task_id, channel="api", agent="script",
                          target="script_tester", lease_owner="script:test")
    kill = Mock()
    monkeypatch.setattr(os, "killpg", kill)
    with TestClient(app) as client, subprocess.Popen(["sleep", "15"], start_new_session=True) as proc:
        try:
            assert queue.set_script_group(task.task_id, "script:test", proc.pid,
                                          int(_stat(proc.pid)[19]) + 1)
            response = client.delete(f"/tasks/{task.task_id}")
            assert response.status_code == 200
            assert response.json()["worker_termination"] != "script_group_terminated"
            kill.assert_not_called()
            assert proc.poll() is None
        finally:
            proc.kill()


def test_cancel_wins_before_group_publication(tmp_path):
    groups = []

    def lost_lease(pgid, ticks):
        groups.append(pgid)
        return False

    with pytest.raises(script_tester.HostSuiteAbandoned):
        script_tester.run_command("exec sleep 30", str(tmp_path), 45, set_group=lost_lease)
    pgid, = groups
    assert not Path(f"/proc/{pgid}").exists()


@pytest.mark.parametrize("leader_after_term,child_ticks,escalate", [
    (None, 20, True),    # Original worker still present after the shell was reaped.
    (None, 21, False),   # No surviving member can prove session ownership.
    (11, 20, False),     # The leader PID was recycled during grace.
])
def test_escalation_rechecks_identity(monkeypatch, leader_after_term, child_ticks, escalate):
    kill = Mock()
    cleanup = Mock()
    monkeypatch.setattr(os, "getsid", lambda pid: pid)
    monkeypatch.setattr(os, "killpg", kill)
    monkeypatch.setattr(script_tester, "kill_session", cleanup)
    monkeypatch.setattr(script_tester, "process_stat", Mock(side_effect=[
        (b"S", 10), (b"S", 10), (None, leader_after_term)]))
    monkeypatch.setattr(script_tester, "session_members", Mock(side_effect=[
        [(1234, 10), (1235, 20)], [(1235, child_ticks)]]))
    script_tester.terminate_script_group(1234, 10, 0)
    expected = [((1234, signal.SIGTERM),)]
    if escalate:
        expected.append(((1234, signal.SIGKILL),))
    assert kill.call_args_list == expected
    assert cleanup.called == escalate
