"""#1101 v2.1: script test rows end on PR close or cancel, keep one slot, and age fairly."""
from __future__ import annotations

import fcntl
import json
import os
import signal
import site
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from agent_crew import github, host_suite, process_cleanup, script_tester as st
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from tests.unit.test_issue_772_script_test_stage import (  # noqa: F401
    GREEN,
    PR,
    PYTEST,
    _task,
    project,
    server,
)

pytestmark = pytest.mark.usefixtures("admit_crew_run")
_LINUX_ONLY = pytest.mark.skipif(sys.platform != "linux", reason="Linux procfs / PDEATHSIG")


def _stat(pid: int | str) -> list[bytes]:
    return Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()


def _live_group(pgid: int) -> list[str]:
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


def _slot_is_free(lock_path: Path) -> bool:
    with lock_path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(handle, fcntl.LOCK_UN)
        return True


class _FakeClock:
    def __init__(self, start: float = 0.0, wall: float = 1_700_000_000.0):
        self.now = start
        self.wall = wall

    def clock(self) -> float:
        return self.now

    def wall_clock(self) -> float:
        return self.wall

    def advance(self, seconds: float) -> None:
        self.now += seconds
        self.wall += seconds

    def sleep(self, seconds: float) -> None:
        self.advance(seconds)


# ── Part A: PR check at slot acquisition and every 5 min during run (cases 35-42) ──


@pytest.mark.parametrize("case", [
    "35_closed_while_waiting",
    "37_merged_in_batch_untouches_batch_row",
    "40_github_error_and_unknown_continue",
    "41_no_pr_number_skips_check",
    "42_reads_row_own_repo_never_default",
    "42_missing_repo_never_reads_default",
    "rollback_pr_check_off",
])
def test_cases_35_37_40_41_42_pre_run_pr_check(case, server, project, tmp_path, monkeypatch):  # noqa: F811
    repo, head = project(GREEN, {"tests/test_b.py": "def test_two():\n    assert True\n"})
    app, queue = server[0](repo, {"test_command": "true"}, notices=[])
    lock = tmp_path / "host_full_suite.lock"
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(lock))
    if case == "rollback_pr_check_off":
        monkeypatch.setenv("AGENT_CREW_TEST_PR_CHECK", "0")

    calls: list[tuple[int, str | None]] = []
    calls_before_run: list[tuple[int, str | None]] = []
    get_repo_before_run: list[bool] = []
    runs: list[str] = []
    fake_clock = _FakeClock()

    def fake_pr_state(pr_number, repo=None, **kw):
        # Verify the check runs outside every SQLite write lock.
        with sqlite3.connect(queue._db_path, timeout=0.2) as probe:
            probe.execute("BEGIN IMMEDIATE")
            probe.rollback()
        calls.append((pr_number, repo))
        if case in ("35_closed_while_waiting", "rollback_pr_check_off"):
            return "closed"
        if case == "37_merged_in_batch_untouches_batch_row":
            return "merged" if pr_number == PR else "open"
        if case == "40_github_error_and_unknown_continue":
            raise RuntimeError("gh silent")
        return "open"

    monkeypatch.setattr(github, "pr_state", fake_pr_state)
    orig_get_repo = github.get_repo
    monkeypatch.setattr(github, "get_repo", lambda **kw: (
        get_repo_before_run.append(True) if not runs else None,
        orig_get_repo(**kw))[1])

    orig_execute = st.execute_test_task

    def stub_runner(cmd, cwd, timeout_s, *, env=None):
        calls_before_run.extend(calls)
        runs.append(cmd)
        return st.RunOutcome(0, counts={"passed": 1}, node_outcomes={"tests/test_a.py::test_one": "passed"})

    monkeypatch.setattr(st, "execute_test_task", lambda *a, **kw: orig_execute(*a, runner=stub_runner, **kw))

    holder = host_suite.host_suite_slot(kind="other")
    if case == "35_closed_while_waiting":
        holder.__enter__()
        orig_from_env = st.HostLoadGate.from_env

        def sleep_then_release(seconds):
            fake_clock.sleep(seconds)
            holder.__exit__(None, None, None)

        monkeypatch.setattr(st.HostLoadGate, "from_env", classmethod(
            lambda cls, **kw: orig_from_env(clock=fake_clock.clock, sleep=sleep_then_release, **kw)))

    if case == "41_no_pr_number_skips_check":
        task = TaskRequest(task_id="test-branch-only", task_type="test", description="Branch test",
                           branch="main", context={"base_branch": "main", "reviewed_sha": head,
                                                   "repo": "owner/repo"})
    elif case == "42_reads_row_own_repo_never_default":
        task = _task(head, repo="other-org/other-repo")
    elif case == "42_missing_repo_never_reads_default":
        task = _task(head, repo="")
    else:
        task = _task(head)
    queue.enqueue(task)

    batch_task = None
    if case == "37_merged_in_batch_untouches_batch_row":
        subprocess.run(["git", "-C", repo, "push", "-q", "origin", f"{head}:refs/pull/99/head"], check=True)
        batch_task = TaskRequest(
            task_id="test-batch-99", task_type="test", description="Batch PR #99",
            branch="feature",
            context={"pr_number": 99, "base_branch": "main", "reviewed_sha": head, "repo": "owner/repo"})
        queue.enqueue(batch_task)

    with TestClient(app):
        app.state.drain_script_tests()

    assert _slot_is_free(lock)
    row = queue.get_task(task.task_id)
    events = queue.get_exec_state(task.task_id)["events"]

    if case == "35_closed_while_waiting":
        assert row.status == "cancelled"
        assert runs == []
        assert queue.get_exec_state(task.task_id)["result_posted_at"] is None
        assert any(e["event"] == "cancelled" and e["reason"] == "pr_closed" for e in events)
        assert not queue.has_successor(task.task_id)
    elif case == "37_merged_in_batch_untouches_batch_row":
        assert row.status == "cancelled"
        assert any(e["event"] == "cancelled" and e["reason"] == "pr_merged" for e in events)
        assert queue.get_task(batch_task.task_id).status == "completed"
        assert len(runs) == 1
    elif case == "40_github_error_and_unknown_continue":
        assert row.status == "completed"
        assert len([e for e in events if e["event"] == st.PR_CHECK_UNREAD_EVENT]) == 1
    elif case == "41_no_pr_number_skips_check":
        assert row.status == "completed"
        assert calls_before_run == []
    elif case == "42_reads_row_own_repo_never_default":
        assert row.status == "completed"
        assert calls_before_run == [(PR, "other-org/other-repo")]
    elif case == "42_missing_repo_never_reads_default":
        assert row.status == "completed"
        assert calls_before_run == []
        assert get_repo_before_run == []
        assert len([e for e in events if e["event"] == st.PR_CHECK_UNREAD_EVENT]) == 1
    elif case == "rollback_pr_check_off":
        assert row.status == "completed"
        assert calls_before_run == []


@pytest.mark.parametrize("case,states,expect_status,expect_reason", [
    ("36_closed_during_run", ["open", "closed", "closed"], "cancelled", "pr_closed"),
    ("36_merged_during_run", ["open", "closed", "merged"], "cancelled", "pr_merged"),
    ("38_reopened_within_60s", ["open", "closed", "open"], "completed", None),
    ("40_mid_run_error_never_ends", ["open", "closed", "unknown"], "completed", None),
    ("rollback_pr_check_off", ["closed", "closed", "closed"], "completed", None),
])
def test_cases_36_38_40_mid_run_pr_check_with_fake_clock(
        case, states, expect_status, expect_reason, server, project, tmp_path, monkeypatch):  # noqa: F811
    repo, head = project(GREEN, {"tests/test_b.py": "def test_two():\n    assert True\n"})
    monkeypatch.setenv("AGENT_CREW_CANCEL_KILL_GRACE", "0.1")
    monkeypatch.setattr(st, "_COMMAND_POLL_S", 0.02)
    if case == "rollback_pr_check_off":
        monkeypatch.setenv("AGENT_CREW_TEST_PR_CHECK", "0")
    lock = tmp_path / "host_full_suite.lock"
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(lock))

    # Real command: sleeps briefly while fake clock advances across 5m + 60s checks.
    done_flag = tmp_path / "done.flag"
    wait_script = tmp_path / "wait_cmd.py"
    wait_script.write_text(
        f"import pathlib, time\n"
        f"end = time.monotonic() + 5\n"
        f"while not pathlib.Path({str(done_flag)!r}).exists() and time.monotonic() < end:\n"
        f"    time.sleep(0.02)\n"
        f"print('1 passed in 0.1s')\n"
    )
    cmd = f"{sys.executable} {wait_script}"
    app, queue = server[0](repo, {"test_command": cmd}, notices=[])
    task = _task(head)
    queue.enqueue(task)

    seq = list(states)
    reads = []
    fake_now = [0.0]

    def fake_clock():
        # Advance 30s per poll inside run_command so 300s + 60s takes ~0.3s real time.
        if reads:
            fake_now[0] += 30.0
        return fake_now[0]

    def fake_pr_state(pr_number, repo=None, **kw):
        val = seq.pop(0) if len(seq) > 1 else seq[0]
        reads.append((fake_now[0], val))
        if len(reads) >= 3 and expect_status == "completed":
            done_flag.write_text("ok")
        return val

    if case == "rollback_pr_check_off":
        done_flag.write_text("ok")
    monkeypatch.setattr(github, "pr_state", fake_pr_state)
    orig_from_env = st.HostLoadGate.from_env
    monkeypatch.setattr(st.HostLoadGate, "from_env", classmethod(
        lambda cls, **kw: orig_from_env(clock=fake_clock, **kw)))

    with TestClient(app):
        app.state.drain_script_tests()

    assert _slot_is_free(lock)
    row = queue.get_task(task.task_id)
    assert row.status == expect_status
    events = queue.get_exec_state(task.task_id)["events"]
    if expect_reason:
        assert fake_now[0] <= 420.0  # stopped within 6 min (300s + 60s)
        assert queue.get_exec_state(task.task_id)["result_posted_at"] is None
        assert any(e["event"] == "cancelled" and e["reason"] == expect_reason for e in events)
        assert not queue.has_successor(task.task_id)
    elif case == "40_mid_run_error_never_ends":
        assert len([e for e in events if e["event"] == st.PR_CHECK_UNREAD_EVENT]) == 1


def test_case_39_reopened_pr_admits_new_test_row_for_same_head(server, project, monkeypatch):  # noqa: F811
    repo, head = project(GREEN, {"tests/test_b.py": "def test_two():\n    assert True\n"})
    app, queue = server[0](repo, {"test_command": PYTEST}, notices=[])
    pr_status = {"value": "closed"}
    monkeypatch.setattr(github, "pr_state", lambda *a, **kw: pr_status["value"])

    first = _task(head)
    queue.enqueue(first)
    with TestClient(app) as client:
        app.state.drain_script_tests()
        assert queue.get_task(first.task_id).status == "cancelled"
        # PR reopens: enqueue a brand-new test row for the exact same head.
        pr_status["value"] = "open"
        resp = client.post("/tasks", json={
            "task_id": "test-review-reopened-1",
            "task_type": "test",
            "description": "Retest reopened PR #7",
            "branch": "feature",
            "context": {"pr_number": PR, "base_branch": "main",
                        "reviewed_sha": head, "repo": "owner/repo", "risk_tier": 1},
        })
        assert resp.status_code in (200, 201), resp.text
        app.state.drain_script_tests()
    assert queue.get_task("test-review-reopened-1").status == "completed"


# ── Part B: Cancel stops the suite (cases 43-46 + PR #1380 tests) ──


def test_case_43_cancel_during_wait_leaves_queue_and_reports_stopping(
        server, project, tmp_path, monkeypatch):  # noqa: F811
    repo, head = project(GREEN, {"tests/test_b.py": "def test_two():\n    assert True\n"})
    app, queue = server[0](repo, {"test_command": "true"}, notices=[])
    lock = tmp_path / "host_full_suite.lock"
    qfile = tmp_path / "host_full_suite.lock.queue.json"
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(lock))
    task = _task(head)
    queue.enqueue(task)

    waiting = threading.Event()
    orig_from_env = st.HostLoadGate.from_env

    def wait_and_signal(cls, **kw):
        orig_on_check = kw.get("on_check")
        def on_check(reading):
            if orig_on_check:
                orig_on_check(reading)
            if reading.get("host_suite_contended"):
                waiting.set()
        kw["on_check"] = on_check
        return orig_from_env(**kw)

    monkeypatch.setattr(st.HostLoadGate, "from_env", classmethod(wait_and_signal))
    with host_suite.host_suite_slot(kind="holder"), TestClient(app) as client, ThreadPoolExecutor(1) as pool:
        fut = pool.submit(app.state.drain_script_tests)
        assert waiting.wait(timeout=5)
        assert [t["task_id"] for t in json.loads(qfile.read_text())] == [task.task_id]
        resp = client.delete(f"/tasks/{task.task_id}")
        assert resp.status_code == 200
        assert resp.json()["worker_termination"] == "script_suite_stopping"
        fut.result(timeout=5)
    assert json.loads(qfile.read_text()) == []
    assert queue.get_task_status(task.task_id) == "cancelled"
    assert queue.get_exec_state(task.task_id)["result_posted_at"] is None


@_LINUX_ONLY
@pytest.mark.parametrize("stage,slot", [("head", 0), ("base", 0), ("rerun", 0), ("head", 1)])
def test_case_44_delete_running_script_ignores_sigterm(
        stage, slot, server, project, tmp_path, monkeypatch):  # noqa: F811
    """Moved from PR #1380 and updated for v2.1 one-slot + script_suite_stopping."""
    address = f"\0suite-1101-{os.getpid()}-{stage}-{slot}"
    test = f"""
import os, signal, socket, subprocess, sys, time
from pathlib import Path

def test_one():
    if not Path('head').exists():
        if {stage!r} != 'base':
            return
    elif {stage!r} != 'head' and not any('::test_one' in arg for arg in sys.argv):
        assert False
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    # Spawn a child worker that also ignores SIGTERM to prove session cleanup.
    subprocess.Popen([sys.executable, "-c",
                      "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"])
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
        sock.sendto(str(os.getpgrp()).encode(), {address!r})
    time.sleep(30)
"""
    repo, head = project({"tests/test_a.py": test}, {"head": "changed"})
    monkeypatch.setenv("AGENT_CREW_CANCEL_KILL_GRACE", "0.15")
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
        sock.settimeout(60)
        run = pool.submit(app.state.drain_script_tests)
        pgid = int(sock.recv(64))
        try:
            # Under v2.1 Change 6 (one slot per row), even rerun still holds the slot.
            assert json.loads(lock.read_text())["kind"] == "script_test"
            state = queue.get_exec_state(task.task_id)
            assert state["script_suite_slot"] == str(lock)
            assert state["script_pgid"] == pgid
            assert state["script_start_ticks"] == int(_stat(pgid)[19])
            start = time.monotonic()
            response = client.delete(f"/tasks/{task.task_id}")
            assert response.status_code == 200
            assert response.json()["worker_termination"] == "script_suite_stopping"
            run.result(timeout=10)
            assert not _live_group(pgid)
            assert _slot_is_free(lock)
            assert not lock.read_text()
            if slot == 1:
                assert json.loads(primary.read_text())["kind"] == "other_job"
                assert not _slot_is_free(primary)
            assert time.monotonic() - start < 10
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


def test_case_45_cancel_same_second_suite_ends_and_finished_never_signals(
        server, project, tmp_path, monkeypatch):  # noqa: F811
    repo, head = project(GREEN, {"tests/test_b.py": "def test_two():\n    assert True\n"})
    lock = tmp_path / "host_full_suite.lock"
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(lock))
    app, queue = server[0](repo, {"test_command": "true"}, notices=[])
    task = _task(head)
    queue.enqueue(task)
    releases = []
    orig_release = host_suite._release_slot
    monkeypatch.setattr(host_suite, "_release_slot", lambda h: releases.append(h.name) or orig_release(h))

    # Race DELETE right after run_command finishes, before result submission.
    orig_run = st.run_command
    with TestClient(app) as client:
        def race_at_end(*args, **kwargs):
            out = orig_run(*args, **kwargs)
            assert client.delete(f"/tasks/{task.task_id}").status_code == 200
            return out
        monkeypatch.setattr(st, "run_command", race_at_end)
        app.state.drain_script_tests()
        assert queue.get_task_status(task.task_id) == "cancelled"
        assert len(releases) == 1
        assert _slot_is_free(lock)
        assert queue.get_exec_state(task.task_id)["result_posted_at"] is None

    # Finished row: DELETE returns 409 and never signals (from PR #1380).
    monkeypatch.setattr(st, "run_command", orig_run)
    done_task = TaskRequest(task_id="test-done-45", task_type="test", description="Done",
                            branch="feature", context={"pr_number": PR, "base_branch": "main",
                                                       "reviewed_sha": head, "repo": "owner/repo"})
    queue.enqueue(done_task)
    with TestClient(app) as client:
        app.state.drain_script_tests()
        assert queue.get_task_status(done_task.task_id) == "completed"
        kill = Mock()
        monkeypatch.setattr(os, "killpg", kill)
        assert client.delete(f"/tasks/{done_task.task_id}").status_code == 409
        kill.assert_not_called()


@pytest.mark.parametrize("cancel_at", ["collection_to_head", "head_to_base", "before_rerun"])
def test_case_46_cancel_between_parts_stops_next_part(
        cancel_at, server, project, tmp_path, monkeypatch):  # noqa: F811
    repo, head = project(GREEN, {"tests/test_b.py": "def test_two():\n    assert True\n"})
    lock = tmp_path / "host_full_suite.lock"
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(lock))
    app, queue = server[0](repo, {"test_command": PYTEST}, notices=[])
    task = _task(head)
    queue.enqueue(task)
    node = "tests/test_a.py::test_one"
    calls = []
    if cancel_at == "collection_to_head":
        monkeypatch.setattr(st, "selection_plan", lambda *a, **kw: {
            "command": PYTEST, "collection_command": f"{PYTEST} --collect-only",
            "selected_test_files": ["tests/test_a.py"], "effective_test_scope": "targeted",
            "test_scope_source": "test"})
    monkeypatch.setattr(st, "pr_test_paths", lambda *a: ({"tests/test_a.py"}, set()))
    orig_execute = st.execute_test_task

    with TestClient(app) as client:
        def runner(command, cwd, timeout_s, *, env=None):
            calls.append(command)
            if cancel_at == "collection_to_head" and len(calls) == 1:
                assert client.delete(f"/tasks/{task.task_id}").status_code == 200
                return st.RunOutcome(0, counts={"passed": 1})
            if cancel_at == "head_to_base" and len(calls) == 1:
                assert client.delete(f"/tasks/{task.task_id}").status_code == 200
                return st.RunOutcome(1, counts={"failed": 1}, node_outcomes={node: "failed"})
            if cancel_at == "before_rerun":
                if len(calls) == 1:
                    return st.RunOutcome(1, counts={"failed": 1}, node_outcomes={node: "failed"})
                if len(calls) == 2:
                    assert client.delete(f"/tasks/{task.task_id}").status_code == 200
                    return st.RunOutcome(0, counts={"passed": 1}, node_outcomes={node: "passed"})
            pytest.fail(f"next part must not start: {calls}")

        monkeypatch.setattr(st, "execute_test_task", lambda *a, **kw: orig_execute(*a, runner=runner, **kw))
        app.state.drain_script_tests()

    expected_calls = 2 if cancel_at == "before_rerun" else 1
    assert len(calls) == expected_calls
    assert queue.get_task_status(task.task_id) == "cancelled"
    assert _slot_is_free(lock)


@_LINUX_ONLY
def test_pr1380_invariants_and_cancel_kill_rollback(server, tmp_path, monkeypatch):  # noqa: F811
    # 1. Default kill grace is 10 s.
    monkeypatch.delenv("AGENT_CREW_SCRIPT_CANCEL_KILL_GRACE", raising=False)
    monkeypatch.delenv("AGENT_CREW_CANCEL_KILL_GRACE", raising=False)
    assert st._script_kill_grace() == 10.0

    # 2. Cancel wins before group publication (PR #1380).
    groups = []
    with pytest.raises(st.HostSuiteAbandoned):
        st.run_command("exec sleep 30", str(tmp_path), 45, set_group=lambda pgid, _: groups.append(pgid) and False)
    assert not Path(f"/proc/{groups[0]}").exists()

    # 3. Recycled group on DELETE never signals (PR #1380).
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
            assert queue.set_script_group(task.task_id, "script:test", proc.pid, int(_stat(proc.pid)[19]) + 1)
            resp = client.delete(f"/tasks/{task.task_id}")
            assert resp.status_code == 200
            assert resp.json()["worker_termination"] == "process_group_unavailable"
            kill.assert_not_called()
            assert proc.poll() is None
        finally:
            proc.kill()

    # 4. Rollback AGENT_CREW_TEST_CANCEL_KILL=0 restores pane_worker_not_killable.
    monkeypatch.setenv("AGENT_CREW_TEST_CANCEL_KILL", "0")
    t2 = TaskRequest(task_id="test-cancel-off", task_type="test", description="Off",
                     branch="feature", context={"pr_number": 9, "base_branch": "main",
                                                "reviewed_sha": "a" * 40, "repo": "owner/repo"})
    queue.enqueue(t2)
    queue.dequeue(agent="script", role="tester")
    with TestClient(app) as client:
        resp = client.delete(f"/tasks/{t2.task_id}")
        assert resp.status_code == 200
        assert resp.json()["worker_termination"] == "pane_worker_not_killable"


@pytest.mark.parametrize("leader_after_term,child_ticks,escalate", [
    (None, 20, True),    # Original worker still present after shell reaped.
    (None, 21, False),   # No surviving member can prove session ownership.
    (11, 20, False),     # Leader PID was recycled during grace.
])
def test_pr1380_escalation_rechecks_identity(monkeypatch, leader_after_term, child_ticks, escalate):
    kill, cleanup = Mock(), Mock()
    monkeypatch.setattr(os, "getsid", lambda pid: pid)
    monkeypatch.setattr(os, "killpg", kill)
    monkeypatch.setattr(st, "kill_session", cleanup)
    monkeypatch.setattr(st, "process_stat", Mock(side_effect=[
        (b"S", 10), (b"S", 10), (None, leader_after_term)]))
    monkeypatch.setattr(st, "session_members", Mock(side_effect=[
        [(1234, 10), (1235, 20)], [(1235, child_ticks)]]))
    st.terminate_script_group(1234, 10, 0)
    expected = [((1234, signal.SIGTERM),)] + ([((1234, signal.SIGKILL),)] if escalate else [])
    assert kill.call_args_list == expected
    assert cleanup.called == escalate


# ── Part C: Killed server — leader + marker startup recovery (cases 1-11 & 49) ──


def _live_session_pids(sid: int) -> list[int]:
    live: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            fields = _stat(entry.name)
        except OSError:
            continue
        if int(fields[3]) == sid and fields[0] not in (b"Z", b"X"):
            live.append(int(entry.name))
    return sorted(live)


def _kill_pids_quietly(pids) -> None:
    for pid in set(pids):
        if pid and pid != os.getpid():
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


def _wait_until(pred, *, timeout: float = 5.0, interval: float = 0.03) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return bool(pred())


def _write_slow_pytest_files(base_dir: Path, ready_addr: str) -> None:
    body = (
        "import os, socket, time\n"
        "def _hold():\n"
        "    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:\n"
        f"        s.sendto(str(os.getpid()).encode(), {ready_addr!r})\n"
        "    time.sleep(20)\n"
        "def test_one():\n"
        "    _hold()\n"
        "def test_two():\n"
        "    _hold()\n"
    )
    (base_dir / "test_slow.py").write_text(body)
    sub = base_dir / "sub"
    sub.mkdir(exist_ok=True)
    (sub / "test_slow.py").write_text(body)


def _command_for_form(form: str) -> tuple[str, int]:
    py = sys.executable
    if form == "plain":
        return f"{py} -m pytest -q -p no:cacheprovider test_slow.py", 1
    if form == "xdist_n2":
        return f"{py} -m pytest -q -p no:cacheprovider -n 2 test_slow.py", 2
    if form == "compound":
        return f"cd sub && {py} -m pytest -q -p no:cacheprovider test_slow.py", 1
    if form == "exec":
        return f"exec {py} -m pytest -q -p no:cacheprovider test_slow.py", 1
    raise ValueError(form)


def _child_py_env(src: str) -> dict[str, str]:
    env = {**os.environ, "PYTHONPATH": src, "PYTHONDONTWRITEBYTECODE": "1"}
    if site.USER_BASE:
        env["PYTHONUSERBASE"] = site.USER_BASE
    return env


def _spawn_parent_suite(
    cwd: Path,
    command: str,
    ready_addr: str,
    *,
    expected_ready: int,
    suite_marker: str | None = None,
) -> tuple[subprocess.Popen, int, int, list[int]]:
    """Launch a real parent running ``st.run_command`` and wait until pytest is live."""
    src = str(Path(st.__file__).parents[1])
    marker_arg = f", suite_marker={suite_marker!r}" if suite_marker is not None else ""
    parent_code = (
        "from agent_crew import script_tester as st\n"
        "def pub(pgid, ticks):\n"
        "    if pgid:\n"
        "        print(pgid, ticks, flush=True)\n"
        "    return True\n"
        f"out = st.run_command({command!r}, '.', 60, set_group=pub{marker_arg})\n"
        "print('UNEXPECTED_EXIT', out.exit_code, out.output_tail, flush=True)\n"
    )
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
        sock.bind(ready_addr)
        sock.settimeout(15)
        parent = subprocess.Popen(
            [sys.executable, "-c", parent_code],
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=_child_py_env(src),
        )
        line = parent.stdout.readline()
        assert line, f"parent died before group publish: {parent.stderr.read()}"
        leader_pid, leader_ticks = map(int, line.split())
        try:
            worker_pids = [int(sock.recv(64)) for _ in range(expected_ready)]
        except TimeoutError:
            rest_out = parent.stdout.read() if parent.poll() is not None else ""
            rest_err = parent.stderr.read() if parent.poll() is not None else ""
            parent.kill()
            parent.wait(timeout=5)
            _kill_pids_quietly(_live_session_pids(leader_pid))
            raise AssertionError(
                f"pytest did not signal ready for {command!r}: "
                f"rc={parent.returncode} out={rest_out!r} err={rest_err!r}"
            )
    return parent, leader_pid, leader_ticks, worker_pids


def _seed_in_progress_script_row(
    queue: TaskQueue,
    task: TaskRequest,
    *,
    pgid: int | None = None,
    ticks: int | None = None,
    slot: str | None = None,
    lease_owner: str = "script:dead",
) -> None:
    queue.enqueue(task)
    queue.dequeue(agent="script", role="tester", claim_source="script_tester")
    queue.record_dispatch(
        task.task_id, channel="api", agent="script",
        target="script_tester", lease_owner=lease_owner,
    )
    if pgid is not None:
        assert queue.set_script_group(task.task_id, lease_owner, pgid, ticks, slot=slot)


@_LINUX_ONLY
@pytest.mark.parametrize("form", ["plain", "xdist_n2", "compound", "exec"])
def test_case_1_killed_parent_stops_all_command_forms_before_restart(form, tmp_path):
    """Case 1: SIGKILL parent leaves 0 suite processes within grace before any new server starts."""
    ready_addr = f"\0suite-1101-c1-{os.getpid()}-{form}"
    _write_slow_pytest_files(tmp_path, ready_addr)
    command, expected_ready = _command_for_form(form)
    parent, leader_pid, _ticks, worker_pids = _spawn_parent_suite(
        tmp_path, command, ready_addr, expected_ready=expected_ready,
    )
    try:
        assert _live_session_pids(leader_pid)
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=5)
        gone = _wait_until(lambda: not _live_session_pids(leader_pid), timeout=4.0)
        left = _live_session_pids(leader_pid)
        assert gone and left == [], f"form={form} left live session processes: {left}"
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        _kill_pids_quietly([*_live_session_pids(leader_pid), *worker_pids])


@_LINUX_ONLY
@pytest.mark.parametrize("form", ["plain", "xdist_n2", "compound", "exec"])
def test_case_2_killed_parent_and_leader_startup_stops_all_forms_before_requeue(
        form, server, tmp_path, monkeypatch):  # noqa: F811
    """Case 2: SIGKILL parent + leader; startup marker stop clears all processes before requeue."""
    monkeypatch.setenv("AGENT_CREW_CANCEL_KILL_GRACE", "0.2")
    app, queue = server[0](str(tmp_path), {}, notices=[])
    db_hash = process_cleanup.script_suite_db_hash(queue._db_path)
    task = _task("a" * 40)
    marker = process_cleanup.script_suite_marker(queue._db_path, task.task_id)
    ready_addr = f"\0suite-1101-c2-{os.getpid()}-{form}"
    _write_slow_pytest_files(tmp_path, ready_addr)
    command, expected_ready = _command_for_form(form)
    parent, leader_pid, leader_ticks, worker_pids = _spawn_parent_suite(
        tmp_path, command, ready_addr, expected_ready=expected_ready, suite_marker=marker,
    )
    try:
        _seed_in_progress_script_row(queue, task, pgid=leader_pid, ticks=leader_ticks)
        # Kill both parent AND leader with SIGKILL so nothing passes SIGTERM on.
        os.kill(leader_pid, signal.SIGKILL)
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=5)
        assert _wait_until(lambda: leader_pid not in _live_session_pids(leader_pid), timeout=3.0)
        assert _live_session_pids(leader_pid), f"expected surviving suite processes for {form}"
        assert task.task_id in process_cleanup.find_script_suite_processes(db_hash)

        requeue_observations: list[tuple[list[int], dict]] = []
        orig_requeue = TaskQueue.requeue

        def observe_requeue(self, tid, *a, **kw):
            if tid == task.task_id:
                requeue_observations.append((
                    _live_session_pids(leader_pid),
                    process_cleanup.find_script_suite_processes(db_hash),
                ))
            return orig_requeue(self, tid, *a, **kw)

        monkeypatch.setattr(TaskQueue, "requeue", observe_requeue)
        with TestClient(app):
            pass

        assert _live_session_pids(leader_pid) == []
        assert process_cleanup.find_script_suite_processes(db_hash) == {}
        assert requeue_observations == [([], {})]
        assert queue.get_task_status(task.task_id) == "pending"
        state = queue.get_exec_state(task.task_id)
        assert state["script_pgid"] is None
        assert any(
            e["event"] == "script_suite_startup_stop" and e["outcome"] == "stopped"
            for e in state["events"]
        )
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        _kill_pids_quietly([*_live_session_pids(leader_pid), *worker_pids])


@_LINUX_ONLY
def test_case_3_server_dies_after_spawn_before_group_stored(server, tmp_path, monkeypatch):  # noqa: F811
    """Case 3: server dies between spawn and set_group; startup stop still finds and stops suite."""
    monkeypatch.setenv("AGENT_CREW_CANCEL_KILL_GRACE", "0.2")
    app, queue = server[0](str(tmp_path), {}, notices=[])
    db_hash = process_cleanup.script_suite_db_hash(queue._db_path)
    task = _task("a" * 40)
    marker = process_cleanup.script_suite_marker(queue._db_path, task.task_id)
    ready_addr = f"\0suite-1101-c3-{os.getpid()}"
    _write_slow_pytest_files(tmp_path, ready_addr)
    command, expected_ready = _command_for_form("plain")
    parent, leader_pid, _ticks, worker_pids = _spawn_parent_suite(
        tmp_path, command, ready_addr, expected_ready=expected_ready, suite_marker=marker,
    )
    try:
        # DB row is in_progress with NULL script_pgid/script_start_ticks (died before set_group).
        _seed_in_progress_script_row(queue, task, pgid=None, ticks=None)
        assert queue.get_exec_state(task.task_id)["script_pgid"] is None
        os.kill(leader_pid, signal.SIGKILL)
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=5)
        assert _live_session_pids(leader_pid)

        with TestClient(app):
            pass

        assert _live_session_pids(leader_pid) == []
        assert process_cleanup.find_script_suite_processes(db_hash) == {}
        assert queue.get_task_status(task.task_id) == "pending"
        events = queue.get_exec_state(task.task_id)["events"]
        assert any(e["event"] == "script_suite_startup_stop" and e["outcome"] == "stopped"
                   for e in events)
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        _kill_pids_quietly([*_live_session_pids(leader_pid), *worker_pids])


@_LINUX_ONLY
def test_case_4_server_dies_after_stop_before_group_cleared(server, tmp_path, monkeypatch):  # noqa: F811
    """Case 4: crash after stop and before clear; next start clears and requeues exactly once."""
    monkeypatch.setenv("AGENT_CREW_CANCEL_KILL_GRACE", "0.2")
    app1, queue = server[0](str(tmp_path), {}, notices=[])
    db_hash = process_cleanup.script_suite_db_hash(queue._db_path)
    task = _task("a" * 40)
    marker = process_cleanup.script_suite_marker(queue._db_path, task.task_id)
    ready_addr = f"\0suite-1101-c4-{os.getpid()}"
    _write_slow_pytest_files(tmp_path, ready_addr)
    command, expected_ready = _command_for_form("plain")
    parent, leader_pid, leader_ticks, worker_pids = _spawn_parent_suite(
        tmp_path, command, ready_addr, expected_ready=expected_ready, suite_marker=marker,
    )
    try:
        _seed_in_progress_script_row(queue, task, pgid=leader_pid, ticks=leader_ticks)
        os.kill(leader_pid, signal.SIGKILL)
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=5)
        assert _live_session_pids(leader_pid)

        # First startup stops the suite, then crashes before clearing the group.
        orig_clear = TaskQueue.clear_script_group
        monkeypatch.setattr(
            TaskQueue, "clear_script_group",
            lambda self, tid: (_ for _ in ()).throw(RuntimeError("simulated crash before clear")),
        )
        with TestClient(app1):
            pass

        assert _live_session_pids(leader_pid) == []
        assert process_cleanup.find_script_suite_processes(db_hash) == {}
        assert queue.get_task_status(task.task_id) == "in_progress"
        assert queue.get_exec_state(task.task_id)["script_pgid"] == leader_pid

        # Second startup clears group and requeues once.
        monkeypatch.setattr(TaskQueue, "clear_script_group", orig_clear)
        with TestClient(app1):
            pass
        assert queue.get_task_status(task.task_id) == "pending"
        assert queue.get_exec_state(task.task_id)["script_pgid"] is None
        requeued_events = [
            e for e in queue.get_exec_state(task.task_id)["events"]
            if e["event"] == "requeued" and e.get("reason") == "server_restart_script_orphan"
        ]
        assert len(requeued_events) == 1

        # Third startup is a no-op: still requeued only once.
        with TestClient(app1):
            pass
        assert queue.get_task_status(task.task_id) == "pending"
        requeued_events_after = [
            e for e in queue.get_exec_state(task.task_id)["events"]
            if e["event"] == "requeued" and e.get("reason") == "server_restart_script_orphan"
        ]
        assert len(requeued_events_after) == 1
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        _kill_pids_quietly([*_live_session_pids(leader_pid), *worker_pids])


@_LINUX_ONLY
def test_case_5_cancelled_while_server_down_stops_suite_stays_cancelled(
        server, tmp_path, monkeypatch):  # noqa: F811
    """Case 5: row cancelled while server is down; startup stops its suite and keeps it cancelled."""
    monkeypatch.setenv("AGENT_CREW_CANCEL_KILL_GRACE", "0.2")
    app, queue = server[0](str(tmp_path), {}, notices=[])
    db_hash = process_cleanup.script_suite_db_hash(queue._db_path)
    task = _task("a" * 40)
    marker = process_cleanup.script_suite_marker(queue._db_path, task.task_id)
    ready_addr = f"\0suite-1101-c5-{os.getpid()}"
    _write_slow_pytest_files(tmp_path, ready_addr)
    command, expected_ready = _command_for_form("plain")
    parent, leader_pid, leader_ticks, worker_pids = _spawn_parent_suite(
        tmp_path, command, ready_addr, expected_ready=expected_ready, suite_marker=marker,
    )
    try:
        _seed_in_progress_script_row(queue, task, pgid=leader_pid, ticks=leader_ticks)
        os.kill(leader_pid, signal.SIGKILL)
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=5)
        assert _live_session_pids(leader_pid)

        # Row is cancelled offline while the server is down.
        assert queue.cancel(task.task_id, reason="operator_while_down")
        assert queue.get_task_status(task.task_id) == "cancelled"

        with TestClient(app):
            pass

        assert _live_session_pids(leader_pid) == []
        assert process_cleanup.find_script_suite_processes(db_hash) == {}
        assert queue.get_task_status(task.task_id) == "cancelled"
        assert queue.get_exec_state(task.task_id)["script_pgid"] is None
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        _kill_pids_quietly([*_live_session_pids(leader_pid), *worker_pids])


@_LINUX_ONLY
@pytest.mark.parametrize("case", [
    "6_other_start_ticks",
    "6_same_start_ticks_after_reboot",
    "49_other_bot_slot_untouched",
])
def test_case_6_and_49_unrelated_pid_and_other_bot_slot_never_signalled(
        case, server, tmp_path, monkeypatch):  # noqa: F811
    """Case 6 (+ #1101 case 49): stored PID reused (different or same start ticks) is never signalled."""
    lock = tmp_path / "host_full_suite.lock"
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(lock))
    app, queue = server[0](str(tmp_path), {}, notices=[])
    sig_log = tmp_path / "sig.log"
    ready_file = tmp_path / "other.ready"
    watcher_code = (
        "import pathlib, signal, time\n"
        f"signal.signal(signal.SIGTERM, lambda s, f: pathlib.Path({str(sig_log)!r}).write_text('TERM'))\n"
        f"pathlib.Path({str(ready_file)!r}).write_text('ready')\n"
        "time.sleep(20)\n"
    )
    other = subprocess.Popen([sys.executable, "-c", watcher_code], start_new_session=True)
    try:
        assert _wait_until(ready_file.exists, timeout=5.0)
        other_ticks = int(_stat(other.pid)[19])
        if case != "49_other_bot_slot_untouched":
            task = _task("a" * 40)
            stored_ticks = other_ticks + 99 if case == "6_other_start_ticks" else other_ticks
            _seed_in_progress_script_row(queue, task, pgid=other.pid, ticks=stored_ticks)
            with TestClient(app):
                pass
            assert other.poll() is None
            assert not sig_log.exists()
            assert queue.get_task_status(task.task_id) == "pending"
            assert queue.get_exec_state(task.task_id)["script_pgid"] is None
        else:
            with host_suite.host_suite_slot(kind="other_bot_suite"):
                with TestClient(app):
                    pass
                assert other.poll() is None
                assert not sig_log.exists()
                assert json.loads(lock.read_text())["kind"] == "other_bot_suite"
    finally:
        if other.poll() is None:
            other.kill()
            other.wait(timeout=5)


@_LINUX_ONLY
def test_case_7_other_crew_suite_and_server_inside_test_not_signalled(
        server, tmp_path, monkeypatch):  # noqa: F811
    """Case 7: another crew's suite (other DB hash) and a test-started server are not signalled."""
    monkeypatch.setenv("AGENT_CREW_CANCEL_KILL_GRACE", "0.2")
    our_dir = tmp_path / "ours"
    other_dir = tmp_path / "other"
    inner_dir = tmp_path / "inner"
    for d in (our_dir, other_dir, inner_dir):
        d.mkdir()
    app, queue = server[0](str(our_dir), {}, notices=[])
    other_db = other_dir / "tasks.db"
    inner_db = inner_dir / "tasks.db"
    src = str(Path(st.__file__).parents[1])

    # 1. Another crew's real suite with a different DB hash.
    other_sig = tmp_path / "other_crew.sig"
    other_ready = tmp_path / "other_crew.ready"
    other_marker = process_cleanup.script_suite_marker(other_db, "other-task-7")
    other_cmd = (
        f"{sys.executable} -c \""
        "import pathlib, signal, time; "
        f"signal.signal(signal.SIGTERM, lambda s, f: pathlib.Path({str(other_sig)!r}).write_text('TERM')); "
        f"pathlib.Path({str(other_ready)!r}).write_text('ok'); "
        "time.sleep(20)\""
    )
    other_parent = subprocess.Popen(
        [sys.executable, "-c",
         f"from agent_crew import script_tester as st; "
         f"st.run_command({other_cmd!r}, {str(other_dir)!r}, 30, suite_marker={other_marker!r})"],
        env=_child_py_env(src),
    )

    # 3. Also prove the reverse: our own live suite is untouched when the inner test server starts.
    our_sig = tmp_path / "our_suite.sig"
    our_ready = tmp_path / "our_suite.ready"
    our_marker = process_cleanup.script_suite_marker(queue._db_path, "our-live-task-7")
    our_cmd = (
        f"{sys.executable} -c \""
        "import pathlib, signal, sys, time; "
        f"signal.signal(signal.SIGTERM, lambda s, f: (pathlib.Path({str(our_sig)!r}).write_text('TERM'), sys.exit(0))); "
        f"pathlib.Path({str(our_ready)!r}).write_text('ok'); "
        "time.sleep(20)\""
    )
    our_parent = subprocess.Popen(
        [sys.executable, "-c",
         f"from agent_crew import script_tester as st; "
         f"st.run_command({our_cmd!r}, {str(our_dir)!r}, 30, suite_marker={our_marker!r})"],
        env=_child_py_env(src),
    )

    # 2. A real server started inside a test subprocess (with its own tasks.db).
    inner_sig = tmp_path / "inner_server.sig"
    inner_ready = tmp_path / "inner_server.ready"
    inner_code = (
        "import pathlib, signal, time\n"
        "from fastapi.testclient import TestClient\n"
        "from agent_crew.server import create_app\n"
        f"signal.signal(signal.SIGTERM, lambda s, f: pathlib.Path({str(inner_sig)!r}).write_text('TERM'))\n"
        f"app = create_app(db_path={str(inner_db)!r}, watchdog_disabled=True, anomaly_disabled=True)\n"
        "with TestClient(app):\n"
        f"    pathlib.Path({str(inner_ready)!r}).write_text('ready')\n"
        "    time.sleep(20)\n"
    )
    inner_srv = None
    try:
        assert _wait_until(lambda: other_ready.exists() and our_ready.exists(), timeout=10.0)
        inner_srv = subprocess.Popen(
            [sys.executable, "-c", inner_code],
            start_new_session=True,
            env=_child_py_env(src),
        )
        assert _wait_until(inner_ready.exists, timeout=10.0)
        # Inner test server startup left our suite and the other crew's suite untouched.
        assert our_parent.poll() is None and not our_sig.exists()
        assert other_parent.poll() is None and not other_sig.exists()

        # Stop our own suite cleanly before testing our server's startup against the other two.
        our_parent.kill()
        our_parent.wait(timeout=5)
        assert _wait_until(
            lambda: not process_cleanup.find_script_suite_processes(
                process_cleanup.script_suite_db_hash(queue._db_path)),
            timeout=4.0,
        )

        # Start our server: neither the other crew's suite nor the inner test server is signalled.
        with TestClient(app):
            pass
        assert other_parent.poll() is None
        assert not other_sig.exists()
        assert inner_srv.poll() is None
        assert not inner_sig.exists()
        assert process_cleanup.find_script_suite_processes(
            process_cleanup.script_suite_db_hash(other_db))
    finally:
        for p in (other_parent, our_parent, inner_srv):
            if p is not None and p.poll() is None:
                p.kill()
                p.wait(timeout=5)
        for dbp in (other_db, queue._db_path):
            for members in process_cleanup.find_script_suite_processes(
                process_cleanup.script_suite_db_hash(dbp)
            ).values():
                _kill_pids_quietly(members)


@_LINUX_ONLY
def test_case_8a_ignores_sigterm_killed_after_grace(server, tmp_path, monkeypatch):  # noqa: F811
    """Case 8a: a process that ignores SIGTERM is killed by real SIGKILL after the grace."""
    monkeypatch.setenv("AGENT_CREW_CANCEL_KILL_GRACE", "0.15")
    app, queue = server[0](str(tmp_path), {}, notices=[])
    task = _task("a" * 40)
    marker = process_cleanup.script_suite_marker(queue._db_path, task.task_id)
    ready = tmp_path / "ready_8a"
    child = subprocess.Popen(
        [sys.executable, "-c",
         "import pathlib, signal, time; "
         "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
         f"pathlib.Path({str(ready)!r}).write_text('ok'); time.sleep(20)"],
        start_new_session=True,
        env={**os.environ, process_cleanup.SCRIPT_SUITE_MARKER_ENV: marker},
    )
    try:
        assert _wait_until(ready.exists, timeout=5.0)
        _seed_in_progress_script_row(queue, task, pgid=child.pid, ticks=int(_stat(child.pid)[19]))
        started = time.monotonic()
        with TestClient(app):
            pass
        elapsed = time.monotonic() - started
        child.wait(timeout=5)
        assert elapsed >= 0.14
        assert child.returncode == -signal.SIGKILL
        assert queue.get_task_status(task.task_id) == "pending"
        assert queue.get_exec_state(task.task_id)["script_pgid"] is None
        assert any(
            e["event"] == "script_suite_startup_stop" and e["outcome"] == "stopped"
            for e in queue.get_exec_state(task.task_id)["events"]
        )
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)


@_LINUX_ONLY
def test_case_8b_unstoppable_keeps_row_blocked_one_event_retried_later(
        server, tmp_path, monkeypatch):  # noqa: F811
    """Case 8b: an unstoppable suite keeps the row blocked with 1 event until a later pass stops it."""
    monkeypatch.setenv("AGENT_CREW_CANCEL_KILL_GRACE", "0.15")
    lock = tmp_path / "host_full_suite.lock"
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(lock))
    app, queue = server[0](str(tmp_path), {"test_command": "true"}, notices=[])
    task = TaskRequest(
        task_id="test-case-8b", task_type="test", description="Blocked orphan",
        branch="feature", context={"pr_number": PR, "base_branch": "main",
                                   "reviewed_sha": "b" * 40, "repo": "owner/repo"})
    other_pending = TaskRequest(
        task_id="test-case-8b-other", task_type="test", description="Must not overlap",
        branch="feature", context={"pr_number": 99, "base_branch": "main",
                                   "reviewed_sha": "c" * 40, "repo": "owner/repo"})
    marker = process_cleanup.script_suite_marker(queue._db_path, task.task_id)
    ready = tmp_path / "ready_8b"
    child = subprocess.Popen(
        [sys.executable, "-c",
         "import pathlib, signal, time; "
         "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
         f"pathlib.Path({str(ready)!r}).write_text('ok'); time.sleep(20)"],
        start_new_session=True,
        env={**os.environ, process_cleanup.SCRIPT_SUITE_MARKER_ENV: marker},
    )
    try:
        assert _wait_until(ready.exists, timeout=5.0)
        child_ticks = int(_stat(child.pid)[19])
        _seed_in_progress_script_row(
            queue, task, pgid=child.pid, ticks=child_ticks,
            slot=str(lock), lease_owner="script:stuck",
        )
        queue.enqueue(other_pending)

        # On Linux non-root any process whose /proc/<pid>/environ is readable is owned by our UID
        # and can always be SIGKILLed; inject EPERM only on SIGKILL for child during pass 1
        # while /proc and SIGTERM remain real, then restore real os.kill for the later pass.
        block_sigkill = {"active": True}
        real_kill = os.kill

        def fault_kill(pid, sig):
            if block_sigkill["active"] and pid == child.pid and sig == signal.SIGKILL:
                raise PermissionError("simulated unstoppable process")
            return real_kill(pid, sig)

        monkeypatch.setattr(process_cleanup.os, "kill", fault_kill)
        with TestClient(app):
            assert child.poll() is None
            assert queue.get_task_status(task.task_id) == "in_progress"
            st_b = queue.get_exec_state(task.task_id)
            assert st_b["script_pgid"] == child.pid
            assert st_b["script_start_ticks"] == child_ticks
            assert st_b["script_suite_slot"] == str(lock)
            assert st_b["lease_owner"] == "script:stuck"
            stop_events = [e for e in st_b["events"] if e["event"] == "script_suite_startup_stop"]
            assert len(stop_events) == 1 and stop_events[0]["outcome"] == "still_alive"
            # Must not start a second suite while the old one is still alive.
            app.state.drain_script_tests()
            assert queue.get_task_status(other_pending.task_id) == "pending"

            # An intermediate maintenance pass while still unstoppable keeps 1 event and stays blocked.
            app.state.watchdog_tick(time.time())
            assert queue.get_task_status(task.task_id) == "in_progress"
            stop_events_mid = [
                e for e in queue.get_exec_state(task.task_id)["events"]
                if e["event"] == "script_suite_startup_stop"
            ]
            assert len(stop_events_mid) == 1

            # Restore real unmocked os.kill; later maintenance pass stops child, clears & requeues.
            block_sigkill["active"] = False
            app.state.watchdog_tick(time.time())
            child.wait(timeout=5)
            assert child.returncode == -signal.SIGKILL
            assert queue.get_task_status(task.task_id) == "pending"
            assert queue.get_exec_state(task.task_id)["script_pgid"] is None
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)


@_LINUX_ONLY
@pytest.mark.parametrize("grandchild_ignores_term", [False, True])
def test_case_9_empty_env_child_goes_with_session(
        grandchild_ignores_term, server, tmp_path, monkeypatch):  # noqa: F811
    """Case 9: a test child started with env={} has no marker, yet goes with its session."""
    monkeypatch.setenv("AGENT_CREW_CANCEL_KILL_GRACE", "0.2")
    app, queue = server[0](str(tmp_path), {}, notices=[])
    db_hash = process_cleanup.script_suite_db_hash(queue._db_path)
    task = _task("a" * 40)
    marker = process_cleanup.script_suite_marker(queue._db_path, task.task_id)
    ready_addr = f"\0suite-1101-c9-{os.getpid()}-{grandchild_ignores_term}"
    gc_code = (
        ("import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(20)"
         if grandchild_ignores_term else "import time; time.sleep(20)")
    )
    (tmp_path / "test_empty_env.py").write_text(
        "import os, socket, subprocess, sys, time\n"
        "def test_spawn_empty():\n"
        f"    gc = subprocess.Popen([sys.executable, '-c', {gc_code!r}], env={{}})\n"
        "    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:\n"
        f"        s.sendto(str(gc.pid).encode(), {ready_addr!r})\n"
        "    time.sleep(20)\n"
    )
    command = f"{sys.executable} -m pytest -q -p no:cacheprovider test_empty_env.py"
    parent, leader_pid, leader_ticks, gc_pids = _spawn_parent_suite(
        tmp_path, command, ready_addr, expected_ready=1, suite_marker=marker,
    )
    gc_pid = gc_pids[0]
    try:
        # Confirm grandchild truly has an empty environment (no marker) and shares the session.
        gc_env = Path(f"/proc/{gc_pid}/environ").read_bytes()
        assert process_cleanup.SCRIPT_SUITE_MARKER_ENV.encode() not in gc_env
        assert int(_stat(gc_pid)[3]) == leader_pid

        _seed_in_progress_script_row(queue, task, pgid=leader_pid, ticks=leader_ticks)
        os.kill(leader_pid, signal.SIGKILL)
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=5)
        assert gc_pid in _live_session_pids(leader_pid)

        with TestClient(app):
            pass

        assert _live_session_pids(leader_pid) == []
        assert process_cleanup.find_script_suite_processes(db_hash) == {}
        assert queue.get_task_status(task.task_id) == "pending"
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        _kill_pids_quietly([*_live_session_pids(leader_pid), gc_pid])


@_LINUX_ONLY
def test_case_10_parity_with_old_launch_marker_refused_and_identity_unchanged(
        server, project, tmp_path, monkeypatch):  # noqa: F811
    """Case 10: exit codes 0/1/3/5, output, timeout, SIGINT match old launch; marker refused & unhashed."""
    work = tmp_path / "parity"
    work.mkdir()
    (work / "test_ok.py").write_text("def test_pass():\n    assert True\n")
    (work / "test_fail.py").write_text("def test_fail():\n    assert False\n")
    (work / "test_empty.py").write_text("def helper():\n    pass\n")
    (work / "test_exit3.py").write_text(
        "import pytest\ndef test_err():\n    pytest.exit('internal', returncode=3)\n"
    )
    py = sys.executable
    cases = [
        ("exit_0", f"{py} -m pytest -q -p no:cacheprovider test_ok.py", 0),
        ("exit_1", f"{py} -m pytest -q -p no:cacheprovider test_fail.py", 1),
        ("exit_3", f"{py} -m pytest -q -p no:cacheprovider test_exit3.py", 3),
        ("exit_5", f"{py} -m pytest -q -p no:cacheprovider test_empty.py", 5),
        ("output", f"{py} -c 'import sys; print(\"out-line\"); print(\"err-line\", file=sys.stderr)'", 0),
        ("sigint", f"{py} -c 'import signal; print(signal.getsignal(signal.SIGINT) is signal.default_int_handler)'", 0),
        ("sh_trap", "trap", 0),
    ]

    results: dict[str, dict[str, st.RunOutcome]] = {"0": {}, "1": {}}
    for switch in ("0", "1"):
        monkeypatch.setenv("AGENT_CREW_TEST_CANCEL_KILL", switch)
        for name, cmd, expected_rc in cases:
            out = st.run_command(
                cmd, str(work), 15,
                suite_marker="0123456789abcdef:task-10",
            )
            assert out.exit_code == expected_rc, (switch, name, out)
            results[switch][name] = out
        timeout_out = st.run_command("sleep 5", str(work), 0.25)
        assert timeout_out.timed_out is True and timeout_out.exit_code is None
        results[switch]["timeout"] = timeout_out

    for name, _, _ in cases:
        assert results["1"][name].exit_code == results["0"][name].exit_code
    assert results["1"]["output"].output_tail == results["0"]["output"].output_tail
    assert "out-line" in results["1"]["output"].output_tail
    assert "err-line" in results["1"]["output"].output_tail
    assert results["1"]["sigint"].output_tail.strip() == "True"
    assert results["1"]["sigint"].output_tail == results["0"]["sigint"].output_tail
    assert results["1"]["sh_trap"].output_tail == results["0"]["sh_trap"].output_tail
    assert results["1"]["timeout"].timed_out == results["0"]["timeout"].timed_out
    assert results["1"]["timeout"].exit_code == results["0"]["timeout"].exit_code

    # test_env setting the marker is refused.
    with pytest.raises(ValueError, match=process_cleanup.SCRIPT_SUITE_MARKER_ENV):
        st.test_environment(
            str(work),
            {"test_env": {process_cleanup.SCRIPT_SUITE_MARKER_ENV: "0123456789abcdef:x"}},
        )

    # Environment identity hash and fingerprint do not change with the marker or switch.
    state_cfg = {"test_env": {"PROJECT_TEST_FLAG": "one"}}
    monkeypatch.setenv("AGENT_CREW_TEST_CANCEL_KILL", "0")
    id_off = st._test_environment_identity(state_cfg, 1800.0)
    env_base = st.test_environment(str(work), state_cfg)
    fp_plain = st.environment_fingerprint(env_base, str(work))
    monkeypatch.setenv("AGENT_CREW_TEST_CANCEL_KILL", "1")
    id_on = st._test_environment_identity(state_cfg, 1800.0)
    fp_with_marker = st.environment_fingerprint(
        {**env_base, process_cleanup.SCRIPT_SUITE_MARKER_ENV: "0123456789abcdef:t1"},
        str(work),
    )
    assert id_on == id_off
    assert fp_with_marker == fp_plain

    # End-to-end server wiring: real drain_script_tests injects the exact <db_hash>:<task_id> marker
    # while leaving the receipt env_fingerprint identical to switch=0.
    marker_file = tmp_path / "seen_marker.txt"
    repo, head = project(
        {"tests/test_a.py": (
            "import os, pathlib\n"
            "def test_marker():\n"
            f"    pathlib.Path({str(marker_file)!r}).write_text("
            f"os.environ.get({process_cleanup.SCRIPT_SUITE_MARKER_ENV!r}, ''))\n"
        )},
        {"tests/test_b.py": "def test_b():\n    assert True\n"},
    )
    app, queue = server[0](repo, {"test_command": PYTEST}, notices=[])
    t_on = TaskRequest(
        task_id="test-c10-on", task_type="test", description="End-to-end marker on",
        branch="feature", context={"pr_number": PR, "base_branch": "main",
                                   "reviewed_sha": head, "repo": "owner/repo"})
    t_off = TaskRequest(
        task_id="test-c10-off", task_type="test", description="End-to-end marker off",
        branch="feature", context={"pr_number": PR, "base_branch": "main",
                                   "reviewed_sha": head, "repo": "owner/repo",
                                   "allow_duplicate_review": True})
    monkeypatch.setenv("AGENT_CREW_TEST_CANCEL_KILL", "1")
    monkeypatch.setenv("AGENT_CREW_SUITE_RECEIPT_REUSE", "0")
    queue.enqueue(t_on)
    with TestClient(app):
        app.state.drain_script_tests()
    assert marker_file.read_text() == process_cleanup.script_suite_marker(queue._db_path, t_on.task_id)
    fp_on = queue.get_task(t_on.task_id).error_info["script_test"]["env_fingerprint"]

    monkeypatch.setenv("AGENT_CREW_TEST_CANCEL_KILL", "0")
    queue.enqueue(t_off)
    with TestClient(app):
        app.state.drain_script_tests()
    assert marker_file.read_text() == ""
    fp_off = queue.get_task(t_off.task_id).error_info["script_test"]["env_fingerprint"]
    assert fp_on == fp_off


@_LINUX_ONLY
def test_case_11_cancel_switch_off_gives_old_launch_no_marker_no_startup_stop(
        server, tmp_path, monkeypatch):  # noqa: F811
    """Case 11: AGENT_CREW_TEST_CANCEL_KILL=0 uses /bin/sh -c, no marker, and no startup stop."""
    monkeypatch.setenv("AGENT_CREW_TEST_CANCEL_KILL", "0")
    probe = (
        f"{sys.executable} -c \""
        "import os, pathlib; "
        "ppid = os.getppid(); "
        "cmd = pathlib.Path(f'/proc/{ppid}/cmdline').read_bytes().decode('utf-8', 'replace'); "
        "print('PARENT=' + cmd.replace('\\x00', ' ').strip()); "
        "print('HAS_MARKER=' + str('AGENT_CREW_SCRIPT_SUITE' in os.environ))\""
    )
    out = st.run_command(probe, str(tmp_path), 10, suite_marker="0123456789abcdef:task-11")
    assert out.exit_code == 0, out.output_tail
    assert "PARENT=/bin/sh -c " in out.output_tail
    assert "HAS_MARKER=False" in out.output_tail

    app, queue = server[0](str(tmp_path), {}, notices=[])
    task = _task("a" * 40)
    marker = process_cleanup.script_suite_marker(queue._db_path, task.task_id)
    sig_log = tmp_path / "c11.sig"
    ready_file = tmp_path / "c11.ready"
    child = subprocess.Popen(
        [sys.executable, "-c",
         "import pathlib, signal, time; "
         f"signal.signal(signal.SIGTERM, lambda s, f: pathlib.Path({str(sig_log)!r}).write_text('TERM')); "
         f"pathlib.Path({str(ready_file)!r}).write_text('ok'); time.sleep(20)"],
        start_new_session=True,
        env={**os.environ, process_cleanup.SCRIPT_SUITE_MARKER_ENV: marker},
    )
    try:
        assert _wait_until(ready_file.exists, timeout=5.0)
        _seed_in_progress_script_row(queue, task, pgid=child.pid, ticks=int(_stat(child.pid)[19]))
        with TestClient(app):
            pass
        assert child.poll() is None
        assert not sig_log.exists()
        events = queue.get_exec_state(task.task_id)["events"]
        assert not any(e["event"] == "script_suite_startup_stop" for e in events)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)


# ── Part D: One slot per row + script_test_head_failed (cases 58-64) ──


def test_case_58_head_fails_while_others_wait_base_runs_next_without_new_ticket(
        server, project, tmp_path, monkeypatch):  # noqa: F811
    repo, head = project(GREEN, {"tests/test_b.py": "def test_two():\n    assert False\n"})
    lock = tmp_path / "host_full_suite.lock"
    qfile = tmp_path / "host_full_suite.lock.queue.json"
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(lock))
    app, queue = server[0](repo, {"test_command": PYTEST}, notices=[])
    task = _task(head)
    queue.enqueue(task)

    head_failed_seen_before_base = []
    other_entered = threading.Event()
    other_waiting = threading.Event()
    other_done = threading.Event()
    orig_execute = st.execute_test_task
    calls = []

    def other_waiter():
        with host_suite.host_suite_slot(
            kind="other_suite", task_id="urgent-other", priority=0,
            sleep=lambda _: other_waiting.set() or time.sleep(0.05),
            on_check=lambda _: other_waiting.set(),
        ):
            other_entered.set()
        other_done.set()

    with ThreadPoolExecutor(1) as pool, TestClient(app):
        def runner(command, cwd, timeout_s, *, env=None):
            calls.append(command)
            if len(calls) == 1:
                # Start an urgent priority-0 waiter while head holds the slot.
                pool.submit(other_waiter)
                assert other_waiting.wait(timeout=5)
                return st.RunOutcome(1, counts={"failed": 1},
                                     node_outcomes={"tests/test_a.py::test_one": "failed"})
            # Base comparison MUST run while still holding the same slot; urgent waiter must NOT have entered.
            assert not other_entered.is_set()
            assert not _slot_is_free(lock)
            events = queue.get_exec_state(task.task_id)["events"]
            head_failed_seen_before_base.extend(e for e in events if e["event"] == st.HEAD_FAILED_EVENT)
            return st.RunOutcome(1, counts={"failed": 1},
                                 node_outcomes={"tests/test_a.py::test_one": "failed"})

        monkeypatch.setattr(st, "execute_test_task", lambda *a, **kw: orig_execute(*a, runner=runner, **kw))
        app.state.drain_script_tests()
        assert other_done.wait(timeout=5)

    assert other_entered.is_set()
    assert len(head_failed_seen_before_base) == 1
    assert head_failed_seen_before_base[0]["failing_ids"] == ["tests/test_a.py::test_one"]
    assert head_failed_seen_before_base[0]["total"] == 1
    record = queue.get_task(task.task_id).error_info["script_test"]
    assert len(record["host_suite"]) == 1
    assert json.loads(qfile.read_text()) == []


@pytest.mark.parametrize("case", [
    "59_cached_base_releases_at_once",
    "60_hundreds_of_ids_capped_event_and_base_timeout",
    "61_base_checkout_hangs_releases_slot",
    "62_cancel_between_head_and_base",
    "62_pr_closed_between_head_and_base",
    "63_all_failures_on_base_passes_event_history",
    "rollback_one_slot_off",
])
def test_cases_59_to_63_one_slot_table(case, server, project, tmp_path, monkeypatch):  # noqa: F811
    repo, head = project(GREEN, {"tests/test_b.py": "def test_two():\n    assert False\n"})
    lock = tmp_path / "host_full_suite.lock"
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(lock))
    if case == "rollback_one_slot_off":
        monkeypatch.setenv("AGENT_CREW_TEST_ONE_SLOT", "0")

    app, queue = server[0](repo, {"test_command": PYTEST}, notices=[])
    task = _task(head)
    queue.enqueue(task)
    pr_box = {"state": "open"}
    monkeypatch.setattr(github, "pr_state", lambda *a, **kw: pr_box["state"])
    monkeypatch.setattr(st, "pr_test_paths", lambda *a: ({"tests/test_a.py"}, set()))

    if case == "59_cached_base_releases_at_once":
        # Warm base cache for tests/test_a.py::test_one before the test row runs.
        base_sha = subprocess.run(["git", "-C", repo, "rev-parse", "origin/main"],
                                  check=True, capture_output=True, text=True).stdout.strip()
        st.base_outcome(
            repo, base_sha, PYTEST, 1800.0, str(tmp_path / "script_test_cache"),
            {"test_command": PYTEST},
            runner=lambda *a, **kw: st.RunOutcome(
                1, counts={"failed": 1}, node_outcomes={"tests/test_a.py::test_one": "failed"}),
            worker_cap=4, node_ids=("tests/test_a.py::test_one",))

    if case == "61_base_checkout_hangs_releases_slot":
        orig_checkout = st.Checkout
        checkout_calls = []

        @contextmanager
        def failing_base_checkout(r, b, h=""):
            checkout_calls.append(bool(h))
            if not h:
                raise subprocess.TimeoutExpired(["git", "worktree"], 300)
            with orig_checkout(r, b, h) as path:
                yield path

        monkeypatch.setattr(st, "Checkout", failing_base_checkout)

    calls = []
    orig_execute = st.execute_test_task

    with TestClient(app) as client:
        def runner(command, cwd, timeout_s, *, env=None):
            calls.append(command)
            if case == "60_hundreds_of_ids_capped_event_and_base_timeout":
                if len(calls) == 1:
                    nodes = {f"tests/test_a.py::test_{i}": "failed" for i in range(250)}
                    return st.RunOutcome(1, counts={"failed": 250}, node_outcomes=nodes)
                return st.RunOutcome(None, timed_out=True, duration_s=timeout_s)
            if len(calls) == 1:
                if case == "62_cancel_between_head_and_base":
                    assert client.delete(f"/tasks/{task.task_id}").status_code == 200
                elif case == "62_pr_closed_between_head_and_base":
                    pr_box["state"] = "closed"
                return st.RunOutcome(1, counts={"failed": 1},
                                     node_outcomes={"tests/test_a.py::test_one": "failed"})
            if case in ("62_cancel_between_head_and_base", "62_pr_closed_between_head_and_base",
                        "59_cached_base_releases_at_once"):
                pytest.fail(f"unexpected base run in {case}")
            if case in ("63_all_failures_on_base_passes_event_history", "rollback_one_slot_off"):
                return st.RunOutcome(1, counts={"failed": 1},
                                     node_outcomes={"tests/test_a.py::test_one": "failed"})
            return st.RunOutcome(0, counts={"passed": 1},
                                 node_outcomes={"tests/test_a.py::test_one": "passed"})

        monkeypatch.setattr(st, "execute_test_task", lambda *a, **kw: orig_execute(*a, runner=runner, **kw))
        app.state.drain_script_tests()

    assert _slot_is_free(lock)
    row = queue.get_task(task.task_id)
    events = queue.get_exec_state(task.task_id)["events"]
    head_events = [e for e in events if e["event"] == st.HEAD_FAILED_EVENT]

    if case == "59_cached_base_releases_at_once":
        assert len(calls) == 1
        assert row.status == "completed"
        assert row.error_info["script_test"]["base"]["cached"] is True
        assert len(row.error_info["script_test"]["host_suite"]) == 1
    elif case == "60_hundreds_of_ids_capped_event_and_base_timeout":
        assert len(head_events) == 1
        assert len(head_events[0]["failing_ids"]) == 20
        assert head_events[0]["total"] == 250
        assert row.status == "needs_human"
        assert row.error_info["reason"] == "script_test_timeout"
    elif case == "61_base_checkout_hangs_releases_slot":
        assert row.status == "needs_human"
        assert row.error_info["script_test"]["outcome"] == st.SETUP_ERROR
    elif case in ("62_cancel_between_head_and_base", "62_pr_closed_between_head_and_base"):
        assert len(calls) == 1
        assert row.status == "cancelled"
        assert queue.get_exec_state(task.task_id)["result_posted_at"] is None
    elif case == "63_all_failures_on_base_passes_event_history":
        assert row.status == "completed"
        assert len(head_events) == 1 and head_events[0]["total"] == 1
        assert not queue.has_successor(task.task_id)
    elif case == "rollback_one_slot_off":
        assert row.status == "completed"
        assert len(row.error_info["script_test"]["host_suite"]) == 2
        assert head_events == []


def test_case_64_server_killed_between_head_and_base_restarts_from_head(
        server, project, tmp_path, monkeypatch):  # noqa: F811
    repo, head = project(GREEN, {"tests/test_b.py": "def test_two():\n    assert True\n"})
    lock = tmp_path / "host_full_suite.lock"
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(lock))
    app, queue = server[0](repo, {"test_command": PYTEST}, notices=[])
    task = _task(head)
    queue.enqueue(task)
    # Simulate server killed after head ran (in_progress, script_tester claim, no live process).
    queue.dequeue(agent="script", role="tester", claim_source="script_tester")
    queue.record_dispatch(task.task_id, channel="api", agent="script",
                          target="script_tester", lease_owner="script:crashed")
    runs = []
    orig_execute = st.execute_test_task
    monkeypatch.setattr(st, "execute_test_task", lambda *a, **kw: orig_execute(
        *a, runner=lambda c, *ar, **k: runs.append(c) or st.RunOutcome(
            0, counts={"passed": 1}, node_outcomes={"tests/test_a.py::test_one": "passed"}), **kw))

    with TestClient(app):
        assert queue.get_task_status(task.task_id) == "pending"
        assert _slot_is_free(lock)
        app.state.drain_script_tests()
    assert len(runs) == 1
    assert queue.get_task_status(task.task_id) == "completed"


# ── Part E: Queue ageing (4 cases + floor + cross-build compatibility) ──


@pytest.mark.parametrize("case,wait_s,p_old,p_new,weight,expected_order", [
    ("age_1_prio1_61min_beats_prio0", 61 * 60, 1, 0, "", ["OLD", "NEW"]),
    ("age_2_prio1_59min_behind_prio0", 59 * 60, 1, 0, "", ["NEW", "OLD"]),
    ("age_4_weight_before_ageing", 61 * 60, 2, 0, "weighted=-1", ["OLD", "NEW"]),
    ("negative_priority_never_beaten_by_floor_0", 5 * 3600, 1, 0, "vip=-1", ["NEW", "OLD"]),
])
def test_ageing_table_with_fake_clock(
        case, wait_s, p_old, p_new, weight, expected_order, tmp_path, monkeypatch):
    lock = tmp_path / "suite.lock"
    qfile = tmp_path / "suite.lock.queue.json"
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(lock))
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_PROJECT_WEIGHT", weight)
    clk = _FakeClock()

    # Register OLD at t=0 via a single poll, then advance fake clock by wait_s.
    with host_suite.host_suite_slot(kind="holder", clock=clk.clock, wall_clock=clk.wall_clock):
        old_proj = "weighted" if "weight" in case else "plain"
        new_proj = "vip" if "negative" in case else "plain"

        # Register OLD at t=0, keep its ticket alive up to wait_s using resume.
        old_resume = None
        def stop_after_register(_):
            raise InterruptedError
        with pytest.raises(InterruptedError):
            with host_suite.host_suite_slot(
                kind="script_test", task_id="OLD", project=old_proj, priority=p_old,
                clock=clk.clock, wall_clock=clk.wall_clock, sleep=stop_after_register,
                on_registered=lambda r: setattr(clk, "res", r),
            ):
                pass
        old_resume = clk.res
        clk.advance(wait_s)

        # Register OLD (resumed with original enqueue time) and NEW (fresh at t=wait_s) into shared queue.
        def check_order(_):
            with pytest.raises(InterruptedError):
                with host_suite.host_suite_slot(
                    kind="script_test", task_id="NEW", project=new_proj, priority=p_new,
                    clock=clk.clock, wall_clock=clk.wall_clock, sleep=stop_after_register,
                ):
                    pass
            raise InterruptedError

        # Put OLD in queue, then NEW polls while OLD is still in queue!
        def nested_new(_):
            with pytest.raises(InterruptedError):
                with host_suite.host_suite_slot(
                    kind="script_test", task_id="NEW", project=new_proj, priority=p_new,
                    clock=clk.clock, wall_clock=clk.wall_clock,
                    sleep=lambda _: setattr(clk, "order", [t["task_id"] for t in json.loads(qfile.read_text())])
                    or (_ for _ in ()).throw(InterruptedError()),
                ):
                    pass
            raise InterruptedError

        with pytest.raises(InterruptedError):
            with host_suite.host_suite_slot(
                kind="script_test", task_id="OLD", project=old_proj, priority=p_old,
                resume=old_resume, clock=clk.clock, wall_clock=clk.wall_clock, sleep=nested_new,
            ):
                pass
    assert clk.order == expected_order


def test_ageing_case_3_resumed_ticket_keeps_age_after_deferral(tmp_path, monkeypatch):
    lock = tmp_path / "suite.lock"
    qfile = tmp_path / "suite.lock.queue.json"
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(lock))
    monkeypatch.delenv("AGENT_CREW_HOST_SUITE_PROJECT_WEIGHT", raising=False)
    clk = _FakeClock()

    with host_suite.host_suite_slot(kind="holder", clock=clk.clock, wall_clock=clk.wall_clock):
        with pytest.raises(host_suite.HostSuiteDeferred) as deferred:
            with host_suite.host_suite_slot(
                kind="script_test", task_id="OLD", priority=1,
                clock=clk.clock, wall_clock=clk.wall_clock, sleep=clk.sleep,
            ):
                pytest.fail("entered while held")
        assert clk.now == 3600.0
        clk.advance(60.0)  # 61 min total since first enqueue

        seen_order = []
        def nested_new(_):
            with pytest.raises(InterruptedError):
                with host_suite.host_suite_slot(
                    kind="script_test", task_id="NEW", priority=0,
                    clock=clk.clock, wall_clock=clk.wall_clock,
                    sleep=lambda _: seen_order.extend(
                        t["task_id"] for t in json.loads(qfile.read_text()))
                    or (_ for _ in ()).throw(InterruptedError()),
                ):
                    pass
            raise InterruptedError

        with pytest.raises(InterruptedError):
            with host_suite.host_suite_slot(
                kind="script_test", task_id="OLD", priority=1, resume=deferred.value.resume,
                clock=clk.clock, wall_clock=clk.wall_clock, sleep=nested_new,
            ):
                pass
    assert seen_order == ["OLD", "NEW"]


def test_cross_build_queue_compatibility(tmp_path, monkeypatch):
    lock = tmp_path / "suite.lock"
    qfile = tmp_path / "suite.lock.queue.json"
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(lock))
    monkeypatch.delenv("AGENT_CREW_HOST_SUITE_PROJECT_WEIGHT", raising=False)
    now = 5000.0

    # 1. Ticket written by an older build (no enqueued_wall) stays valid AND ages by enqueued_at.
    old_build_ticket = {
        "id": "legacy-ticket",
        "pid": os.getpid(),
        "project": "athena",
        "pid_start": host_suite._process_stat(os.getpid())[1],
        "port": 8114,
        "task_id": "LEGACY",
        "priority": 1,
        "enqueued_at": int((now - 3660.0) * 1_000_000_000),  # 61 min old
        "expires_at": now + 240.0,
    }
    captured = []
    with host_suite.host_suite_slot(kind="holder", clock=lambda: now):
        qfile.write_text(json.dumps([old_build_ticket]))
        with pytest.raises(InterruptedError):
            with host_suite.host_suite_slot(
                kind="script_test", task_id="NEW", priority=0, clock=lambda: now,
                sleep=lambda _: captured.extend(json.loads(qfile.read_text()))
                or (_ for _ in ()).throw(InterruptedError()),
            ):
                pass
    assert [t["task_id"] for t in captured] == ["LEGACY", "NEW"]

    # 2. Ticket written by our build satisfies the exact older-build _live_ticket & sort rules.
    ours = next(t for t in captured if t["task_id"] == "NEW")
    assert isinstance(ours, dict)
    assert {"project", "port", "task_id"} <= ours.keys()
    assert isinstance(ours.get("id"), str)
    assert type(ours.get("priority")) is int
    assert type(ours.get("enqueued_at")) is int
    assert type(ours.get("expires_at")) in (int, float)
    assert now < ours["expires_at"] <= now + host_suite._LEASE_S
    assert type(ours.get("pid")) is int and ours["pid"] > 0
    assert sorted([ours, old_build_ticket], key=lambda t: (t["priority"], t["enqueued_at"])) == [ours, old_build_ticket]


# ── Part F: First enqueue time kept across wait limit, restart, reboot, one repost ──


def test_first_time_wait_limit_keeps_row_queued_not_needs_human(
        server, project, tmp_path, monkeypatch):  # noqa: F811
    repo, head = project(GREEN, {"tests/test_b.py": "def test_two():\n    assert True\n"})
    lock = tmp_path / "host_full_suite.lock"
    qfile = tmp_path / "host_full_suite.lock.queue.json"
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(lock))
    app, queue = server[0](repo, {"test_command": "true"}, notices=[])
    task = _task(head)
    queue.enqueue(task)

    clk = _FakeClock()
    holder = host_suite.host_suite_slot(kind="holder", clock=clk.clock, wall_clock=clk.wall_clock)
    holder.__enter__()
    seen_enqueued = set()
    deferred_checks = []

    def fake_sleep(seconds):
        rows = json.loads(qfile.read_text())
        if rows:
            seen_enqueued.add((rows[0]["enqueued_at"], rows[0]["enqueued_wall"]))
        clk.sleep(seconds)
        if clk.now >= 7320.0:  # Past TWO 3600s wait limits!
            assert queue.get_task_status(task.task_id) == "in_progress"
            holder.__exit__(None, None, None)

    orig_from_env = st.HostLoadGate.from_env
    monkeypatch.setattr(st.HostLoadGate, "from_env", classmethod(
        lambda cls, **kw: orig_from_env(clock=clk.clock, wall_clock=clk.wall_clock,
                                        sleep=fake_sleep, **kw)))
    orig_exec = st.execute_test_task
    monkeypatch.setattr(st, "execute_test_task", lambda *a, **kw: orig_exec(
        *a, runner=lambda *ar, **k: st.RunOutcome(
            0, counts={"passed": 1}, node_outcomes={"tests/test_a.py::test_one": "passed"}), **kw))

    with TestClient(app):
        app.state.drain_script_tests()

    assert len(seen_enqueued) == 1  # Exact same first enqueue time kept throughout
    row = queue.get_task(task.task_id)
    assert row.status == "completed"  # Never became needs_human!
    events = queue.get_exec_state(task.task_id)["events"]
    deferred_events = [e for e in events if e["event"] == "host_suite_deferred"]
    assert len(deferred_events) >= 2 and all(e["will_resume"] is True for e in deferred_events)
    assert row.error_info["script_test"]["queue_wait_s"] >= 7320.0


@pytest.mark.parametrize("reboot", [False, True], ids=["same_boot_restart", "host_reboot"])
def test_first_time_preserved_across_server_restart_and_host_reboot(
        reboot, server, project, tmp_path, monkeypatch):  # noqa: F811
    repo, head = project(GREEN, {"tests/test_b.py": "def test_two():\n    assert True\n"})
    lock = tmp_path / "host_full_suite.lock"
    qfile = tmp_path / "host_full_suite.lock.queue.json"
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(lock))
    boot = {"id": "boot-1"}
    monkeypatch.setattr(host_suite, "_boot_id", lambda: boot["id"])

    app1, queue = server[0](repo, {"test_command": "true"}, notices=[])
    task = TaskRequest(task_id="test-restart-f", task_type="test", description="Wait then restart",
                       branch="feature", priority=1,
                       context={"pr_number": PR, "base_branch": "main",
                                "reviewed_sha": head, "repo": "owner/repo"})
    queue.enqueue(task)

    clk = _FakeClock(start=500_000.0, wall=1_700_000_000.0)
    orig_from_env = st.HostLoadGate.from_env
    # Server 1: task registers its first enqueue time while slot is held, then server dies.
    with host_suite.host_suite_slot(kind="holder", clock=clk.clock, wall_clock=clk.wall_clock):
        monkeypatch.setattr(st.HostLoadGate, "from_env", classmethod(
            lambda cls, **kw: orig_from_env(
                clock=clk.clock, wall_clock=clk.wall_clock,
                sleep=lambda _: (_ for _ in ()).throw(RuntimeError("simulated server crash")), **kw)))
        with TestClient(app1):
            # Force claim + dispatch up to registration, leaving row in_progress as after SIGKILL.
            claimed = queue.dequeue(agent="script", role="tester", claim_source="script_tester")
            assert claimed.task_id == task.task_id
            queue.record_dispatch(task.task_id, channel="api", agent="script",
                                  target="script_tester", lease_owner="script:boot1")
            queue.record_suite_enqueue(
                task.task_id, enqueued_at=int(clk.now * 1_000_000_000),
                enqueued_wall=clk.wall, boot_id=boot["id"])

    # Advance 61 minutes; if reboot, reset monotonic clock and change boot_id.
    if reboot:
        boot["id"] = "boot-2"
        clk.now = 10.0
        clk.wall += 61 * 60.0
    else:
        clk.advance(61 * 60.0)

    # Server 2 starts up, requeues orphan, re-enters queue and beats a brand-new priority-0 waiter!
    seen_order = []
    with host_suite.host_suite_slot(kind="holder", clock=clk.clock, wall_clock=clk.wall_clock):
        def inspect_and_stop(_):
            with pytest.raises(InterruptedError):
                with host_suite.host_suite_slot(
                    kind="script_test", task_id="FRESH_P0", priority=0,
                    clock=clk.clock, wall_clock=clk.wall_clock,
                    sleep=lambda _: seen_order.extend(
                        t["task_id"] for t in json.loads(qfile.read_text()))
                    or (_ for _ in ()).throw(InterruptedError()),
                ):
                    pass
            raise host_suite.HostSuiteAbandoned("stop_test")

        monkeypatch.setattr(st.HostLoadGate, "from_env", classmethod(
            lambda cls, **kw: orig_from_env(clock=clk.clock, wall_clock=clk.wall_clock,
                                            sleep=inspect_and_stop, **kw)))
        with TestClient(app1):
            assert queue.get_task_status(task.task_id) == "pending"
            app1.state.drain_script_tests()

    assert seen_order == [task.task_id, "FRESH_P0"]


@pytest.mark.parametrize("scenario", [
    "one_repost_inherits",
    "second_repost_sequential_starts_at_zero",
    "second_repost_concurrent_starts_at_zero",
    "other_head_starts_at_zero",
    "got_slot_does_not_donate",
])
def test_first_time_repost_inheritance_table(scenario, tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    h1, h2 = "a" * 40, "b" * 40

    def mk(tid: str, sha: str, **extra) -> TaskRequest:
        return TaskRequest(
            task_id=tid, task_type="test", description=f"Test {tid}",
            branch="feature", project="apify-forge",
            context={"pr_number": 485, "base_branch": "main", "reviewed_sha": sha,
                     "repo": "org/apify-forge", **extra})

    # Original row waits for slot at t_wall = 1_700_000_000, enqueued_at = 111_000.
    queue.enqueue(mk("orig", h1))
    queue.dequeue(agent="script", role="tester")
    queue.record_suite_enqueue("orig", enqueued_at=111_000, enqueued_wall=1_700_000_000.0, boot_id="boot-1")
    if scenario == "got_slot_does_not_donate":
        queue.record_suite_slot_acquired("orig", at=1_700_000_010.0)
    queue.cancel("orig", reason="reposted")

    if scenario == "one_repost_inherits":
        queue.enqueue(mk("repost-1", h1))
        ws = queue.get_suite_wait_state("repost-1")
        assert ws is not None
        assert (ws["enqueued_at"], ws["enqueued_wall"], ws["boot_id"]) == (111_000, 1_700_000_000.0, "boot-1")
    elif scenario == "second_repost_sequential_starts_at_zero":
        queue.enqueue(mk("repost-1", h1))
        assert queue.get_suite_wait_state("repost-1")["enqueued_at"] == 111_000
        queue.cancel("repost-1", reason="reposted_again")
        queue.enqueue(mk("repost-2", h1))
        assert queue.get_suite_wait_state("repost-2") is None
    elif scenario == "second_repost_concurrent_starts_at_zero":
        queue.enqueue(mk("repost-1", h1))
        queue.enqueue(mk("repost-2", h1, allow_duplicate_review=True))
        assert queue.get_suite_wait_state("repost-1")["enqueued_at"] == 111_000
        assert queue.get_suite_wait_state("repost-2") is None
    elif scenario == "other_head_starts_at_zero":
        queue.enqueue(mk("repost-new-head", h2))
        assert queue.get_suite_wait_state("repost-new-head") is None
    elif scenario == "got_slot_does_not_donate":
        queue.enqueue(mk("repost-after-slot", h1))
        assert queue.get_suite_wait_state("repost-after-slot") is None


@pytest.mark.parametrize("reap", [True, False])
def test_first_time_dead_process_leaves_queue_and_holds_no_place(reap, tmp_path, monkeypatch):
    if not reap and not Path("/proc/self/stat").exists():
        pytest.skip("zombie check needs Linux procfs")
    lock = tmp_path / "suite.lock"
    qfile = tmp_path / "suite.lock.queue.json"
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(lock))
    script = (
        "import os\n"
        "from agent_crew.host_suite import host_suite_slot\n"
        "with host_suite_slot(kind='script_test', task_id='DEAD', priority=0, "
        "keep_queued=True, sleep=lambda _: os._exit(0)):\n"
        "    raise AssertionError('entered while held')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(st.__file__).parents[1])}
    with ExitStack() as stack:
        with host_suite.host_suite_slot(kind="holder"):
            child = stack.enter_context(subprocess.Popen([sys.executable, "-c", script], env=env))
            if reap:
                assert child.wait(timeout=10) == 0
            else:
                assert os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT).si_status == 0
            assert [t["task_id"] for t in json.loads(qfile.read_text())] == ["DEAD"]
        # Dead waiter holds no place; next waiter enters immediately with position 1.
        with host_suite.host_suite_slot(kind="next", priority=3,
                                        sleep=lambda _: pytest.fail("dead waiter blocked queue")) as receipt:
            assert receipt["ticket_position"] == 1
    assert json.loads(qfile.read_text()) == []
