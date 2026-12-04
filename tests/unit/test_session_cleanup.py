"""Session cleanup catches helpers moved into a GNU timeout process group."""
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from unittest.mock import Mock

import pytest

from agent_crew import process_cleanup, script_tester


@pytest.mark.parametrize("comm", ["sleep", "name with spaces", "a ) tricky (name))"])
def test_stat_parser_and_signal_errors(tmp_path, monkeypatch, comm):
    for pid, sid in [(101, 42), (102, 43), (103, 42), (104, 42)]:
        directory = tmp_path / str(pid)
        directory.mkdir()
        (directory / "stat").write_text(f"{pid} ({comm}) S 1 99 {sid} 0 0")
    (tmp_path / "105").mkdir()  # process vanished before stat could be read
    (tmp_path / "106").mkdir()
    (tmp_path / "106" / "stat").write_bytes(b"malformed")
    monkeypatch.setattr(process_cleanup, "Path", lambda _: tmp_path)
    monkeypatch.setattr(process_cleanup.os, "getpid", lambda: 104)
    kill = Mock(side_effect=[PermissionError(), None])
    monkeypatch.setattr(process_cleanup.os, "kill", kill)
    assert process_cleanup.kill_session(42, signal.SIGKILL) == [103]
    assert kill.call_args_list == [((101, signal.SIGKILL),), ((103, signal.SIGKILL),)]


def test_non_linux_is_noop(monkeypatch):
    monkeypatch.setattr(process_cleanup.sys, "platform", "darwin")
    kill = Mock()
    monkeypatch.setattr(process_cleanup.os, "kill", kill)
    assert process_cleanup.kill_session(42, signal.SIGKILL) == []
    kill.assert_not_called()


def test_script_timeout_calls_session_cleanup(tmp_path, monkeypatch, caplog):
    proc = Mock(pid=12345, returncode=None)
    proc.communicate.side_effect = [subprocess.TimeoutExpired("test", 1), ("", None)]
    monkeypatch.setattr(script_tester.subprocess, "Popen", Mock(return_value=proc))
    group = Mock()
    monkeypatch.setattr(script_tester.os, "killpg", group)
    cleanup = Mock(return_value=[12346])
    monkeypatch.setattr(script_tester, "kill_session", cleanup)
    assert script_tester.run_command("test", str(tmp_path), 1).timed_out
    group.assert_called_once_with(proc.pid, signal.SIGKILL)
    cleanup.assert_called_once_with(proc.pid, signal.SIGKILL)
    assert "session_killed=[12346]" in caplog.text


@pytest.mark.skipif(sys.platform != "linux", reason="Linux /proc sessions")
def test_timeout_kills_changed_group_and_releases_flock(tmp_path, caplog):
    lock = tmp_path / "suite.lock"
    pid_file = tmp_path / "sleep.pid"
    # timeout creates a separate process group, but retains the shell's session.
    inner = f"echo $$ > {shlex.quote(str(pid_file))}; exec sleep 600"
    command = f"flock {shlex.quote(str(lock))} timeout 60 sh -c {shlex.quote(inner)}"
    try:
        outcome = script_tester.run_command(command, str(tmp_path), 1)
        assert outcome.timed_out
        pid = int(pid_file.read_text())
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            stat = Path(f"/proc/{pid}/stat")
            if not stat.exists() or stat.read_text().rsplit(")", 1)[1].split()[0] == "Z":
                break  # An unreaped orphan zombie no longer runs or holds a lock.
            time.sleep(0.02)
        else:
            pytest.fail("escaped sleep still running")
        assert subprocess.run(["flock", "-n", str(lock), "true"], timeout=5).returncode == 0
        assert "session_killed=" in caplog.text
    finally:
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.mark.skipif(sys.platform != "linux", reason="Linux /proc sessions")
def test_dispatch_timeout_kills_changed_group_and_releases_flock(
        tmp_path, monkeypatch, unused_tcp_port):
    from tests.unit.test_issue_265_timeout_is_not_failure import _dispatch_outcome

    lock = tmp_path / "dispatch.lock"
    pid_file = tmp_path / "dispatch-sleep.pid"
    group_file = tmp_path / "dispatch-timeout.pid"
    leader_file = tmp_path / "dispatch-leader.pid"
    inner = f"echo $$ > {shlex.quote(str(pid_file))}; exec sleep 600"
    command = (
        f"echo $$ > {shlex.quote(str(leader_file))}; "
        f"flock {shlex.quote(str(lock))} timeout 60 sh -c {shlex.quote(inner)} & "
        f"echo $! > {shlex.quote(str(group_file))}; wait"
    )
    try:
        task = _dispatch_outcome(
            tmp_path, monkeypatch, behaviour="hang", unused_tcp_port=unused_tcp_port,
            real_command=command,
        )
        assert task.status == "timed_out"
        assert task.error_info["reason"] == "dispatcher_timeout"
        pid = int(pid_file.read_text())
        assert pid in task.error_info["session_killed_pids"]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            except FileNotFoundError:
                break
            # GNU timeout's process group differs from the dispatch leader's.
            assert int(fields[2]) != int(leader_file.read_text())
            if fields[0] == "Z":
                break  # Dead orphan waiting for init to reap; holds no lock.
            time.sleep(0.02)
        else:
            pytest.fail("dispatch left escaped sleep running")
        assert subprocess.run(["flock", "-n", str(lock), "true"], timeout=5).returncode == 0
    finally:
        # Clean up only the test's recorded children if an assertion fails.
        for path in (pid_file, group_file, leader_file):
            if path.exists():
                try:
                    os.kill(int(path.read_text()), signal.SIGKILL)
                except ProcessLookupError:
                    pass
