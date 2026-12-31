"""#1101 systemd integration. All units use a private temporary database."""
# ruff: noqa: F811  (shared pytest fixtures)
import fcntl
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from agent_crew import github, script_tester as st
from tests.unit.test_issue_772_script_test_stage import GREEN, PYTEST, _task, project, server  # noqa: F401

UID = os.getuid()
ROOT = Path(f"/sys/fs/cgroup/user.slice/user-{UID}.slice/user@{UID}.service/app.slice")
MANAGER = dict(os.environ, XDG_RUNTIME_DIR=f"/run/user/{UID}")
TID = "test-review-1"


def prefix(db):
    return "agent-crew-suite-" + hashlib.sha256(os.path.realpath(db).encode()).hexdigest()[:16] + "-"


def until(condition, seconds=8):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, condition
        time.sleep(.02)


def free(lock):
    with lock.open('a+') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True


def groups(db):
    return list(ROOT.glob(prefix(db) + "*.scope"))


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    if not (shutil.which("systemd-run") and os.access(ROOT / "cgroup.kill", os.W_OK)
            and subprocess.run(["systemctl", "--user", "show-environment"], env=MANAGER,
                               stdout=subprocess.DEVNULL, timeout=5).returncode == 0):
        pytest.skip("requires a systemd user manager and delegated cgroup v2 cgroup.kill")
    monkeypatch.setenv(st.CANCEL_KILL_ENV, "1")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_SCRIPT_CANCEL_KILL_GRACE", ".12")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", ".05")
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    yield
    for db in tmp_path.rglob("*.db"):
        for group in groups(db):
            try:
                (group / "cgroup.kill").write_text("1")
            except FileNotFoundError:
                pass
        for path in groups(db):
            retire(path)
    assert not list(tmp_path.glob("agent_crew_script_test_*"))


def retire(path):
    # systemd 249 can leave an empty cgroup directory after collecting a bound unit.
    def gone():
        try:
            if "populated 0" in (path / "cgroup.events").read_text():
                path.rmdir()
        except FileNotFoundError:
            return True
        except OSError:
            return False
        return not path.exists()
    until(gone, 5)


@contextmanager
def old(db, command="exec setsid env -i sleep 45"):
    unit = prefix(db) + os.urandom(8).hex() + "-deadbeef-1.scope"
    path = ROOT / unit
    with subprocess.Popen(["systemd-run", "--user", "--scope", "-q", "--collect", "--unit=" + unit,
                           "/bin/sh", "-c", command], env=MANAGER) as proc:
        try:
            until(lambda: (path / "cgroup.procs").exists())
            yield path
        finally:
            try:
                (path / "cgroup.kill").write_text("1")
            except FileNotFoundError:
                pass
            proc.wait(timeout=5)
            until(lambda: not path.exists())


def enqueue(server, project, command, change=None):
    repo, head = project(GREEN, change or {"head": "changed"})
    app, q = server[0](repo, {"test_command": command}, notices=[])
    q.enqueue(_task(head))
    return app, q


def unreadable(monkeypatch, path):
    """Inject a cgroup read failure. Leave every signal and kill write real."""
    read = Path.read_text

    failures = []

    def read_text(file, *a, **kw):
        if file.parent == path and file.name in ("cgroup.events", "cgroup.procs"):
            failures.append(file)
            raise PermissionError(file)
        return read(file, *a, **kw)
    monkeypatch.setattr(Path, "read_text", read_text)
    return failures


@pytest.mark.parametrize("mode", ["dispatcher", "drain"])
def test_case_3_old_blocks_both_paths(server, project, tmp_path, monkeypatch, mode):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", str(int(mode == "dispatcher")))
    ran = tmp_path / "ran"
    app, q = enqueue(server, project, f"echo run >> {ran}")
    with old(q._db_path) as path, monkeypatch.context() as m:
        failures = unreadable(m, path)
        with TestClient(app):
            if mode == "drain":
                app.state.drain_script_tests()
            else:
                until(lambda: ran.exists() or len(failures) >= 2)
            assert q.get_task_status(TID) == "pending"
            assert path.exists() and not ran.exists()
            m.undo()
            if mode == "drain":
                app.state.drain_script_tests()
            until(lambda: q.get_task_status(TID) == "completed")
            assert not path.exists()
            assert ran.read_text().splitlines() == ["run"]


def test_case_4_failed_stop_rediscovered_after_restart(server, project, tmp_path, monkeypatch):
    ran = tmp_path / "ran"
    app, q = enqueue(server, project, f"echo run >> {ran}")
    with old(q._db_path, "setsid env -i sleep 45 & exit 0") as path:
        with monkeypatch.context() as m:
            unreadable(m, path)
            for _ in range(2):
                with TestClient(app):
                    app.state.drain_script_tests()
                    app.state.drain_script_tests()
                    assert not ran.exists() and path.exists()
                app, _ = server[0](str(tmp_path / "checkout"), {"test_command": f"echo run >> {ran}"})
            assert len(q.list_exec_events("script_suite_blocked")) == 1
        with TestClient(app):
            assert not path.exists() or not (path / "cgroup.procs").read_text().strip()
            app.state.drain_script_tests()
        assert ran.read_text().splitlines() == ["run"]


@pytest.mark.parametrize("stage", ["slot", "running"])
def test_case_7_cancel_during_hung_read(server, project, tmp_path, monkeypatch, stage):
    ready, release = threading.Event(), threading.Event()
    running = tmp_path / "running"
    lock = tmp_path / "host_full_suite.lock"
    app, q = enqueue(server, project, f"trap '' TERM; touch {running}; exec sleep 25")
    calls = []

    def read(*a, **kw):
        calls.append(1)
        if stage == "running" and len(calls) == 1:
            return "open"
        ready.set()
        release.wait(20)
        return "closed"

    monkeypatch.setattr(github, "pr_state", read)
    init = st._PRMonitor.__init__
    monkeypatch.setattr(st._PRMonitor, "__init__", lambda self, *a, **k: init(self, *a, interval_s=.4, **k))
    with TestClient(app) as client, ThreadPoolExecutor(1) as pool:
        run = pool.submit(app.state.drain_script_tests)
        try:
            assert ready.wait(8)
            assert not free(lock)
            assert running.exists() == (stage == "running")
            start = time.monotonic()
            assert client.delete(f"/tasks/{TID}").status_code == 200
            until(lambda: free(lock), 15)
            assert time.monotonic() - start < 15
        finally:
            release.set()
        run.result(5)
        assert q.get_task_status(TID) == "cancelled"
        assert not running.exists() or stage == "running"
        until(lambda: not groups(q._db_path))


def slow_git(tmp, monkeypatch, step):
    real = shutil.which("git")
    wrapper = tmp / "git"
    wrapper.write_text(f"""#!/bin/sh
echo "$* $(cat /proc/self/cgroup)" >> {tmp}/steps
case "$*" in
  *'worktree add '*) if [ "{step}" = base ] && [ -f {tmp}/ran ]; then
    {real} "$1" "$2" worktree add --lock --detach --force "$7" "$8" || exit 9
    echo "$7" > {tmp}/slow
    exec sleep 25
  fi ;;
  *'merge --squash'*) if [ "{step}" = merge ]; then
    echo "$2" > {tmp}/slow
    exec sleep 25
  fi ;;
  *'worktree remove '*) if [ "{step}" = remove ] && [ ! -e {tmp}/slow ]; then
    echo "$6" > {tmp}/slow
    sleep 1
  fi ;;
esac
exec {real} "$@"
""")
    wrapper.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp) + ":" + os.environ["PATH"])


@pytest.mark.parametrize("step", ["base", "merge"])
def test_case_17a_cancel_checkout(server, project, tmp_path, monkeypatch, step):
    checkout_case(server, project, tmp_path, monkeypatch, step)


def test_case_17b_cancel_removal(server, project, tmp_path, monkeypatch):
    checkout_case(server, project, tmp_path, monkeypatch, "remove")


def checkout_case(server, project, tmp, monkeypatch, step):
    ran = tmp / "ran"
    change = {"tests/test_a.py": f"def test_one():\n    open('{ran}', 'w').close()\n    assert False\n"}
    app, q = enqueue(server, project, PYTEST, change)
    slow_git(tmp, monkeypatch, step)
    slow = tmp / "slow"
    lock = tmp / "host_full_suite.lock"
    with TestClient(app) as client, ThreadPoolExecutor(1) as pool:
        run = pool.submit(app.state.drain_script_tests)
        until(slow.exists, 12)
        path = Path(slow.read_text().strip())
        assert path.exists()
        if step == "base":
            assert not free(lock)
            assert list((tmp / "checkout/.git/worktrees").glob("*/locked"))
        else:
            assert free(lock)
        assert client.delete(f"/tasks/{TID}").status_code == 200
        until(lambda: free(lock), 15)
        run.result(6)
        assert not path.exists()
        assert not list((tmp / "checkout/.git/worktrees").glob("*/locked"))
        steps = [line for line in (tmp / "steps").read_text().splitlines()
                 if "worktree " in line or "merge --squash" in line]
        assert steps and all(prefix(q._db_path) in step for step in steps)
        assert ran.exists() == (step != "merge")
        assert q.get_exec_state(TID)["result_posted_at"] is None
        assert q.get_task_status(TID) == "cancelled"
        until(lambda: not groups(q._db_path))


def test_case_1_cancel_after_leader_exit(server, project, tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_SCRIPT_CANCEL_KILL_GRACE", ".7")
    first, second = tmp_path / "first", tmp_path / "second"
    command = (f"setsid env -i sh -c 'echo $$ > {first}; exec sleep 30' & "
               f"(trap '' TERM; touch {second}; exec sleep 30) & "
               f"while [ ! -f {first} ] || [ ! -f {second} ]; do sleep .01; done; exit 0")
    app, q = enqueue(server, project, command)
    # Give DELETE time to race normal-end cleanup after the shell exits.
    with TestClient(app) as client, ThreadPoolExecutor(1) as pool:
        run = pool.submit(app.state.drain_script_tests)
        until(lambda: first.exists() and second.exists())
        until(lambda: len(groups(q._db_path)) == 1 and len(st.suite_scope._members(groups(q._db_path)[0])) <= 2)
        start = time.monotonic()
        assert client.delete(f"/tasks/{TID}").status_code == 200
        until(lambda: not groups(q._db_path))
        assert time.monotonic() - start < 5.7
        run.result(5)
        assert q.get_task_status(TID) == "cancelled"


# Run the production owner, queue and launcher in a killable process. Deliberately
# omit checkout setup so SIGKILL cannot leave a worktree in the test repository.
CHILD = """
import sys, threading
from agent_crew import suite_scope, script_tester
from agent_crew.queue import TaskQueue
db, command = sys.argv[1:]
q = TaskQueue(db)
owner = suite_scope.Owner(db, True, .1)
assert owner.ready(q)
t = q.dequeue(agent='script', role='tester', claim_source='script_tester')
assert t
q.record_dispatch(t.task_id, channel='api', agent='script', target='script_tester', lease_owner='script:child')
with suite_scope.bind(suite_scope.Run(owner, t.task_id, threading.Event())):
    script_tester.run_command(command, '.', 45, env=dict(__import__('os').environ))
"""


def child_argv(db, command):
    return [sys.executable, "-c", CHILD, db, command]


def python_env():
    import site
    return dict(os.environ, PYTHONUSERBASE=site.USER_BASE, PYTHONPATH=str(Path(st.__file__).parents[1]))


@contextmanager
def live_owner(q, command, ready):
    with subprocess.Popen(child_argv(q._db_path, command), env=python_env()) as proc:
        try:
            until(lambda: proc.poll() is not None or ready(), 12)
            assert proc.poll() is None
            assert q.get_task_status(TID) == "in_progress"
            yield proc
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(5)


@pytest.mark.parametrize("form", ["plain", "xdist", "compound", "exec"])
def test_case_2_sigkill_then_restart(server, project, tmp_path, form, monkeypatch):
    app, q = enqueue(server, project, "true")
    ready = tmp_path / "ready"
    test = tmp_path / "test_slow.py"
    test.write_text(f"import time\ndef test_wait():\n    open('{ready}', 'w').close()\n    time.sleep(30)\n")
    command = f"{PYTEST} {test}"
    command = {"plain": command, "xdist": command + " -n 2",
               "compound": f"cd {tmp_path} && {command}", "exec": "exec " + command}[form]
    with live_owner(q, command, ready.exists):
        path, = groups(q._db_path)
        if form == "xdist":
            assert len((path / "cgroup.procs").read_text().split()) >= 3
    assert path.exists()
    requeue = type(q).requeue

    def observe(self, tid, **kwargs):
        assert not path.exists() or not (path / "cgroup.procs").read_text().strip()
        return requeue(self, tid, **kwargs)

    monkeypatch.setattr(type(q), "requeue", observe)
    with TestClient(app):
        assert q.get_task_status(TID) == "pending"
        until(lambda: not groups(q._db_path))


def test_case_5_foreign_databases_survive(server, project, tmp_path):
    app, q = enqueue(server, project, "true")
    a, b = tmp_path / "other.db", tmp_path / "nested.db"
    with old(a) as first, old(b) as second, old(q._db_path) as ours, TestClient(app):
        until(lambda: not ours.exists())
        assert all((p / "cgroup.procs").read_text().strip() for p in [first, second])


def test_case_6_cancel_while_down(server, project, tmp_path):
    app, q = enqueue(server, project, "true")
    ready = tmp_path / "ready"
    with live_owner(q, f"touch {ready}; sleep 25", ready.exists):
        pass
    q.cancel(TID, reason="cancelled offline")
    with TestClient(app):
        until(lambda: not groups(q._db_path))
        assert q.get_task_status(TID) == "cancelled"


def test_case_8_late_closed_answer(server, project, tmp_path, monkeypatch):
    app, q = enqueue(server, project, "sleep .35")
    started, release, ended = threading.Event(), threading.Event(), threading.Event()

    def read(*args, **kw):
        if not started.is_set():
            started.set()
            release.wait(10)
            ended.set()
            return "closed"
        release.set()
        return "open"

    monkeypatch.setattr(github, "pr_state", read)
    with TestClient(app) as client, ThreadPoolExecutor(1) as pool:
        run = pool.submit(app.state.drain_script_tests)
        assert started.wait(8)
        assert client.delete(f"/tasks/{TID}").status_code == 200
        run.result(5)
        task = q.get_task(TID)
        q.enqueue(type(task)(task_id="next", task_type="test", description="run again",
                             branch=task.branch, context=task.context))
        app.state.drain_script_tests()
        assert ended.is_set()
        assert q.get_task_status("next") == "completed"


def test_case_9_command_parity(tmp_path):
    from agent_crew import suite_scope
    from agent_crew.queue import TaskQueue

    db = str(tmp_path / "tasks.db")
    owner = suite_scope.Owner(db, True, .1)
    env = st.test_environment(str(tmp_path), {"test_env": {"CUSTOM": "choice here"}})
    identity = st._test_environment_identity({}, 60)
    fingerprint = st.environment_fingerprint(env, str(tmp_path))
    try:
        assert owner.ready(TaskQueue(db))
        for code in (0, 1, 3, 5):
            command = f"env | sort; echo hello; echo error >&2; exit {code}"
            plain = st.run_command(command, str(tmp_path), 5, env=env)
            with suite_scope.bind(suite_scope.Run(owner, TID, threading.Event())):
                scoped = st.run_command(command, str(tmp_path), 5, env=env)
                assert scoped.exit_code == plain.exit_code == code
                assert scoped.output_tail == plain.output_tail
                assert identity == st._test_environment_identity({}, 60)
                assert fingerprint == st.environment_fingerprint(env, str(tmp_path))
        with suite_scope.bind(suite_scope.Run(owner, TID, threading.Event())):
            result = st.run_command("echo start; exec sleep 25", str(tmp_path), .3, env=env)
            assert result.timed_out and result.exit_code is None
            assert result.output_tail == "start\n"
        until(lambda: not groups(db))
    finally:
        owner.close()


def test_case_10_manager_unavailable(server, project, tmp_path, monkeypatch):
    ran = tmp_path / "ran"
    command = f"echo run >> {ran}"
    app, q = enqueue(server, project, command)
    wrapper = tmp_path / "systemd-run"
    real = shutil.which("systemd-run")
    wrapper.write_text(f"""#!/bin/sh
unset DBUS_SESSION_BUS_ADDRESS
export XDG_RUNTIME_DIR={tmp_path}
{real} "$@"
rc=$?
echo "$rc" >> {tmp_path}/failures
exit "$rc"
""")
    wrapper.chmod(0o755)
    with monkeypatch.context() as m:
        m.setenv("PATH", str(tmp_path) + ":" + os.environ["PATH"])
        # Kill the server after the failed launch, then retry on the same DB.
        marker = tmp_path / "tried"
        worker = f"""
from fastapi.testclient import TestClient
from agent_crew.server import create_app
from pathlib import Path
import time
app = create_app({q._db_path!r}, project="proj", state_path="{tmp_path}/state.json",
                 watchdog_disabled=True, anomaly_disabled=True, worktree_map={{"implementer": "{tmp_path}/checkout"}})
with TestClient(app):
    app.state.drain_script_tests()
    Path("{marker}").touch()
    time.sleep(30)
"""
        with subprocess.Popen([sys.executable, "-c", worker], env=python_env()) as proc:
            try:
                until(marker.exists, 10)
                assert q.get_task_status(TID) == "pending" and not ran.exists()
                assert len(q.list_exec_events("script_suite_blocked")) == 1
            finally:
                proc.kill()
                proc.wait(5)
        for _ in range(2):
            with TestClient(app):
                for _ in range(2):
                    app.state.drain_script_tests()
                    assert q.get_task_status(TID) == "pending"
                    assert q.get_exec_state(TID)["result_posted_at"] is None
                    assert not ran.exists()
            app, _ = server[0](str(tmp_path / "checkout"), {"test_command": command})
        assert len(q.list_exec_events("script_suite_blocked")) == 1
    assert set((tmp_path / "failures").read_text().splitlines()) == {"1"}
    with TestClient(app):
        app.state.drain_script_tests()
        assert ran.read_text().splitlines() == ["run"]
        assert q.get_task_status(TID) == "completed"


def test_case_11_switch_off(server, project, tmp_path, monkeypatch):
    monkeypatch.setenv(st.CANCEL_KILL_ENV, "0")
    group = tmp_path / "group"
    app, q = enqueue(server, project, f"cat /proc/self/cgroup > {group}")
    with old(q._db_path) as path, TestClient(app):
        app.state.drain_script_tests()
        assert path.exists()
        assert group.read_text() == Path("/proc/self/cgroup").read_text()


def test_case_12_nested_owner_takeover_and_outer_cancel(server, project, tmp_path):
    _, q = enqueue(server, project, "true")
    outer = tmp_path / "outer.db"
    first, second = tmp_path / "first", tmp_path / "second"
    sentinel = tmp_path / "sentinel"
    a = child_argv(q._db_path, f"echo $$ > {first}; exec sleep 45")
    b = child_argv(q._db_path, f"trap '' TERM; echo $$ > {second}; exec sleep 45")
    driver = tmp_path / "nested.py"
    driver.write_text(f"""
import subprocess, time, signal
from pathlib import Path
signal.signal(signal.SIGTERM, lambda *_: Path('{sentinel}').touch())
a = subprocess.Popen({a!r})
while not Path('{first}').exists():
    time.sleep(.02)
a.kill()
a.wait()
b = subprocess.Popen({b!r})
b.wait(40)
""")
    env = python_env()
    command = shlex.join(["env", "PYTHONPATH=" + env["PYTHONPATH"], "PYTHONUSERBASE=" + env["PYTHONUSERBASE"],
                          "AGENT_CREW_HOST_SUITE_LOCK=" + str(tmp_path / "inner.lock"), sys.executable, str(driver)])
    with old(outer, "exec " + command) as parent:
        until(second.exists, 12)
        child, = groups(q._db_path)
        assert int(second.read_text()) in map(int, (child / "cgroup.procs").read_text().split())
        assert not Path(f"/proc/{first.read_text().strip()}/exe").exists()
        assert parent.exists() and not sentinel.exists()
    retire(child)
    assert not groups(q._db_path)


def test_case_13_unknown_list(server, project, tmp_path, monkeypatch):
    ran = tmp_path / "ran"
    app, q = enqueue(server, project, f"echo run >> {ran}")
    ls = Path.iterdir

    def denied(path):
        if path == ROOT:
            raise PermissionError(path)
        return ls(path)

    with TestClient(app):
        with monkeypatch.context() as m:
            m.setattr(Path, "iterdir", denied)
            app.state.drain_script_tests()
            app.state.drain_script_tests()
            assert q.get_task_status(TID) == "pending" and not ran.exists()
            assert len(q.list_exec_events("script_suite_blocked")) == 1
        app.state.drain_script_tests()
        assert ran.read_text().splitlines() == ["run"]


def test_case_14_second_server_waits_for_owner(server, project, tmp_path):
    ready, ran = tmp_path / "ready", tmp_path / "ran"
    app, q = enqueue(server, project, f"echo run >> {ran}")
    with live_owner(q, f"touch {ready}; exec sleep 30", ready.exists) as proc, TestClient(app):
        path, = groups(q._db_path)
        app.state.drain_script_tests()
        app.state.watchdog_tick(time.time() + 100000)
        assert path.exists() and q.get_task_status(TID) == "in_progress"
        assert not ran.exists()
        proc.kill()
        proc.wait(5)
        app.state.drain_script_tests()
        app.state.drain_script_tests()
        assert not path.exists()
        assert ran.read_text().splitlines() == ["run"]
        assert len(q.list_exec_events("requeued")) == 1


def test_case_15_dispatcher_while_draining(server, project, tmp_path, monkeypatch):
    ran, done = tmp_path / "ran", tmp_path / "done"
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", ".25")
    monkeypatch.setenv("AGENT_CREW_SUITE_RECEIPT_REUSE", "0")
    app, q = enqueue(server, project, f"echo start >> {ran}; sleep 1; echo done >> {done}")
    with ThreadPoolExecutor(1) as pool, TestClient(app):
        run = pool.submit(app.state.drain_script_tests)
        until(ran.exists)
        assert not run.done()
        task = q.get_task(TID)
        q.enqueue(type(task)(task_id="next", task_type="test", description="other",
                             branch="", context={"reviewed_sha": task.context["reviewed_sha"]}))
        time.sleep(.65)
        assert q.get_task_status("next") == "pending"
        assert len(groups(q._db_path)) == 1
        run.result(10)
        until(lambda: q.get_task_status("next") == "completed")
        assert done.read_text().splitlines() == ["done", "done"]


def test_case_16_pidfd_rechecks_membership(server, project, tmp_path, monkeypatch):
    from agent_crew import suite_scope
    app, q = enqueue(server, project, "true")
    seen = []
    members = suite_scope._members
    with old(tmp_path / "other.db") as foreign, old(q._db_path, "sleep .4 & exec sleep 30") as ours:
        until(lambda: len(members(ours)) == 2)
        outsider = int((foreign / "cgroup.procs").read_text().split()[0])

        def stale(path):
            pids = members(path)
            if path == ours:
                seen.append(pids)
                if len(seen) == 1:
                    until(lambda: len(members(path)) == 1)
                    return {outsider, *pids}
            return pids

        monkeypatch.setattr(suite_scope, "_members", stale)
        with TestClient(app):
            until(lambda: not ours.exists())
            assert len(seen) >= 2
            assert outsider in members(foreign)


def test_case_18_closed_deadline(server, project, tmp_path, monkeypatch, record_property):
    # 20x clock: a 14 s read takes 700 ms. Real processes, slot and scope stop.
    origin = time.monotonic()
    def clock():
        return (time.monotonic() - origin) * 20

    answers = []
    app, q = enqueue(server, project, "trap '' TERM; exec sleep 40")
    init = st.HostLoadGate.from_env
    monkeypatch.setattr(st.HostLoadGate, "from_env", classmethod(lambda cls, **kw: init(clock=clock, **kw)))
    monkeypatch.setattr(st.suite_scope, "POLL", .0125)

    def read(*args, **kwargs):
        time.sleep(.7)
        answers.append(clock())
        return "open" if len(answers) == 1 else "closed"

    monkeypatch.setattr(github, "pr_state", read)
    lock = tmp_path / "host_full_suite.lock"
    with TestClient(app), ThreadPoolExecutor(1) as pool:
        run = pool.submit(app.state.drain_script_tests)
        until(lambda: len(answers) == 3, 23)
        until(lambda: free(lock))
        freed = clock()
        run.result(5)
    record_property("second_closed_s", answers[2] - answers[0])
    record_property("slot_free_s", freed - answers[0])
    assert 254 <= answers[1] - answers[0] < 260
    assert 74 <= answers[2] - answers[1] < 80
    assert answers[2] <= freed <= answers[0] + 360
    assert q.get_task_status(TID) == "cancelled"


def test_case_19_reopened(server, project, tmp_path, monkeypatch):
    done = tmp_path / "done"
    app, q = enqueue(server, project, f"sleep 1; touch {done}")
    init = st._PRMonitor.__init__
    monkeypatch.setattr(st._PRMonitor, "__init__",
                        lambda self, *a, **kw: init(self, *a, interval_s=.2, confirm_s=.1, **kw))
    monkeypatch.setattr(st.suite_scope, "POLL", .02)
    answers = []

    def read(*a, **kw):
        answers.append("closed" if len(answers) == 1 else "open")
        return answers[-1]

    monkeypatch.setattr(github, "pr_state", read)
    with TestClient(app):
        app.state.drain_script_tests()
        assert answers[:3] == ["open", "closed", "open"]
        assert done.exists() and q.get_task_status(TID) == "completed"


def test_disappearing_group_during_read(server, project, tmp_path, monkeypatch):
    """A transient ENODEV from a retiring scope must not strand the row."""
    import errno

    app, q = enqueue(server, project, "true")
    read = Path.read_text
    observed = []

    def race(path, *a, **kw):
        if path.name == "cgroup.events" and path.parent.name.startswith(prefix(q._db_path)) and not observed:
            observed.append(path)
            raise OSError(errno.ENODEV, "retiring")
        return read(path, *a, **kw)

    with TestClient(app):
        monkeypatch.setattr(Path, "read_text", race)
        app.state.drain_script_tests()
        assert observed and q.get_task_status(TID) == "completed"
        assert not q.list_exec_events("script_suite_blocked")
