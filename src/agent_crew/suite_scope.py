"""One systemd user scope per script-test command, one owner per queue."""
from __future__ import annotations

import fcntl
import hashlib
import itertools
import os
import secrets
import select
import signal
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from pathlib import Path

from agent_crew.host_suite import HostSuiteAbandoned

_UID = os.getuid()
_ROOT = Path(f"/sys/fs/cgroup/user.slice/user-{_UID}.slice/user@{_UID}.service/app.slice")
POLL = .25
current = ContextVar("suite_run", default=None)


class Unavailable(Exception):
    """No verdict or round may be recorded for this attempt."""


def _hash(value):
    return hashlib.sha256(value.encode()).hexdigest()[:16]


def _members(path):
    return set(map(int, (path / "cgroup.procs").read_text().split()))


def _empty(path, wait=0):
    end = time.monotonic() + wait
    while "populated 0" not in (path / "cgroup.events").read_text().splitlines():
        if time.monotonic() >= end:
            return False
        time.sleep(.025)
    return True


def _stop(path, grace):
    try:
        if _empty(path):
            return True
        if grace:
            for pid in _members(path):
                with suppress(ProcessLookupError):
                    fd = os.pidfd_open(pid)
                    try:
                        if pid in _members(path):
                            signal.pidfd_send_signal(fd, signal.SIGTERM)
                    finally:
                        os.close(fd)
            if _empty(path, grace):
                return True
        (path / "cgroup.kill").write_text("1")
        return _empty(path, 3)
    except OSError:
        # During removal kernfs can invalidate cgroup.events before unlinking
        # the directory. Require positive evidence of disappearance or emptiness.
        for _ in range(4):
            try:
                return _empty(path)
            except OSError:
                try:
                    path.stat()
                except FileNotFoundError:
                    return True
                except OSError:
                    return False
                time.sleep(.01)
        return False


class Owner:
    def __init__(self, db, enabled, grace):
        self.db = os.path.realpath(db)
        self.prefix = f"agent-crew-suite-{_hash(self.db)}-"
        self.token = self.prefix + secrets.token_hex(8) + "-"
        self.counter = itertools.count()
        self.enabled, self.grace = enabled, min(grace, 10)
        self.lock = threading.Lock()
        self.file = None
        self.recovered = False

    def close(self):
        with self.lock:
            if self.file:
                self.file.close()
                self.file = None
                self.recovered = False

    def _notice(self, key, blocked, task_id="script_tester"):
        # Only notification deduplication survives restart. Never use it for admission.
        self.file.seek(0)
        keys = set(self.file.read().splitlines())
        if (key in keys) == blocked:
            return
        if blocked:
            self.queue.record_exec_event(task_id, "script_suite_blocked", reason=key)
            keys.add(key)
        else:
            keys.remove(key)
        self.file.seek(0)
        self.file.truncate()
        self.file.write("\n".join(keys))
        self.file.flush()

    def ready(self, queue, *, locked=False):
        """Re-enumerate before each claim and again under the run lock before exec."""
        with self.lock:
            if self.file is None:
                try:
                    handle = open(self.db + ".suite.lock", "a+")
                except OSError:
                    return False
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    handle.close()
                    return False
                self.file, self.queue = handle, queue
            if self.enabled:
                try:
                    scopes = [p for p in _ROOT.iterdir()
                              if p.name.startswith(self.prefix) and p.name.endswith(".scope")]
                except OSError:
                    self._notice("unknown", True)
                    return False
                self._notice("unknown", False)
                clear = True
                for path in scopes:
                    if not locked and path.name.startswith(self.token):
                        clear = False
                        continue
                    stopped = _stop(path, self.grace)
                    self._notice(path.name, not stopped)
                    clear &= stopped
                if not clear:
                    return False
            if not self.recovered:
                for tid in queue.script_claims():
                    queue.requeue(tid, reason="server_restart_script_orphan")
                self.recovered = True
            return True


class Run:
    def __init__(self, owner, tid, cancelled):
        self.owner, self.tid, self.cancelled = owner, tid, cancelled
        self.monitor = None
        self.cleanup = False
        self.folders = []

    def check(self):
        if not self.cleanup:
            if self.cancelled.is_set():
                raise HostSuiteAbandoned("cancelled")
            if self.monitor:
                self.monitor.poll()

    def launch(self, args, *, timeout, cwd=None, env=None, merged=False):
        owner = self.owner
        self.check()
        if not owner.ready(owner.queue, locked=True):
            raise Unavailable
        path = _ROOT / f"{owner.token}{_hash(self.tid)}-{next(owner.counter)}.scope"
        try:
            if not os.access(_ROOT / "cgroup.kill", os.W_OK):
                raise Unavailable
            argv = ["systemd-run", "--user", "--scope", "-q", "--collect", "--unit=" + path.name]
            outer = Path(Path("/proc/self/cgroup").read_text().strip().split("::")[-1]).name
            if outer.startswith("agent-crew-suite-") and outer.endswith(".scope"):
                argv += ["-p", "BindsTo=" + outer, "-p", "After=" + outer, "-p", "TimeoutStopSec=2"]
            env = dict(os.environ if env is None else env)
            argv += ["/usr/bin/env", "-u", "XDG_RUNTIME_DIR", "-u", "INVOCATION_ID"]
            argv += [f"{k}={env[k]}" for k in ("XDG_RUNTIME_DIR", "INVOCATION_ID") if k in env]
            env["XDG_RUNTIME_DIR"] = f"/run/user/{_UID}"
            self.check()
            with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
                proc = subprocess.Popen(argv + args, cwd=cwd, env=env, start_new_session=True,
                                        stdout=out, stderr=out if merged else err)
                timed_out = self._wait(proc, path, timeout, merged)
                self.check()
                out.seek(0)
                err.seek(0)
                result = subprocess.CompletedProcess(args, proc.returncode, out.read(), err.read())
        except (Unavailable, OSError) as exc:
            with owner.lock:
                owner._notice("launch", True, self.tid)
            raise Unavailable from exc
        with owner.lock:
            owner._notice("launch", False)
        if timed_out:
            raise subprocess.TimeoutExpired(args, timeout, output=result.stdout)
        return result

    def _wait(self, proc, path, timeout, suite):
        # pidfd readiness preserves the zombie's cgroup until we check it.
        deadline = time.monotonic() + timeout
        timed_out = False
        fd = None
        try:
            fd = os.pidfd_open(proc.pid)
            poller = select.poll()
            poller.register(fd, select.POLLIN)
            while not poller.poll(1000 * max(0, min(POLL, deadline - time.monotonic()))):
                self.check()
                if time.monotonic() >= deadline:
                    timed_out = True
                    break
        finally:
            if fd is not None:
                os.close(fd)
            membership = Path(f"/proc/{proc.pid}/cgroup")
            try:
                # A cancellation may race systemd-run before it enters the scope.
                end = time.monotonic() + 3
                while membership.read_text().strip().removesuffix(" (deleted)") != (
                        "0::" + str(path).removeprefix("/sys/fs/cgroup")):
                    if os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) or time.monotonic() >= end:
                        raise Unavailable
                    time.sleep(.01)
            finally:
                stopped = _stop(path, self.owner.grace if suite and not timed_out else 0)
                if not stopped:
                    raise Unavailable
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    raise Unavailable
        return timed_out


@contextmanager
def bind(run):
    token = current.set(run)
    try:
        yield
    finally:
        current.reset(token)


def capture(args, *, timeout, cwd=None, env=None, **kwargs):
    if run := current.get():
        result = run.launch(args, cwd=cwd, env=env, timeout=timeout)
        if kwargs.get("check"):
            result.check_returncode()
        return result
    if cwd is not None:
        kwargs["cwd"] = cwd
    if env is not None:
        kwargs["env"] = env
    return subprocess.run(args, timeout=timeout, capture_output=True, **kwargs)
