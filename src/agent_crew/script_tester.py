"""Deterministic script test stage (#772).

The test stage runs the project's own test command on the rebased PR head (the
PR head squashed onto its base branch). No LLM provider is called, so a
provider quota can no longer block or skip this stage.

Failures that also fail on the base head are ``pre_existing`` and are not
blamed on the PR. The base run is cached per base sha, command and test
environment/config identity, including the failing node selection.

⛔No command configured is ``SKIPPED_NO_TEST_COMMAND`` — reported as
  ``needs_human`` so the server never auto-merges it. It never auto-passes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shlex
import shutil
import signal
import site
import sqlite3
import subprocess
import tempfile
import threading
import time
import xml.etree.ElementTree as ElementTree
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager, ExitStack, nullcontext, suppress
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import NamedTuple, Optional

from agent_crew.process_cleanup import (
    SCRIPT_SUITE_MARKER_ENV, kill_session, parent_death_preexec,
    process_stat, script_suite_leader_argv, session_members,
)
from agent_crew.protocol import TaskResult
from agent_crew.auto_batch import BatchHandoff
from agent_crew.host_suite import (
    HostSuiteAbandoned, HostSuiteDeferred, HostSuiteResume, host_suite_slot,
)
from agent_crew.memory_capture import _redact
from agent_crew import script_testmon
from agent_crew.script_test_selection import pytest_parts, selection_plan, shared_configuration_changed

logger = logging.getLogger(__name__)

#: The tester role's agent name for this stage (role_mapping default).
SCRIPT_TESTER = "script"
ReceiptLookup = Callable[[str, str], Iterable[tuple[str, dict]]]
DEFAULT_TEST_COMMAND = "python3 -m pytest -q"
DEFAULT_TEST_TIMEOUT_S = 1800.0

PASSED = "PASSED"
FAILED = "FAILED"
INCOMPLETE = "INCOMPLETE"
SKIPPED_NO_TEST_COMMAND = "SKIPPED_NO_TEST_COMMAND"
SETUP_ERROR = "SETUP_ERROR"

_OUTPUT_TAIL_CHARS = 4000
_FAILURE_TEXT_NODES = 20
_FAILURE_TEXT_BYTES = 2000
_FAILURE_TOTAL_BYTES = 32 * 1024
_ID_RE = re.compile(r"^(?:FAILED|ERROR) (.+)$")
_COUNT_RE = re.compile(
    r"(\d+) (passed|failed|errors?|skipped|xfailed|xpassed|deselected)\b")
_TEST_ENV_KEYS = ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "TMPDIR")
_PRIVATE_ENV_KEY = re.compile(
    r"(?:TOKEN|SECRET|PASSWORD|API_KEY|CREDENTIAL|AUTH|PRIVATE_KEY)", re.I)
_MAX_RERUN_CANDIDATES = 5
_RERUN_BUDGET_S = 600.0  # watchdog adds this capped budget plus checkout allowance


class TestConfig(NamedTuple):
    command: Optional[str]
    timeout_s: float
    max_rerun_candidates: int
    rerun_budget_s: float


def _rerun_limit(state: Mapping, key: str, env_key: str, default: int | float,
                 *, integer: bool) -> int | float:
    raw = os.environ.get(env_key) if env_key in os.environ else state.get(key)
    if raw is None and env_key not in os.environ and key not in state:
        return default
    try:
        if isinstance(raw, bool):
            raise ValueError("boolean is not a limit")
        value = int(raw) if integer else float(raw)
        if integer and str(raw).strip() != str(value):
            raise ValueError("not an integer")
        if value <= 0 or not math.isfinite(value):
            raise ValueError("limit must be positive and finite")
        return value
    except (TypeError, ValueError, OverflowError):
        logger.warning("invalid %s=%r; using default %s", env_key if env_key in os.environ
                       else key, raw, default)
        return default


MAX_LOAD_ENV = "AGENT_CREW_SCRIPT_TEST_MAX_LOAD"
WORKERS_ENV = "AGENT_CREW_SCRIPT_TEST_WORKERS"
PR_CHECK_ENV = "AGENT_CREW_TEST_PR_CHECK"
CANCEL_KILL_ENV = "AGENT_CREW_TEST_CANCEL_KILL"
ONE_SLOT_ENV = "AGENT_CREW_TEST_ONE_SLOT"
DEFAULT_MAX_LOAD, DEFAULT_WORKERS, LOAD_RECHECK_S, LOAD_MAX_WAIT_S = 20.0, 4, 120.0, 3600.0
PR_CHECK_INTERVAL_S, PR_CLOSED_CONFIRM_S, _COMMAND_POLL_S = 300.0, 60.0, 0.25
HOST_BUSY_WAIT_EVENT = "host_busy_wait"
HEAD_FAILED_EVENT = "script_test_head_failed"
PR_CHECK_UNREAD_EVENT = "script_test_pr_check_unread"
_LOADAVG_PATH = "/proc/loadavg"

def pr_check_enabled() -> bool:
    return os.getenv(PR_CHECK_ENV, "1").strip() != "0"

def cancel_kill_enabled() -> bool:
    return os.getenv(CANCEL_KILL_ENV, "1").strip() != "0"

def one_slot_enabled() -> bool:
    return os.getenv(ONE_SLOT_ENV, "1").strip() != "0"

def _script_kill_grace() -> float:
    for key in ("AGENT_CREW_SCRIPT_CANCEL_KILL_GRACE", "AGENT_CREW_CANCEL_KILL_GRACE"):
        with suppress(TypeError, ValueError):
            if (raw := os.getenv(key)) is not None and math.isfinite(val := float(raw)) and val >= 0:
                return val
    return 10.0

class _PRMonitor:
    """Check PR state at slot acquisition and every 5 minutes during a run (#1101)."""

    def __init__(self, read_state: Callable[[], str], *, clock: Callable[[], float] = time.monotonic,
                 on_error: Optional[Callable[[dict], None]] = None,
                 interval_s: float = PR_CHECK_INTERVAL_S, confirm_s: float = PR_CLOSED_CONFIRM_S):
        self._read_state, self._clock, self._on_error = read_state, clock, on_error
        self._interval_s, self._confirm_s = interval_s, confirm_s
        self._next_check_at = self._first_closed_at = None
        self._unread_logged = False

    def _read(self) -> str:
        try:
            state = self._read_state()
        except Exception:
            state = "unknown"
        if state in ("open", "closed", "merged"):
            if state == "open":
                self._unread_logged = False
            return state
        if not self._unread_logged and self._on_error:
            self._unread_logged = True
            self._on_error({"state": str(state or "unknown")})
        return "unknown"

    def check_now(self) -> Optional[str]:
        state = self._read()
        self._first_closed_at, self._next_check_at = None, self._clock() + self._interval_s
        return f"pr_{state}" if state in ("closed", "merged") else None

    def poll(self, now: float) -> Optional[str]:
        if self._next_check_at is None:
            self._next_check_at = now + self._interval_s
        if now < self._next_check_at:
            return None
        if (state := self._read()) not in ("closed", "merged"):
            self._first_closed_at, self._next_check_at = None, now + self._interval_s
            return None
        if self._first_closed_at is None:
            self._first_closed_at, self._next_check_at = now, now + self._confirm_s
            return None
        if now - self._first_closed_at >= self._confirm_s:
            return f"pr_{state}"
        self._next_check_at = self._first_closed_at + self._confirm_s
        return None


def read_load_5m() -> Optional[float]:
    """The host's 5-minute load average; ``None`` when it cannot be read."""
    try:
        with open(_LOADAVG_PATH) as f:
            value = float(f.read().split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return value if math.isfinite(value) else None


def max_load() -> float:
    """``AGENT_CREW_SCRIPT_TEST_MAX_LOAD``: 5-min load under which a full suite starts."""
    return float(_rerun_limit({}, "max_load", MAX_LOAD_ENV, DEFAULT_MAX_LOAD, integer=False))


def max_workers() -> int:
    """``AGENT_CREW_SCRIPT_TEST_WORKERS``: xdist worker cap for a full suite."""
    return int(_rerun_limit({}, "workers", WORKERS_ENV, DEFAULT_WORKERS, integer=True))


@dataclass
class HostLoadGate:
    """#1082: hold a full suite while the host is loaded, for a bounded time.

    The load is read every ``recheck_s`` for at most ``max_wait_s``; after that
    the suite runs anyway and the record says ``load_contended``. ``sleep``,
    ``clock`` and ``read_load`` are injectable so tests never really wait.
    ``on_wait_start`` fires once per wait; ``on_check`` on every reading.
    """
    max_load: float = DEFAULT_MAX_LOAD
    recheck_s: float = LOAD_RECHECK_S
    max_wait_s: float = LOAD_MAX_WAIT_S
    read_load: Optional[Callable[[], Optional[float]]] = None
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    on_wait_start: Optional[Callable[[dict], None]] = None
    on_check: Optional[Callable[[dict], None]] = None
    port: Optional[int] = None
    on_deferred: Optional[Callable[[dict], None]] = None
    on_acquired: Optional[Callable[[], None]] = None
    check_active: Optional[Callable[[], bool]] = None
    cancel_event: Optional[threading.Event] = None
    read_pr_state: Optional[Callable[[], str]] = None
    on_pr_check_error: Optional[Callable[[dict], None]] = None
    on_head_failed: Optional[Callable[[dict], None]] = None
    initial_resume: Optional[HostSuiteResume] = None
    on_ticket_registered: Optional[Callable[[HostSuiteResume], None]] = None
    on_slot_acquired: Optional[Callable[[], None]] = None
    keep_queued: bool = False
    wall_clock: Optional[Callable[[], float]] = None

    @classmethod
    def from_env(cls, *, cancel_event=None, **kwargs) -> "HostLoadGate":
        if cancel_event is not None:
            kwargs.setdefault("sleep", cancel_event.wait)
            kwargs["cancel_event"] = cancel_event
        return cls(max_load=max_load(), **kwargs)

    def confirm_launch(self) -> bool:
        """Verify the lease under flock and across the one-time acquisition hook."""
        if self.on_acquired is not None:
            if self.check_active and not self.check_active():
                return False
            callback, self.on_acquired = self.on_acquired, None
            callback()
        return self.check_active is None or self.check_active()

    def wait_for_rerun(self, deadline: float) -> None:
        """An isolated launch needs the same lease, within the existing rerun budget."""
        while self.check_active and not self.check_active():
            if self.on_check:
                self.on_check({"rerun_wait": True})
            remaining = deadline - self.clock()
            if remaining <= 0:
                return
            self.sleep(min(self.recheck_s, remaining))

    def admit(self) -> dict:
        """Block until the suite may start; return the admission evidence."""
        read = self.read_load or read_load_5m
        started = self.clock()
        readings: list = []
        while True:
            if self.check_active:
                self.check_active()
            load = read()
            waited = self.clock() - started
            readings.append({"load_5m": load, "waited_s": round(waited, 3)})
            if self.on_check:
                self.on_check(readings[-1])
            if load is None or load < self.max_load:
                return {"max_load": self.max_load, "readings": readings,
                        "waited_s": round(waited, 3), "load_contended": False,
                        **({"load_unavailable": True} if load is None else {})}
            if waited >= self.max_wait_s:
                return {"max_load": self.max_load, "readings": readings,
                        "waited_s": round(waited, 3), "load_contended": True}
            if len(readings) == 1 and self.on_wait_start:
                self.on_wait_start({"load_5m": load, "max_load": self.max_load,
                                    "recheck_s": self.recheck_s,
                                    "max_wait_s": self.max_wait_s})
            self.sleep(min(self.recheck_s, self.max_wait_s - waited))


_MAXPROCESSES = "--maxprocesses"
_SHELL_EXPANSION = re.compile(r"[$`]")
# Anything that would make an appended word mean something other than one more
# pytest argument: operators, redirects, subshells, comments, continuations.
_SHELL_SYNTAX = re.compile(r"[;&|<>()#\n\\]")


def _direct_pytest(command: str, words: list[str]) -> bool:
    """Whether ``command`` is one plain pytest argv, safe to extend at its end."""
    return (bool(words) and not _SHELL_SYNTAX.search(command)
            and _pytest_launcher(words, 0) is not None and "--" not in words
            and sum(_pytest_launcher(words, i) is not None for i in range(len(words))) == 1)


def _maxprocesses_values(words: list[str]) -> list[str]:
    """Every ``--maxprocesses`` value in ``words``, in order (argparse: last wins)."""
    values = []
    for index, word in enumerate(words):
        if word.startswith(_MAXPROCESSES + "="):
            values.append(word[len(_MAXPROCESSES) + 1:])
        elif word == _MAXPROCESSES:
            values.append(words[index + 1] if index + 1 < len(words) else "")
    return values


def _within(value: str, cap: int) -> bool:
    return bool(re.fullmatch(r"\d+", value)) and 0 < int(value) <= cap


def _pytest_launcher(words: list[str], index: int) -> Optional[str]:
    """``module`` for ``python -m pytest``, ``script`` for ``pytest``, else None."""
    name = os.path.basename(words[index])
    if re.fullmatch(r"python(?:\d+(?:\.\d+)?)?", name) and words[index + 1:index + 3] == [
            "-m", "pytest"]:
        return "module"
    if name in {"pytest", "py.test"} and words[index - 1:index] != ["-m"]:
        return "script"
    return None


def _pytest_interpreters(words: list[str], env: Mapping[str, str],
                         cwd: str) -> Optional[list[str]]:
    """The interpreter of every pytest launcher in ``words``; None if any is unknown."""
    interpreters = []
    for index, word in enumerate(words):
        launcher_kind = _pytest_launcher(words, index)
        if launcher_kind == "module":
            interpreter = word
        elif launcher_kind == "script":
            launcher = shutil.which(word, path=env.get("PATH", os.defpath)) if (
                os.sep not in word) else os.path.join(cwd, word)
            try:
                with open(launcher or "", "rb") as f:
                    shebang = f.readline().decode(errors="replace")[2:].split()
            except OSError:
                return None
            if shebang[:1] and os.path.basename(shebang[0]) == "env":
                shebang = shebang[1:]
            if not shebang or not re.fullmatch(r"python(?:\d+(?:\.\d+)?)?",
                                               os.path.basename(shebang[0])):
                return None                       # an sh wrapper or unknown launcher
            interpreter = shebang[0]
        else:
            continue
        resolved = (shutil.which(interpreter, path=env.get("PATH", os.defpath))
                    if os.sep not in interpreter else os.path.join(cwd, interpreter))
        if not resolved:
            return None
        interpreters.append(resolved)
    return interpreters or None


def _target_has_xdist(interpreter: str, env: Mapping[str, str], cwd: str) -> bool:
    """Whether the interpreter the command runs pytest with can import xdist."""
    try:
        return subprocess.run([interpreter, "-c", "import xdist"], cwd=cwd, env=dict(env),
                              capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def cap_xdist_workers(command: str, env: Mapping[str, str], cap: int, *,
                      cwd: str) -> tuple[str, dict[str, str], dict]:
    """Bound a full suite's xdist workers by ``cap``; returns (command, env, evidence).

    A direct pytest launch (one plain pytest argv, no shell syntax) gets
    ``--maxprocesses=<cap>`` appended as its last argument, which wins over any
    earlier value: ``injection`` is ``appended`` and the bound is enforced
    (scope decision on #1082). Every other command is best-effort through
    ``PYTEST_ADDOPTS`` as below.

    Such a command is never rewritten: it runs under ``/bin/sh -c``, so redirects,
    pipes, variables and chained commands keep their meaning (review of #1083).
    pytest reads ini ``addopts``, then ``PYTEST_ADDOPTS``, then the command's
    own arguments, and the last ``--maxprocesses`` wins; xdist then bounds any
    ``-n`` by it. The option is injected only where pytest accepts it: every
    pytest the command launches can load xdist, and no larger or unreadable
    value follows in the command. Otherwise the env is unchanged and
    ``injection`` is ``skipped`` with a ``reason``.

    Shell-local assignments, ini settings and launchers can still change what
    runs, so the cap is a request, never a claim: ``worker_cap_receipt``
    records it next to the workers the run explicitly reported, if any.
    """
    env = dict(env)
    evidence: dict = {"cap_requested": cap, "mechanism": f"PYTEST_ADDOPTS {_MAXPROCESSES}"}

    def skipped(reason: str) -> tuple[str, dict[str, str], dict]:
        return command, env, {**evidence, "injection": "skipped", "reason": reason}

    addopts = env.get("PYTEST_ADDOPTS", "")
    try:
        words, addopt_words = shlex.split(command), shlex.split(addopts)
    except ValueError:
        return skipped("unparseable")
    if any(_SHELL_EXPANSION.search(word) for word in words):
        return skipped("command_expands_at_runtime")
    if "PYTEST_DISABLE_PLUGIN_AUTOLOAD" in env or "no:xdist" in words + addopt_words:
        return skipped("xdist_disabled")
    interpreters = _pytest_interpreters(words, env, cwd)
    if interpreters is None:
        return skipped("pytest_launcher_unresolved")
    if not all(_target_has_xdist(interpreter, env, cwd) for interpreter in interpreters):
        return skipped("xdist_unavailable")
    if _direct_pytest(command, words):
        return f"{command} {_MAXPROCESSES}={cap}", env, {
            "cap_requested": cap, "mechanism": f"argv {_MAXPROCESSES}",
            "injection": "appended"}
    if not all(_within(value, cap) for value in _maxprocesses_values(words)):
        return skipped("command_overrides_cap")
    addopt_values = _maxprocesses_values(addopt_words)
    if addopt_values and _within(addopt_values[-1], cap):
        return command, env, {**evidence, "injection": "already_configured",
                              "configured": int(addopt_values[-1])}
    env["PYTEST_ADDOPTS"] = " ".join([addopts, f"{_MAXPROCESSES}={cap}"]).strip()
    return command, env, {**evidence, "injection": "injected"}


_XDIST_WORKERS_RE = re.compile(
    r"^(?:created: \d+/(\d+) workers?|(\d+) workers? \[\d+ items?\])\s*$", re.M)


def observed_xdist_workers(output: str) -> Optional[int]:
    """The worker count of an explicit xdist line in ``output``, else None.

    A summary without such a line proves nothing: quiet flags, plugins and
    redirected invocations all hide it, so the count stays unknown.
    """
    workers = [int(a or b) for a, b in _XDIST_WORKERS_RE.findall(output)]
    return max(workers) if workers else None


def worker_cap_receipt(injection: Mapping, command: str, outcome: "RunOutcome") -> dict:
    """The requested cap and the observed workers; never a claim of enforcement.

    ``observed_workers`` is kept only when the command visibly launches exactly
    one pytest, so the output cannot belong to a different invocation.
    """
    try:
        words = shlex.split(command)
    except ValueError:
        words = []
    launches = sum(_pytest_launcher(words, index) is not None for index in range(len(words)))
    return {**injection,
            "observed_workers": outcome.observed_workers if launches == 1 else None}


CI_GATE_ENV = "AGENT_CREW_SCRIPT_TEST_CI_GATE"
# #1038: CI states that establish no job ran a step: no check at all, or every
# failure is an Actions job with no runner and no steps (billing block). Only
# these yield to a local pass. ``pending`` covers a runner still executing
# steps and ``error`` means CI could not be read, so neither proves the absence
# of a failing job; they stay INCOMPLETE. ``head_checks_state`` reports any
# genuinely failed run as red.
_CI_NOT_GATING_STATES = frozenset({"none", "infra_unavailable"})


def ci_gate_enabled() -> bool:
    """``AGENT_CREW_SCRIPT_TEST_CI_GATE``: unset/``1`` gates on red CI, ``0`` does not."""
    raw = os.environ.get(CI_GATE_ENV)
    if raw is None:
        return True
    value = raw.strip()
    if value in ("0", "1"):
        return value == "1"
    logger.warning("invalid %s=%r; using default 1", CI_GATE_ENV, raw)
    return True


@dataclass
class RunOutcome:
    exit_code: Optional[int]
    counts: dict = field(default_factory=dict)
    failing_ids: list = field(default_factory=list)
    timed_out: bool = False
    duration_s: float = 0.0
    output_tail: str = ""
    observed_workers: Optional[int] = None        # None: the run did not report it
    worker_cap: Optional[dict] = None
    #: Per-node outcomes this run recorded itself (pytest nodeid -> passed /
    #: failed / error / skipped); None when it recorded none (#1082).
    node_outcomes: Optional[dict] = None
    node_outcomes_error: Optional[str] = None
    node_failure_counts: Optional[dict] = None
    unsafe_nodeids: list = field(default_factory=list)
    # Transient evidence from the pytest controller, including under xdist.
    no_matching_tests: bool = False
    collected: int | None = None
    testmon_mode: str | None = None
    # Diagnostics belong to head and rerun records only, never the base cache.
    failure_diagnostics: dict = field(default_factory=dict)

    @property
    def clean(self) -> bool:
        return self.exit_code == 0 and not self.timed_out and not self.failing_ids

    def to_dict(self, *, diagnostics: bool = True) -> dict:
        return {"exit_code": self.exit_code, "counts": dict(self.counts),
                "failing_ids": list(self.failing_ids), "timed_out": self.timed_out,
                **(self.failure_diagnostics if diagnostics else {}),
                "unsafe_nodeids": list(self.unsafe_nodeids),
                "duration_s": round(self.duration_s, 3),
                "observed_workers": self.observed_workers,
                **({"worker_cap": dict(self.worker_cap)} if self.worker_cap else {}),
                **({"node_outcomes": dict(self.node_outcomes)}
                   if self.node_outcomes is not None else {}),
                **({"node_failure_counts": dict(self.node_failure_counts)}
                   if self.node_failure_counts is not None else {}),
                **({"node_outcomes_error": self.node_outcomes_error}
                   if self.node_outcomes_error else {})}

    @classmethod
    def from_dict(cls, data: Mapping) -> "RunOutcome":
        return cls(exit_code=data.get("exit_code"), counts=dict(data.get("counts") or {}),
                   failing_ids=list(data.get("failing_ids") or []),
                   timed_out=bool(data.get("timed_out")),
                   duration_s=float(data.get("duration_s") or 0.0),
                   observed_workers=data.get("observed_workers"),
                   worker_cap=data.get("worker_cap"),
                   node_outcomes=(dict(data["node_outcomes"])
                                  if isinstance(data.get("node_outcomes"), Mapping) else None),
                   node_outcomes_error=data.get("node_outcomes_error"),
                   node_failure_counts=data.get("node_failure_counts"),
                   unsafe_nodeids=list(data.get("unsafe_nodeids") or []))


def resolve_test_config(state: Optional[Mapping], checkout: str) -> TestConfig:
    """Return the suite command, timeout, and isolated rerun limits.

    ``state.test_command`` wins; an explicit ``""``/``null`` opts out. With the
    key absent, ``python3 -m pytest -q`` applies when ``tests/`` exists.
    """
    state = state if isinstance(state, Mapping) else {}
    max_candidates = _rerun_limit(
        state, "max_rerun_candidates", "AGENT_CREW_SCRIPT_TEST_MAX_RERUN_CANDIDATES",
        _MAX_RERUN_CANDIDATES, integer=True)
    rerun_budget = _rerun_limit(
        state, "rerun_budget_s", "AGENT_CREW_SCRIPT_TEST_RERUN_BUDGET_S",
        _RERUN_BUDGET_S, integer=False)
    timeout = DEFAULT_TEST_TIMEOUT_S
    raw_timeout = state.get("test_timeout_s")
    if not isinstance(raw_timeout, bool):
        try:
            value = float(raw_timeout)
            if value > 0 and value != float("inf"):
                timeout = value
        except (TypeError, ValueError, OverflowError):
            pass
    if "test_command" in state:
        command = state.get("test_command")
        command = command.strip() if isinstance(command, str) else ""
        return TestConfig(command or None, timeout, max_candidates, rerun_budget)
    if os.path.isdir(os.path.join(checkout, "tests")):
        return TestConfig(DEFAULT_TEST_COMMAND, timeout, max_candidates, rerun_budget)
    return TestConfig(None, timeout, max_candidates, rerun_budget)


def _after_balanced_group(line: str, start: int) -> Optional[int]:
    opener = line[start]
    closer = ")" if opener == "(" else "]"
    depth = 1
    end = start + 1
    while end < len(line) and depth:
        if line[end] == opener:
            depth += 1
        elif line[end] == closer:
            depth -= 1
        end += 1
    return end if depth == 0 else None


def parse_test_output(text: str) -> tuple[dict, list]:
    """Pytest summary counts and diagnostic (potentially lossy) parent IDs."""
    ids = []
    for line in (text or "").splitlines():
        match = _ID_RE.match(line)
        if match:
            entry = match.group(1)
        elif line.startswith(("SUBFAILED(", "SUBFAILED[")):
            # Pytest subtests put their case detail before the parent node ID.
            # Find the matching delimiter: detail can contain nested delimiters
            # and the same " - " separator used before a failure reason.
            end = _after_balanced_group(line, len("SUBFAILED"))
            if end is None or not line.startswith(" ", end):
                continue
            entry = line[end + 1:]
            if entry.startswith("("):
                params_end = _after_balanced_group(entry, 0)
                if params_end is None or not entry.startswith(" ", params_end):
                    continue
                entry = entry[params_end + 1:]
        else:
            continue
        # The pytest summary separates a node id from its reason with " - ".
        # A parametrized id can contain both spaces and that separator inside
        # brackets, so split only after the closing bracket.
        depth = 0
        for index, char in enumerate(entry):
            if char == "[":
                depth += 1
            elif char == "]" and depth:
                depth -= 1
            elif depth == 0 and entry.startswith(" - ", index):
                entry = entry[:index]
                break
        path, separator, name = entry.partition("::")
        if (separator and path.endswith(".py") and path and name
                and not re.search(r"[\s:]", path) and entry not in ids):
            ids.append(entry)
    counts: dict = {}
    for line in reversed((text or "").splitlines()):
        found = _COUNT_RE.findall(line)
        if found and (" in " in line or line.startswith("=")):
            for number, kind in found:
                kind = "errors" if kind.startswith("error") else kind
                counts[kind] = int(number)
            break
    return counts, ids


def watchdog_timeout_seconds(state: Optional[Mapping], ordinary_timeout_s: float) -> float:
    """Bound both suite runs, isolated reruns, and fetch/checkout setup."""
    config = resolve_test_config(state, "")
    rerun_budget_s = config.rerun_budget_s
    if isinstance(state, Mapping) and "script_test_rerun_budget_s" in state:
        try:
            stored = float(state["script_test_rerun_budget_s"])
            if not math.isfinite(stored) or stored <= 0:
                raise ValueError("invalid persisted rerun budget")
            rerun_budget_s = stored
        except (TypeError, ValueError, OverflowError):
            logger.warning("invalid persisted script_test_rerun_budget_s=%r; "
                           "using configured budget", state["script_test_rerun_budget_s"])
    return max(ordinary_timeout_s,
               2 * config.timeout_s + min(rerun_budget_s, config.timeout_s) + 600.0)


def _isolated_rerun_command(command: str, node_id: str) -> Optional[str]:
    """Keep a plain pytest launcher's options and replace its paths with one node."""
    try:
        words = shlex.split(command)
    except ValueError:
        return None
    if not _direct_pytest(command, words) or _SHELL_EXPANSION.search(command):
        return None

    # Only consume values for known options. In particular, never drop a
    # selector or interpret an unknown option's argument as a suite path.
    value_options = {
        "--dist", "--numprocesses", "--maxprocesses", "--timeout", "--timeout-method", "-p",
        "--rootdir", "-c", "--basetemp", "-o", "--tb", "--color", "-W", "--capture",
    }
    start = 3 if _pytest_launcher(words, 0) == "module" else 1
    options = words[:start]
    args = iter(words[start:])
    targets = []
    has_dist = False
    worker_count = None
    worker_pattern = r"[0-9]+|auto|logical"
    for word in args:
        option, equals, value = word.partition("=")
        if word in {"-q", "-v", "-x", "--disable-warnings"}:
            options.append(word)
        elif word == "-n" or re.fullmatch(r"-n[0-9]+", word):
            if word == "-n" and not re.fullmatch(worker_pattern, next(args, "")):
                return None
            options.extend(["-n", "0"])
            worker_count = "0"
        elif option in value_options:
            options.append(word)
            if not equals:
                value = next(args, "")
                options.append(value)
            if not value or value.startswith(("-", "@")):
                return None
            if option == "--timeout" and not re.fullmatch(r"\d+(?:\.\d+)?", value):
                return None
            if option == "--maxprocesses" and not value.isdecimal():
                return None
            if option == "--numprocesses":
                if not re.fullmatch(worker_pattern, value):
                    return None
                # Preserve the configured long form. The last worker option wins.
                worker_count = value
            if option == "--dist":
                has_dist = True
        else:
            target = Path(word)
            if (not word or word.startswith(("-", "@")) or "::" in word
                    or any(char in word for char in "*?[") or ".." in target.parts):
                return None
            targets.append(target)

    node_path = Path(node_id.split("::", 1)[0])
    if not node_path.name or node_id.startswith(("-", "@")) or ".." in node_path.parts:
        return None
    if targets and not any(node_path.is_relative_to(target) for target in targets):
        return None
    if has_dist and worker_count != "0":
        options.extend(["-n", "0"])
    return shlex.join([*options, node_id])


def test_environment(checkout: str, state: Optional[Mapping]) -> dict[str, str]:
    """Small, explicit environment for a test checkout, never the dispatcher env.

    ``state.test_env`` supplies project-specific non-secret values. PYTHONPATH
    always points at this checkout, so pytest imports the code under test.
    """
    env = {key: os.environ[key] for key in _TEST_ENV_KEYS if key in os.environ}
    env.setdefault("PATH", os.defpath)
    if site.USER_BASE:
        # Tests that isolate HOME still need the installed pytest in user site.
        env["PYTHONUSERBASE"] = site.USER_BASE
    env["PYTHONPATH"] = os.path.join(checkout, "src")
    extra = (state or {}).get("test_env", {})
    if not isinstance(extra, Mapping):
        raise ValueError("test_env must be an object")
    for key, value in extra.items():
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(f"invalid test_env key {key!r}")
        if (key.startswith("AGENT_CREW_") or key == "PYTHONPATH"
                or _PRIVATE_ENV_KEY.search(key)):
            raise ValueError(f"test_env key {key} is reserved")
        if not isinstance(value, str):
            raise ValueError(f"test_env value for {key} must be text")
        env[key] = value
    return env


def _test_environment_identity(state: Optional[Mapping], timeout_s: float) -> str:
    template = test_environment("<CHECKOUT>", state)
    payload = json.dumps({"environment": template, "timeout_s": timeout_s},
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _has_original_member(pgid: int, members: Mapping[int, Optional[int]]) -> bool:
    return any(ticks is not None and members.get(pid) == ticks for pid, ticks in session_members(pgid))

def _kill_group_and_session(pgid: int) -> list[int]:
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGKILL)
    return kill_session(pgid, signal.SIGKILL)

def _wait_group_exit(pgid: int, start_ticks: Optional[int], members: Mapping[int, Optional[int]],
                     deadline: float, *, check_leader: bool = True) -> str:
    while True:
        current = process_stat(pgid)[1] if check_leader else None
        if current is None and not _has_original_member(pgid, members):
            return "gone"
        if current is not None and current != start_ticks:
            return "recycled"
        if (remaining := deadline - time.monotonic()) <= 0:
            return "alive"
        time.sleep(min(0.05, remaining))

def terminate_script_group(pgid: int, start_ticks: int, grace_s: float) -> str:
    """Signal only the recorded session leader, rechecking identity at escalation."""
    if not (isinstance(pgid, int) and pgid > 1 and isinstance(start_ticks, int)):
        return "process_group_unavailable"
    try:
        if os.getsid(pgid) != pgid or process_stat(pgid)[1] != start_ticks:
            return "process_group_unavailable"
        members = dict(session_members(pgid))
        if process_stat(pgid)[1] != start_ticks:
            return "process_group_unavailable"
        os.killpg(pgid, signal.SIGTERM)
    except OSError:
        return "process_group_unavailable"
    state = _wait_group_exit(pgid, start_ticks, members, time.monotonic() + max(0.0, grace_s))
    if state != "alive":
        return "script_group_terminated" if state == "gone" else "process_group_unavailable"
    try:
        with suppress(ProcessLookupError):
            os.killpg(pgid, signal.SIGKILL)
        kill_session(pgid, signal.SIGKILL)
    except PermissionError:
        return "process_group_unavailable"
    return "script_group_terminated"

GroupWriter = Callable[[Optional[int], Optional[int]], bool]

def _stop_child_group(proc: subprocess.Popen, start_ticks: Optional[int], grace_s: float) -> None:
    """SIGTERM process group, wait up to grace_s, then SIGKILL group and session."""
    members, deadline = dict(session_members(proc.pid)), time.monotonic() + max(0.0, grace_s)
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.communicate(timeout=max(0.0, grace_s))
    except subprocess.TimeoutExpired:
        current = process_stat(proc.pid)[1]
        if (proc.returncode is None or current == start_ticks
                or (current is None and _has_original_member(proc.pid, members))):
            _kill_group_and_session(proc.pid)
        proc.communicate()
        return
    if _wait_group_exit(proc.pid, start_ticks, members, deadline, check_leader=False) == "alive":
        _kill_group_and_session(proc.pid)


def run_command(command: str, cwd: str, timeout_s: float, *, env: Optional[Mapping[str, str]] = None,
                set_group: Optional[GroupWriter] = None, cancel_event: Optional[threading.Event] = None,
                pr_monitor: Optional[_PRMonitor] = None, clock: Callable[[], float] = time.monotonic,
                kill_grace_s: Optional[float] = None,
                suite_marker: Optional[str] = None) -> RunOutcome:
    """Run ``command`` in ``cwd``; stop on cancel/PR close or kill on timeout."""
    started, cancel_kill = clock(), cancel_kill_enabled()
    child_env = dict(env) if env is not None else test_environment(cwd, {})
    if cancel_kill and suite_marker:
        child_env[SCRIPT_SUITE_MARKER_ENV] = suite_marker
    elif not cancel_kill:
        child_env.pop(SCRIPT_SUITE_MARKER_ENV, None)
    argv = script_suite_leader_argv(command) if cancel_kill else ["/bin/sh", "-c", command]
    proc = subprocess.Popen(
        argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, start_new_session=True,
        preexec_fn=parent_death_preexec(signal.SIGTERM) if cancel_kill else None,
        env=child_env)
    start_ticks = process_stat(proc.pid)[1]
    if cancel_kill and set_group:
        try:
            if start_ticks is None or not set_group(proc.pid, start_ticks):
                raise RuntimeError("cannot identify script process group") if start_ticks is None else HostSuiteAbandoned("lease_changed")
        except BaseException:
            _kill_group_and_session(proc.pid)
            proc.communicate()
            raise
    timed_out, abandoned_reason, output = False, None, ""
    watch = (cancel_kill and cancel_event is not None) or pr_monitor is not None
    grace = _script_kill_grace() if kill_grace_s is None else kill_grace_s
    try:
        while True:
            now = clock()
            if cancel_kill and cancel_event is not None and cancel_event.is_set():
                abandoned_reason = "cancelled"
                break
            if pr_monitor is not None and (pr_reason := pr_monitor.poll(now)):
                abandoned_reason = pr_reason
                break
            if (remaining := timeout_s - (now - started)) <= 0:
                timed_out = True
                break
            try:
                output, _ = proc.communicate(timeout=min(_COMMAND_POLL_S, remaining) if watch else remaining)
                break
            except subprocess.TimeoutExpired:
                if not watch:
                    timed_out = True
                    break
        if abandoned_reason is not None:
            _stop_child_group(proc, start_ticks, grace)
            raise HostSuiteAbandoned(abandoned_reason)
        if timed_out:
            logger.warning("script test timeout: pid=%s session_killed=%s",
                           proc.pid, _kill_group_and_session(proc.pid))
            output, _ = proc.communicate()
    finally:
        if cancel_kill and set_group and not set_group(None, None) and abandoned_reason is None:
            raise HostSuiteAbandoned("lease_changed")
    if cancel_kill and cancel_event is not None and cancel_event.is_set():
        raise HostSuiteAbandoned("cancelled")
    counts, ids = parse_test_output(output or "")
    return RunOutcome(exit_code=None if timed_out else proc.returncode, counts=counts, failing_ids=ids,
                      timed_out=timed_out, duration_s=max(0.0, clock() - started),
                      output_tail=(output or "")[-_OUTPUT_TAIL_CHARS:],
                      observed_workers=observed_xdist_workers(output or ""))


def _git(repo: str, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True,
                          timeout=300)
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {proc.stderr.strip()[:300]}")
    return proc


def resolve_refs(repo: str, *, base_branch: str, pr_number: Optional[int],
                 head_sha: str = "", branch: str = "", remote: str = "origin") -> tuple[str, str]:
    """Fetch and return ``(base_sha, head_sha)`` for this test."""
    _git(repo, "fetch", "--quiet", remote,
         f"+refs/heads/{base_branch}:refs/agent_crew/script_test/base")
    base_sha = _git(repo, "rev-parse", "refs/agent_crew/script_test/base").stdout.strip()
    head_ref = (f"refs/pull/{pr_number}/head" if isinstance(pr_number, int)
                else f"refs/heads/{branch}" if branch else "")
    if head_ref:
        _git(repo, "fetch", "--quiet", remote,
             f"+{head_ref}:refs/agent_crew/script_test/head")
    if head_sha:
        # Test the exact revision the reviewer approved, never a newer one.
        _git(repo, "cat-file", "-e", f"{head_sha}^{{commit}}")
        return base_sha, head_sha
    if not head_ref:
        raise RuntimeError("no PR number, branch or reviewed sha to test")
    return base_sha, _git(repo, "rev-parse", "refs/agent_crew/script_test/head").stdout.strip()


def pr_base_branch(pr_number: int, repo: str = "") -> str:
    """The PR's base branch name via ``gh``; ``""`` when it cannot be read."""
    if not repo or not repo.strip():
        raise RuntimeError("missing context.repo for PR base branch lookup")
    cmd = ["gh", "pr", "view", str(pr_number), "--json", "baseRefName", "-q", ".baseRefName",
           "--repo", repo]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return proc.stdout.strip() if proc.returncode == 0 else ""


class Checkout:
    """A detached temporary worktree at ``base``, optionally with ``head`` squashed on."""

    def __init__(self, repo: str, base_sha: str, head_sha: str = ""):
        self.repo, self.base_sha, self.head_sha = repo, base_sha, head_sha
        self.path = ""

    def __enter__(self) -> str:
        self.path = tempfile.mkdtemp(prefix="agent_crew_script_test_")
        _git(self.repo, "worktree", "add", "--detach", "--force", self.path, self.base_sha)
        if self.head_sha:
            merged = _git(self.path, "merge", "--squash", "--no-commit", self.head_sha,
                          check=False)
            if merged.returncode != 0:
                raise MergeConflict(merged.stdout.strip()[-300:] or merged.stderr.strip()[-300:])
        return self.path

    def __exit__(self, *exc) -> None:
        if self.path:
            _git(self.repo, "worktree", "remove", "--force", self.path, check=False)
            shutil.rmtree(self.path, ignore_errors=True)
            _git(self.repo, "worktree", "prune", check=False)


class MergeConflict(RuntimeError):
    pass


def _cache_path(cache_dir: str, base_sha: str, command: str,
                environment_identity: str) -> str:
    digest = hashlib.sha256((command + "\0" + environment_identity).encode()).hexdigest()[:12]
    return os.path.join(cache_dir, f"{base_sha}-{digest}.json")


def _admit_full_suite(load_gate: Optional[HostLoadGate], record: Optional[dict]) -> bool:
    """Hold a full suite on host load (#1082) and keep the evidence in ``record``.

    Returns whether the suite was admitted ``load_contended``.
    """
    if load_gate is None:
        return False
    admission = load_gate.admit()
    if record is not None:
        record.setdefault("host_load", []).append(admission)
        if admission["load_contended"]:
            record["load_contended"] = True
    return admission["load_contended"]


@contextmanager
def _full_suite_slot(load_gate: Optional[HostLoadGate], record: Optional[dict],
                     *, pr_monitor: Optional[_PRMonitor] = None):
    ticket = {key: record.get(key) for key in ("project", "task_id", "priority")} if record else {}
    stay_queued = bool(load_gate is not None and load_gate.keep_queued
                       and not (record and record.get("head")))

    def _on_wait_limit(receipt, _resume):
        deferred = {**receipt, "outcome": "DEFERRED", "reason": HostSuiteDeferred.reason}
        count = int((record or {}).get("host_suite_resume_count") or 0)
        if record is not None:
            record.setdefault("host_suite", []).append(deferred)
            record["host_suite_resume_count"] = count + 1
        if load_gate is not None and load_gate.on_deferred:
            load_gate.on_deferred({**deferred, "resume_count": count, "will_resume": True})
    timing = ({"clock": load_gate.clock, "sleep": load_gate.sleep, "on_check": load_gate.on_check,
               "port": load_gate.port, "check_active": load_gate.check_active,
               "confirm_launch": load_gate.confirm_launch, "wall_clock": load_gate.wall_clock,
               "on_registered": load_gate.on_ticket_registered, "keep_queued": stay_queued,
               "on_wait_limit": _on_wait_limit if stay_queued else None}
              if load_gate is not None else {})
    if load_gate is not None and load_gate.initial_resume is not None:
        ticket["resume"] = load_gate.initial_resume
    with ExitStack() as stack:
        # Resume once in the same task/executor binding; never enter unlocked.
        for attempt in range(2):
            try:
                # Each entry (including resume) checks before its first ticket.
                receipt = stack.enter_context(host_suite_slot(kind="script_test", **ticket, **timing))
                break
            except HostSuiteDeferred as exc:
                if record is not None:
                    record.setdefault("host_suite", []).append(exc.receipt)
                    record["queue_wait_s"] = record.get("queue_wait_s", 0) + exc.receipt["queue_wait_s"]
                resumed = bool(record and record.get("host_suite_resume_count"))
                if load_gate is not None and load_gate.on_deferred:
                    load_gate.on_deferred({**exc.receipt, "resume_count": int(resumed),
                                           "will_resume": not resumed and not attempt})
                if attempt or resumed:
                    raise
                ticket["resume"] = exc.resume
                if record is not None:
                    record["host_suite_resume_count"] = 1
        if load_gate is not None and load_gate.on_slot_acquired:
            load_gate.on_slot_acquired()
        if pr_monitor is not None and (pr_reason := pr_monitor.check_now()):
            raise HostSuiteAbandoned(pr_reason)
        if record is not None:
            record.setdefault("host_suite", []).append(receipt)
            record["queue_wait_s"] = round(
                record.get("queue_wait_s", 0.0) + receipt["queue_wait_s"], 3)
            record["host_suite_contended"] = False
        yield receipt


BASE_CACHE_FORMAT = 5  # 5: reject identities altered by JUnit escaping (#1131)
NODEID_NOT_JUNIT_SAFE = "nodeid_not_junit_safe"
_NODEID_PROPERTY = "agent_crew_nodeid"
# Loaded into the target interpreter, including xdist workers. Take identity
# directly from pytest's report; JUnit classname/name cannot recover paths.
_NODEID_PLUGIN = """
import json
from pathlib import Path
import pytest
from _pytest.junitxml import bin_xml_escape

def pytest_sessionfinish(session):
    if hasattr(session.config, "workerinput"):
        return
    tm = getattr(session.config, "testmon_config", None)
    mode = None
    if getattr(tm, "collect", False):
        mode = "select" if getattr(tm, "select", False) else "record"
    Path(__file__).with_suffix(".json").write_text(json.dumps([session.testscollected, mode]))

@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    report.user_properties = [
        (key, value) for key, value in report.user_properties
        if key not in ("agent_crew_nodeid", "agent_crew_phase", "agent_crew_nodeid_unsafe")
    ] + [("agent_crew_nodeid", report.nodeid), ("agent_crew_phase", report.when)]
    if bin_xml_escape(report.nodeid) != report.nodeid:
        report.user_properties.append(("agent_crew_nodeid_unsafe", "1"))
"""


# Let pytest resolve parameterization, plugins and imported cases on the base.
# Filtering collected items avoids the usage error a missing argv node causes.
_BASE_SELECTION_PLUGIN = """
@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    path = Path(__file__).with_suffix(".selection")
    wanted = set(json.loads(path.read_text()))
    keep, drop, unsafe = [], [], []
    for item in items:
        if item.nodeid in wanted:
            keep.append(item)
        else:
            drop.append(item)
            # A literal '#x..' on head can alias an escaped base ID (#1131).
            escaped = bin_xml_escape(item.nodeid)
            if escaped in wanted:
                unsafe.append(escaped)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep
    worker = getattr(config, "workerinput", {}).get("workerid", "local")
    path.with_suffix(".matched-" + worker).write_text(json.dumps([len(keep), unsafe]))
"""


def read_junit_outcomes(path: str) -> tuple[Optional[dict], Optional[str]]:
    """Exact report identities, never reconstructed from JUnit display names."""
    root, _ = _load_junit(path)
    outcomes, error, _, unsafe = _read_junit_evidence(root)
    if unsafe:
        return None, NODEID_NOT_JUNIT_SAFE
    return outcomes, error


def _load_junit(path: str):
    try:
        return ElementTree.parse(path).getroot(), None
    except OSError:
        return None, "junit_missing"
    except (ElementTree.ParseError, LookupError, ValueError):
        return None, "junit_invalid"


def _junit_node_id(props):
    identities = [prop.get("value") for prop in props if prop.get("name") == _NODEID_PROPERTY]
    if len(identities) == 1 and identities[0] and "::" in identities[0]:
        return identities[0]
    return None


def _read_junit_evidence(root):
    if root is None:
        return None, BASE_OUTCOMES_MISSING, None, []
    outcomes, phases = {}, {}
    unsafe = set()
    counts = {"failed": 0, "errors": 0}
    rank = {"passed": 0, "skipped": 1, "failed": 2, "error": 3}
    for case in root.iter("testcase"):
        kinds = {child.tag for child in case}
        for child in case:
            if child.tag == "error" and child.get("message") == "collection failure":
                return None, BASE_COLLECTION_ERROR, None, []
            if child.tag in ("failure", "error"):
                counts["failed" if child.tag == "failure" else "errors"] += 1
        outcome = ("error" if "error" in kinds else "failed" if "failure" in kinds
                   else "skipped" if "skipped" in kinds else "passed")
        props = case.findall("properties/property")
        key = _junit_node_id(props)
        if key is None:
            return None, BASE_OUTCOMES_MISSING, None, []
        if any(prop.get("name") == "agent_crew_nodeid_unsafe" for prop in props):
            unsafe.add(key)
        phase = [prop.get("value") for prop in props
                 if prop.get("name") == "agent_crew_phase"]
        if key in outcomes:
            # JUnit emits separate cases for call failure + teardown error.
            # Identical or absent phase evidence is ambiguous, not another pass.
            if (phase != ["teardown"] or phases[key] != {"call"}
                    or outcomes[key] != "failed" or outcome != "error"):
                return None, BASE_OUTCOMES_MISSING, None, []
        phases.setdefault(key, set()).update(phase)
        if rank[outcome] >= rank.get(outcomes.get(key), -1):
            outcomes[key] = outcome
    return outcomes, None, counts, sorted(unsafe)


def _failure_excerpt(parts: list[str], limit: int) -> str:
    # Redact before cutting through a token. Keep the message and traceback tail.
    text = _redact("\n".join(parts))
    data = text.encode()
    if len(data) <= limit:
        return text
    marker = "\n[truncated]\n"
    half = (limit - len(marker)) // 2
    return data[:half].decode(errors="ignore") + marker + data[-half:].decode(errors="ignore")


def _failure_diagnostics(root, error, failing_ids: list[str]) -> dict:
    """Read only diagnostic text, after the report has been judged independently."""
    if error:
        return {"failure_text_error": error}
    if not failing_ids:
        return {}
    parts = {node: [] for node in failing_ids[:_FAILURE_TEXT_NODES]}
    for case in root.iter("testcase"):
        if case.find("failure") is None and case.find("error") is None:
            continue
        node = _junit_node_id(case.findall("properties/property"))
        if node in parts:
            for child in case:
                if child.tag in ("failure", "error"):
                    parts[node].extend(filter(None, (child.get("message"), child.text)))
    limit = min(_FAILURE_TEXT_BYTES, _FAILURE_TOTAL_BYTES // len(parts))
    excerpts = {node: _failure_excerpt(values, limit) for node, values in parts.items() if values}
    result = {"failure_text": excerpts} if excerpts else {}
    if len(excerpts) < len(parts):
        result["failure_text_error"] = "junit_incomplete"
    if len(failing_ids) > _FAILURE_TEXT_NODES:
        result["failure_text_truncated"] = len(failing_ids) - _FAILURE_TEXT_NODES
    return result


def _use_report_failures(run: RunOutcome) -> None:
    """Only report-derived IDs can support attribution or a flaky waiver.

    Terminal IDs remain diagnostic when evidence is unavailable, but callers
    must reject attribution in that case. Count reports, not unique parents:
    several subtest failures (or call + teardown failures) can share a node.
    """
    if run.node_outcomes is None or run.node_outcomes_error:
        return
    failed = [node for node, outcome in run.node_outcomes.items()
              if outcome in ("failed", "error")]
    observed = run.node_failure_counts
    if observed is None:
        # Injected runners can provide their own exact per-node outcomes.
        observed = {"failed": sum(v == "failed" for v in run.node_outcomes.values()),
                    "errors": sum(v == "error" for v in run.node_outcomes.values())}
    expected = {key: run.counts.get(key, 0) for key in ("failed", "errors")}
    if (observed != expected or (run.exit_code == 0 and failed)
            or (run.exit_code == 1 and not failed)):
        run.node_outcomes_error = "report_failure_counts_inconsistent"
        run.node_outcomes = None
        return
    run.failing_ids = failed


def run_recording_nodes(runner: Callable, command: str, cwd: str, timeout_s: float,
                        env: Mapping[str, str], *,
                        node_ids: tuple[str, ...] | None = None) -> RunOutcome:
    """Run ``command`` with pytest writing junitxml; attach the per-node outcomes.

    A command that does not run pytest (or drops the option) records nothing,
    and nothing it ran can then be waived. A runner may supply its own
    ``node_outcomes``.
    """
    tmp = tempfile.mkdtemp(prefix="agent_crew_junit_")
    try:
        path = os.path.join(tmp, "nodes.xml")
        with open(os.path.join(tmp, "_agent_crew_nodeids.py"), "w") as plugin:
            plugin.write(_NODEID_PLUGIN)
            if node_ids is not None:
                (Path(tmp) / "_agent_crew_nodeids.selection").write_text(json.dumps(node_ids))
                plugin.write(_BASE_SELECTION_PLUGIN)
        env = dict(env)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [tmp, env.get("PYTHONPATH", "")]))
        env["PYTEST_ADDOPTS"] = " ".join(
            filter(None, [env.get("PYTEST_ADDOPTS", ""), shlex.quote(f"--junitxml={path}"),
                          "-p _agent_crew_nodeids"]))
        outcome = runner(command, cwd, timeout_s, env=env)
        try:
            collected, mode = json.loads((Path(tmp) / "_agent_crew_nodeids.json").read_text())
            if type(collected) is int and collected >= 0:
                outcome.collected, outcome.testmon_mode = collected, mode
        except (OSError, TypeError, ValueError):
            pass
        root, error = _load_junit(path)
        if outcome.node_outcomes is None and outcome.node_outcomes_error is None:
            (outcome.node_outcomes, outcome.node_outcomes_error,
             outcome.node_failure_counts, outcome.unsafe_nodeids) = _read_junit_evidence(root)
        if node_ids is not None:
            for evidence in Path(tmp).glob("_agent_crew_nodeids.matched-*"):
                try:
                    matched, unsafe = json.loads(evidence.read_text())
                    outcome.unsafe_nodeids.extend(unsafe)
                    if matched == 0 and outcome.exit_code == 5:
                        outcome.no_matching_tests = True
                except (OSError, ValueError, TypeError):
                    continue
            outcome.unsafe_nodeids = sorted(set(outcome.unsafe_nodeids))
        _use_report_failures(outcome)
        if outcome.failing_ids or outcome.exit_code:
            try:
                outcome.failure_diagnostics = _failure_diagnostics(root, error, outcome.failing_ids)
            except Exception:
                # Optional diagnostics must never replace a verdict or leak unredacted text.
                outcome.failure_diagnostics = {"failure_text_error": "extraction_failed"}
        return outcome
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _cacheable_base(run: RunOutcome) -> bool:
    """Only pytest exits 0 and 1 give a verdict. Other exits can leave partial reports."""
    return (not run.timed_out and type(run.exit_code) is int and run.exit_code in (0, 1)
            and bool(run.node_outcomes) and not run.node_outcomes_error)


def _publish_testmon_base(snapshot, path, run, runner, command, checkout, timeout_s, env):
    """Independently collect the plain suite before trusting a testmon run."""
    if (not _cacheable_base(run) or run.testmon_mode != "record"
            or run.collected != len(run.node_outcomes) or run.duration_s >= timeout_s):
        return
    try:
        full = run_recording_nodes(runner, command + " --collect-only", checkout,
                                   timeout_s - run.duration_s, env)
        run.duration_s += full.duration_s
        if full.clean and full.collected == run.collected and not full.testmon_mode:
            snapshot.publish(path, run.exit_code, full.collected, run.node_outcomes)
    except (OSError, subprocess.SubprocessError, sqlite3.Error):
        logger.warning("Cannot verify or store testmon snapshot", exc_info=True)


def _suite_run(runner: Callable, command: str, checkout: str, timeout_s: float, env: dict, *,
               snapshot: script_testmon.Snapshot | None = None,
               selection_digest: str | None = None) -> tuple[RunOutcome, bool]:
    """Instrument a fresh full base or an isolated head copy, within one slot."""
    if not snapshot:
        return run_recording_nodes(runner, command, checkout, timeout_s, env), False

    spent = 0.0
    try:
        cache_dir = snapshot.data.parent.parent
        cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
            path = Path(tmp) / "suite.testmondata"
            if selection_digest and not snapshot.copy_to(path, selection_digest):
                raise OSError("testmon snapshot changed while waiting for slot")
            flags = "--testmon" if selection_digest else "--testmon --testmon-noselect"
            # testmon 2.2 checks pytest's "lf" even when the cache plugin is
            # disabled. Explicit selection skips that check on plain commands.
            if selection_digest and "no:cacheprovider" in command:
                flags += " --testmon-forceselect"
            instrumented = {**env, "TESTMON_DATAFILE": str(path),
                            "PYTEST_ADDOPTS": (env.get("PYTEST_ADDOPTS", "") + " " + flags).strip()}
            run = run_recording_nodes(runner, command, checkout, timeout_s, instrumented)
            if run.timed_out:
                return run, bool(selection_digest)
            if selection_digest:
                if (_cacheable_base(run) and run.testmon_mode == "select"
                        and run.collected == len(run.node_outcomes)):
                    return run, True
            elif _cacheable_base(run) or "testmon" not in run.output_tail.lower():
                # Preserve the original verdict on ordinary collection errors
                # and interruptions. Neither can authorize a snapshot.
                _publish_testmon_base(snapshot, path, run, runner, command, checkout, timeout_s, env)
                return run, False
            spent = run.duration_s
    except (OSError, subprocess.SubprocessError, sqlite3.Error):
        logger.warning("Testmon unavailable, running plain suite", exc_info=True)
    if spent >= timeout_s:
        return RunOutcome(None, timed_out=True, duration_s=spent), False
    run = run_recording_nodes(runner, command, checkout, timeout_s - spent, env)
    run.duration_s += spent
    return run, False


def _target_has_testmon(command: str, checkout: str, env: dict) -> bool:
    """Probe the target interpreter without starting pytest, even on receipt reuse."""
    interpreters = _pytest_interpreters(shlex.split(command), env, checkout)
    if not interpreters:
        return False
    try:
        return subprocess.run([interpreters[0], "-c", "import testmon"], cwd=checkout, env=env,
                              capture_output=True, timeout=10, check=False).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _selection_digest(snapshot, checkout, command, env) -> str | None:
    if not script_testmon.supported(command, env):
        return None
    digest = snapshot.verified_digest()
    if not digest:
        return None
    try:
        changed = pr_test_paths(checkout, snapshot.base_sha)[1]
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        return None
    # Line coverage cannot identify consumers of fixtures, schemas or scripts.
    if (changed and all(path.endswith(".py") for path in changed)
            and not shared_configuration_changed(changed)
            and _target_has_testmon(command, checkout, env)):
        return digest
    return None


def base_outcome(repo: str, base_sha: str, command: str, timeout_s: float,
                 cache_dir: str, state: Optional[Mapping],
                 runner: Callable = run_command, *,
                 load_gate: Optional[HostLoadGate] = None,
                 record: Optional[dict] = None,
                 worker_cap: Optional[int] = None,
                 node_ids: tuple[str, ...] | None = None,
                 slot_receipt: Optional[dict] = None,
                 pr_monitor: Optional[_PRMonitor] = None) -> tuple[RunOutcome, bool]:
    """The base outcome, cached per base sha, command and test environment.

    Only reuse or store runs with integer exit code 0 or 1, no timeout and
    validated, nonempty node outcomes. Skip incomplete entries already on disk.
    Under ``worker_cap`` a baseline is keyed by the workers it was observed to
    run with (or ``unknown``), never by the requested cap: a base seen with
    more workers than the cap is not reused under it. A base admitted
    ``load_contended`` is used for this run but not cached as a clean baseline.
    Slot contention defers without running.
    """
    if node_ids is not None and not node_ids:
        return RunOutcome(None, node_outcomes={}, no_matching_tests=True), False
    identity = _test_environment_identity(state, timeout_s)
    if node_ids is not None:
        # The selection plugin is part of the launch, even for identical argv.
        identity += ":nodes:" + json.dumps(sorted(node_ids))

    def path_for(workers) -> str:
        if worker_cap is None:
            return _cache_path(cache_dir, base_sha, command, identity)
        return _cache_path(cache_dir, base_sha, command, f"{identity}-w{workers}")

    keys = [None] if worker_cap is None else [*range(worker_cap, 0, -1), "unknown"]
    for key in keys:
        try:
            with open(path_for(key)) as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        if not isinstance(data, Mapping):
            continue
        if data.get("cache_format") != BASE_CACHE_FORMAT:
            continue  # Never reuse lossy identities or other old-format evidence.
        cached = RunOutcome.from_dict(data)
        _use_report_failures(cached)
        if _cacheable_base(cached):
            return cached, True
    contended = (_admit_full_suite(load_gate, record) if slot_receipt is None
                 else bool(record and record.get("load_contended")))
    with Checkout(repo, base_sha) as checkout:
        env, launched = test_environment(checkout, state), command
        if worker_cap is not None:
            launched, env, injection = cap_xdist_workers(command, env, worker_cap,
                                                         cwd=checkout)
        slot_cm = (nullcontext(slot_receipt) if slot_receipt is not None
                   else _full_suite_slot(load_gate, record, pr_monitor=pr_monitor))
        with slot_cm as active_slot:
            snapshot = None
            if (node_ids is None and script_testmon.supported(command, env)
                    and not (record or {}).get("collection_command")
                    and not contended and not active_slot["host_suite_contended"]):
                # Worker-specific result caches share a single sealed snapshot.
                candidate = script_testmon.Snapshot.for_suite(cache_dir, base_sha, command, identity)
                if not candidate.verified_digest() and _target_has_testmon(command, checkout, env):
                    snapshot = candidate
            if node_ids is None:
                outcome, _ = _suite_run(runner, launched, checkout, timeout_s, env, snapshot=snapshot)
            else:
                outcome = run_recording_nodes(runner, launched, checkout, timeout_s, env,
                                              node_ids=node_ids)
        if worker_cap is not None:
            outcome.worker_cap = worker_cap_receipt(injection, launched, outcome)
    path = path_for(None if worker_cap is None else
                    outcome.worker_cap["observed_workers"] or "unknown")
    if (_cacheable_base(outcome) and not contended
            and not active_slot["host_suite_contended"]):
        os.makedirs(cache_dir, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump({**outcome.to_dict(diagnostics=False), "cache_format": BASE_CACHE_FORMAT}, f)
        os.replace(tmp, path)
    return outcome, False


NEW_TEST_NO_WAIVER = "new_test_no_waiver"
PR_PATHS_UNKNOWN = "pr_changed_paths_unknown"
BASE_PASS_UNPROVEN = "base_pass_unproven"
BASE_RUN_INCOMPLETE = "base_run_incomplete"
BASE_OUTCOMES_MISSING = "base_outcomes_missing"
BASE_OUTCOMES_OLD_FORMAT = "base_outcomes_old_format"
BASE_COLLECTION_ERROR = "base_collection_error"
RERUN_PASS_UNPROVEN = "rerun_pass_unproven"


def _git_paths(checkout: str, *args: str) -> Optional[set]:
    proc = _git(checkout, *args, check=False)
    if proc.returncode != 0:
        return None
    return set(filter(None, proc.stdout.split("\0")))


def pr_test_paths(checkout: str, base_sha: str) -> tuple[Optional[set], Optional[set]]:
    """``(base_paths, changed_paths)`` of the squashed PR; either None if unreadable."""
    return (_git_paths(checkout, "ls-tree", "-r", "-z", "--name-only", base_sha),
            _git_paths(checkout, "diff", "--cached", "-z", "--name-only", "--no-renames",
                       base_sha))


def _base_selection(plan: Mapping, failing_ids: list[str],
                    base_paths: set[str] | None) -> tuple[str, tuple[str, ...]]:
    """Drop head-only files before pytest parses argv. Keep broad collection
    roots for suite fixtures and import context, then execute only matching IDs.
    """
    nodes = tuple(node for node in failing_ids
                  if base_paths is None or node.split("::", 1)[0] in base_paths)
    command = plan["command"]
    # A generated file list can contain quoted paths outside pytest_parts'
    # conservative command grammar. Its launcher was already validated.
    parts = ((shlex.split(plan["rerun_prefix"]), plan["selected_test_files"])
             if plan.get("rerun_prefix") else pytest_parts(command))
    if parts and nodes:
        options, roots = parts
        paths = {node.split("::", 1)[0] for node in nodes}
        # Keep the original spelling/order, never convert report text into argv.
        selected = [root for root in roots
                    if not root.endswith(".py") or os.path.normpath(root) in paths]
        if selected and selected != roots:
            command = shlex.join(options + selected)
    return command, nodes


def no_waiver_reasons(candidates, base_paths: Optional[set],
                      changed: Optional[set]) -> dict:
    """Head failures the PR's paths already refuse the flaky waiver (#1082).

    A test in a file the PR adds or edits is the PR's own claim, and one
    failure of it is a new failure. This is only the cheap veto: a file left
    untouched can still collect ids that base never had (cases imported from
    a module the PR changed), so ``base_pass_vetoes`` must still find each
    remaining id passed in the base suite. Unreadable paths waive nothing (fail closed).
    """
    reasons = {}
    for node_id in candidates:
        path = node_id.split("::", 1)[0]
        if base_paths is not None and path not in base_paths:
            reasons[node_id] = NEW_TEST_NO_WAIVER
        elif base_paths is None or changed is None:
            reasons[node_id] = PR_PATHS_UNKNOWN
        elif path in changed:
            reasons[node_id] = NEW_TEST_NO_WAIVER
    return reasons


def node_outcome(outcomes: Optional[Mapping], node_id: str) -> Optional[str]:
    """The recorded outcome of ``node_id``, or None if it was not recorded."""
    return None if outcomes is None else outcomes.get(node_id)


def base_pass_vetoes(candidates, base: RunOutcome) -> dict:
    """Waiver candidates the base suite itself did not record as passed (#1082).

    Use the report from the base collection, never an isolated retry of a
    skipped or missing case. Missing or incomplete evidence waives nothing.
    """
    if base.node_outcomes is None:
        reason = base.node_outcomes_error or BASE_OUTCOMES_MISSING
        return {node_id: reason for node_id in candidates}
    return {node_id: BASE_PASS_UNPROVEN for node_id in candidates
            if node_outcome(base.node_outcomes, node_id) != "passed"}


def rerun_passed(run: RunOutcome, node_id: str) -> bool:
    """The head rerun recorded ``node_id`` itself as passed, not skipped or absent."""
    return (run.exit_code == 0 and not run.timed_out and not run.failing_ids
            and node_id not in run.unsafe_nodeids
            and node_outcome(run.node_outcomes, node_id) == "passed")


@dataclass
class _SuitePlan:
    selection: dict
    head_env: dict
    cap: int
    command: str
    env: dict
    injection: dict
    snapshot: script_testmon.Snapshot | None = None
    digest: str | None = None

    def receipt_inputs(self, checkout: str) -> dict:
        return {"suite_command": self.command,
                "env_fingerprint": environment_fingerprint(self.env, checkout),
                "selection_mode": "testmon" if self.digest else "full",
                "datafile_digest": self.digest}


def _plan_suite(checkout: str, base_sha: str, config: TestConfig, state: Mapping | None,
                cache_dir: str, *, project: str, force_full: bool) -> _SuitePlan:
    """Resolve the exact launch on the staged squash, before collection or reuse."""
    head_env = test_environment(checkout, state)
    plan = selection_plan(checkout, config.command, lambda: pr_test_paths(checkout, base_sha)[1],
                          project=project, force_full=force_full)
    # An empty selection cannot pass. Only a previous plain full run can publish.
    command = plan["command"] or config.command
    cap = max_workers()
    launched, env, injection = cap_xdist_workers(command, head_env, cap, cwd=checkout)
    suite = _SuitePlan(plan, head_env, cap, launched, env, injection)
    if (cache_dir and not plan.get("force_full") and not plan.get("collection_command")
            and not plan.get("scope_fallback")):
        candidate = script_testmon.Snapshot.for_suite(
            cache_dir, base_sha, command, _test_environment_identity(state, config.timeout_s))
        digest = _selection_digest(candidate, checkout, command, env)
        if digest:
            suite.snapshot, suite.digest = candidate, digest
            plan["effective_test_scope"] = "targeted"
    return suite


def _step_guard(load_gate: Optional[HostLoadGate], pr_monitor: Optional[_PRMonitor]) -> None:
    if load_gate is not None and load_gate.check_active:
        load_gate.check_active()
    if pr_monitor is not None and (pr_reason := pr_monitor.check_now()):
        raise HostSuiteAbandoned(pr_reason)


def _bind_command_runner(runner: Callable, load_gate: Optional[HostLoadGate],
                         pr_monitor: Optional[_PRMonitor]) -> Callable:
    if not (runner is run_command or (isinstance(runner, partial) and runner.func is run_command)):
        return runner
    extra = {**({"clock": load_gate.clock} if load_gate else {}),
             **({"cancel_event": load_gate.cancel_event} if load_gate and cancel_kill_enabled() and load_gate.cancel_event else {}),
             **({"pr_monitor": pr_monitor} if pr_monitor else {})}
    return partial(runner, **extra) if extra else runner


def _run_script_test(repo: str, *, base_sha: str, head_sha: str, state: Optional[Mapping],
                    cache_dir: str, runner: Callable = run_command,
                    load_gate: Optional[HostLoadGate] = None, project: str = "",
                    receipt_lookup: Optional[ReceiptLookup] = None,
                    force_full: bool = False, task_id: str = "", priority: int = 3) -> dict:
    """Run the stage and return its durable record (``outcome`` is the verdict).

    Full suites (head and uncached base) wait on ``load_gate`` and run with
    their xdist workers capped; isolated reruns use the plain environment.
    """
    record: dict = {"executor": SCRIPT_TESTER, "provider_calls": 0,
                    "project": project, "task_id": task_id, "priority": priority,
                    "selection_mode": "full", "datafile_digest": None, "selected_node_count": 0,
                    "base_sha": base_sha, "head_sha": head_sha, "rebased": True,
                    "pre_existing": [], "new_failures": [], "flaky": [], "reruns": {}}
    pr_monitor = (
        _PRMonitor(load_gate.read_pr_state, clock=load_gate.clock,
                   on_error=load_gate.on_pr_check_error)
        if pr_check_enabled() and load_gate is not None and load_gate.read_pr_state is not None
        else None)
    runner = _bind_command_runner(runner, load_gate, pr_monitor)
    one_slot = one_slot_enabled()
    try:
        with Checkout(repo, base_sha, head_sha) as checkout, ExitStack() as row_stack:
            config = resolve_test_config(state, checkout)
            command, timeout_s = config.command, config.timeout_s
            record.update(command=command, timeout_s=timeout_s)
            if not command:
                record["outcome"] = SKIPPED_NO_TEST_COMMAND
                return record
            record["tree_hash"] = _git(checkout, "write-tree").stdout.strip()
            suite = _plan_suite(checkout, base_sha, config, state, cache_dir,
                                project=project, force_full=force_full)
            plan, head_env, cap = suite.selection, suite.head_env, suite.cap
            record.update({k: v for k, v in plan.items() if k not in {"command", "rerun_prefix"}})
            if plan["command"]:
                command = record["command"] = plan["command"]
                record.update(suite.receipt_inputs(checkout))
                if receipt_lookup and _reuse_suite_receipt(record, receipt_lookup):
                    return record
            row_slot = None
            if one_slot:
                _admit_full_suite(load_gate, record)
                row_slot = row_stack.enter_context(
                    _full_suite_slot(load_gate, record, pr_monitor=pr_monitor))

            def _step_slot():
                if one_slot:
                    return nullcontext(row_slot)
                _admit_full_suite(load_gate, record)
                return _full_suite_slot(load_gate, record, pr_monitor=pr_monitor)

            collection_duration = 0.0
            if plan.get("collection_command"):
                collect_command, collect_env, _ = cap_xdist_workers(
                    plan["collection_command"], head_env, cap, cwd=checkout)
                record["collection_command"] = collect_command
                with _step_slot():
                    collection = runner(collect_command, checkout, timeout_s, env=collect_env)
                record["collection"] = collection.to_dict()
                collection_duration = collection.duration_s
                record["duration_s"] = collection_duration
                if not collection.clean:
                    record.update(outcome=INCOMPLETE if collection.timed_out else FAILED,
                                  reason="collection_failed", output_tail=collection.output_tail)
                    return record
                if not plan["selected_test_files"]:
                    record.update(outcome=INCOMPLETE, reason='no_selected_tests', counts={}, selected=0,
                                  suite_command=collect_command,
                                  env_fingerprint=environment_fingerprint(collect_env, checkout))
                    return record
                # Collection shares the head budget; the existing watchdog allows
                # one head budget plus one base budget and bounded reruns.
                if timeout_s <= collection_duration:
                    record.update(outcome=INCOMPLETE, reason="script_test_timeout")
                    return record
                _step_guard(load_gate, pr_monitor)
            with _step_slot():
                head, selected = _suite_run(
                    runner, suite.command, checkout, timeout_s - collection_duration,
                    suite.env, snapshot=suite.snapshot, selection_digest=suite.digest)
            if suite.snapshot and not selected:
                record.update(selection_mode="full", datafile_digest=None,
                              effective_test_scope="full_suite", scope_fallback="testmon_unavailable")
            record["selected_node_count"] = (
                head.collected if head.collected is not None else len(head.node_outcomes or {})
                or sum(n for k, n in head.counts.items() if k != "deselected"))
            record["worker_cap"] = worker_cap_receipt(suite.injection, suite.command, head)
            record["head"] = head.to_dict()
            record["counts"] = dict(head.counts)
            record["duration_s"] = head.duration_s + collection_duration
            if head.timed_out:
                record.update(outcome=INCOMPLETE, reason="script_test_timeout")
                return record
            if one_slot and head.failing_ids and load_gate and load_gate.on_head_failed:
                load_gate.on_head_failed({"failing_ids": list(head.failing_ids[:20]), "total": len(head.failing_ids)})
            if ((head.exit_code == 1 and
                 (head.node_outcomes is None or head.node_outcomes_error))
                    or head.node_outcomes_error == "report_failure_counts_inconsistent"):
                record.update(outcome=FAILED, reason="head_failure_identity_unproven")
                return record
            if head.failing_ids:
                _step_guard(load_gate, pr_monitor)
                base_paths, changed = pr_test_paths(checkout, base_sha)
                base_command, nodes = _base_selection(plan, head.failing_ids, base_paths)
                base, cached = base_outcome(
                    repo, base_sha, base_command, timeout_s, cache_dir, state, runner,
                    load_gate=load_gate, record=record, worker_cap=cap, node_ids=nodes,
                    slot_receipt=row_slot, pr_monitor=pr_monitor)
                record["base"] = {**base.to_dict(diagnostics=False), "cached": cached,
                                  "command": base_command if nodes else None}
                if base.no_matching_tests:
                    record["base"]["reason"] = "no_matching_base_tests"
                if base.node_outcomes is not None:
                    # The full map lives in the base cache; the record keeps its size.
                    record["base"]["node_outcomes"] = len(base.node_outcomes)
                record["duration_s"] += base.duration_s
                if base.timed_out:
                    record.update(outcome=INCOMPLETE, reason="script_test_timeout")
                    return record
                if ((base.worker_cap or {}).get("observed_workers") or 0) > cap:
                    # Not comparable with a head bounded by the cap (#1082).
                    record.update(outcome=INCOMPLETE, reason="script_test_base_over_cap")
                    return record
                base_ids = set()
                if (base.node_outcomes is not None and not base.node_outcomes_error
                        and base.exit_code in (0, 1)):
                    base_ids = set(base.failing_ids).intersection(nodes)
                # These keys are diagnostic only: the writer changed their identity.
                # Either side may collide with a literal "#x.." ID on the other.
                unsafe_ids = set(head.unsafe_nodeids) | set(base.unsafe_nodeids)
                base_ids -= unsafe_ids
                record["pre_existing"] = [i for i in head.failing_ids if i in base_ids]
                candidates = [i for i in head.failing_ids if i not in base_ids]
                if base.exit_code in (0, 1) or base.no_matching_tests:
                    no_waiver = no_waiver_reasons(candidates, base_paths, changed)
                    no_waiver.update(base_pass_vetoes(
                        [i for i in candidates if i not in no_waiver], base))
                    record["base_node_outcomes"] = {
                        i: node_outcome(base.node_outcomes, i) for i in candidates}
                else:
                    # A base that did not finish has no evidence about any id.
                    no_waiver = {i: BASE_RUN_INCOMPLETE if i in nodes else NEW_TEST_NO_WAIVER
                                 for i in candidates}
                no_waiver.update({i: NODEID_NOT_JUNIT_SAFE
                                  for i in candidates if i in unsafe_ids})
                record["no_waiver"] = no_waiver
                waivable = [i for i in candidates if i not in no_waiver]
                if head.exit_code == 1 and waivable:
                    skip_reason = ("script_test_rerun_limit"
                                   if len(waivable) > config.max_rerun_candidates else None)
                    rerun_commands = ({
                        node_id: _isolated_rerun_command(plan.get("rerun_prefix", command), node_id)
                        for node_id in waivable
                    } if not skip_reason else {})
                    if not skip_reason and any(
                            value is None for value in rerun_commands.values()):
                        skip_reason = "script_test_rerun_unavailable"
                    if skip_reason:
                        # The head suite produced a test verdict; unavailable
                        # flake checks must not suppress its new failures.
                        record["reruns_skipped"] = skip_reason
                    else:
                        record["rerun_budget_s"] = min(config.rerun_budget_s, timeout_s)
                        clock = load_gate.clock if load_gate else time.monotonic
                        rerun_deadline = clock() + record["rerun_budget_s"]
                        for node_id in waivable:
                            attempts = record["reruns"][node_id] = []
                            for _ in range(2):
                                if load_gate:
                                    load_gate.wait_for_rerun(rerun_deadline)
                                if pr_monitor is not None and (pr_reason := pr_monitor.check_now()):
                                    raise HostSuiteAbandoned(pr_reason)
                                remaining = rerun_deadline - clock()
                                if remaining <= 0:
                                    record.update(outcome=INCOMPLETE,
                                                  reason="script_test_timeout")
                                    return record
                                rerun = run_recording_nodes(
                                    runner, rerun_commands[node_id], checkout,
                                    min(timeout_s, remaining), head_env)
                                attempts.append(rerun.to_dict())
                                record["duration_s"] += rerun.duration_s
                                if rerun.timed_out:
                                    record.update(outcome=INCOMPLETE,
                                                  reason="script_test_timeout")
                                    return record
                                if rerun_passed(rerun, node_id):
                                    record["flaky"].append(node_id)
                                    break
                                if rerun.exit_code == 0 and not rerun.failing_ids:
                                    # Clean exit, but the node was skipped,
                                    # deselected or never collected.
                                    no_waiver[node_id] = (
                                        NODEID_NOT_JUNIT_SAFE if node_id in rerun.unsafe_nodeids
                                        else RERUN_PASS_UNPROVEN)
                                    break
                                if rerun.exit_code != 1 or node_id not in rerun.failing_ids:
                                    record.update(outcome=INCOMPLETE,
                                                  reason="script_test_rerun_unjudged")
                                    return record
                record["new_failures"] = [i for i in candidates if i not in record["flaky"]]
                if not record["no_waiver"]:
                    del record["no_waiver"]
    except HostSuiteDeferred as exc:
        record.update(outcome="DEFERRED", reason=exc.reason, owner=exc.receipt.get("holder"))
        return record

    except MergeConflict as exc:
        record.update(outcome=FAILED, reason="merge_conflict", detail=str(exc))
        return record
    if head.exit_code not in (0, 1):
        # Collection, configuration and interrupted runs can print ERROR ids,
        # but they did not produce a test verdict about the PR.
        record.update(outcome=FAILED, reason=f"exit_code_{head.exit_code}")
        record["output_tail"] = head.output_tail[-1500:]
    elif record["new_failures"]:
        record.update(outcome=FAILED, reason="new_failures")
    elif head.exit_code == 0 or (head.exit_code == 1 and head.failing_ids):
        record["outcome"] = PASSED
    else:
        record.update(outcome=FAILED, reason=f"exit_code_{head.exit_code}")
    return record


def _counts_text(counts: Mapping) -> str:
    return ", ".join(f"{n} {k}" for k, n in sorted(counts.items())) or "no counts parsed"


def record_to_result(task_id: str, record: Mapping, pr_number=None) -> TaskResult:
    """Include the scope decision for every verdict, including failures."""
    result = _record_to_result(task_id, record, pr_number)
    if record.get("selection_mode") == "testmon":
        result.summary += f"; testmon selected={record['selected_node_count']}"
    elif record.get('scope_fallback'):
        result.summary += (f"; scope={record['effective_test_scope']}"
                           f" reason={record['scope_fallback']}")
    return result


def _record_to_result(task_id: str, record: Mapping, pr_number=None) -> TaskResult:
    """Map the stage record onto the existing test task result contract."""
    outcome = record.get("outcome")
    info = {"script_test": dict(record)}
    if outcome == PASSED:
        pre = record.get("pre_existing") or []
        flaky = record.get("flaky") or []
        summary = (f"script test {PASSED}: {_counts_text(record.get('counts') or {})}"
                   + (f"; ci_state={record.get('ci_state')} (not gated: "
                      f"{record.get('ci_not_gated')})" if record.get("ci_not_gated") else "")
                   + (f"; pre_existing failures not blamed on PR: {len(pre)}" if pre else "")
                   + (f"; flaky: {', '.join(flaky[:20])}" if flaky else ""))
        if record.get("effective_test_scope") == "targeted" and record.get("selection_mode") != "testmon":
            files = record.get("selected_test_files", [])
            summary += f"; targeted selected={len(files)}"
            summary += (f" files={', '.join(files)}" if files else
                        "; collection only; no tests executed, no full-suite pass claimed")
        return TaskResult(task_id, "completed", summary, pr_number=pr_number, error_info=info)
    if outcome == SKIPPED_NO_TEST_COMMAND:
        return TaskResult(task_id, "needs_human",
                          f"{SKIPPED_NO_TEST_COMMAND}: no test command configured; "
                          "PR left for the coordinator gate (not auto-passed)",
                          pr_number=pr_number,
                          error_info={**info, "kind": "config_error"})
    if outcome == SETUP_ERROR:
        # The suite never ran: neither a pass nor a PR failure to fix.
        return TaskResult(task_id, "needs_human",
                          f"script test {SETUP_ERROR}: {record.get('detail', '')[:300]}; "
                          "PR left for the coordinator gate",
                          pr_number=pr_number,
                          error_info={**info, "kind": "config_error"})
    if outcome in (INCOMPLETE, "DEFERRED"):
        return TaskResult(task_id, "needs_human",
                          f"script test {outcome}: {record.get('reason')}; "
                          "PR left for the coordinator gate",
                          pr_number=pr_number,
                          error_info={**info, "kind": "deferred" if outcome == "DEFERRED" else "timeout",
                                      "reason": record.get("reason")})
    reason = record.get("reason") or "failed"
    new = record.get("new_failures") or []
    summary = f"script test {FAILED} ({reason}): {_counts_text(record.get('counts') or {})}"
    if new:
        summary += f"; new failures: {', '.join(new[:20])}"
    no_waiver = record.get("no_waiver") or {}
    if no_waiver:
        summary += (f"; not waived as flaky ({', '.join(sorted(set(no_waiver.values())))}): "
                    f"{len(no_waiver)}")
    flaky = record.get("flaky") or []
    if flaky:
        summary += f"; flaky: {', '.join(flaky[:20])}"
    return TaskResult(task_id, "failed", summary, findings=[f"new failure: {i}" for i in new],
                      pr_number=pr_number,
                      error_info={**info, "kind": "test_failure" if new else "agent_failed",
                                  "reason": f"script_test_{reason}", "final": True})


def head_has_workflows(repo: str, head_sha: str) -> bool:
    """Check the tested commit, not the checkout's current branch, for CI workflows."""
    result = subprocess.run(
        ["git", "-C", repo, "ls-tree", "-r", "--name-only", head_sha,
         "--", ".github/workflows"],
        capture_output=True, text=True, timeout=15)
    if result.returncode:
        raise RuntimeError(f"workflow lookup failed: {result.stderr.strip()[:200]}")
    return any(path.endswith((".yml", ".yaml")) for path in result.stdout.splitlines())


def _scope_requires_full(repo: str, project: str, has_snapshot: bool) -> bool:
    from agent_crew.testing_policy import load_scope
    try:
        scope = load_scope(repo, project)
    except (OSError, ValueError):
        return True
    return scope["full_suite"] or (scope["source_kind"] != "operator" and not has_snapshot)


def _pr_requires_full(repo: str, pr_number: int | None) -> bool:
    """Unknown PR metadata keeps the full command at execution and publication."""
    if type(pr_number) is not int or pr_number <= 0:
        return True
    try:
        args = ["gh", "pr", "view", str(pr_number), "--json", "headRefName,title,labels"]
        # Resolve against the tested checkout's remote, not an ingress repo hint.
        proc = subprocess.run(args, cwd=repo, capture_output=True, text=True, timeout=30, check=True)
        data = json.loads(proc.stdout)
        # The squash already contains the whole union. Only missing or
        # malformed metadata vetoes selection, never the PR's naming.
        return not (isinstance(data["headRefName"], str) and data["headRefName"].strip()
                    and isinstance(data["title"], str) and data["title"].strip()
                    and isinstance(data["labels"], list)
                    and all(isinstance(label["name"], str) and label["name"].strip()
                            for label in data["labels"]))
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return True


def _has_snapshot(cache_dir: str, base_sha: str) -> bool:
    return bool(cache_dir) and script_testmon.enabled() and any(
        (Path(cache_dir) / "testmon").glob(f"{base_sha}-*.json"))


def _requires_full(repo: str, project: str, has_snapshot: bool, pr_number: int | None) -> bool:
    return _scope_requires_full(repo, project, has_snapshot) or _pr_requires_full(repo, pr_number)


def integration_test_task(task, repo: str, project: str, has_snapshot: bool = False) -> bool:
    """Check scope and metadata before selecting from the squashed PR diff."""
    return _requires_full(repo, project, has_snapshot, (task.context or {}).get("pr_number"))


def execute_test_task(task, *, repo: str, state: Optional[Mapping], cache_dir: str,
                      runner: Optional[Callable] = None,
                      set_group: Optional[GroupWriter] = None,
                      suite_marker: Optional[str] = None,
                      receipt_lookup: Optional[ReceiptLookup] = None,
                      load_gate: Optional[HostLoadGate] = None, project: str = "") -> TaskResult:
    """Run one script test. Hand-offs and abandoned waits propagate to the server."""
    ctx = task.context if isinstance(task.context, dict) else {}
    pr_number = ctx.get("pr_number")
    pr_number = pr_number if isinstance(pr_number, int) and not isinstance(pr_number, bool) else None
    try:
        if not repo:
            raise RuntimeError("no project checkout to run tests from")
        base_branch = ctx.get("base_branch") or ""
        if not base_branch and pr_number:
            from agent_crew.github import get_repo
            gh_repo = ctx.get("repo") or get_repo(cwd=repo)
            if not gh_repo:
                raise RuntimeError("missing context.repo for PR base branch lookup")
            base_branch = pr_base_branch(pr_number, gh_repo)
        base_branch = base_branch or "main"
        base_sha, head_sha = resolve_refs(
            repo, base_branch=base_branch, pr_number=pr_number,
            head_sha=ctx.get("reviewed_sha") or ctx.get("expected_head_sha") or "",
            branch=task.branch or "")
        if ctx.get("test_scope") not in (None, ""):
            logger.warning("script test: ingress test_scope ignored (§7.2) task_id=%s requested=%r",
                           task.task_id, ctx.get("test_scope"))
        has_snapshot = _has_snapshot(cache_dir, base_sha)
        force_full = integration_test_task(task, repo, project, has_snapshot)
        if runner is None:
            extra = {**({"set_group": set_group} if set_group else {}),
                     **({"suite_marker": suite_marker} if suite_marker else {})}
            runner = partial(run_command, **extra) if extra else run_command
        record = run_script_test(repo, base_sha=base_sha, head_sha=head_sha, state=state,
                                 cache_dir=cache_dir, runner=runner, load_gate=load_gate,
                                 receipt_lookup=receipt_lookup,
                                 task_id=task.task_id, priority=getattr(task, "priority", 3),
                                 project=project, force_full=force_full)
        record["base_branch"] = base_branch
        if record.get("outcome") == PASSED and head_has_workflows(repo, head_sha):
            from agent_crew.github import get_repo, head_checks_state
            gh_repo = ctx.get("repo") or get_repo(cwd=repo)
            if not gh_repo:
                raise RuntimeError("missing context.repo for CI checks lookup")
            ci_state, ci_detail = head_checks_state(gh_repo, head_sha)
            record.update(ci_state=ci_state, ci_detail=ci_detail)
            # #1038: the local suite verdict stays authoritative unless a CI
            # job really ran and failed; CI is then recorded as evidence only.
            if ci_state == "green":
                pass
            elif not ci_gate_enabled():
                record["ci_not_gated"] = "gate off"
            elif ci_state in _CI_NOT_GATING_STATES:
                record["ci_not_gated"] = "infra"
            elif ci_state == "red":
                record.update(outcome=FAILED, reason="ci_red")
            else:
                record.update(outcome=INCOMPLETE, reason=f"ci_{ci_state}")
    except (BatchHandoff, HostSuiteAbandoned):
        raise
    except Exception as exc:  # noqa: BLE001 — the stage reports, never crashes
        logger.exception("script test setup failed for %s", task.task_id)
        record = {"executor": SCRIPT_TESTER, "provider_calls": 0,
                  "outcome": SETUP_ERROR, "detail": str(exc)}
    return record_to_result(task.task_id, record, pr_number=pr_number)


def not_run_trigger(status: str, info: dict | None) -> str | None:
    """#1358: final not_run outcome, including a deferred base comparison.

    A head run alone cannot identify new failures when the base never ran.
    Intermediate waits never produce a DEFERRED result.
    """
    if not isinstance(info, dict):
        return None
    script = info.get("script_test")
    if not isinstance(script, dict) or script.get("new_failures"):
        return None
    if (status == "needs_human" and info.get("kind") == "deferred"
            and script.get("outcome") == "DEFERRED"
            and info.get("reason") == script.get("reason") == HostSuiteDeferred.reason):
        return HostSuiteDeferred.reason
    if (status == "failed" and info.get("kind") != "test_failure" and script.get("head") is None
            and info.get("reason") == "script_test_merge_conflict"
            and script.get("outcome") == FAILED and script.get("reason") == "merge_conflict"):
        return "script_test_merge_conflict"
    return None


def is_script_test_result(result: TaskResult) -> bool:
    return isinstance(result.error_info, dict) and "script_test" in result.error_info


RECEIPT_ROLLBACK_ENV = "AGENT_CREW_SUITE_RECEIPT_ROLLBACK"


def _receipt_digest(value: Mapping) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def environment_fingerprint(env: Mapping, checkout: str) -> str:
    """Hash explicit names/values; normalize only the generated checkout path."""
    values = dict(env)
    values.pop(SCRIPT_SUITE_MARKER_ENV, None)
    if values.get("PYTHONPATH") == os.path.join(checkout, "src"):
        values["PYTHONPATH"] = "<CHECKOUT>/src"
    return _receipt_digest(values)


def run_script_test(*args, **kwargs) -> dict:
    record = _run_script_test(*args, **kwargs)
    # Seal once after classification, within the existing script_test record.
    receipt = {key: record.get(key) for key in (
        "head_sha", "base_sha", "tree_hash", "suite_command", "env_fingerprint", "outcome",
        "selection_mode", "datafile_digest", "selected_node_count")}
    counts = record.get("counts") or {}
    receipt["counts"] = {"passed": counts.get("passed", 0),
                         "failed": counts.get("failed", 0),
                         "new_failures": len(record.get("new_failures") or [])}
    receipt["version"] = 1
    record["receipt"] = {**receipt, "digest": _receipt_digest(receipt)}
    return record


def validate_receipt(record, expected: Mapping, *, task=None) -> str:
    """Empty reason means PASS; missing or mismatched evidence fails closed."""
    receipt = record.get("receipt") if isinstance(record, Mapping) else None
    if not isinstance(receipt, dict):
        return "receipt_missing"
    payload = {k: v for k, v in receipt.items() if k != "digest"}
    if receipt.get("version") != 1 or receipt.get("digest") != _receipt_digest(payload):
        return "receipt_corrupt"
    # Publication may supply a second exact launch for the configured full suite.
    # Dispatch passes only its own launch. Neither alternative changes the squash.
    full = expected.get("full_launch")
    if (isinstance(full, Mapping) and receipt.get("selection_mode", "full") == "full"
            and receipt.get("suite_command") == full.get("suite_command")):
        expected = {**expected, "suite_command": full.get("suite_command"),
                    "env_fingerprint": full.get("env_fingerprint")}
    for key, reason in (("head_sha", "head_changed"), ("base_sha", "base_changed"),
                        ("tree_hash", "tree_hash_mismatch"),
                        ("suite_command", "command_mismatch"),
                        ("env_fingerprint", "env_fingerprint_mismatch")):
        if not expected.get(key) or receipt.get(key) != expected[key]:
            return reason
    mode = receipt.get("selection_mode", "full")  # pre-selection v1 receipts were full
    if (mode != expected.get("selection_mode", "full")
            and not (mode == "full" and expected.get("allow_full_fallback"))):
        return "selection_mode_mismatch"
    if "selection_mode" in receipt and (
            type(receipt.get("selected_node_count")) is not int or receipt["selected_node_count"] < 0):
        return "receipt_corrupt"
    if mode == "testmon":
        if (not receipt.get("datafile_digest")
                or receipt["datafile_digest"] != expected.get("datafile_digest")):
            return "datafile_digest_mismatch"
        if not receipt["selected_node_count"]:
            return "receipt_corrupt"
    elif mode != "full" or receipt.get("datafile_digest") is not None:
        return "receipt_corrupt"
    counts = receipt.get("counts")
    if (not isinstance(counts, dict) or any(type(counts.get(k)) is not int or counts[k] < 0
            for k in ("passed", "failed", "new_failures"))):
        return "receipt_corrupt"
    if counts["new_failures"]:
        return "new_failures"
    if receipt.get("outcome") != PASSED or record.get("outcome") != PASSED:
        return "suite_not_passed"
    return ""


def _reuse_suite_receipt(record: dict, lookup: ReceiptLookup) -> bool:
    """Reuse only an original crew run. Leave CI and publication to this task."""
    if os.getenv("AGENT_CREW_SUITE_RECEIPT_REUSE") == "0":
        return False
    try:
        for task_id, prior in lookup(record["project"], record["head_sha"]):
            if (task_id == record["task_id"] or prior.get("task_id") != task_id
                    or prior.get("project") != record["project"]
                    or prior.get("executor") != SCRIPT_TESTER
                    or prior.get("new_failures") or validate_receipt(prior, record)):
                continue
            # Exit 1 can pass after classifying pre-existing or flaky failures.
            # Reuse rows have no head run, so provenance never forms a chain.
            head = prior.get("head")
            if (not isinstance(head, dict) or head.get("timed_out")
                    or type(head.get("exit_code")) is not int or head["exit_code"] not in (0, 1)):
                continue
            receipt = prior["receipt"]
            counts = prior.get("counts")
            if (not isinstance(counts, dict) or counts != head.get("counts")
                    or any(type(n) is not int or n < 0 for n in counts.values())
                    or any(counts.get(k, 0) != receipt["counts"][k] for k in ("passed", "failed"))):
                continue
            record.update(outcome=PASSED, duration_s=0.0, counts=counts,
                          selected_node_count=receipt.get("selected_node_count", sum(counts.values())),
                          pre_existing=prior.get("pre_existing", []), flaky=prior.get("flaky", []),
                          reused_receipt={"task_id": task_id, "digest": receipt["digest"]})
            return True
    except sqlite3.Error:
        logger.warning("Script receipt lookup failed, running suite", exc_info=True)
    return False


class ReceiptHeadChanged(ValueError):
    """The fetched PR head no longer matches the independent approval."""


def expected_merge_receipt(*, repo: str, repo_slug: str, pr_number: int, head_sha: str,
                           project: str, db_path: str, state_path: str | None) -> dict:
    """Rebuild the strict merge gate's suite plan from current PR and project inputs."""
    state = {}
    if state_path:
        with open(state_path) as stream:
            state = json.load(stream)
    base_branch = pr_base_branch(pr_number, repo_slug)
    if not base_branch:
        raise ValueError("base branch unavailable")
    base_sha, current_head = resolve_refs(repo, base_branch=base_branch, pr_number=pr_number)
    if current_head != head_sha:
        raise ReceiptHeadChanged("head_changed")
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(db_path)), "script_test_cache")
    return expected_receipt(repo, base_sha, head_sha, state, cache_dir, pr_number, project)


def expected_receipt(repo: str, base_sha: str, head_sha: str, state: Mapping,
                     cache_dir: str = "", pr_number: int | None = None, project: str = "") -> dict:
    """Reconstruct current inputs without running a suite."""
    force_full = _requires_full(repo, project, _has_snapshot(cache_dir, base_sha), pr_number)
    with Checkout(repo, base_sha, head_sha) as checkout:
        config = resolve_test_config(state, checkout)
        if not config.command:
            raise ValueError("no test command configured")
        tree_hash = _git(checkout, "write-tree").stdout.strip()
        suite = _plan_suite(checkout, base_sha, config, state, cache_dir,
                            project=project, force_full=force_full)
        expected = {"head_sha": head_sha, "base_sha": base_sha, "tree_hash": tree_hash,
                    **suite.receipt_inputs(checkout), "allow_full_fallback": bool(suite.digest)}
        if suite.selection["command"] and suite.selection["command"] != config.command:
            launched, env, _ = cap_xdist_workers(
                config.command, suite.head_env, suite.cap, cwd=checkout)
            expected["full_launch"] = {"suite_command": launched,
                                       "env_fingerprint": environment_fingerprint(env, checkout)}
        return expected
