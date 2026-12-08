"""#1168: crew batch children run at low CPU/IO priority.

Provider dispatches and script-test runs get a ``nice``/``ionice`` argv prefix;
crew servers do not. The prefix is opt-in (``AGENT_CREW_BATCH_NICE=1``); unset or
``0`` leaves argv unchanged.
"""

import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from agent_crew import proc_priority
from agent_crew.proc_priority import batch_argv
from agent_crew.script_tester import run_command

pytestmark = [pytest.mark.batch_nice, pytest.mark.usefixtures("legacy_gemini_tester_policy")]

SRC = Path(__file__).resolve().parents[2] / "src" / "agent_crew"
NICE = shutil.which("nice") or "nice"
IONICE = shutil.which("ionice") or "ionice"
needs_binaries = pytest.mark.skipif(not (shutil.which("nice") and shutil.which("ionice")), reason="nice/ionice not installed")


@needs_binaries
def test_prefix_wraps_the_command_itself():
    assert batch_argv(["claude", "-p"]) == [
        NICE, "-n", "10", IONICE, "-c2", "-n7", "-t", "claude", "-p"]


@pytest.mark.parametrize("value", [None, "0", "", "yes"])
def test_off_unless_explicitly_opted_in(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("AGENT_CREW_BATCH_NICE", raising=False)
    else:
        monkeypatch.setenv("AGENT_CREW_BATCH_NICE", value)
    assert batch_argv(["/bin/sh", "-c", "pytest"]) == ["/bin/sh", "-c", "pytest"]


@pytest.mark.parametrize("missing", [{"nice", "ionice"}, {"ionice"}])
def test_missing_binary_runs_unprefixed_and_logs_once(monkeypatch, caplog, missing):
    monkeypatch.setattr(proc_priority, "_missing_logged", set())
    monkeypatch.setattr(proc_priority.shutil, "which",
                        lambda name: None if name in missing else f"/usr/bin/{name}")
    with caplog.at_level("WARNING", logger="agent_crew.proc_priority"):
        first = batch_argv(["pytest"])
        second = batch_argv(["pytest"])
    assert first == second
    assert first[-1] == "pytest"
    assert not any(part in first for part in (f"/usr/bin/{m}" for m in missing))
    assert len(caplog.records) == len(missing)


@needs_binaries
def test_script_test_child_runs_at_batch_priority(tmp_path):
    outcome = run_command("nice; ionice", str(tmp_path), 30, env=dict(os.environ))
    niceness, ioclass = outcome.output_tail.split("\n")[:2]
    assert int(niceness) == min(19, os.nice(0) + 10)
    assert ioclass.strip() == "best-effort: prio 7"


@needs_binaries
def test_already_niced_parent_caps_at_19_without_error():
    out = subprocess.run([NICE, "-n", "15", *batch_argv([NICE])],
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "19"


@needs_binaries
def test_prefix_execs_so_the_spawned_pid_is_the_real_child():
    """pid/pgid timeout kills (#1137) see the real child, not a wrapper."""
    proc = subprocess.Popen(batch_argv(["/bin/sh", "-c", "echo $$; sleep 30"]),
                            stdout=subprocess.PIPE, text=True, start_new_session=True)
    try:
        assert proc.stdout is not None
        assert int(proc.stdout.readline()) == proc.pid
        assert os.getpgid(proc.pid) == proc.pid
    finally:
        os.killpg(proc.pid, 9)
        proc.wait()


@needs_binaries
def test_script_test_timeout_still_kills_the_child(tmp_path):
    outcome = run_command("sleep 30", str(tmp_path), 0.5, env=dict(os.environ))
    assert outcome.timed_out and outcome.duration_s < 10


@needs_binaries
def test_provider_dispatch_spawns_the_provider_under_the_prefix(tmp_path, monkeypatch,
                                                                 unused_tcp_port):
    from tests.unit.test_issue_260_claude_session_cap import _dispatch_cmd

    cmd = _dispatch_cmd(tmp_path, monkeypatch, "claude", unused_tcp_port=unused_tcp_port)
    assert cmd[:7] == [NICE, "-n", "10", IONICE, "-c2", "-n7", "-t"]
    assert cmd[7] == "claude"


def test_provider_dispatch_unprefixed_by_default(tmp_path, monkeypatch, unused_tcp_port):
    from tests.unit.test_issue_260_claude_session_cap import _dispatch_cmd

    monkeypatch.delenv("AGENT_CREW_BATCH_NICE", raising=False)
    cmd = _dispatch_cmd(tmp_path, monkeypatch, "claude", unused_tcp_port=unused_tcp_port)
    assert cmd[0] == "claude"


# Every long-lived spawn in src, classified. A new site fails here until it is
# placed: batch children must go through batch_argv, servers stay unchanged.
BATCH_SITES = {
    ("server.py", "asyncio.create_subprocess_exec("),   # provider implement/review/test
    ("script_tester.py", "subprocess.Popen("),          # script tester + union pytest
}
EXEMPT_SITES = {
    ("cli.py", "subprocess.Popen("),                    # crew server (uvicorn) launches
    ("cea/broker_lifecycle.py", "subprocess.Popen("),   # CEA broker server
}


def _spawn_sites():
    pattern = re.compile(r"(?:asyncio\.create_subprocess_(?:exec|shell)|subprocess\.Popen)\(")
    for path in SRC.rglob("*.py"):
        text = path.read_text()
        for match in pattern.finditer(text):
            yield str(path.relative_to(SRC)), match.group(0), text[match.end():match.end() + 200]


def test_every_spawn_site_is_classified():
    found = {(f, call) for f, call, _ in _spawn_sites()}
    assert found == BATCH_SITES | EXEMPT_SITES


def test_batch_sites_use_the_prefix():
    for f, call, args in _spawn_sites():
        if (f, call) in BATCH_SITES:
            assert "batch_argv(" in args.split(",")[0], f"{f}: {call} not wrapped"


# The offline replay script (#1168 review): an error is a miss, and lock wait is
# timed inside put's own transaction.

def _replay(monkeypatch):
    import importlib.util

    from agent_crew import memory_runtime

    path = SRC.parents[1] / "scripts" / "replay_1168_batch_nice.py"
    spec = importlib.util.spec_from_file_location("replay_1168", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(memory_runtime, "sqlite3", module.TRACED)
    return module


def test_replay_put_failure_is_a_miss_not_a_fast_success(tmp_path, monkeypatch):
    import sqlite3

    from agent_crew.memory_runtime import MemoryRecord, SQLiteMemoryStorage

    replay = _replay(monkeypatch)
    db = str(tmp_path / "m.db")
    storage = SQLiteMemoryStorage(db, busy_timeout_seconds=0.2)
    holder = sqlite3.connect(db, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    monkeypatch.setattr(replay.sqlite3, "connect", _short_timeout(sqlite3.connect))
    try:
        sample = replay.traced_put(storage, MemoryRecord("episodic", "k", {}, replay.SCOPE), db)
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert sample["outcome"].startswith("OperationalError")
    assert sample["begin_wait_s"] >= 0.2
    summary = replay.summary({"put": [sample], "retrieve_ranked": [sample],
                              "prejudgment_read": [sample]})
    assert summary["put"]["ok"] == 0 and summary["put"]["deadline_share"] == 1.0
    assert summary["put"]["wall_ok_only"] is None


def _short_timeout(connect):
    def wrapped(*args, **kwargs):
        kwargs["timeout"] = 0.2
        return connect(*args, **kwargs)
    return wrapped


def test_replay_put_success_reads_back_and_splits_its_own_waits(tmp_path, monkeypatch):
    from agent_crew.memory_runtime import MemoryRecord, SQLiteMemoryStorage

    replay = _replay(monkeypatch)
    db = str(tmp_path / "m.db")
    storage = SQLiteMemoryStorage(db)
    sample = replay.traced_put(storage, MemoryRecord("episodic", "k", {"text": "x"},
                                                     replay.SCOPE), db)
    assert sample["outcome"] == "ok"
    assert 0 <= sample["begin_wait_s"] <= sample["wall_s"]
    assert 0 <= sample["commit_wait_s"] <= sample["wall_s"]


# Round 2 (review of PR #1169): the replay forces each arm's treatment instead of
# inheriting the parent's opt-in, and refuses to compare when it is absent.

@needs_binaries
@pytest.mark.parametrize("value", [None, "0"])
def test_replay_arms_force_treatment_whatever_the_parent_env(monkeypatch, value):
    replay = _replay(monkeypatch)
    if value is None:
        monkeypatch.delenv("AGENT_CREW_BATCH_NICE", raising=False)
    else:
        monkeypatch.setenv("AGENT_CREW_BATCH_NICE", value)
    assert replay.arm_prefix("policy") == [NICE, "-n", "10", IONICE, "-c2", "-n7", "-t"]
    assert replay.arm_prefix("base") == []
    assert batch_argv(["x"]) == ["x"]  # production wrapper: still off


def test_explicit_enabled_overrides_env_both_ways(monkeypatch):
    monkeypatch.setenv("AGENT_CREW_BATCH_NICE", "1")
    assert batch_argv(["x"], enabled=False) == ["x"]
    monkeypatch.setenv("AGENT_CREW_BATCH_NICE", "0")
    assert batch_argv(["x"], enabled=True)[-1] == "x"


def test_replay_refuses_without_binaries(tmp_path):
    import sys

    script = SRC.parents[1] / "scripts" / "replay_1168_batch_nice.py"
    env = {k: v for k, v in os.environ.items() if k != "AGENT_CREW_BATCH_NICE"}
    env["PATH"] = str(tmp_path)  # stub PATH: neither nice nor ionice resolves
    out = subprocess.run([sys.executable, str(script), "--runs", "1"], env=env,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 2, out.stderr
    assert "TREATMENT_ABSENT" in out.stdout and "TREATMENT_ABSENT" in out.stderr
    assert "athena878" not in out.stdout and '"policy": {' not in out.stdout


def test_replay_rejects_children_off_their_arm_priority(monkeypatch):
    replay = _replay(monkeypatch)
    prefix = ["/usr/bin/nice", "-n", "10", "/usr/bin/ionice", "-c2", "-n7", "-t"]
    good = {"pid": 1, "nice": 10, "ioprio": {"class": "best-effort", "level": 7}}
    assert replay.treatment_problems("policy", prefix, [good], 0) == []
    assert replay.treatment_problems("policy", prefix, [dict(good, nice=0)], 0)
    assert replay.treatment_problems("policy", prefix,
                                     [dict(good, ioprio={"class": "none", "level": 0})], 0)
    assert replay.treatment_problems("policy", prefix, [], 0)  # nothing sampled
    assert replay.treatment_problems("policy", [], [good], 0)  # empty prefix
    assert replay.treatment_problems("base", [], [dict(good, nice=0)], 0) == []
    assert replay.treatment_problems("base", prefix, [dict(good, nice=0)], 0)


@needs_binaries
def test_replay_samples_a_policy_child_at_nice_10_best_effort_7(monkeypatch):
    import sys

    replay = _replay(monkeypatch)
    monkeypatch.delenv("AGENT_CREW_BATCH_NICE", raising=False)
    proc = subprocess.Popen([*replay.arm_prefix("policy"), sys.executable, "-c",
                             "import time; time.sleep(30)"])
    try:
        deadline = time.time() + 10
        while time.time() < deadline:  # wait for nice -> ionice -> python exec chain
            if Path(f"/proc/{proc.pid}/cmdline").read_bytes().startswith(sys.executable.encode()):
                break
            time.sleep(0.05)
        sample = replay.priority(proc.pid)
    finally:
        proc.kill()
        proc.wait()
    assert replay.treatment_problems("policy", replay.arm_prefix("policy"), [sample],
                                     os.nice(0)) == []
