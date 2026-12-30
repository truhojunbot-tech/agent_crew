"""#1453 B: only a complete, immutable base can narrow a crew pytest launch."""
import hashlib
import json
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_crew import script_tester as st
from tests.unit.test_issue_772_script_test_stage import _task, project  # noqa: F401


@pytest.fixture
def example(project, tmp_path, monkeypatch, request):  # noqa: F811
    pytest.importorskip("testmon")
    monkeypatch.delenv("AGENT_CREW_SUITE_CHANGE_SELECT", raising=False)
    monkeypatch.delenv("AGENT_CREW_SUITE_RECEIPT_REUSE", raising=False)
    monkeypatch.delenv("AGENT_CREW_TEST_SCOPE", raising=False)
    monkeypatch.setenv("AGENT_CREW_BASE", str(tmp_path / "state"))
    repo, head = project({
        "src/thing.py": "def value(): return 1\n",
        "data/schema.json": "{}",
        "tests/test_thing.py": "import thing\ndef test_value(): assert thing.value() > 0\n",
        "tests/test_other.py": ("from pathlib import Path\n"
                                "def test_other(): assert Path('data/schema.json').read_text() == '{}'\n"),
    }, getattr(request, "param", {"src/thing.py": "def value(): return 2\n"}))
    base, head = st.resolve_refs(repo, base_branch="main", pr_number=7, head_sha=head)
    cache = tmp_path / "state" / "script_test_cache"
    state = {"test_command": st.DEFAULT_TEST_COMMAND + " tests"}
    return {"repo": repo, "base_sha": base, "head_sha": head, "state": state, "cache_dir": str(cache)}


def mock_pr(monkeypatch, requirement="ordinary"):
    run = subprocess.run

    def pr_metadata(cmd, *args, **kwargs):
        if cmd[:3] == ["gh", "pr", "view"]:
            assert cmd[3] == "7"
            if requirement == "unknown":
                raise OSError("offline")
            title = "Union of changes" if requirement == "union" else "Fix"
            return subprocess.CompletedProcess(cmd, 0, json.dumps(
                {"headRefName": "feature", "title": title, "labels": []}))
        return run(cmd, *args, **kwargs)

    monkeypatch.setattr(st.subprocess, "run", pr_metadata)


def seed(example):
    state = example["state"]
    return st.base_outcome(example["repo"], example["base_sha"], state["test_command"],
                           1800.0, example["cache_dir"], state, worker_cap=st.max_workers())


@pytest.mark.parametrize("example", [{"src/thing.py": "def value(): return 2\n",
                                      "data/schema.json": "broken"}], indirect=True)
@pytest.mark.parametrize("operator", [False, True])
def test_mixed_change_runs_untraced_data_consumer(example, operator):
    seed(example)
    if operator:
        scope = Path(example["cache_dir"]).parent / "demo" / "test_scope.json"
        scope.parent.mkdir()
        scope.write_text('{"full_suite": false}')
    record = st.run_script_test(**example, project="demo")
    assert record["outcome"] == st.FAILED
    assert record["effective_test_scope"] == ("targeted" if operator else "full_suite")
    if operator:
        assert record["selected_test_files"] == ["tests/test_other.py", "tests/test_thing.py"]
    assert record["receipt"]["selection_mode"] == "full"
    assert record["new_failures"] == ["tests/test_other.py::test_other"]


def test_missing_base_result_preserves_snapshot_and_receipt(example, monkeypatch):
    mock_pr(monkeypatch)
    seed(example)
    first = st.run_script_test(**example)
    assert first["receipt"]["selection_mode"] == "testmon"
    cache = Path(example["cache_dir"])
    [result] = cache.glob("*.json")
    [data] = (cache / "testmon").glob("*.testmondata")
    metadata = data.with_suffix(".json")
    before = (data.stat().st_ino, metadata.stat().st_ino)
    result.unlink()
    run, cached = seed(example)
    assert not cached and run.clean
    assert not st.validate_receipt(first, st.expected_receipt(**example, pr_number=7))
    assert (data.stat().st_ino, metadata.stat().st_ino) == before
    assert not run.testmon_mode


def test_second_publisher_cannot_replace_verified_snapshot(tmp_path):
    snapshot = st.script_testmon.Snapshot.for_suite(str(tmp_path), "base", "pytest", "env")
    for index in (1, 2):
        path = tmp_path / f"run{index}.testmondata"
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE test_execution (test_name TEXT, run INTEGER)")
            db.execute("INSERT INTO test_execution VALUES ('node', ?)", (index,))
            db.commit()
        snapshot.publish(path, 0, 1, {"node": "passed"})
        if index == 1:
            first = snapshot.verified_digest()
            assert first
    assert snapshot.verified_digest() == first


def test_receipt_selection_fields_and_legacy_v1():
    full = dict(head_sha="head", base_sha="base", tree_hash="tree", suite_command="pytest",
                env_fingerprint="env", selection_mode="full", datafile_digest=None)
    selected = {**full, "selection_mode": "testmon", "datafile_digest": "a" * 64}

    def validate(expected, *, legacy=False, **changes):
        payload = dict(expected, version=1, outcome=st.PASSED, selected_node_count=1,
                       counts={"passed": 1, "failed": 0, "new_failures": 0})
        payload.update(changes)
        if legacy:
            for field in ("selection_mode", "selected_node_count", "datafile_digest"):
                del payload[field]
        record = {"outcome": st.PASSED, "receipt": {**payload, "digest": st._receipt_digest(payload)}}
        return st.validate_receipt(record, expected)

    assert not validate(selected)
    assert validate(selected, selected_node_count=0) == "receipt_corrupt"
    assert validate(selected, selected_node_count=True) == "receipt_corrupt"
    assert validate(full, datafile_digest="a" * 64) == "receipt_corrupt"
    assert not validate(full, legacy=True)
    assert validate(selected, legacy=True) == "selection_mode_mismatch"


@pytest.mark.parametrize("example", [{"src/thing.py": "def value(): return 1\n# comment\n"}],
                         indirect=True)
def test_empty_selection_retries_plain_suite(example, monkeypatch):
    seed(example)
    calls = []
    original = st.run_recording_nodes

    def observe(*args, **kwargs):
        run = original(*args, **kwargs)
        calls.append((run.testmon_mode, run.exit_code, run.collected))
        return run

    monkeypatch.setattr(st, "run_recording_nodes", observe)
    record = st.run_script_test(**example)
    assert calls[0] == ("select", 0, 0)
    assert len(calls) == 2 and calls[1][2] == 2
    assert record["receipt"]["selection_mode"] == "full"
    assert record["receipt"]["datafile_digest"] is None
    assert record["outcome"] == st.PASSED


@pytest.mark.parametrize("requirement", ["operator", "invalid", "union", "unknown", "context", "ordinary"])
def test_publication_checks_current_scope_and_pr(example, monkeypatch, requirement):
    from scripts import premerge_gate

    seed(example)
    first = st.run_script_test(**example)
    assert first["receipt"]["selection_mode"] == "testmon"
    state_dir = Path(example["cache_dir"]).parent
    (state_dir / "state.json").write_text(json.dumps(example["state"]))
    if requirement in ("operator", "invalid"):
        scope = state_dir / "agent_crew" / "test_scope.json"
        scope.parent.mkdir()
        scope.write_text('{"full_suite":true}' if requirement == "operator" else "{")
    task = SimpleNamespace(task_type="test", status="completed", pr_number=7,
                           context={"pr_number": 7, "integration_pr": requirement == "context"},
                           error_info={"script_test": first})
    queue = SimpleNamespace(list_test_tasks_for_pr=lambda number: [task])
    monkeypatch.setattr("agent_crew.queue.TaskQueue", lambda *a, **kw: queue)
    monkeypatch.setenv("AGENT_CREW_PREMERGE_DB", str(state_dir / "tasks.db"))
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    monkeypatch.setattr(premerge_gate, "ROOT", Path(example["repo"]))
    mock_pr(monkeypatch, requirement)
    message, code = premerge_gate.test_pr(7, example["head_sha"], example["base_sha"], None)
    if requirement in ("ordinary", "context", "union"):
        assert code == 0, message
    else:
        assert code == 75 and "selection_mode_mismatch" in message


def test_real_selection_and_receipt_reuse(example, monkeypatch):
    cold = st.run_script_test(**example)
    assert cold["receipt"]["selection_mode"] == "full"
    assert cold["receipt"]["selected_node_count"] == 2
    base, cached = seed(example)
    assert not cached and base.counts == {"passed": 2}
    cache = Path(example["cache_dir"])
    [data] = (cache / "testmon").glob("*.testmondata")
    assert example["base_sha"] in data.name
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    first = st.run_script_test(**example, task_id="first")
    assert first["outcome"] == st.PASSED
    assert first["head"]["node_outcomes"] == {"tests/test_thing.py::test_value": "passed"}
    assert first["receipt"]["selection_mode"] == "testmon"
    assert first["receipt"]["datafile_digest"] == digest
    assert first["receipt"]["selected_node_count"] == 1
    assert hashlib.sha256(data.read_bytes()).hexdigest() == digest
    assert seed(example)[1]  # selecting on head did not replace the full base result
    assert "testmon" in st.record_to_result("first", first).summary
    assert st.validate_receipt(first, cold) == "selection_mode_mismatch"
    assert st.validate_receipt(cold, first) == "selection_mode_mismatch"
    assert st.validate_receipt(first, {**first, "datafile_digest": "other"})
    assert st.validate_receipt(first, st.expected_receipt(**example)) == "selection_mode_mismatch"
    mock_pr(monkeypatch)
    expected = st.expected_receipt(**example, pr_number=7)
    assert not st.validate_receipt(first, expected)
    assert not st.validate_receipt(cold, expected)  # cold/full fallback still publishable

    def lookup(*args):
        return [("first", first)]

    reused = st.run_script_test(**example, task_id="second", receipt_lookup=lookup,
                                runner=lambda *a, **kw: pytest.fail("duplicate launch"))
    assert reused["receipt"] == first["receipt"]
    with monkeypatch.context() as missing:
        missing.setattr(st, "_target_has_testmon", lambda *a: False)
        plain = st.run_script_test(**example, task_id="missing", receipt_lookup=lookup)
        assert plain["receipt"] == cold["receipt"] and "head" in plain
    monkeypatch.setenv("AGENT_CREW_SUITE_CHANGE_SELECT", "0")
    full = st.run_script_test(**example, task_id="third", receipt_lookup=lookup)
    assert full["receipt"] == cold["receipt"] and "head" in full
    assert st.validate_receipt(first, st.expected_receipt(**example, pr_number=7))


def test_bad_data_and_shared_changes_never_select(example, monkeypatch):
    seed(example)
    cache = Path(example["cache_dir"]) / "testmon"
    [path] = cache.glob("*.json")
    original = json.loads(path.read_text())

    def full(command, cwd, timeout_s, *, env):
        assert "TESTMON_DATAFILE" not in env and "--testmon" not in env["PYTEST_ADDOPTS"]
        return st.RunOutcome(0, counts={"passed": 2})

    def check():
        record = st.run_script_test(**example, runner=full)
        assert record["receipt"]["selection_mode"] == "full"
        assert record["outcome"] == st.PASSED

    for patch in ({"base_sha": "stale"}, {"complete": False}, {"exit_code": 2}, {"exit_code": True},
                  {"collected": 1}, {"full_count": 3}, {"datafile_digest": "bad"}):
        path.write_text(json.dumps({**original, **patch}))
        check()
    path.write_text("{")
    check()
    path.write_text(json.dumps(original))
    for change in ("tests/conftest.py", "pyproject.toml", "requirements/dev.txt", "pytest.ini"):
        monkeypatch.setattr(st, "pr_test_paths", lambda *a, change=change: (set(), {change}))
        check()
    def timeout(*args):
        raise subprocess.TimeoutExpired("git", 300)

    monkeypatch.setattr(st, "pr_test_paths", timeout)
    check()
    monkeypatch.setattr(st, "pr_test_paths", lambda *a: (set(), None))
    check()
    monkeypatch.setattr(st, "pr_test_paths", lambda *a: (set(), {"src/thing.py"}))
    [data] = cache.glob("*.testmondata")
    data.write_bytes(data.read_bytes()[:1024])
    check()


def test_testmon_error_retries_plain_pytest(example):
    seed(example)
    calls = []

    def runner(command, cwd, timeout_s, *, env):
        calls.append("TESTMON_DATAFILE" in env)
        if calls[-1]:
            return st.RunOutcome(4, output_tail="unrecognized arguments: --testmon")
        return st.run_command(command, cwd, timeout_s, env=env)

    record = st.run_script_test(**example, runner=runner)
    assert calls == [True, False]
    assert record["outcome"] == st.PASSED and record["counts"]["passed"] == 2
    assert record["receipt"]["selection_mode"] == "full"
    assert record["receipt"]["datafile_digest"] is None


def test_execute_default_scope_selects_for_integration_and_ordinary_pr(example, monkeypatch):
    seed(example)
    monkeypatch.setattr(st, "head_has_workflows", lambda *a: False)
    mock_pr(monkeypatch)
    for integration in (False, True):
        result = st.execute_test_task(_task(example["head_sha"], integration_pr=integration),
                                      repo=example["repo"], state=example["state"],
                                      cache_dir=example["cache_dir"])
        assert result.error_info["script_test"]["receipt"]["selection_mode"] == "testmon"


def test_crew_command_with_xdist_and_no_cacheprovider(example):
    pytest.importorskip("xdist")
    example["state"]["test_command"] = "python3 -m pytest -q -p no:cacheprovider -n 2 tests"
    base, _ = seed(example)
    assert base.counts["passed"] == 2
    record = st.run_script_test(**example)
    assert record["head"]["node_outcomes"] == {"tests/test_thing.py::test_value": "passed"}
    assert record["receipt"]["selection_mode"] == "testmon"


@pytest.mark.parametrize("partial", ["failfast", "deselected", "complete"])
def test_only_complete_exit_one_base_supplies_snapshot(project, tmp_path, partial):  # noqa: F811
    pytest.importorskip("testmon")
    repo, head = project({
        "conftest.py": (
            "def pytest_collection_modifyitems(config, items):\n"
            "    items.sort(key=lambda item: item.nodeid)\n"
            + ("    if config.getoption('--testmon', False): items.pop()\n"
               if partial == "deselected" else "")),
        "src/thing.py": "def value(): return True\n",
        "tests/test_a.py": "def test_old_failure(): assert False\n",
        "tests/test_b.py": "import thing\ndef test_regression(): assert thing.value()\n",
        "tests/test_c.py": "def test_unrelated(): pass\n",
    }, {"src/thing.py": "def value(): return False\n"})
    base, head = st.resolve_refs(repo, base_branch="main", pr_number=7, head_sha=head)
    state = {"test_command": st.DEFAULT_TEST_COMMAND + (" -x" if partial == "failfast" else "")}
    cache = tmp_path / "cache"
    example = {"repo": repo, "base_sha": base, "head_sha": head, "state": state, "cache_dir": str(cache)}
    run, _ = seed(example)
    assert run.exit_code == 1
    assert len(run.node_outcomes) == {"failfast": 1, "deselected": 2, "complete": 3}[partial]
    record = st.run_script_test(**example)
    if partial == "complete":
        assert record["receipt"]["selection_mode"] == "testmon"
        assert record["receipt"]["selected_node_count"] == 2
        assert record["outcome"] == st.FAILED
        assert record["pre_existing"] == ["tests/test_a.py::test_old_failure"]
        assert record["new_failures"] == ["tests/test_b.py::test_regression"]
    else:
        assert not list((cache / "testmon").glob("*.json"))
        assert record["receipt"]["selection_mode"] == "full"


def test_plugin_unavailable_on_base_uses_full_suite(tmp_path, monkeypatch):
    from contextlib import nullcontext

    monkeypatch.setattr(st, "Checkout", lambda *a: nullcontext(str(tmp_path)))
    monkeypatch.setattr(st, "_target_has_testmon", lambda *a: True)
    calls = []

    def runner(command, cwd, timeout_s, *, env):
        calls.append("TESTMON_DATAFILE" in env)
        if calls[-1]:
            return st.RunOutcome(4, output_tail="unrecognized arguments: --testmon")
        return st.RunOutcome(0, counts={"passed": 1}, node_outcomes={"test_a.py::test_a": "passed"})

    run, _ = st.base_outcome("repo", "base", "pytest", 60, str(tmp_path / "cache"), {}, runner)
    assert run.clean and calls == [True, False]
    assert not list((tmp_path / "cache/testmon").glob("*.json"))


@pytest.mark.parametrize("example", [{"src/unmapped.py": "VALUE = 1"}], indirect=True)
def test_operator_fallback_cannot_be_overridden_by_coverage(example):
    seed(example)
    scope = Path(example["cache_dir"]).parent / "demo" / "test_scope.json"
    scope.parent.mkdir()
    scope.write_text('{"full_suite": false}')
    record = st.run_script_test(**example, project="demo")
    assert record["scope_fallback"] == "unmapped_change:src/unmapped.py"
    assert record["receipt"]["selection_mode"] == "full"
    assert record["counts"] == {"passed": 2}
