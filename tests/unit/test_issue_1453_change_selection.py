"""#1453 B: only a complete, immutable base can narrow a crew pytest launch."""
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from agent_crew import script_tester as st
from tests.unit.test_issue_772_script_test_stage import _task, project  # noqa: F401


@pytest.fixture
def example(project, tmp_path, monkeypatch):  # noqa: F811
    pytest.importorskip("testmon")
    monkeypatch.delenv("AGENT_CREW_SUITE_CHANGE_SELECT", raising=False)
    monkeypatch.delenv("AGENT_CREW_SUITE_RECEIPT_REUSE", raising=False)
    repo, head = project({
        "src/thing.py": "def value(): return 1\n",
        "tests/test_thing.py": "import thing\ndef test_value(): assert thing.value() > 0\n",
        "tests/test_other.py": "def test_other(): pass\n",
    }, {"src/thing.py": "def value(): return 2\n"})
    base, head = st.resolve_refs(repo, base_branch="main", pr_number=7, head_sha=head)
    cache = tmp_path / "state" / "script_test_cache"
    state = {"test_command": st.DEFAULT_TEST_COMMAND + " tests"}
    return {"repo": repo, "base_sha": base, "head_sha": head, "state": state, "cache_dir": str(cache)}


def seed(example):
    state = example["state"]
    return st.base_outcome(example["repo"], example["base_sha"], state["test_command"],
                           1800.0, example["cache_dir"], state, worker_cap=st.max_workers())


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
    expected = st.expected_receipt(**example)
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
    assert st.validate_receipt(first, st.expected_receipt(**example))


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

    for patch in ({"complete": False}, {"exit_code": 2}, {"exit_code": True},
                  {"collected": 1}, {"full_count": 3}, {"datafile_digest": "bad"}):
        path.write_text(json.dumps({**original, **patch}))
        check()
    path.write_text("{")
    check()
    path.write_text(json.dumps(original))
    for change in ("tests/conftest.py", "pyproject.toml", "requirements/dev.txt", "pytest.ini"):
        monkeypatch.setattr(st, "pr_test_paths", lambda *a, change=change: (set(), {change}))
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


def test_execute_default_scope_selects_only_for_ordinary_pr(example, monkeypatch):
    seed(example)
    monkeypatch.setattr(st, "head_has_workflows", lambda *a: False)
    run = subprocess.run

    def pr_metadata(cmd, *args, **kwargs):
        if cmd[:3] == ["gh", "pr", "view"]:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(
                {"headRefName": "feature", "title": "Fix", "labels": []}))
        return run(cmd, *args, **kwargs)

    monkeypatch.setattr(st.subprocess, "run", pr_metadata)
    for integration, mode in [(False, "testmon"), (True, "full")]:
        result = st.execute_test_task(_task(example["head_sha"], integration_pr=integration),
                                      repo=example["repo"], state=example["state"],
                                      cache_dir=example["cache_dir"])
        assert result.error_info["script_test"]["receipt"]["selection_mode"] == mode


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
