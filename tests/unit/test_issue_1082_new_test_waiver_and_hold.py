"""#1082: no flaky waiver for a PR's own test, and auto-merge honours ``crew:hold``.

Live case 11-29: PR 1112 added a test that failed once and passed on rerun; it
was waived as flaky and auto-merged while the coordinator held the PR in
writing. A PR's own test failing is a new failure; a hold is a label the merge
re-reads last.
"""

import subprocess
import threading

import pytest
from fastapi.testclient import TestClient

from agent_crew import cli as cli_module
from agent_crew import github, script_tester
from agent_crew.github import pr_label_names as real_pr_label_names
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.dispatch_provenance import record_dispatch_provenance
from tests.unit.test_issue_772_script_test_stage import (  # noqa: F401 — fixture
    GREEN, PR, PYTEST, _suite, project)

NODE = "tests/test_b.py::test_two"
OK_B = {"tests/test_b.py": "def test_two():\n    assert True\n"}


def _run(project, tmp_path, base_files, pr_files, *, base_fails=False):
    """Head suite fails NODE once; every isolated rerun of it passes."""
    repo, head_sha = project(base_files, pr_files)
    base_sha, _ = script_tester.resolve_refs(
        repo, base_branch="main", pr_number=PR, head_sha=head_sha, branch="feature")
    calls = []

    def runner(command, cwd, timeout_s, *, env=None):
        calls.append(command)
        if len(calls) == 1:
            return script_tester.RunOutcome(exit_code=1, failing_ids=[NODE],
                                            counts={"failed": 1, "passed": 1})
        if _suite(command):
            return script_tester.RunOutcome(exit_code=1 if base_fails else 0,
                                            failing_ids=[NODE] if base_fails else [])
        return script_tester.RunOutcome(exit_code=0, counts={"passed": 1})

    return script_tester.run_script_test(
        repo, base_sha=base_sha, head_sha=head_sha, state={"test_command": PYTEST},
        cache_dir=str(tmp_path / "cache"), runner=runner), calls


def test_a_pr_added_test_failing_once_is_a_new_failure(project, tmp_path):
    record, _ = _run(project, tmp_path, GREEN, {"tests/test_b.py": "def test_two():\n    pass\n"})
    assert record["outcome"] == "FAILED" and record["reason"] == "new_failures"
    assert record["new_failures"] == [NODE] and record["flaky"] == []
    assert record["no_waiver"] == {NODE: "new_test_no_waiver"}
    assert record["reruns"] == {}  # a rerun could not change the verdict
    result = script_tester.record_to_result("t", record)
    assert result.status == "failed" and "new_test_no_waiver" in result.summary


def test_b_test_in_a_file_the_pr_changed_is_a_new_failure(project, tmp_path):
    record, _ = _run(project, tmp_path, {**GREEN, **OK_B},
                     {"tests/test_b.py": "def test_two():\n    assert 1\n"})
    assert record["outcome"] == "FAILED"
    assert record["new_failures"] == [NODE]
    assert record["no_waiver"] == {NODE: "new_test_no_waiver"}


def test_c_unchanged_base_test_failing_once_stays_flaky(project, tmp_path):
    record, _ = _run(project, tmp_path, {**GREEN, **OK_B},
                     {"tests/test_c.py": "def test_three():\n    pass\n"})
    assert record["outcome"] == "PASSED"
    assert record["flaky"] == [NODE] and record["new_failures"] == []
    assert "no_waiver" not in record
    assert record["base_node_runs"][NODE]["counts"] == {"passed": 1}
    assert len(record["reruns"][NODE]) == 1


def test_d_pre_existing_failure_unchanged(project, tmp_path):
    record, _ = _run(project, tmp_path, {**GREEN, **OK_B},
                     {"tests/test_b.py": "def test_two():\n    assert 0\n"}, base_fails=True)
    assert record["outcome"] == "PASSED"
    assert record["pre_existing"] == [NODE]
    assert record["new_failures"] == [] and "no_waiver" not in record


def test_unreadable_pr_paths_waive_nothing(project, tmp_path, monkeypatch):
    monkeypatch.setattr(script_tester, "pr_test_paths", lambda *a: (None, None))
    record, _ = _run(project, tmp_path, {**GREEN, **OK_B},
                     {"tests/test_c.py": "def test_three():\n    pass\n"})
    assert record["outcome"] == "FAILED"
    assert record["no_waiver"] == {NODE: "pr_changed_paths_unknown"}


# --- merge hold -------------------------------------------------------------

@pytest.mark.parametrize(("labels", "expected"), [
    ({"crew:hold", "bug"}, "coordinator_hold"),
    (None, "coordinator_hold_unreadable"),
    ({"bug"}, None),
    (set(), None),
])
def test_pr_hold_reason(monkeypatch, labels, expected):
    monkeypatch.setattr(github, "pr_label_names", lambda *a, **k: labels)
    assert github.pr_hold_reason(7, repo="owner/repo") == expected


@pytest.mark.parametrize(("proc", "expected"), [
    (subprocess.CompletedProcess([], 0, '{"labels":[{"name":"crew:hold"}]}', ""),
     {"crew:hold"}),
    (subprocess.CompletedProcess([], 0, '{"labels":[]}', ""), set()),
    (subprocess.CompletedProcess([], 1, "", "HTTP 502"), None),
    (subprocess.CompletedProcess([], 0, "not json", ""), None),
    (subprocess.CompletedProcess([], 0, '{"labels":null}', ""), None),
    (subprocess.CompletedProcess([], 0, '{"labels":[null,{}]}', ""), None),
    (subprocess.CompletedProcess([], 0, '{"labels":[{"name":"bug"},{}]}', ""), None),
    (subprocess.CompletedProcess([], 0, '{"labels":[{"name":""}]}', ""), None),
    (subprocess.CompletedProcess([], 0, '{"labels":[{"name":5}]}', ""), None),
    (subprocess.CompletedProcess([], 0, '[]', ""), None),
    (subprocess.TimeoutExpired(["gh"], 20), None),
])
def test_pr_label_names_fails_closed(monkeypatch, proc, expected):
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    seen = []

    def run(argv, *a, **k):
        seen.append(argv)
        if isinstance(proc, Exception):
            raise proc
        return proc

    monkeypatch.setattr(github.subprocess, "run", run)
    assert real_pr_label_names(7, repo="owner/repo") == expected
    assert seen == [["gh", "pr", "view", "7", "--repo", "owner/repo", "--json", "labels"]]


def _server(tmp_path, monkeypatch, labels):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.delenv("AGENT_CREW_AUTO_MERGE", raising=False)
    monkeypatch.setattr("agent_crew.server._pipeline_reresolve_pending_rounds_caps",
                        lambda *a, **k: None)
    monkeypatch.setattr("agent_crew.conformance_gate._conformance_gate_allows_merge",
                        lambda *a, **k: True)
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: "a" * 40)
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: "open")
    monkeypatch.setattr(github, "independent_review_for_head",
                        lambda *a, **k: ("a" * 40, "claude", "review-1082", "ok"))
    monkeypatch.setattr(github, "publish_independent_review_status", lambda *a, **k: True)
    monkeypatch.setattr(github, "independent_review_succeeded", lambda *a, **k: True)
    monkeypatch.setattr(github, "head_checks_state", lambda *a: ("green", ""))
    monkeypatch.setattr(github, "pr_label_names", lambda *a, **k: labels)
    merged = threading.Event()
    monkeypatch.setattr(github, "merge_pr", lambda *a, **k: merged.set() or True)
    notices = []
    monkeypatch.setattr("agent_crew.server.coordinator_notice_once",
                        lambda q, task_id, kind, detail="", *a, **k:
                        notices.append((task_id, kind, detail)))
    db = str(tmp_path / "tasks.db")
    queue = TaskQueue(db)
    queue.enqueue(TaskRequest("impl-1082", "implement", "work", branch="fix/1082"))
    queue.submit_result("impl-1082", TaskResult("impl-1082", "completed", "done"))
    queue.enqueue(TaskRequest("review-1082", "review", "review", branch="fix/1082",
                              context={"prev_task_id": "impl-1082", "pr_number": 1082,
                                       "reviewed_sha": "a" * 40}))
    queue.submit_result("review-1082", TaskResult("review-1082", "completed", "approved",
                                                   verdict="approve", pr_number=1082))
    queue.enqueue(TaskRequest("test-1082", "test", "test", branch="fix/1082",
                              context={"prev_task_id": "review-1082", "pr_number": 1082,
                                       "reviewed_sha": "a" * 40, "repo": "owner/repo"}))
    app = create_app(db, pane_map={}, project="agent_crew", push_fn=lambda *a, **k: None,
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app) as client:
        record_dispatch_provenance(queue, "test-1082")
        response = client.post("/tasks/test-1082/result", json={
            "task_id": "test-1082", "status": "completed", "summary": "passed",
            "pr_number": 1082,
            "error_info": {"script_test": {"outcome": "PASSED", "head_sha": "a" * 40}}})
        assert response.status_code == 200, response.text
    return queue, merged, notices


@pytest.mark.parametrize(("labels", "reason"), [
    ({"crew:hold"}, "coordinator_hold"),           # e
    (None, "coordinator_hold_unreadable"),         # f
])
def test_server_held_pr_is_left_to_coordinator(tmp_path, monkeypatch, labels, reason):
    queue, merged, notices = _server(tmp_path, monkeypatch, labels)
    assert not merged.is_set()
    op = queue.external_op_get("merge:pr:1082")
    assert op["state"] == "skipped" and op["last_error"].endswith(reason)
    held = [n for n in notices if n[1] == "merge_left_to_coordinator"]
    assert held and held[0][0] == "impl-1082" and f"reason_code={reason}" in held[0][2]


def test_server_unlabelled_pr_merges(tmp_path, monkeypatch):     # g
    queue, merged, notices = _server(tmp_path, monkeypatch, {"bug"})
    assert merged.is_set()
    assert queue.external_op_get("merge:pr:1082")["state"] == "done"
    assert not [n for n in notices if n[1] == "merge_left_to_coordinator"]


@pytest.mark.parametrize(("labels", "held"), [
    ({"crew:hold"}, True), (None, True), (set(), False)])
def test_cli_merge_hold(monkeypatch, capsys, labels, held):
    monkeypatch.setattr(github, "pr_label_names", lambda *a, **k: labels)
    assert cli_module._merge_held(1082, "owner/repo") is held
    out = capsys.readouterr().out
    assert ("merge left to coordinator" in out) is held


def test_cli_auto_merge_checks_hold_before_gh_merge():
    source = open(cli_module.__file__).read()
    body = source[source.index("def _auto_merge_pr("):]
    assert body.index("_merge_held(pr_number, resolved_repo)") < body.index('"gh", "pr", "merge"')


# --- per-node base pass evidence (review of PR #1114) ------------------------

def _real(project, tmp_path, base_files, pr_files):
    repo, head_sha = project(base_files, pr_files)
    base_sha, _ = script_tester.resolve_refs(
        repo, base_branch="main", pr_number=PR, head_sha=head_sha, branch="feature")
    return script_tester.run_script_test(
        repo, base_sha=base_sha, head_sha=head_sha, state={"test_command": PYTEST},
        cache_dir=str(tmp_path / "cache"))


def _flaky_once(tmp_path, condition):
    """A parametrized test over ``CASES`` that fails once where ``condition`` holds."""
    flag = tmp_path / "failed-once"
    return ("import os, pytest\nfrom tests.cases import CASES\n"
            "@pytest.mark.parametrize('case', CASES)\n"
            "def test_case(case):\n"
            f"    if {condition} and not os.path.exists({str(flag)!r}):\n"
            f"        open({str(flag)!r}, 'w').close()\n"
            "        assert False, 'first run'\n")


def test_data_driven_id_absent_from_base_collection_is_not_waived(project, tmp_path):
    test_file = {"tests/__init__.py": "", "tests/test_x.py": _flaky_once(tmp_path, "case == 'new'")}
    record = _real(project, tmp_path, {**test_file, "tests/cases.py": "CASES = ['old']\n"},
                   {"tests/cases.py": "CASES = ['old', 'new']\n"})
    node = "tests/test_x.py::test_case[new]"
    assert record["outcome"] == "FAILED", record
    assert record["new_failures"] == [node] and record["flaky"] == []
    assert record["no_waiver"] == {node: "base_pass_unproven"}


def test_id_skipped_on_base_is_not_waived(project, tmp_path):
    base = {"tests/__init__.py": "", "tests/cases.py": "SKIP = True\nCASES = ['a']\n"}
    base["tests/test_x.py"] = ("import os, pytest\nfrom tests.cases import CASES, SKIP\n"
                               "pytestmark = pytest.mark.skipif(SKIP, reason='base')\n"
                               + _flaky_once(tmp_path, "True").split("\n", 2)[2])
    record = _real(project, tmp_path, base, {"tests/cases.py": "SKIP = False\nCASES = ['a']\n"})
    node = "tests/test_x.py::test_case[a]"
    assert record["outcome"] == "FAILED", record
    assert record["no_waiver"] == {node: "base_pass_unproven"}


def test_real_flake_in_unchanged_test_that_passes_on_base_is_waived(project, tmp_path):
    test_file = {"tests/__init__.py": "", "tests/test_x.py": _flaky_once(tmp_path, "case == 'old'"),
                 "tests/cases.py": "CASES = ['old']\n"}
    (tmp_path / "failed-once").touch()  # base suite passes; armed again for head below
    repo, head_sha = project(test_file, {"tests/other.py": "X = 1\n"})
    base_sha, _ = script_tester.resolve_refs(
        repo, base_branch="main", pr_number=PR, head_sha=head_sha, branch="feature")
    calls = []

    def runner(command, cwd, timeout_s, *, env=None):
        calls.append(command)
        if len(calls) == 1:          # head suite: arm the one-time failure
            (tmp_path / "failed-once").unlink()
        return script_tester.run_command(command, cwd, timeout_s, env=env)

    record = script_tester.run_script_test(
        repo, base_sha=base_sha, head_sha=head_sha, state={"test_command": PYTEST},
        cache_dir=str(tmp_path / "cache"), runner=runner)
    node = "tests/test_x.py::test_case[old]"
    assert record["outcome"] == "PASSED", record
    assert record["flaky"] == [node] and "no_waiver" not in record
    assert record["base_node_runs"][node]["counts"] == {"passed": 1}


def test_incomplete_base_run_waives_nothing(project, tmp_path):
    repo, head_sha = project({**GREEN, **OK_B}, {"tests/test_c.py": "def test_three():\n    pass\n"})
    base_sha, _ = script_tester.resolve_refs(
        repo, base_branch="main", pr_number=PR, head_sha=head_sha, branch="feature")
    calls = []

    def runner(command, cwd, timeout_s, *, env=None):
        calls.append(command)
        if len(calls) == 1:
            return script_tester.RunOutcome(exit_code=1, failing_ids=[NODE], counts={"failed": 1})
        if _suite(command):
            return script_tester.RunOutcome(exit_code=2)   # collection error on base
        return script_tester.RunOutcome(exit_code=0, counts={"passed": 1})

    record = script_tester.run_script_test(
        repo, base_sha=base_sha, head_sha=head_sha, state={"test_command": PYTEST},
        cache_dir=str(tmp_path / "cache"), runner=runner)
    assert record["outcome"] == "FAILED"
    assert record["no_waiver"] == {NODE: "base_run_incomplete"}
    assert len(calls) == 2  # no rerun spent
