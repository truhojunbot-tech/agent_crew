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
NODE_KEY = NODE   # Exact pytest report identity
OK_B = {"tests/test_b.py": "def test_two():\n    assert True\n"}


def _run(project, tmp_path, base_files, pr_files, *, base_fails=False,
         base_nodes="passed", rerun_node="passed", repo_head=None):
    """Head suite fails NODE once; every isolated rerun of it records ``rerun_node``.

    The base suite records NODE as ``base_nodes`` (None: no junit evidence).
    """
    repo, head_sha = repo_head or project(base_files, pr_files)
    base_sha, _ = script_tester.resolve_refs(
        repo, base_branch="main", pr_number=PR, head_sha=head_sha, branch="feature")
    calls = []

    def runner(command, cwd, timeout_s, *, env=None):
        calls.append(command)
        if len(calls) == 1:
            return script_tester.RunOutcome(exit_code=1, failing_ids=[NODE],
                                            counts={"failed": 1, "passed": 1},
                                            node_outcomes={NODE: "failed"})
        if _suite(command):
            return script_tester.RunOutcome(
                exit_code=1 if base_fails else 0, failing_ids=[NODE] if base_fails else [],
                counts={"failed": 1} if base_fails else {},
                node_outcomes=None if base_nodes is None else {NODE_KEY: "failed" if base_fails else base_nodes})
        return script_tester.RunOutcome(exit_code=0, counts={rerun_node: 1},
                                        node_outcomes={NODE_KEY: rerun_node})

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
    assert record["base_node_outcomes"] == {NODE: "passed"}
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
    # These hold tests use legacy head-only evidence, not receipt fixtures.
    monkeypatch.setenv(script_tester.RECEIPT_ROLLBACK_ENV, "1")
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
    assert body.index("_merge_held(pr_number, resolved_repo)") < body.index("github.merge_pr(")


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
    assert record["base_node_outcomes"] == {node: "passed"}
    # Evidence came from real junitxml: the base suite's own record of the node.
    # The optional testmon completeness check only collects the base.
    executions = [cmd for cmd in calls if "--collect-only" not in cmd]
    assert len(executions) == 3  # head suite, base suite, one head rerun; no base rerun
    assert executions[0] == executions[1] and node in executions[2]


def test_incomplete_base_run_waives_nothing(project, tmp_path):
    repo, head_sha = project({**GREEN, **OK_B}, {"tests/test_c.py": "def test_three():\n    pass\n"})
    base_sha, _ = script_tester.resolve_refs(
        repo, base_branch="main", pr_number=PR, head_sha=head_sha, branch="feature")
    calls = []

    def runner(command, cwd, timeout_s, *, env=None):
        calls.append(command)
        if len(calls) == 1:
            return script_tester.RunOutcome(exit_code=1, failing_ids=[NODE], counts={"failed": 1},
                                            node_outcomes={NODE: "failed"})
        if _suite(command):
            return script_tester.RunOutcome(exit_code=2)   # collection error on base
        return script_tester.RunOutcome(exit_code=0, counts={"passed": 1})

    record = script_tester.run_script_test(
        repo, base_sha=base_sha, head_sha=head_sha, state={"test_command": PYTEST},
        cache_dir=str(tmp_path / "cache"), runner=runner)
    assert record["outcome"] == "FAILED"
    assert record["no_waiver"] == {NODE: "base_run_incomplete"}
    assert len(calls) == 2  # no rerun spent


# --- base pass recorded by the base suite itself (review r1 of PR #1114) -----

def test_reviewer_case_skipped_in_base_suite_passing_alone_is_not_waived(project, tmp_path):
    """Case a: test_b is skipped in the full base suite and passes alone; the
    PR flips cfg.py so the full head suite fails it while it still passes alone."""
    node = "tests/test_b.py::test_b"
    base = {"tests/__init__.py": "", "tests/cfg.py": "MODE = 'skip'\n",
            "tests/test_a.py": "def test_a():\n    pass\n",
            "tests/test_b.py": ("import sys, pytest\nfrom tests import cfg\n"
                                "def test_b():\n"
                                "    if 'tests.test_a' in sys.modules:\n"
                                "        if cfg.MODE == 'skip':\n"
                                "            pytest.skip('suite only')\n"
                                "        assert False, 'suite only'\n")}
    record = _real(project, tmp_path, base, {"tests/cfg.py": "MODE = 'check'\n"})
    assert record["outcome"] == "FAILED" and record["reason"] == "new_failures", record
    assert record["new_failures"] == [node] and record["flaky"] == []
    assert record["no_waiver"] == {node: "base_pass_unproven"}
    assert record["base_node_outcomes"] == {node: "skipped"}
    assert record["reruns"] == {}


def test_case_b_base_suite_pass_and_rerun_pass_is_flaky(project, tmp_path):
    record, calls = _run(project, tmp_path, {**GREEN, **OK_B},
                         {"tests/test_c.py": "def test_three():\n    pass\n"})
    assert record["outcome"] == "PASSED" and record["flaky"] == [NODE]
    assert len(calls) == 3


@pytest.mark.parametrize("rerun_node", ["skipped", "deselected"])
def test_case_c_head_rerun_not_passing_the_node_is_not_a_reproduced_pass(
        project, tmp_path, rerun_node):
    record, _ = _run(project, tmp_path, {**GREEN, **OK_B},
                     {"tests/test_c.py": "def test_three():\n    pass\n"},
                     rerun_node=rerun_node)
    assert record["outcome"] == "FAILED" and record["reason"] == "new_failures"
    assert record["new_failures"] == [NODE] and record["flaky"] == []
    assert record["no_waiver"] == {NODE: "rerun_pass_unproven"}
    assert len(record["reruns"][NODE]) == 1
    result = script_tester.record_to_result("t", record)
    assert result.status == "failed" and "rerun_pass_unproven" in result.summary


def test_rerun_without_junit_evidence_is_not_a_reproduced_pass():
    run = script_tester.RunOutcome(exit_code=0, counts={"passed": 1})
    assert not script_tester.rerun_passed(run, NODE)
    run.node_outcomes = {NODE_KEY: "passed"}
    assert script_tester.rerun_passed(run, NODE)


def test_case_d_old_format_base_cache_waives_nothing_then_refreshes(project, tmp_path):
    import json
    repo_head = project({**GREEN, **OK_B}, {"tests/test_c.py": "def test_three():\n    pass\n"})
    record, calls = _run(project, tmp_path, None, None, repo_head=repo_head)
    assert record["flaky"] == [NODE] and len(calls) == 3
    [path] = (tmp_path / "cache").iterdir()
    data = json.loads(path.read_text())
    assert data["cache_format"] == script_tester.BASE_CACHE_FORMAT
    data["cache_format"] = 2
    data["node_outcomes"] = {"tests.test_b::test_two": "passed"}
    path.write_text(json.dumps(data))

    record, calls = _run(project, tmp_path, None, None, repo_head=repo_head,
                         base_nodes="skipped")
    assert record["base"]["cached"] is False and len(calls) == 2
    assert record["new_failures"] == [NODE]
    assert record["no_waiver"] == {NODE: "base_pass_unproven"}
    assert json.loads(path.read_text())["cache_format"] == script_tester.BASE_CACHE_FORMAT


def test_missing_base_outcomes_waive_nothing(project, tmp_path):
    record, calls = _run(project, tmp_path, {**GREEN, **OK_B},
                         {"tests/test_c.py": "def test_three():\n    pass\n"}, base_nodes=None)
    assert record["outcome"] == "FAILED"
    assert record["no_waiver"] == {NODE: "base_outcomes_missing"}
    assert len(calls) == 2


def test_case_e_base_collection_error_waives_nothing(project, tmp_path):
    repo, head_sha = project({**GREEN, **OK_B}, {"tests/test_c.py": "def test_three():\n    pass\n"})
    base_sha, _ = script_tester.resolve_refs(
        repo, base_branch="main", pr_number=PR, head_sha=head_sha, branch="feature")
    calls = []

    def runner(command, cwd, timeout_s, *, env=None):
        calls.append(command)
        if len(calls) == 1:
            return script_tester.RunOutcome(exit_code=1, failing_ids=[NODE], counts={"failed": 1},
                                            node_outcomes={NODE: "failed"})
        return script_tester.RunOutcome(exit_code=1, node_outcomes=None,
                                        node_outcomes_error="base_collection_error")

    record = script_tester.run_script_test(
        repo, base_sha=base_sha, head_sha=head_sha, state={"test_command": PYTEST},
        cache_dir=str(tmp_path / "cache"), runner=runner)
    assert record["outcome"] == "FAILED"
    assert record["no_waiver"] == {NODE: "base_collection_error"}
    assert len(calls) == 2


def test_read_junit_outcomes_from_real_pytest(tmp_path):
    import sys
    (tmp_path / "test_good.py").write_text(
        "import pytest\ndef test_ok(): pass\n"
        "@pytest.mark.parametrize('c', ['a b', 'x'])\ndef test_p(c): pass\n"
        "def test_s(): pytest.skip('no')\n"
        "class TestK:\n    def test_m(self): assert 0\n")
    (tmp_path / "_agent_crew_nodeids.py").write_text(script_tester._NODEID_PLUGIN)
    out = tmp_path / "out.xml"
    env = script_tester.test_environment(str(tmp_path), {})
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                    "-p", "_agent_crew_nodeids", f"--junitxml={out}"], cwd=tmp_path, env=env, capture_output=True)
    outcomes, error = script_tester.read_junit_outcomes(str(out))
    assert error is None
    get = lambda node: script_tester.node_outcome(outcomes, node)  # noqa: E731
    assert get("test_good.py::test_ok") == "passed"
    assert get("test_good.py::test_p[a b]") == "passed"
    assert get("test_good.py::test_s") == "skipped"
    assert get("test_good.py::TestK::test_m") == "failed"
    assert get("test_good.py::test_gone") is None

    (tmp_path / "test_bad.py").write_text("import nope\n")
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                    "--continue-on-collection-errors", "-p", "_agent_crew_nodeids", f"--junitxml={out}"],
                   cwd=tmp_path, env=env, capture_output=True)
    assert script_tester.read_junit_outcomes(str(out)) == (None, "base_collection_error")
    assert script_tester.read_junit_outcomes(str(tmp_path / "absent.xml")) == (
        None, "base_outcomes_missing")


def test_dotted_and_nested_paths_cannot_waive_new_imported_case(project, tmp_path):
    node = 'tests/a.b/test_x.py::test_case[new]'
    base = {
        'pytest.ini': '[pytest]\naddopts = --import-mode=importlib\n',
        'tests/__init__.py': '',
        'tests/cases.py': "CASES = ['old']\n",
        'tests/a.b/test_x.py': _flaky_once(tmp_path, "case == 'new'"),
        'tests/a/b/test_x.py': (
            "import pytest\n@pytest.mark.parametrize('case', ['new'])\n"
            "def test_case(case): pass\n"),
    }
    repo, head_sha = project(base, {'tests/cases.py': "CASES = ['old', 'new']\n"})
    base_sha, _ = script_tester.resolve_refs(
        repo, base_branch='main', pr_number=PR, head_sha=head_sha, branch='feature')
    record = script_tester.run_script_test(
        repo, base_sha=base_sha, head_sha=head_sha, state={'test_command': PYTEST},
        cache_dir=str(tmp_path / 'cache'))
    # Verify that the failing head node really passes in isolation afterward.
    with script_tester.Checkout(repo, base_sha, head_sha) as checkout:
        isolated = script_tester.run_command(
            f'{PYTEST} {node!r}', checkout, 30,
            env=script_tester.test_environment(checkout, {}))
    assert isolated.exit_code == 0 and isolated.counts['passed'] == 1
    assert record['new_failures'] == [node], record
    assert record['flaky'] == []
    assert record['no_waiver'] == {node: 'base_pass_unproven'}


@pytest.mark.parametrize('properties', [
    '',
    '<property name="agent_crew_nodeid" value=""/>',
    '<property name="agent_crew_nodeid" value="tests/a.b/test_x.py::test_x"/>'
    '<property name="agent_crew_nodeid" value="tests/a/b/test_x.py::test_x"/>',
])
def test_missing_or_ambiguous_report_identity_refuses_waiver(tmp_path, properties):
    path = tmp_path / 'nodes.xml'
    path.write_text('<testsuite><testcase classname="tests.a.b.test_x" name="test_x">'
                    f'<properties>{properties}</properties></testcase></testsuite>')
    nodes, error = script_tester.read_junit_outcomes(str(path))
    base = script_tester.RunOutcome(exit_code=0, node_outcomes=nodes,
                                    node_outcomes_error=error)
    node = 'tests/a.b/test_x.py::test_x'
    assert script_tester.base_pass_vetoes([node], base) == {node: 'base_outcomes_missing'}


def test_duplicate_report_nodeid_refuses_waiver(tmp_path):
    case = ('<testcase><properties><property name="agent_crew_nodeid" '
            'value="tests/test_x.py::test_x"/></properties></testcase>')
    path = tmp_path / 'nodes.xml'
    path.write_text(f'<testsuite>{case}{case}</testsuite>')
    assert script_tester.read_junit_outcomes(str(path)) == (None, 'base_outcomes_missing')


def test_real_xdist_reports_keep_dotted_and_nested_nodeids(tmp_path):
    import sys
    env = script_tester.test_environment(str(tmp_path), {})
    if not script_tester._target_has_xdist(sys.executable, env, str(tmp_path)):
        pytest.skip('xdist unavailable')
    for directory in ('a.b', 'a/b'):
        path = tmp_path / 'tests' / directory / 'test_x.py'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('def test_x(): pass\n')
    run = script_tester.run_recording_nodes(
        script_tester.run_command,
        f'{PYTEST} --import-mode=importlib -n 2', str(tmp_path), 30, env)
    assert run.exit_code == 0, run.output_tail
    assert run.node_outcomes == {
        'tests/a.b/test_x.py::test_x': 'passed',
        'tests/a/b/test_x.py::test_x': 'passed',
    }


def test_imported_delimiter_id_uses_exact_head_failure(project, tmp_path):
    files = {'tests/__init__.py': '',
             'tests/cases.py': "CASES = ['old']\n",
             'tests/test_x.py': (
                 'import pytest\nfrom tests.cases import CASES\n'
                 "@pytest.mark.parametrize('case', CASES)\n"
                 "def test_case(case): assert case == 'old'\n")}
    record = _real(project, tmp_path, files,
                   {'tests/cases.py': "CASES = ['old', 'old] - new']\n"})
    node = 'tests/test_x.py::test_case[old] - new]'
    assert record['new_failures'] == [node], record
    assert record['flaky'] == []
    assert record['no_waiver'] == {node: 'base_pass_unproven'}


@pytest.mark.parametrize('duplicate', [False, True])
def test_head_missing_or_duplicate_identity_cannot_waive(project, tmp_path, duplicate):
    repo, head = project({**GREEN, **OK_B}, {'tests/other.py': 'X = 1\n'})
    base, _ = script_tester.resolve_refs(
        repo, base_branch='main', pr_number=PR, head_sha=head, branch='feature')
    calls = []

    def runner(command, cwd, timeout_s, *, env):
        calls.append(command)
        if len(calls) == 1:
            import shlex
            from pathlib import Path
            path = next(arg.split('=', 1)[1] for arg in shlex.split(env['PYTEST_ADDOPTS'])
                        if arg.startswith('--junitxml='))
            prop = f'<property name="agent_crew_nodeid" value="{NODE}"/>'
            case = (f'<testcase><properties>{prop if duplicate else ""}</properties>'
                    '<failure/></testcase>')
            Path(path).write_text(f'<testsuite>{case * (2 if duplicate else 1)}</testsuite>')
            return script_tester.RunOutcome(exit_code=1, failing_ids=[NODE], counts={'failed': 1})
        return script_tester.RunOutcome(exit_code=0, node_outcomes={NODE: 'passed'})

    record = script_tester.run_script_test(
        repo, base_sha=base, head_sha=head, state={'test_command': PYTEST},
        cache_dir=str(tmp_path / 'cache'), runner=runner)
    assert record['outcome'] == 'FAILED', record
    assert record['flaky'] == [] and record['pre_existing'] == []


@pytest.mark.parametrize('source, expected_counts', [
    ('import pytest\n@pytest.fixture\ndef broken():\n    yield\n    assert False\n'
     'def test_x(broken): assert False\n', {'failed': 1, 'errors': 1}),
    ('import unittest\nclass TestX(unittest.TestCase):\n'
     '    def test_x(self):\n'
     '        for x in (1, 2):\n'
     '            with self.subTest(x=x): self.assertEqual(x, 0)\n', None),
])
def test_real_multiple_failure_reports_keep_parent_identity(tmp_path, source, expected_counts):
    (tmp_path / 'test_x.py').write_text(source)
    run = script_tester.run_recording_nodes(
        script_tester.run_command, PYTEST, str(tmp_path), 30,
        script_tester.test_environment(str(tmp_path), {}))
    assert run.exit_code == 1
    assert run.node_outcomes_error is None, run.to_dict()
    assert len(run.failing_ids) == 1
    assert run.failing_ids[0] in ('test_x.py::test_x', 'test_x.py::TestX::test_x')
    if expected_counts:
        assert run.node_failure_counts == expected_counts


@pytest.mark.parametrize('stage', ['head', 'base'])
def test_inconsistent_report_failure_counts_never_waive(project, tmp_path, stage):
    repo, head = project({**GREEN, **OK_B}, {'tests/other.py': 'X = 1\n'})
    base, _ = script_tester.resolve_refs(
        repo, base_branch='main', pr_number=PR, head_sha=head, branch='feature')
    calls = []

    def runner(command, cwd, timeout_s, *, env):
        calls.append(command)
        is_head = len(calls) == 1
        bad = is_head == (stage == 'head')
        return script_tester.RunOutcome(
            exit_code=1, failing_ids=[NODE], counts={'failed': 2 if bad else 1},
            node_outcomes={NODE: 'failed'})

    record = script_tester.run_script_test(
        repo, base_sha=base, head_sha=head, state={'test_command': PYTEST},
        cache_dir=str(tmp_path / 'cache'), runner=runner)
    assert record['outcome'] == 'FAILED'
    assert record['new_failures'] == ([NODE] if stage == 'base' else [])
    assert record['pre_existing'] == [] and record['flaky'] == []
    if stage == 'head':
        assert record['reason'] == 'head_failure_identity_unproven'
        assert len(calls) == 1


def test_delimiter_id_on_base_is_attributed_by_exact_report(project, tmp_path):
    files = {'tests/__init__.py': '',
             'tests/cases.py': "CASES = ['old', 'old] - new']\n",
             'tests/test_x.py': (
                 'import pytest\nfrom tests.cases import CASES\n'
                 "@pytest.mark.parametrize('case', CASES)\n"
                 "def test_case(case): assert case == 'old'\n")}
    record = _real(project, tmp_path, files, {'tests/other.py': 'X = 1\n'})
    assert record['pre_existing'] == ['tests/test_x.py::test_case[old] - new]']
    assert record['new_failures'] == [] and record['flaky'] == []


@pytest.mark.parametrize('old_format', [None, 2, 3, 4])
def test_all_older_cache_formats_ignore_terminal_failure_ids(project, tmp_path, old_format):
    import json
    repo_head = project({**GREEN, **OK_B}, {'tests/other.py': 'X = 1\n'})
    _run(project, tmp_path, None, None, repo_head=repo_head)
    [path] = (tmp_path / 'cache').iterdir()
    cached = json.loads(path.read_text())
    cached.update(cache_format=old_format, exit_code=1, failing_ids=[NODE])
    path.write_text(json.dumps(cached))
    record, calls = _run(project, tmp_path, None, None, repo_head=repo_head,
                         base_nodes='skipped')
    assert record['base']['cached'] is False
    assert len(calls) == 2
    assert record['new_failures'] == [NODE] and record['pre_existing'] == []


def test_duplicate_passes_with_different_phases_are_not_double_failure(tmp_path):
    cases = ''.join(
        '<testcase><properties>'
        '<property name="agent_crew_nodeid" value="tests/test_x.py::test_x"/>'
        f'<property name="agent_crew_phase" value="{phase}"/>'
        '</properties></testcase>' for phase in ('call', 'teardown'))
    path = tmp_path / 'nodes.xml'
    path.write_text(f'<testsuite>{cases}</testsuite>')
    assert script_tester.read_junit_outcomes(str(path)) == (None, 'base_outcomes_missing')


def test_cached_failure_ids_are_derived_again_from_report_evidence(project, tmp_path):
    import json
    repo_head = project({**GREEN, **OK_B}, {'tests/other.py': 'X = 1\n'})
    _run(project, tmp_path, None, None, repo_head=repo_head)
    [path] = (tmp_path / 'cache').iterdir()
    cached = json.loads(path.read_text())
    cached['failing_ids'] = [NODE]  # Disagrees with the cached passing report.
    path.write_text(json.dumps(cached))
    record, calls = _run(project, tmp_path, None, None, repo_head=repo_head)
    assert record['base']['cached'] is True
    assert record['pre_existing'] == [] and record['flaky'] == [NODE]
    assert len(calls) == 2  # Head and rerun; cached report establishes base pass.


@pytest.mark.parametrize('base_case, head_case, unsafe', [
    ('old#x01', 'old\x01', True),
    ('old\x01', 'old#x01', True),
    ('old#x01', 'old#x01', False),
])
def test_real_junit_escaped_nodeid_collision_fails_closed(
        project, tmp_path, base_case, head_case, unsafe):
    files = {
        'pytest.ini': (
            '[pytest]\n'
            'disable_test_id_escaping_and_forfeit_all_rights_to_community_support = True\n'),
        'tests/__init__.py': '',
        'tests/cases.py': f'CASES = [{base_case!r}]\n',
        'tests/test_x.py': (
            'import pytest\nfrom tests.cases import CASES\n'
            "@pytest.mark.parametrize('case', CASES)\n"
            'def test_case(case): assert False\n'),
    }
    record = _real(project, tmp_path, files,
                   {'tests/cases.py': f'CASES = [{head_case!r}]\n',
                    'tests/other.py': 'X = 1\n'})
    node = 'tests/test_x.py::test_case[old#x01]'
    assert record['outcome'] == ('FAILED' if unsafe else 'PASSED'), record
    assert record['new_failures'] == ([node] if unsafe else [])
    assert record['pre_existing'] == ([] if unsafe else [node])
    assert record['flaky'] == []
    if unsafe:
        assert record['no_waiver'] == {node: 'nodeid_not_junit_safe'}
        assert record['reruns'] == {}


def test_safe_literal_escape_id_can_still_be_flaky(project, tmp_path):
    files = {
        'tests/__init__.py': '',
        'tests/cases.py': "CASES = ['old#x01']\n",
        'tests/test_x.py': _flaky_once(tmp_path, "case == 'old#x01'"),
    }
    record = _real(project, tmp_path, files, {'tests/other.py': 'X = 1\n'})
    assert record['outcome'] == 'PASSED', record
    assert record['flaky'] == ['tests/test_x.py::test_case[old#x01]']
    assert record['new_failures'] == []


def test_unsafe_nodeids_survive_cached_outcome():
    run = script_tester.RunOutcome(
        exit_code=1, unsafe_nodeids=['test_x.py::test_case[old#x01]'])
    restored = script_tester.RunOutcome.from_dict(run.to_dict())
    assert restored.unsafe_nodeids == run.unsafe_nodeids
