"""Only a completed script dispatch can supply a reusable suite receipt."""
import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from agent_crew import github
from agent_crew import script_tester as st
from agent_crew.conformance_gate import test_pass_for_head as has_pass
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from tests.unit.test_issue_959_replay_merge import merge_case  # noqa: F401
from tests.unit.test_issue_1100_suite_receipt import green, run_case  # noqa: F401

pytestmark = pytest.mark.usefixtures("admit_crew_run")


@pytest.fixture(autouse=True)
def default_reuse(monkeypatch):
    monkeypatch.delenv("AGENT_CREW_SUITE_RECEIPT_REUSE", raising=False)


def store_run(queue, record, **overrides):
    task_id = record["task_id"]
    queue.enqueue(TaskRequest(task_id=task_id, task_type="test", description="test",
                              project="project", context={"pr_number": 7, "allow_duplicate_review": True}))
    queue.record_dispatch(task_id, channel="api", agent="script", target="script_tester")
    queue.submit_result(task_id, st.record_to_result(task_id, record, pr_number=7))
    if overrides:
        fields = ", ".join(f"{key}=?" for key in overrides)
        with sqlite3.connect(queue._db_path) as db:
            db.execute(f"UPDATE tasks SET {fields} WHERE task_id=?", (*overrides.values(), task_id))


@pytest.mark.parametrize("targeted", [False, True])
def test_server_publishes_reused_receipt(merge_case, run_case, tmp_path, monkeypatch, targeted):  # noqa: F811
    queue, app, head, merges, _ = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    monkeypatch.setattr("agent_crew.conformance_gate.test_pass_for_head", has_pass)
    monkeypatch.setattr(github, "pr_label_names", lambda *a, **kw: set())
    monkeypatch.setattr(github, "receipt_boundary", lambda *a: {"reason": ""})
    monkeypatch.setattr(github, "receipt_destination", lambda *a: {"reason": ""})
    published = []
    monkeypatch.setattr(github, "publish_independent_review_status",
                        lambda *a, **kw: published.append(a) or True)
    monkeypatch.setattr(st, "pr_base_branch", lambda *a: "main")
    monkeypatch.setattr(st, "resolve_refs", lambda *a, **kw: ("base", head["sha"]))
    monkeypatch.setattr(st, "head_has_workflows", lambda *a: False)
    (tmp_path / "tests").mkdir()
    if targeted:
        monkeypatch.delenv("AGENT_CREW_TEST_SCOPE", raising=False)
        monkeypatch.setenv("AGENT_CREW_BASE", str(tmp_path))
        (tmp_path / "project/test_scope.json").write_text('{"full_suite": false}')
        (tmp_path / "tests/test_a.py").write_text("def test_a(): pass")
        monkeypatch.setattr(st, "pr_test_paths", lambda *a: (set(), {"tests/test_a.py"}))
        monkeypatch.setattr(st, "_pr_requires_full", lambda repo, number: number != 959)
    first = st.run_script_test("repo", head_sha=head["sha"], base_sha="base", state={},
                               project="project", task_id="first", cache_dir=str(tmp_path),
                               runner=green)
    store_run(queue, first)
    # The merge fixture has no worktree. Use the checkout supplied by run_case.
    execute = st.execute_test_task

    def dispatch(task, **kwargs):
        kwargs["repo"] = "repo"
        return execute(task, **kwargs, runner=lambda *a, **kw: pytest.fail("duplicate launch"))

    monkeypatch.setattr(st, "execute_test_task", dispatch)
    with TestClient(app):
        app.state.drain_script_tests()
    result = queue.get_result("test-959")
    assert result.status == "completed"
    record = result.error_info["script_test"]
    assert record["outcome"] == st.PASSED
    assert record["task_id"] == "test-959"
    if targeted:
        assert record["selected_test_files"] == ["tests/test_a.py"]
    assert record["counts"] == first["counts"]
    assert record["reused_receipt"] == {"task_id": "first", "digest": first["receipt"]["digest"]}
    assert queue.get_task_context("test-959")["script_test"] == record
    assert "head" not in record and "host_suite" not in record
    assert len(published) == 1 and merges == [1]


@pytest.mark.parametrize("change", [
    None, "head_sha", "base_sha", "tree_hash", "suite_command", "env_fingerprint",
    "digest", "missing", "FAILED", "DEFERRED", "interrupted", "timeout", "counts",
    "coordinator", "quarantined", "wrong_project", "failed_row", "disabled", "context_only",
])
def test_receipt_lookup(run_case, tmp_path, monkeypatch, change):  # noqa: F811
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    monkeypatch.setattr(st, "selection_plan", lambda *a, **kw: {
        "command": "pytest tests/test_a.py", "collection_command": "pytest --collect-only",
        "selected_test_files": ["tests/test_a.py"], "effective_test_scope": "targeted",
        "test_scope_source": "operator"})
    launches = []

    def runner(command, *args, **kwargs):
        launches.append(command)
        return st.RunOutcome(0, counts={"passed": 12, "skipped": 2})

    def run(task_id):
        launches.clear()
        return run_case(runner, project="project", task_id=task_id,
                        receipt_lookup=queue.iter_script_test_results)

    first = run("first")
    assert launches == ["pytest --collect-only", "pytest tests/test_a.py"]
    receipt = first["receipt"]
    updates = {}
    if change in ("head_sha", "base_sha", "tree_hash", "suite_command", "env_fingerprint"):
        first[change] = receipt[change] = "other"
        receipt["digest"] = st._receipt_digest({k: v for k, v in receipt.items() if k != "digest"})
    elif change == "digest":
        receipt["digest"] = "corrupt"
    elif change == "missing":
        first.pop("receipt")
    elif change in ("FAILED", "DEFERRED"):
        first["outcome"] = change
        updates = {"status": "completed"}  # The verdict must also pass independently.
    elif change == "interrupted":
        first["head"]["exit_code"] = -15
    elif change == "timeout":
        first["head"]["timed_out"] = True
    elif change == "counts":
        first["counts"]["passed"] += 1
        first["head"]["counts"] = first["counts"]
    elif change == "coordinator":
        updates = {"dispatch_agent": "coordinator", "dispatch_target": "tool"}
    elif change == "quarantined":
        updates = {"quarantine_field": "context"}
    elif change == "wrong_project":
        updates = {"project": "elsewhere"}
    elif change == "failed_row":
        updates = {"status": "failed"}
    elif change == "disabled":
        monkeypatch.setenv("AGENT_CREW_SUITE_RECEIPT_REUSE", "0")
    elif change == "context_only":
        updates = {"context": json.dumps({"script_test": first}), "error_info": None}
    store_run(queue, first, **updates)
    record = run("again")
    if change is not None:
        assert launches == ["pytest --collect-only", "pytest tests/test_a.py"]
        assert "reused_receipt" not in record
        return
    assert launches == []
    assert record["counts"] == first["counts"]
    assert st.validate_receipt(record, first) == ""
    store_run(queue, record)
    assert run("third")["reused_receipt"] == {"task_id": "first", "digest": receipt["digest"]}
    assert launches == []


def test_pre_existing_failure_pass_is_reusable(run_case, tmp_path, monkeypatch):  # noqa: F811
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    node = "tests/test_a.py::test_old"
    monkeypatch.setattr(st, "pr_test_paths", lambda *a: ({"tests/test_a.py"}, set()))

    def failed(*args, **kwargs):
        return st.RunOutcome(1, counts={"failed": 1}, node_outcomes={node: "failed"})

    first = run_case(failed, project="project", task_id="first")
    assert first["outcome"] == st.PASSED
    store_run(queue, first)
    record = run_case(lambda *a, **kw: pytest.fail("duplicate launch"),
                      project="project", task_id="again", receipt_lookup=queue.iter_script_test_results)
    assert record["pre_existing"] == [node]
    assert record["receipt"] == first["receipt"]
