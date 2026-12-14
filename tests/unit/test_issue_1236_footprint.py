"""#1236: merge and dispatch reads must not hydrate task history."""
import hashlib
import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from agent_crew import conformance_gate, github, server
from agent_crew.conformance_gate import test_pass_for_head as has_pass
from agent_crew.github import independent_review_for_head as independent
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from tests.dispatch_provenance import record_dispatch_provenance
from tests.unit.test_issue_959_replay_merge import merge_case
from tests.unit.test_issue_1100_suite_receipt import expected, green, run_case


@pytest.fixture
def filtered(monkeypatch):
    calls = []
    original = TaskQueue.list_tasks

    def spy(self, status="", limit=None):
        calls.append(status)
        return original(self, status=status, limit=limit)

    monkeypatch.setattr(TaskQueue, "list_tasks", spy)
    yield calls
    assert "" not in calls


def test_role_refusal(tmp_path, monkeypatch, filtered):
    def refuse(*args):
        raise server.RoleResolutionError("invalid")

    monkeypatch.setattr(server, "_load_role_to_agent", refuse)
    app = server.create_app(str(tmp_path / "tasks.db"), project="project", pane_map={})
    with TestClient(app) as client:
        response = client.get("/tasks/next", headers={"X-Agent-Crew-Project": "project"})
    assert response.status_code == 409
    assert "pending" in filtered


@pytest.mark.parametrize("case", ["approve", "request_changes", "same_provider", "missing"])
def test_merge(merge_case, monkeypatch, filtered, case):
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    queue, app, head, merges, _ = merge_case
    monkeypatch.setattr(github, "independent_review_for_head", independent)
    monkeypatch.setattr(conformance_gate, "test_pass_for_head", has_pass)
    monkeypatch.setattr(TaskQueue, "get_attribution", lambda self, key: {
        "agent": "claude" if key == "review-959" and case != "same_provider" else "codex"})
    if case == "request_changes":
        with sqlite3.connect(queue._db_path) as db:
            db.execute("UPDATE tasks SET verdict='request_changes' WHERE task_id='review-959'")
    if case == "missing":
        monkeypatch.delenv("AGENT_CREW_SUITE_RECEIPT_ROLLBACK")
        monkeypatch.setattr(github, "defer_receipt_publication", lambda *a: {})
        monkeypatch.setattr(github, "receipt_destination", lambda *a: {"reason": ""})
        monkeypatch.setattr(github, "receipt_destination_head_only", lambda d: False)
        from agent_crew import script_tester
        monkeypatch.setattr(script_tester, "pr_base_branch", lambda *a: "main")
        monkeypatch.setattr(script_tester, "resolve_refs", lambda *a, **kw: ("base", head["sha"]))
        monkeypatch.setattr(script_tester, "expected_receipt", lambda *a: {})
    record_dispatch_provenance(queue, "test-959")
    with TestClient(app) as client:
        response = client.post("/tasks/test-959/result", json={
            "task_id": "test-959", "status": "completed", "summary": "PASS", "pr_number": 959,
            "error_info": {"script_test": {"outcome": "PASSED", "head_sha": head["sha"]}},
        }, headers={"X-Agent-Crew-Project": "project"})
    assert response.status_code == 200
    assert merges == ([1] if case == "approve" else [])
    if case in ("request_changes", "same_provider"):
        reason = queue.external_op_get("merge:pr:959")["last_error"]
        assert ("request_changes" if case == "request_changes" else
                "reviewer agent equals implementer agent") in reason
    if case == "missing":
        assert queue.get_task_context("impl-959")["merge_test_gate"]["error"] == "receipt_missing"


def test_single_copy_and_legacy_projection(tmp_path, run_case, monkeypatch, filtered):
    monkeypatch.delenv("AGENT_CREW_SUITE_RECEIPT_ROLLBACK", raising=False)
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    ctx = {"pr_number": 7, "expected_head_sha": "head"}
    queue.enqueue(TaskRequest("review", "review", "review", branch="topic", context=ctx))
    queue.enqueue(TaskRequest("test", "test", "test", branch="topic",
                              context={**ctx, "prev_task_id": "review"}))
    for task_id, override in (("other-pr", {"pr_number": 8}),
                              ("other-review", {"prev_task_id": "other"}),
                              ("other-head", {"reviewed_sha": "stale"})):
        queue.enqueue(TaskRequest(task_id, "test", task_id, branch=task_id))
        queue.patch_context(task_id, {**ctx, "prev_task_id": "review", **override})
    matches = queue.list_test_tasks_for_pr(7, "review", "head")
    assert [task.task_id for task in matches] == ["test"]
    record = run_case(green)
    nodes = {"test_one": "passed", "test_two": "failed"}
    record["head"].update(node_outcomes=nodes, failing_ids=["test_two"], counts={"failed": 1})
    findings = ["finding " + str(i) for i in range(150)]
    queue.submit_result("test", TaskResult("test", "completed", "done", pr_number=7,
                                           findings=findings, error_info={"script_test": record}))
    assert has_pass(queue, "review", 7, "head", expected=expected(record))
    with sqlite3.connect(queue._db_path) as db:
        context, info, replay = db.execute(
            "SELECT context,error_info,result_json FROM tasks JOIN cascade_outbox "
            "ON task_id=parent_task_id WHERE task_id='test'").fetchone()
        assert json.loads(context)["script_test"]["head"]["node_outcomes"] == nodes
        digest = hashlib.sha256(json.dumps(nodes, sort_keys=True, separators=(",", ":")).encode())
        for data in (json.loads(info), json.loads(replay)["error_info"]):
            head = data["script_test"]["head"]
            assert "node_outcomes" not in head
            assert head["node_outcomes_sha256"] == digest.hexdigest()
        db.execute("UPDATE tasks SET error_info=? WHERE task_id='test'",
                   (json.dumps({"script_test": record}),))
    for task in [queue.get_task("test"), *queue.list_tasks(status="completed")]:
        assert task.findings == findings
        for data in (task.context, task.error_info, queue.get_result("test").error_info,
                     queue.get_task_context("test")):
            head = data["script_test"]["head"]
            assert "node_outcomes" not in head
            assert head["failing_ids"] == ["test_two"] and head["counts"] == {"failed": 1}
    assert has_pass(queue, "review", 7, "head", expected=expected(record))
    with sqlite3.connect(queue._db_path) as db:
        assert "node_outcomes" in db.execute("SELECT error_info FROM tasks WHERE task_id='test'").fetchone()[0]
