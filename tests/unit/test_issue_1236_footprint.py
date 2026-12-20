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
from tests.unit.test_issue_1100_publication_boundary import _http_case, STRICT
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


@pytest.mark.parametrize("case", ["approve", "request_changes", "same_provider", "missing",
                                  "cycle", "missing_parent"])
def test_merge(merge_case, monkeypatch, filtered, case):
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    queue, app, head, merges, _ = merge_case
    monkeypatch.setattr(github, "independent_review_for_head", independent)
    monkeypatch.setattr(conformance_gate, "test_pass_for_head", has_pass)
    monkeypatch.setattr(TaskQueue, "get_attribution", lambda self, key: {
        "agent": "claude" if key == "review-959" and case != "same_provider" else "codex"})
    if case in ("cycle", "missing_parent"):
        queue.patch_context("impl-959", {"prev_task_id": "review-959" if case == "cycle" else "absent"})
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
    if case in ("cycle", "missing_parent"):
        assert "lineage unresolved" in queue.external_op_get("merge:pr:959")["last_error"]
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
    queue.submit_result("review", TaskResult("review", "completed", "approved",
                                             verdict="approve", pr_number=7))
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
    result = TaskResult("test", "completed", "done", pr_number=7,
                        findings=findings, error_info={"script_test": record})

    def abort(*args):
        raise RuntimeError("rollback")

    with pytest.raises(RuntimeError, match="rollback"):
        queue.submit_result("test", result, before_commit=abort)
    assert "script_test" not in queue.get_task_context("test")
    assert queue.get_result("test") is None and queue.outbox_get("test") is None
    queue.submit_result("test", result)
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
    assert queue.get_task("test").context["script_test"]["head"]["node_outcomes"] == nodes
    listed = next(t for t in queue.list_tasks(status="completed") if t.task_id == "test")
    for task in [queue.get_task("test", compact=True), listed]:
        assert task.findings == findings
        for data in (task.context, task.error_info, queue.get_result("test", compact=True).error_info,
                     queue.get_task_context("test", compact=True)):
            head = data["script_test"]["head"]
            assert "node_outcomes" not in head
            assert head["failing_ids"] == ["test_two"] and head["counts"] == {"failed": 1}
    assert has_pass(queue, "review", 7, "head", expected=expected(record))
    with sqlite3.connect(queue._db_path) as db:
        assert "node_outcomes" in db.execute("SELECT error_info FROM tasks WHERE task_id='test'").fetchone()[0]


@pytest.mark.parametrize("location", ["context", "error_info", "both"])
def test_historical_detail(merge_case, location):
    queue, app, _, _, _ = merge_case
    nodes = {"a": "passed", "b": "skipped", "c": "failed"}
    with TestClient(app) as client:
        with sqlite3.connect(queue._db_path) as db:
            ctx = queue.get_task_context("test-959")
            info = {}
            for key, obj in (("context", ctx), ("error_info", info)):
                head = {"failing_ids": ["c"], "counts": {"failed": 1}}
                if location in (key, "both"):
                    head["node_outcomes"] = nodes
                obj["script_test"] = {"head": head}
            db.execute("UPDATE tasks SET context=?,error_info=?,status='completed' "
                       "WHERE task_id='test-959'", (json.dumps(ctx), json.dumps(info)))
        response = client.get("/tasks/test-959", headers={"X-Agent-Crew-Project": "project"})
        assert response.status_code == 200
        detail = response.json()
        assert detail["context"] == queue.get_task_context("test-959") == ctx
        assert detail["error_info"] == queue.get_result("test-959").error_info == info
        projected = next(t for t in queue.list_tasks("completed") if t.task_id == "test-959")
        for data in (projected.context, projected.error_info):
            assert data["script_test"]["head"] == {"failing_ids": ["c"], "counts": {"failed": 1}}


@pytest.mark.parametrize("quarantined", ["review-959", "impl-959"])
@pytest.mark.parametrize("replay", [False, True])
def test_quarantined_merge(merge_case, monkeypatch, filtered, quarantined, replay, run_case):
    from agent_crew.queue import MalformedStoredRow
    from tests.unit.test_issue_959_replay_merge import _resume

    queue, app, head, merges, _ = merge_case
    published = []
    monkeypatch.setattr(github, "publish_independent_review_status",
                        lambda *a, **kw: published.append(True) or True)
    monkeypatch.setattr(conformance_gate, "test_pass_for_head", has_pass)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    record_dispatch_provenance(queue, "test-959")
    record = run_case(green)
    from agent_crew import script_tester
    record["head_sha"] = record["receipt"]["head_sha"] = head["sha"]
    record["receipt"]["digest"] = script_tester._receipt_digest(
        {k: v for k, v in record["receipt"].items() if k != "digest"})
    assert not script_tester.validate_receipt(record, expected(record))
    queue.enqueue(TaskRequest("unrelated", "test", "other", branch="elsewhere",
                              context={"prev_task_id": "other-review", "pr_number": 7,
                                       "reviewed_sha": "head"}))
    queue.submit_result("unrelated", TaskResult("unrelated", "completed", "done",
                                                pr_number=7, error_info={"script_test": record}))
    record["head"]["node_outcomes"] = {"a": "passed"}
    with TestClient(app) as client:
        if replay:
            queue.set_stop_epoch(True)
        with sqlite3.connect(queue._db_path) as db:
            db.execute("UPDATE tasks SET quarantine_field='context' WHERE task_id=?", (quarantined,))
        with pytest.raises(MalformedStoredRow):
            queue.get_task(quarantined)
        response = client.post("/tasks/test-959/result", json={
            "task_id": "test-959", "status": "completed", "summary": "PASS", "pr_number": 959,
            "error_info": {"script_test": record},
        }, headers={"X-Agent-Crew-Project": "project"})
        assert response.status_code == 200
        if replay:
            assert queue.outbox_get("test-959")["state"] == "pending"
            _resume(queue)
            assert client.post("/admin/replay-suppressed").status_code == 200
        op = queue.external_op_get("merge:pr:959")
        assert op["state"] == "failed" and "lineage unresolved" in op["last_error"]
        assert not merges and not published
        assert queue.outbox_get("test-959")["state"] == "applied"
        detail = client.get("/tasks/test-959", headers={"X-Agent-Crew-Project": "project"}).json()
        assert detail["context"]["script_test"]["head"]["node_outcomes"] == {"a": "passed"}
        assert "node_outcomes" not in detail["error_info"]["script_test"]["head"]
        assert detail["error_info"]["script_test"]["receipt"] == record["receipt"]
        if quarantined == "review-959":
            refusal = {}
            monkeypatch.delenv("AGENT_CREW_SUITE_RECEIPT_ROLLBACK")
            assert not has_pass(queue, quarantined, 959, head["sha"],
                                expected=expected(record), refusal=refusal)
            assert refusal["reason"] == "receipt_missing"


def test_independent_approval_with_matching_receipt(merge_case, run_case, filtered, monkeypatch):
    monkeypatch.setattr(github, "independent_review_for_head", independent)
    monkeypatch.setattr(TaskQueue, "get_attribution", lambda self, key: {
        "agent": "claude" if key == "review-959" else "codex"})
    _, calls, _ = _http_case(merge_case, run_case, monkeypatch, lambda: STRICT)
    assert sum("state=success" in call for call in calls) == 1
    assert sum(call[:3] == ["gh", "pr", "merge"] for call in calls) == 1
