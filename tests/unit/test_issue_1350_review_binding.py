"""#1350: a PR suite certifies only its own review, even on a shared head."""

import pytest
from fastapi.testclient import TestClient

from agent_crew import github, pipeline, script_tester
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import StaleTestReviewError, TaskQueue
from agent_crew.server import create_app
from tests.dispatch_provenance import record_dispatch_provenance

HEAD = "a" * 40
PR = {"pr_number": 1350, "reviewed_sha": HEAD, "repo": "owner/repo", "risk_tier": 1}
HEADERS = {"X-Agent-Crew-Project": "project"}


def _approve(queue, task_id):
    queue.enqueue(TaskRequest(task_id, "review", "review", branch="fix/1350", project="project",
                              context={**PR, "prev_task_id": "impl", "allow_duplicate_review": True}))
    queue.submit_result(task_id, TaskResult(task_id, "completed", "approved",
                                            verdict="approve", pr_number=1350))
    queue.record_attribution(task_id, agent="chatgpt", task_type="review")


@pytest.fixture
def queue(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    queue.enqueue(TaskRequest("impl", "implement", "work", branch="fix/1350", project="project"))
    queue.submit_result("impl", TaskResult("impl", "completed", "done"))
    queue.record_attribution("impl", agent="codex", task_type="implement")
    _approve(queue, "first")
    _approve(queue, "latest")
    return queue


def _client(queue, notices):
    return TestClient(create_app(
        queue.db_path, project="project", pane_map={}, watchdog_disabled=True,
        anomaly_disabled=True, coordinator_notify_fn=lambda msg: notices.append(msg) or True))


def _suite(prev, **extra):
    return TaskRequest("suite", "test", "test", branch="fix/1350", project="project",
                       context={**PR, "prev_task_id": prev, **extra})


@pytest.mark.parametrize("override", [False, True])
def test_stale_review_refused_before_reserving_head(queue, override):
    with _client(queue, []) as client:
        response = client.post("/tasks", headers=HEADERS,
                               json=vars(_suite("first", allow_duplicate_review=override)))
        assert response.status_code == 409, response.text
        detail = response.json()["detail"]
        assert detail["error"] == "TEST_PREV_NOT_LATEST_REVIEW"
        assert detail["latest_review_task_id"] == "latest"
        assert queue.get_task("suite") is None
        assert client.post("/tasks", headers=HEADERS, json=vars(_suite("latest"))).status_code == 201


def test_review_completed_between_precheck_and_insert(queue, monkeypatch):
    precheck = queue._admission_precheck

    def race(conn, task, *args, **kwargs):
        snapshot = precheck(conn, task, *args, **kwargs)
        if task.task_type == "test":
            _approve(queue, "newer")
        return snapshot

    monkeypatch.setattr(queue, "_admission_precheck", race)
    monkeypatch.setattr("agent_crew.queue._ADMISSION_SNAPSHOT_ATTEMPTS", 1)
    with pytest.raises(StaleTestReviewError, match="newer"):
        queue.enqueue(_suite("latest"))
    assert queue.get_task("suite") is None


def test_stale_cascade_records_typed_refusal(queue):
    notices = []
    assert pipeline.auto_enqueue_test(
        queue, "first", pr_state_fn=lambda pr: "open",
        coordinator_notify_fn=lambda message: notices.append(message) or True) is None
    assert queue.get_task_context("first")["lineage_terminal_reason"] == (
        "successor_refused: TEST_PREV_NOT_LATEST_REVIEW")
    assert len(notices) == 1 and "latest" in notices[0]


@pytest.mark.parametrize("prev,pr", [("first", None), ("impl", 1350)])
def test_unbound_test_is_unaffected(queue, prev, pr):
    assert queue.enqueue(_suite(prev, pr_number=pr)) == "suite"


@pytest.mark.parametrize("superseded", [False, True])
def test_pass_respects_original_review_binding(queue, monkeypatch, superseded):
    monkeypatch.setenv(script_tester.RECEIPT_ROLLBACK_ENV, "1")
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    monkeypatch.setattr("agent_crew.conformance_gate._conformance_gate_allows_merge",
                        lambda *a, **k: True)
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: HEAD)
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: "open")
    monkeypatch.setattr(github, "pr_label_names", lambda *a, **k: set())
    monkeypatch.setattr(github, "head_checks_state", lambda *a: ("green", ""))
    monkeypatch.setattr(github, "independent_review_succeeded", lambda *a, **k: True)
    calls, notices = [], []
    monkeypatch.setattr(github, "publish_independent_review_status",
                        lambda *a, **k: calls.append(a[2]) or True)
    monkeypatch.setattr(github, "merge_pr", lambda *a, **k: calls.append("merge") or True)
    queue.enqueue(_suite("latest"))
    record_dispatch_provenance(queue, "suite")
    if superseded:
        _approve(queue, "newer")
    with _client(queue, notices) as client:
        response = client.post("/tasks/suite/result", headers=HEADERS, json={
            "task_id": "suite", "status": "completed", "summary": "PASS", "pr_number": 1350,
            "error_info": {"script_test": {"outcome": "PASSED", "head_sha": HEAD}}})
        assert response.status_code == 200, response.text
        assert client.post("/admin/replay-suppressed").status_code == 200
    assert queue.get_task("suite").status == "completed"
    assert queue.outbox_get("suite")["state"] == "applied"
    gate = queue.get_task_context("impl").get("merge_test_gate")
    if not superseded:
        assert calls == ["latest", "merge"]
        assert gate is None
        return
    assert calls == []
    assert gate and "latest completed review is newer" in gate["error"]
    assert gate["stage"] == "independent_review_for_head"
    assert gate["review_task_id"] == "latest"
    assert gate["test_task_id"] == "suite" and gate["replay_owed"] is False
    assert queue.get_task("impl").status == "needs_human"
    assert len(notices) == 1 and "newer" in notices[0]
    assert "kind=merge_review_refused" in notices[0]
    assert queue.external_op_get("merge:pr:1350")["attempt"] == 1
