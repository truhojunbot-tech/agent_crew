"""#1350: a PR suite certifies only its own review, even on a shared head."""

import re
import threading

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


def _review(queue, task_id, verdict="approve"):
    queue.enqueue(TaskRequest(task_id, "review", "review", branch="fix/1350", project="project",
                              context={**PR, "prev_task_id": "impl", "allow_duplicate_review": True}))
    queue.submit_result(task_id, TaskResult(task_id, "completed", verdict,
                                            verdict=verdict, pr_number=1350))
    queue.record_attribution(task_id, agent="chatgpt", task_type="review")


@pytest.fixture
def queue(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    queue.enqueue(TaskRequest("impl", "implement", "work", branch="fix/1350", project="project"))
    queue.submit_result("impl", TaskResult("impl", "completed", "done"))
    queue.record_attribution("impl", agent="codex", task_type="implement")
    _review(queue, "first")
    _review(queue, "latest")
    return queue


def _client(queue, notices):
    return TestClient(create_app(
        queue.db_path, project="project", pane_map={}, watchdog_disabled=True,
        anomaly_disabled=True, coordinator_notify_fn=lambda msg: notices.append(msg) or True))


def _suite(prev, task_id="suite", **extra):
    return TaskRequest(task_id, "test", "test", branch="fix/1350", project="project",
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
            _review(queue, "newer")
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


@pytest.fixture
def merge_calls(monkeypatch):
    monkeypatch.setenv(script_tester.RECEIPT_ROLLBACK_ENV, "1")
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    monkeypatch.setattr("agent_crew.conformance_gate._conformance_gate_allows_merge",
                        lambda *a, **k: True)
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: HEAD)
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: "open")
    monkeypatch.setattr(github, "pr_label_names", lambda *a, **k: set())
    monkeypatch.setattr(github, "head_checks_state", lambda *a: ("green", ""))
    monkeypatch.setattr(github, "independent_review_succeeded", lambda *a, **k: True)
    calls = []
    monkeypatch.setattr(github, "publish_independent_review_status",
                        lambda *a, **k: calls.append(a[2]) or True)
    monkeypatch.setattr(github, "merge_pr", lambda *a, **k: calls.append("merge") or True)
    return calls


def _pass(client, queue, task_id="suite", record=None):
    record_dispatch_provenance(queue, task_id)
    response = client.post(f"/tasks/{task_id}/result", headers=HEADERS, json={
        "task_id": task_id, "status": "completed", "summary": "PASS", "pr_number": 1350,
        "error_info": {"script_test": record or {"outcome": "PASSED", "head_sha": HEAD}}})
    assert response.status_code == 200, response.text


@pytest.mark.parametrize("superseded", [False, True])
def test_pass_respects_original_review_binding(queue, merge_calls, superseded):
    calls, notices = merge_calls, []
    queue.enqueue(_suite("latest"))
    if superseded:
        _review(queue, "newer")
    with _client(queue, notices) as client:
        _pass(client, queue)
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


def test_pending_review_without_completed_review_is_refused(queue):
    queue.enqueue(TaskRequest("pending", "review", "review", project="project",
                              context={**PR, "pr_number": 1351}))
    with _client(queue, []) as client:
        response = client.post("/tasks", headers=HEADERS,
                               json=vars(_suite("pending", pr_number=1351)))
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["error"] == "TEST_PREV_NOT_LATEST_REVIEW"
    assert detail["latest_review_task_id"] is None
    assert "no completed review" in detail["reason"]
    assert queue.get_task("suite") is None


def test_two_refusals_keep_both_passes_and_notices(queue, merge_calls):
    notices = []
    with _client(queue, notices) as client:
        for test, review, replacement in (("suite", "latest", "r3"), ("again", "r3", "r4")):
            queue.enqueue(_suite(review, test, allow_duplicate_review=True))
            _review(queue, replacement)
            _pass(client, queue, test)
            for _ in range(2):
                assert client.post("/admin/replay-suppressed").status_code == 200
    assert merge_calls == []
    assert len(notices) == 2
    for target, test, review, replacement, notice in (
            ("impl", "suite", "latest", "r3", notices[0]),
            ("again", "again", "r3", "r4", notices[1])):
        gate = queue.get_task_context(target)["merge_test_gate"]
        assert (gate["test_task_id"], gate["review_task_id"]) == (test, review)
        assert gate["error"] == f"latest completed review is {replacement}"
        assert f"task={target} kind=merge_review_refused" in notice
        assert gate["error"] in notice
        assert f"test_task_id={test} review_task_id={review}" in notice
        assert queue.get_task(test).status == "completed"


BASE = "b" * 40
MOVED = "c" * 40


@pytest.fixture
def receipt(merge_calls, monkeypatch):
    monkeypatch.delenv(script_tester.RECEIPT_ROLLBACK_ENV)
    inputs = {"head_sha": HEAD, "base_sha": BASE, "tree_hash": "tree",
              "suite_command": "pytest", "env_fingerprint": "env"}
    payload = {**inputs, "version": 1, "outcome": "PASSED",
               "counts": {"passed": 1, "failed": 0, "new_failures": 0}}
    record = {"head_sha": HEAD, "outcome": "PASSED",
              "receipt": {**payload, "digest": script_tester._receipt_digest(payload)}}
    assert not script_tester.validate_receipt(record, inputs)
    monkeypatch.setattr(script_tester, "pr_base_branch", lambda *a: "main")
    monkeypatch.setattr(script_tester, "resolve_refs", lambda *a, **kw: (inputs["base_sha"], HEAD))
    monkeypatch.setattr(script_tester, "expected_receipt", lambda *a: inputs)
    monkeypatch.setattr(github, "receipt_destination", lambda *a: {"reason": ""})
    monkeypatch.setattr(github, "receipt_boundary", lambda *a: {"reason": ""})
    monkeypatch.setattr(github, "defer_receipt_publication",
                        lambda *a: {"invalidation_published": True})
    return record, inputs


def test_base_moved_before_validation(queue, merge_calls, receipt):
    record, inputs = receipt
    inputs["base_sha"] = MOVED
    notices = []
    queue.enqueue(_suite("latest"))
    with _client(queue, notices) as client:
        _pass(client, queue, record=record)
        assert client.post("/admin/replay-suppressed").status_code == 200
    assert merge_calls == []
    ctx = queue.get_task_context("impl")
    assert ctx["receipt_status_invalidation"]["invalidation_published"]
    gate = ctx["merge_test_gate"]
    assert BASE in gate["error"] and MOVED in gate["error"]
    assert (gate["tested_base_sha"], gate["current_base_sha"]) == (BASE, MOVED)
    assert (gate["test_task_id"], gate["review_task_id"], gate["head_sha"]) == (
        "suite", "latest", HEAD)
    assert len(notices) == 1 and BASE in notices[0] and MOVED in notices[0]


@pytest.mark.parametrize("change", ["request_changes", "approve", "base_changed"])
def test_ci_recheck_keeps_original_pass(queue, merge_calls, receipt, monkeypatch, change):
    record, inputs = receipt
    notices, checked = [], threading.Event()
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "0.02")
    monkeypatch.setattr("agent_crew.server._pipeline_reresolve_pending_rounds_caps",
                        lambda *a, **k: None)
    monkeypatch.setattr(TaskQueue, "dequeue", lambda *a, **k: None)
    monkeypatch.setattr(TaskQueue, "dequeue_discuss_for_agent", lambda *a, **k: None)
    monkeypatch.setattr(github, "head_checks_state", lambda *a: ("pending", "unit"))
    scan = TaskQueue.pending_ci_merge_ops

    def observe(self):
        ops = scan(self)
        op = self.external_op_get("merge:pr:1350")
        if op and op["state"] == "failed":
            checked.set()
        return ops

    monkeypatch.setattr(TaskQueue, "pending_ci_merge_ops", observe)
    queue.enqueue(_suite("latest"))
    with _client(queue, notices) as client:
        _pass(client, queue, record=record)
        op, = queue.pending_ci_merge_ops()
        assert queue.outbox_get("suite")["state"] == "applied"
        assert notices == []
        if change == "base_changed":
            inputs["base_sha"] = MOVED
        else:
            _review(queue, "newer", change)
        op["last_error"] = re.sub(r"checked=[0-9.]+", "checked=0", op["last_error"])
        queue.external_op_mark(op["op_key"], "reserved", last_error=op["last_error"])
        assert checked.wait(10)
        assert client.post("/admin/replay-suppressed").status_code == 200
    assert merge_calls == ["latest"]
    # A duplicate recheck cannot consume the same pending receipt twice.
    assert queue.finish_test_merge(
        "suite", "", outcome="refused", cap=3, ci_op=op, implement_id="impl",
        failure={"stage": "recheck", "error": "duplicate"}) == (False, None)
    gate = queue.get_task_context("impl")["merge_test_gate"]
    assert len(notices) == 1
    if change == "base_changed":
        assert gate["current_base_sha"] == MOVED
        assert BASE in gate["error"] and MOVED in gate["error"]
        assert "kind=merge_test_pass_missing" in notices[0]
    else:
        assert gate["error"] == "latest completed review is newer"
        assert "kind=merge_review_refused" in notices[0]
    assert (gate["test_task_id"], gate["review_task_id"], gate["head_sha"],
            gate["tested_base_sha"]) == ("suite", "latest", HEAD, BASE)
    assert queue.outbox_get("suite")["state"] == "applied"
    assert queue.external_op_get("merge:pr:1350")["attempt"] == 1
