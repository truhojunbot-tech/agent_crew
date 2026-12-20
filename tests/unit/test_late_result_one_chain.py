"""A late original result and its provider fallback share one review lineage."""

import json

import pytest
from fastapi.testclient import TestClient

from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue, _CEA_SYSTEM_SUCCESSOR_PROVENANCE
from agent_crew.server import create_app
from tests.dispatch_provenance import record_dispatch_provenance


def _prepare(db, fallback_status=None, original_status="failed", owner=None):
    queue = TaskQueue(db)
    queue.enqueue(TaskRequest(task_id="impl-root", task_type="implement",
                              description="work", branch="feature",
                              context={"crew_run_branch": True}))
    assert queue.dequeue(role="implementer")
    record_dispatch_provenance(queue, "impl-root")
    queue.submit_result("impl-root", TaskResult(
        task_id="impl-root", status=original_status, summary="wrapper failed"),
        issue_resubmission="server-token", cascade_owner=owner)
    if fallback_status is not None:
        queue.enqueue(TaskRequest(
            task_id="fallback-impl-root-d1", task_type="implement",
            description="work", branch="feature",
            context={"original_task_id": "impl-root",
                     "fallback_from_task_id": "impl-root", "fallback_chain_depth": 1},
        ), _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
        if fallback_status in ("in_progress", "completed", "failed", "timed_out"):
            assert queue.dequeue(role="implementer")
        if fallback_status in ("completed", "failed", "timed_out"):
            queue.submit_result("fallback-impl-root-d1", TaskResult(
                task_id="fallback-impl-root-d1", status=fallback_status,
                summary="fallback done"))
        if fallback_status == "cancelled":
            assert queue.cancel("fallback-impl-root-d1")
    return queue


def _late_post(db, token=None):
    app = create_app(db, watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app) as client:
        return client.post("/tasks/impl-root/result", json={
            "task_id": "impl-root", "status": "completed", "summary": "original finished",
            "commit": "a" * 40, "executor_binding": {"resubmission_token": token},
        })


@pytest.mark.parametrize("fallback_status", ["pending", "in_progress"])
@pytest.mark.parametrize("original_status", ["failed", "timed_out"])
def test_unfinished_fallback_keeps_ownership(tmp_db, fallback_status, original_status):
    queue = _prepare(tmp_db, fallback_status, original_status)
    before = queue.outbox_get("impl-root")
    response = _late_post(tmp_db, "server-token")
    assert response.status_code == 409, response.text
    assert response.json()["code"] == "SUCCESSOR_OWNS_TASK"
    assert queue.get_task_status("impl-root") == original_status
    assert queue.get_task_status("fallback-impl-root-d1") == fallback_status
    assert queue.outbox_get("impl-root") == before
    assert not [t for t in queue.list_tasks() if t.task_type == "review"]


def test_replaying_lease_never_costs_the_fallback(tmp_db):
    queue = _prepare(tmp_db, "pending", owner="replay")
    for leased in (True, False):
        before = queue.outbox_get("impl-root")
        response = _late_post(tmp_db, "server-token")
        assert queue.get_task_status("fallback-impl-root-d1") == "pending"
        assert response.status_code == 409, response.text
        assert response.json()["code"] == "SUCCESSOR_OWNS_TASK"
        assert queue.outbox_get("impl-root") == before
        if leased:
            assert queue.outbox_mark_applied("impl-root", "replay")


def test_real_transient_retry_keeps_ownership_across_transports(tmp_db):
    from agent_crew.mcp_server import build_mcp_server

    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest("d", "implement", "work"))
    record_dispatch_provenance(queue, "d")
    with TestClient(create_app(tmp_db, watchdog_disabled=True, anomaly_disabled=True)) as client:
        failed = client.post("/tasks/d/result", json=dict(
            task_id="d", status="failed", summary="retry", error_info={"kind": "transient"}))
        assert queue.get_task_context("retry-d-a1")["retry_of"] == "d"
        before = queue.outbox_get("d")
        corrected = dict(task_id="d", status="completed", summary="done", commit="a" * 40,
                         executor_binding={"resubmission_token": failed.json()["resubmission_token"]})
        response = client.post("/tasks/d/result", json=corrected)
        assert response.status_code == 409, response.text
        assert response.json()["code"] == "SUCCESSOR_OWNS_TASK"
    submit = build_mcp_server(tmp_db)._tool_manager._tools["submit_result"].fn
    assert submit(**corrected)["code"] == "SUCCESSOR_OWNS_TASK"
    assert queue.get_task_status("d") == "failed"
    assert queue.get_task_status("retry-d-a1") == "pending"
    assert queue.outbox_get("d") == before
    assert not [t for t in queue.list_tasks() if t.task_type == "review"]


def test_replacement_clears_all_old_refs_and_fences_stale_retry(tmp_db):
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest("d", "implement", "work", context={"coordinator_managed": True}))
    record_dispatch_provenance(queue, "d")
    queue.submit_result("d", TaskResult("d", "failed", "old", branch="old", commit="a" * 40),
                        issue_resubmission="token", result_refs={
                            "result_branch": "old", "result_commit": "a" * 40,
                            "result_artifact": {"kind": "old"}})
    with TestClient(create_app(tmp_db, watchdog_disabled=True, anomaly_disabled=True)) as client:
        response = client.post("/tasks/d/result", json=dict(
            task_id="d", status="completed", summary="new", commit="b" * 40, pr_number=46,
            executor_binding={"resubmission_token": "token"}))
        assert response.status_code == 200, response.text
    stored = queue.get_result("d")
    report = json.loads(queue.outbox_get("d")["result_json"])
    assert stored.branch == report["branch"] == ""
    assert stored.commit == report["commit"] == "b" * 40
    assert not queue.get_task_context("d").get("result_artifact")
    assert stored.producer_agent is None
    # A retry computed from the failed generation must lose if it enqueues second.
    with pytest.raises(ValueError, match="superseded"):
        queue.enqueue(TaskRequest("retry-d-a1", "implement", "retry", context={"retry_of": "d"}),
                      ingress="retry.failed_task",
                      _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
    assert queue.get_task("retry-d-a1") is None
    with pytest.raises(ValueError, match="superseded"):
        queue.enqueue(TaskRequest("fallback-d", "implement", "retry", context={"original_task_id": "d"}),
                      _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
    assert queue.get_task("fallback-d") is None


@pytest.mark.parametrize("fallback_status", ["completed", "failed", "timed_out", "cancelled"])
def test_finished_fallback_keeps_original_failed_and_audits_late_result(tmp_db, fallback_status):
    queue = _prepare(tmp_db, fallback_status)
    replacement = _late_post(tmp_db, "server-token")
    assert replacement.status_code == 409
    assert replacement.json()["code"] == "SUCCESSOR_OWNS_TASK"
    response = _late_post(tmp_db)
    assert response.status_code == 200, response.text
    assert response.json() == {"status": "ignored_late_result",
                               "fallback_task_id": "fallback-impl-root-d1"}
    assert queue.get_task_status("impl-root") == "failed"
    assert queue.get_task_status("fallback-impl-root-d1") == fallback_status
    assert not [t for t in queue.list_tasks() if t.task_type == "review"]
    late = [event for event in queue.get_exec_state("impl-root")["events"]
            if event["event"] == "late_result"]
    assert len(late) == 1
    assert late[0]["summary"] == "original finished"


def test_late_original_without_fallback_requires_a_resubmission_token(tmp_db):
    queue = _prepare(tmp_db)
    response = _late_post(tmp_db)
    assert response.status_code == 409, response.text
    assert "RESULT_CONFLICT" in response.json()["reason"]
    assert queue.get_task_status("impl-root") == "failed"
    assert not [t for t in queue.list_tasks() if t.task_type == "review"]


def test_invalid_resubmission_cannot_cancel_fallback(tmp_db):
    queue = _prepare(tmp_db, "pending")
    response = _late_post(tmp_db, "wrong")
    assert response.status_code == 409, response.text
    assert queue.get_task_status("fallback-impl-root-d1") == "pending"
    assert queue.get_task_status("impl-root") == "failed"
