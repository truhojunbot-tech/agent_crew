"""A script test that could not start needs producer evidence for a grant."""

from dataclasses import asdict

import pytest
from fastapi.testclient import TestClient

from agent_crew.lineage_human_gate import LineageHumanGateError
from agent_crew.queue import TaskQueue
from agent_crew.script_tester import record_to_result
from tests.dispatch_provenance import record_dispatch_provenance
from tests.unit.test_issue_854_auto_rebase_on_conflict import (
    HEAD_1,
    PR,
    _app,
    _conflict,
    _refusals,
)
from tests.unit.test_issue_854_auto_rebase_on_conflict import harness as rebase_harness
from tests.unit.test_issue_1081cr_lineage_admission import extra
from tests.unit.test_issue_1216_supersede_rca_gate import corrective

TEST = "test-original"
harness = rebase_harness


def deferred(**fields):
    return record_to_result(TEST, {
        "outcome": "DEFERRED", "reason": "host_suite_contended",
        "host_suite_resume_count": 1, "head_sha": HEAD_1, **fields,
    }, PR)


def grant(correct=False):
    request = (corrective(parent=TEST, model_escalation={"claude": "claude-fable-5-1"})
               if correct else extra("technical", TEST))
    request.context.update(repo="owner/repo", issue=854, pr_number=PR)
    auth = request.context["technical_extra_round"]
    auth.update(issue="owner/repo#854")
    auth["failure_rca"]["evidence_ref"] = TEST
    return request


def assert_receipt(queue, code):
    terminal = f"successor_refused: test_not_run:{code}"
    assert _refusals(queue) == [terminal]
    assert queue.get_task(TEST).context["lineage_terminal_reason"] == terminal
    event, = [e for e in queue.get_exec_state(TEST)["events"] if e["event"] == "successor_refused"]
    assert event["reason_code"] == code
    return event


@pytest.mark.parametrize("code", [
    "rebase_disabled", "rebase_round_used", "rebase_head_unverified",
    "rebase_unsafe_lineage", "pr_base_unknown", "pr_not_open", "head_moved",
    "rebase_id_conflict", "rebase_enqueue_failed",
])
def test_conflict_without_rebase(harness, monkeypatch, code):
    client, queue, notices, head = harness
    source = HEAD_1
    if code == "rebase_disabled":
        monkeypatch.setenv("AGENT_CREW_AUTO_REBASE_ON_CONFLICT", "0")
    elif code == "rebase_round_used":
        queue.merge_task_context(TEST, {"auto_rebase_of": "previous"})
    elif code == "rebase_head_unverified":
        source = ""
    elif code == "rebase_unsafe_lineage":
        queue.merge_task_context(TEST, {"issue": None})
    elif code == "pr_base_unknown":
        monkeypatch.setattr("agent_crew.script_tester.pr_base_branch", lambda *a, **kw: "")
    elif code == "pr_not_open":
        monkeypatch.setattr("agent_crew.github.pr_state", lambda *a, **kw: "closed")
    elif code == "head_moved":
        head["sha"] = "b" * 40
    elif code == "rebase_id_conflict":
        original = TaskQueue.get_task

        def collision(self, name, **kwargs):
            return original(self, TEST if name == f"rebase-pr{PR}-{HEAD_1}" else name, **kwargs)

        monkeypatch.setattr(TaskQueue, "get_task", collision)
    elif code == "rebase_enqueue_failed":
        def fail(*args, **kwargs):
            raise RuntimeError("enqueue interrupted")
        monkeypatch.setattr(TaskQueue, "enqueue", fail)
    for _ in range(2):
        record_dispatch_provenance(queue, TEST)
        assert _conflict(client, head=source).status_code == 200
    assert_receipt(queue, code)
    assert not queue.has_successor(TEST)
    assert len(notices) == 1 and "reason_code=script_test_merge_conflict" in notices[0]
    if code == "rebase_disabled":
        assert queue.enqueue(grant()) == "technical"


def test_deferral_releases_slot_and_allows_corrective_round(harness):
    client, queue, notices, _ = harness
    assert queue.dequeue(role="tester", agent="codex").task_id == TEST
    record_dispatch_provenance(queue, TEST)
    response = client.post(f"/tasks/{TEST}/result", json=asdict(deferred()))
    assert response.status_code == 200, response.text
    assert queue.get_task(TEST).status == "needs_human"
    assert queue.get_exec_state(TEST)["lease_owner"] is None
    assert not queue.has_successor(TEST)
    assert_receipt(queue, "host_suite_contended")
    assert len(notices) == 1 and "reason_code=host_suite_contended" in notices[0]
    assert queue.enqueue(grant(correct=True)) == "corr"


def test_deferral_with_new_failures_is_not_grant_evidence(harness):
    client, queue, _, _ = harness
    record_dispatch_provenance(queue, TEST)
    result = deferred(new_failures=["test_regression"])
    assert client.post(f"/tasks/{TEST}/result", json=asdict(result)).status_code == 200
    assert not _refusals(queue)


@pytest.mark.parametrize("conflict", [True, False])
def test_interrupted_writer_holds_until_replay(harness, monkeypatch, conflict):
    client, queue, notices, _ = harness
    monkeypatch.setenv("AGENT_CREW_AUTO_REBASE_ON_CONFLICT", "0")
    record_dispatch_provenance(queue, TEST)

    def interrupted(*a, **kw):
        raise RuntimeError("interrupted before receipt")

    with monkeypatch.context() as patch:
        patch.setattr(TaskQueue, "record_successor_refusal", interrupted)
        resp = (_conflict(client) if conflict else
                client.post(f"/tasks/{TEST}/result", json=asdict(deferred())))
        assert resp.status_code == 503 and "HOLD" in resp.text
        assert queue.outbox_get(TEST)["state"] == "pending"
        assert not _refusals(queue) and not notices
        with pytest.raises(LineageHumanGateError, match="REFUSAL_RECEIPT_MISSING|durable_refusal_required"):
            queue.enqueue(grant())
    assert client.post("/admin/replay-suppressed").json()["replayed"] == [TEST]
    assert_receipt(queue, "rebase_disabled" if conflict else "host_suite_contended")
    assert queue.enqueue(grant()) == "technical"


@pytest.mark.parametrize("record", [{}, {"head": {"exit_code": 1, "failing_ids": ["test_x"]}}])
def test_restart_backfills_applied_result_once_through_producer(harness, monkeypatch, record):
    _, queue, notices, _ = harness
    queue.submit_result(TEST, deferred(**record))
    assert queue.outbox_get(TEST)["state"] == "applied"
    assert not _refusals(queue)
    called = []
    original = TaskQueue.record_successor_refusal

    def track(self, task_id, reason, **kwargs):
        called.append((task_id, reason))
        return original(self, task_id, reason, **kwargs)

    monkeypatch.setattr(TaskQueue, "record_successor_refusal", track)
    for _ in range(2):
        with TestClient(_app(queue.db_path, notices)):
            pass
    assert called == [(TEST, "test_not_run:host_suite_contended")]
    assert assert_receipt(queue, "host_suite_contended")["backfill"]
    assert queue.enqueue(grant(correct=True)) == "corr"


def test_replay_after_receipt_does_not_reconsider_rebase(harness, monkeypatch):
    client, queue, notices, _ = harness
    record_dispatch_provenance(queue, TEST)
    with monkeypatch.context() as patch:
        patch.setenv("AGENT_CREW_AUTO_REBASE_ON_CONFLICT", "0")
        patch.setattr(TaskQueue, "outbox_mark_applied", lambda *args: False)
        assert _conflict(client).status_code == 503
    assert client.post("/admin/replay-suppressed").json()["replayed"] == [TEST]
    assert_receipt(queue, "rebase_disabled")
    assert len(notices) == 1 and not queue.has_successor(TEST)


def test_refusal_marker_without_producer_event_cannot_admit(harness):
    _, queue, _, _ = harness
    queue.submit_result(TEST, deferred())
    queue.merge_task_context(TEST, {
        "lineage_terminal_reason": "successor_refused: test_not_run:host_suite_contended",
    })
    with pytest.raises(LineageHumanGateError, match="durable_refusal_required"):
        queue.enqueue(grant(correct=True))


def test_restart_skips_existing_rebase(harness):
    client, queue, notices, _ = harness
    record_dispatch_provenance(queue, TEST)
    assert _conflict(client).status_code == 200
    assert queue.has_successor(TEST)
    with TestClient(_app(queue.db_path, notices)):
        assert not _refusals(queue)
    assert not notices
