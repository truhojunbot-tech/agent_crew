"""#1394: an applied cascade is not proof that the review reached GitHub."""
import logging
import threading
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from agent_crew import github
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.dispatch_provenance import record_dispatch_provenance


HEAD = "a" * 40
TASK = "review-1394"
KEY = f"comment:review:{TASK}"
REPO = "example/reviews"


@pytest.fixture
def harness(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setattr(github, "pr_head_sha", Mock(return_value=HEAD))
    monkeypatch.setattr(github, "pr_state", Mock(return_value="open"))
    monkeypatch.setattr(github, "pr_has_comment_containing", Mock(return_value=False))
    monkeypatch.setattr(github, "post_review_comment", Mock(return_value=True))
    app = create_app(tmp_db, pane_map={}, push_fn=lambda *a, **k: None,
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app) as client:
        yield TaskQueue(tmp_db), app, client


def review(queue, task_id=TASK, number=1394):
    queue.enqueue(TaskRequest(task_id, "review", "Review the changes", branch="agent/recovery",
                              context={"pr_number": number, "reviewed_sha": HEAD,
                                       "repo": REPO, "no_tester": True}))
    record_dispatch_provenance(queue, task_id, agent="gemini")
    return TaskResult(task_id, "completed", "The implementation handles the reported case.",
                      verdict="approve", pr_number=number, files_reviewed=["example.py"])


def test_reserve_error_then_exactly_one_publication(harness, monkeypatch, caplog):
    queue, app, client = harness
    result = review(queue)
    with monkeypatch.context() as patch:
        patch.setattr(TaskQueue, "external_op_reserve", Mock(return_value={
            "admitted": False, "state": "error", "reserved": False, "locked": True}))
        response = client.post(f"/tasks/{TASK}/result", json=vars(result))
    assert response.status_code == 200, response.text
    assert queue.outbox_get(TASK)["state"] == "applied"
    op = queue.external_op_get(KEY)
    assert op and op["state"] == "failed" and op["last_error"]
    assert "review comment reserve error" in caplog.text
    assert "STOP admission" not in caplog.text
    github.post_review_comment.assert_not_called()

    app.state.reconcile_review_comments()
    app.state.reconcile_review_comments()
    github.pr_has_comment_containing.assert_called_once_with(1394, f"task: {TASK}", repo=REPO)
    github.post_review_comment.assert_called_once_with(
        pr_number=1394, repo=REPO, task_id=TASK, reviewer="gemini", verdict="approve",
        summary=result.summary, findings=[], files_reviewed=["example.py"], reviewed_head_sha=HEAD)
    assert queue.external_op_get(KEY)["state"] == "done"


@pytest.mark.parametrize("marker", [True, False, None])
def test_applied_review_without_receipt_checks_marker_first(harness, marker):
    queue, app, _ = harness
    queue.submit_result(TASK, review(queue))
    assert queue.external_op_get(KEY) is None
    github.pr_has_comment_containing.return_value = marker
    app.state.reconcile_review_comments()
    assert github.pr_has_comment_containing.called
    assert github.post_review_comment.call_count == int(marker is False)
    assert ((queue.external_op_get(KEY) or {}).get("state") == "done") == (marker is not None)


def test_stop_between_marker_and_reservation(harness, caplog):
    queue, app, _ = harness
    queue.submit_result(TASK, review(queue))

    def stop(*args, **kwargs):
        queue.set_stop_epoch(True, incident="race")
        return False

    github.pr_has_comment_containing.side_effect = stop
    with caplog.at_level(logging.WARNING):
        app.state.reconcile_review_comments()
    assert "STOP admission" in caplog.text
    assert "reserve error" not in caplog.text
    assert queue.external_op_get(KEY) is None
    github.post_review_comment.assert_not_called()


@pytest.mark.parametrize("state,head", [("closed", HEAD), ("unknown", HEAD),
                                        ("open", "b" * 40), ("open", "")])
def test_recovery_does_not_publish_on_closed_stale_or_unknown_pr(harness, state, head):
    queue, app, _ = harness
    queue.submit_result(TASK, review(queue))
    github.pr_state.return_value = state
    github.pr_head_sha.return_value = head
    app.state.reconcile_review_comments()
    github.post_review_comment.assert_not_called()


def test_recovery_is_bounded_and_unknown_marker_does_not_starve_older_rows(harness):
    queue, app, _ = harness
    for i in range(3):
        task_id = f"{TASK}-{i}"
        queue.submit_result(task_id, review(queue, task_id, 1394 + i))
    github.pr_has_comment_containing.return_value = None
    app.state.reconcile_review_comments(limit=2)
    assert github.pr_has_comment_containing.call_count == 2
    app.state.reconcile_review_comments(limit=2)
    assert len({c.args[0] for c in github.pr_has_comment_containing.call_args_list}) == 3
    github.post_review_comment.assert_not_called()


def test_failed_post_then_remote_success_is_reconciled(harness):
    queue, app, client = harness
    result = review(queue)
    github.post_review_comment.return_value = False
    assert client.post(f"/tasks/{TASK}/result", json=vars(result)).status_code == 200
    assert queue.external_op_get(KEY)["state"] == "failed"

    # gh timed out, but GitHub accepted the comment.
    github.pr_has_comment_containing.return_value = True
    app.state.reconcile_review_comments()
    github.post_review_comment.assert_called_once()
    assert queue.external_op_get(KEY)["state"] == "done"


def test_recovery_cannot_steal_a_live_publication_after_marker_read(harness):
    queue, app, _ = harness
    queue.submit_result(TASK, review(queue))

    def reserve_during_lookup(*args, **kwargs):
        assert queue.external_op_reserve(KEY, 1394)["claimed"]
        return False

    github.pr_has_comment_containing.side_effect = reserve_during_lookup
    app.state.reconcile_review_comments()
    assert queue.external_op_get(KEY)["state"] == "reserved"
    github.post_review_comment.assert_not_called()


def test_failed_recovery_checks_for_remote_success_before_retiring(harness):
    queue, app, _ = harness
    queue.submit_result(TASK, review(queue))
    github.post_review_comment.return_value = False
    app.state.reconcile_review_comments()
    github.post_review_comment.assert_called_once()
    assert queue.external_op_get(KEY)["state"] == "failed"
    github.pr_has_comment_containing.return_value = True
    app.state.reconcile_review_comments()
    github.post_review_comment.assert_called_once()
    assert queue.external_op_get(KEY)["state"] == "done"


def test_stop_active_preserves_failed_receipt(harness):
    queue, app, _ = harness
    queue.submit_result(TASK, review(queue))
    queue.record_review_reserve_error(KEY, 1394, "database is locked")
    queue.set_stop_epoch(True, incident="paused")
    app.state.reconcile_review_comments()
    github.pr_has_comment_containing.assert_not_called()
    github.post_review_comment.assert_not_called()
    assert queue.external_op_get(KEY)["state"] == "failed"


def test_server_sweeps_stored_reviews_after_restart(harness, tmp_db):
    queue, _, _ = harness
    queue.submit_result(TASK, review(queue))
    posted = threading.Event()
    github.post_review_comment.side_effect = lambda **kw: posted.set() or True
    app = create_app(tmp_db, pane_map={}, push_fn=lambda *a, **k: None,
                     watchdog_interval=0.1, watchdog_disabled=False, anomaly_disabled=True)
    with TestClient(app):
        assert posted.wait(5), "server did not run review comment recovery"
    github.post_review_comment.assert_called_once()


@pytest.mark.parametrize("reason", ["closed", "merged", "superseded", "stale", "exhausted"])
def test_terminal_review_stops_github_reads(harness, monkeypatch, reason):
    queue, app, _ = harness
    queue.submit_result(TASK, review(queue))
    if reason == "exhausted":
        github.post_review_comment.return_value = False
        app.state.reconcile_review_comments()
        github.post_review_comment.assert_called_once()
        assert queue.external_op_get(KEY)["attempt"] == 2
        github.post_review_comment.reset_mock()
        github.pr_has_comment_containing.reset_mock()
    elif reason == "superseded":
        monkeypatch.setattr(TaskQueue, "has_superseding_review", lambda self, task_id: True)
    elif reason == "stale":
        github.pr_head_sha.return_value = "b" * 40
    else:
        github.pr_state.return_value = reason

    app.state.reconcile_review_comments()
    github.pr_has_comment_containing.assert_called_once()
    reads = (github.pr_has_comment_containing, github.pr_state, github.pr_head_sha)
    for read in reads:
        read.reset_mock()
    app.state.reconcile_review_comments()
    app.state.reconcile_review_comments()
    assert [read.call_count for read in reads] == [0, 0, 0]
    github.post_review_comment.assert_not_called()
    receipt = queue.external_op_get(KEY)
    assert receipt["state"] == "skipped"
    assert reason in receipt["last_error"]
    assert queue.pending_review_comments(before=None, limit=5) == []


@pytest.mark.parametrize("unknown", ["marker", "PR", "head"])
def test_inconclusive_reads_leave_review_recoverable(harness, unknown):
    queue, app, _ = harness
    queue.submit_result(TASK, review(queue))
    if unknown == "marker":
        github.pr_has_comment_containing.side_effect = [None, False]
    elif unknown == "PR":
        github.pr_state.side_effect = ["unknown", "open"]
    else:
        github.pr_head_sha.side_effect = ["", HEAD]
    app.state.reconcile_review_comments()
    github.post_review_comment.assert_not_called()
    app.state.reconcile_review_comments()
    github.post_review_comment.assert_called_once()
    assert queue.external_op_get(KEY)["state"] == "done"


@pytest.mark.parametrize("previous_failure", [False, True])
def test_retiring_stale_candidate_preserves_new_claim(harness, previous_failure):
    queue, app, _ = harness
    queue.submit_result(TASK, review(queue))
    if previous_failure:
        queue.record_review_reserve_error(KEY, 1394, "reserve failed")

    def claim_during_read(*args, **kwargs):
        assert queue.external_op_reserve(KEY, 1394, review_retry=True)["claimed"]
        return "closed"

    github.pr_state.side_effect = claim_during_read
    app.state.reconcile_review_comments()
    github.pr_state.assert_called_once()
    assert queue.external_op_get(KEY)["state"] == "reserved"
    github.post_review_comment.assert_not_called()
