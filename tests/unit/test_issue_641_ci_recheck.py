"""The dispatcher revisits a pending merge without losing its repo or slots."""

import threading
import time

import pytest
from fastapi.testclient import TestClient

from agent_crew import github
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import coordinator_notice_once, create_app
from tests.dispatch_provenance import record_dispatch_provenance


def _pending_merge(tmp_path, monkeypatch, *, timeout=False, notify_fn=None):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "0.02")
    monkeypatch.delenv("AGENT_CREW_AUTO_MERGE", raising=False)
    monkeypatch.setattr("agent_crew.server._pipeline_reresolve_pending_rounds_caps",
                        lambda *a, **k: None)
    monkeypatch.setattr("agent_crew.conformance_gate._conformance_gate_allows_merge",
                        lambda *a, **k: True)
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    (worktree / ".git").write_text("gitdir: /fake")
    repo_cwds = []

    def get_repo(cwd=None):
        repo_cwds.append(cwd)
        return "owner/repo" if cwd == str(worktree) else None

    monkeypatch.setattr(github, "get_repo", get_repo)
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: "a" * 40)
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: "open")
    monkeypatch.setattr(github, "independent_review_for_head",
                        lambda *a, **k: ("a" * 40, "claude", "review-641", "ok"))
    monkeypatch.setattr(github, "publish_independent_review_status", lambda *a, **k: True)
    monkeypatch.setattr(github, "independent_review_succeeded", lambda *a, **k: True)
    ci_calls = []

    def checks(*args):
        ci_calls.append(args)
        return ("pending", "unit") if len(ci_calls) == 1 or timeout else ("green", "")

    monkeypatch.setattr(github, "head_checks_state", checks)
    merged = threading.Event()
    monkeypatch.setattr(github, "merge_pr", lambda *a, **k: merged.set() or True)
    db = str(tmp_path / "tasks.db")
    queue = TaskQueue(db)
    queue.enqueue(TaskRequest("impl-641", "implement", "work", branch="fix/641"))
    queue.submit_result("impl-641", TaskResult("impl-641", "completed", "done"))
    queue.enqueue(TaskRequest("review-641", "review", "review", branch="fix/641",
                              context={"prev_task_id": "impl-641", "pr_number": 641,
                                       "reviewed_sha": "a" * 40}))
    queue.submit_result("review-641", TaskResult("review-641", "completed", "approved",
                                                  verdict="approve", pr_number=641))
    queue.enqueue(TaskRequest("test-641", "test", "test", branch="fix/641",
                              context={"prev_task_id": "review-641", "pr_number": 641,
                                       "reviewed_sha": "a" * 40}))
    # This fixture drives result submissions; leave task claims to dedicated
    # dispatcher tests so a pending follow-up is not failed for lack of panes.
    monkeypatch.setattr(TaskQueue, "dequeue", lambda self, *a, **k: None)
    monkeypatch.setattr(TaskQueue, "dequeue_discuss_for_agent",
                        lambda self, *a, **k: None)
    app = create_app(db, pane_map={}, project="agent_crew",
                     worktree_map={"implementer": str(worktree)},
                     coordinator_notify_fn=notify_fn,
                     push_fn=lambda *a, **k: None,
                     watchdog_disabled=True, anomaly_disabled=True)
    return app, queue, repo_cwds, ci_calls, merged, str(worktree)


# One dispatcher tick takes 1-4s under full-suite load on the gate box (#1076).
_TICK_WAIT = 10


def _wait_until(predicate):
    deadline = time.monotonic() + _TICK_WAIT
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.02)


def _post_result(client, task_id):
    response = client.post(f"/tasks/{task_id}/result", json={
        "task_id": task_id, "status": "completed", "summary": "passed",
        "pr_number": 641,
        "error_info": {"script_test": {"outcome": "PASSED", "head_sha": "a" * 40}}})
    assert response.status_code == 200, response.text


def test_tick_rechecks_pending_then_merges_with_worktree_repo(
        tmp_path, monkeypatch, unprotected_pr_destination):
    notices = []
    app, queue, repo_cwds, ci_calls, merged, worktree = _pending_merge(
        tmp_path, monkeypatch, notify_fn=lambda msg: notices.append(msg) or True)
    with TestClient(app) as client:
        record_dispatch_provenance(queue, "test-641")
        _post_result(client, "test-641")
        assert queue.external_op_get("merge:pr:641")["state"] == "reserved"
        time.sleep(0.1)
        assert len(ci_calls) == 1  # ten-second throttle prevents duplicate checks
        op = queue.external_op_get("merge:pr:641")
        since = op["last_error"].split("since=")[1].split()[0]
        queue.external_op_mark("merge:pr:641", "reserved", last_error=(
            f"head={'a' * 40} CI pending since={since} checked=0: unit"))
        assert merged.wait(_TICK_WAIT), "dispatcher tick did not merge after CI turned green"
    assert len(ci_calls) == 2
    assert repo_cwds == [worktree, worktree]
    assert queue.external_op_get("merge:pr:641")["state"] == "done"
    assert len(notices) == 1 and "wake=none" in notices[0]
    assert not queue.retryable_coordinator_notices()


@pytest.mark.parametrize("ci, reason", [("red", "CI red: unit"), ("green", "gh pr merge")])
def test_failed_ci_recheck_wakes_once(
        tmp_path, monkeypatch, unprotected_pr_destination, ci, reason):
    notices = []
    app, queue, *_ = _pending_merge(
        tmp_path, monkeypatch, notify_fn=lambda msg: notices.append(msg) or True)
    with TestClient(app) as client:
        record_dispatch_provenance(queue, "test-641")
        _post_result(client, "test-641")
        assert len(notices) == 1 and "wake=none" in notices[0]
        monkeypatch.setattr(github, "head_checks_state", lambda *a: (ci, "unit"))
        monkeypatch.setattr(github, "merge_pr", lambda *a, **k: False)
        queue.external_op_mark("merge:pr:641", "reserved", last_error=(
            f"head={'a' * 40} CI pending since={time.time()} checked=0: unit"))
        _wait_until(lambda: len(notices) > 1)
        op = queue.external_op_get("merge:pr:641")
        assert op["state"] == "failed" and reason in op["last_error"]
        assert op["attempt"] == 1
    assert len(notices) == 2
    assert "wake=coordinator why=merge_path" in notices[1]
    assert "pr_number=641" in notices[1] and reason in notices[1]
    assert not queue.retryable_coordinator_notices()


def test_recheck_notice_survives_interruption_before_delivery(
        tmp_path, monkeypatch, unprotected_pr_destination):
    notices = []
    app, queue, *_ = _pending_merge(
        tmp_path, monkeypatch, notify_fn=lambda msg: notices.append(msg) or True)
    with TestClient(app) as client:
        record_dispatch_provenance(queue, "test-641")
        _post_result(client, "test-641")
        # Simulate the dispatcher exiting between settlement and the first claim.
        monkeypatch.setattr("agent_crew.server.coordinator_notice_once", lambda *a, **k: None)
        monkeypatch.setattr(github, "head_checks_state", lambda *a: ("red", "unit"))
        queue.external_op_mark("merge:pr:641", "reserved", last_error=(
            f"head={'a' * 40} CI pending since={time.time()} checked=0: unit"))
        _wait_until(lambda: queue.external_op_get("merge:pr:641")["state"] == "failed")
    reopened = TaskQueue(queue._db_path)
    assert not reopened.pending_ci_merge_ops()
    [key] = reopened.retryable_coordinator_notices()
    for _ in range(2):
        coordinator_notice_once(reopened, *key, "delivery retry",
                                lambda msg: notices.append(msg) or True)
    assert len(notices) == 2 and "wake=none" in notices[0]
    assert "kind=merge_ci_recheck_failed " in notices[1]
    assert "CI red: unit" in notices[1] and "wake=coordinator why=merge_path" in notices[1]
    assert not reopened.retryable_coordinator_notices()


def test_pending_timeout_preserves_since_and_stays_skipped(
        tmp_path, monkeypatch, unprotected_pr_destination):
    notices = []
    app, queue, _, ci_calls, merged, _ = _pending_merge(
        tmp_path, monkeypatch, timeout=True, notify_fn=lambda msg: notices.append(msg) or True)
    with TestClient(app) as client:
        record_dispatch_provenance(queue, "test-641")
        _post_result(client, "test-641")
        op = queue.external_op_get("merge:pr:641")
        since = op["last_error"].split("since=")[1].split()[0]
        queue.external_op_mark("merge:pr:641", "reserved", last_error=(
            f"head={'a' * 40} CI pending since={since} checked=0: unit"))
        # Wait for the recheck to write its own `checked=<now>` back, not just
        # for the CI call: overwriting the op while that write is still in
        # flight lets the recheck's write land last and re-arm the 10s
        # throttle, so the timeout below never fires (#1076).
        _wait_until(lambda: len(ci_calls) >= 2
                    and "checked=0:" not in queue.external_op_get("merge:pr:641")["last_error"])
        assert len(ci_calls) == 2
        assert len(notices) == 1 and "wake=none" in notices[0]
        assert f"since={since}" in queue.external_op_get("merge:pr:641")["last_error"]
        queue.external_op_mark("merge:pr:641", "reserved", last_error=(
            f"head={'a' * 40} CI pending since={time.time() - 121} checked=0: unit"))
        _wait_until(lambda: queue.external_op_get("merge:pr:641")["state"] == "skipped")
        op = queue.external_op_get("merge:pr:641")
        assert op["state"] == "skipped"
        assert op["attempt"] == 0
        assert "CI pending timed out" in op["last_error"]
        _wait_until(lambda: len(notices) > 1)
        assert "wake=coordinator why=merge_path" in notices[1]
        assert "CI pending timed out" in notices[1]
        queue.enqueue(TaskRequest("test-641-again", "test", "test", branch="fix/641",
                                  context={"prev_task_id": "review-641", "pr_number": 641,
                                           "reviewed_sha": "a" * 40,
                                           "allow_duplicate_review": True}))
        record_dispatch_provenance(queue, "test-641-again")
        _post_result(client, "test-641-again")
    assert not merged.is_set()
    assert len(ci_calls) == 3
    assert sum("wake=coordinator" in msg for msg in notices) == 1
    assert not queue.retryable_coordinator_notices()


def test_ci_scan_failure_does_not_skip_dispatch_tick(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "0.02")
    monkeypatch.setattr(TaskQueue, "pending_ci_merge_ops",
                        lambda self: (_ for _ in ()).throw(RuntimeError("scan failed")))
    monkeypatch.setattr("agent_crew.server._pipeline_reresolve_pending_rounds_caps",
                        lambda *a, **k: None)
    dispatched = threading.Event()

    def dequeue(self, *args, **kwargs):
        dispatched.set()
        return None

    monkeypatch.setattr(TaskQueue, "dequeue", dequeue)
    app = create_app(str(tmp_path / "tasks.db"), pane_map={}, project="agent_crew",
                     push_fn=lambda *a, **k: None,
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app):
        assert dispatched.wait(1), "CI scan exception prevented task dispatch"
