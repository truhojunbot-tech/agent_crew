"""#943: a terminal pipeline leaf wakes the coordinator exactly once."""

import sqlite3

import pytest
from fastapi.testclient import TestClient

from agent_crew.mcp_server import build_mcp_server
from agent_crew.pipeline import fix_task_id
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.dispatch_provenance import record_dispatch_provenance


@pytest.fixture
def harness(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    db = str(tmp_path / "tasks.db")
    notices = []
    app = create_app(db, project="agent_crew", pane_map={}, identity_required=False,
                     watchdog_disabled=True, anomaly_disabled=True,
                     coordinator_notify_fn=lambda message: notices.append(message) or True)
    return app, TaskQueue(db), notices


def _task(queue, task_id, task_type="discuss", **context):
    queue.enqueue(TaskRequest(task_id=task_id, task_type=task_type,
                              description="task", branch="agent/943", project="agent_crew",
                              context={"risk_tier": 2, "issue": 943, **context}),
                  ingress="http.tasks")


def _result(client, task_id, status="completed", **fields):
    return client.post(f"/tasks/{task_id}/result", json={
        "task_id": task_id, "status": status, "summary": "x" * 350,
        "findings": [], **fields})


def test_A_standalone_completion_has_one_structured_end_notice(harness):
    app, queue, notices = harness
    _task(queue, "research-943")
    with TestClient(app) as client:
        record_dispatch_provenance(queue, "research-943")
        response = _result(client, "research-943")
    assert response.status_code == 200, response.text
    assert len(notices) == 1
    assert all(s in notices[0] for s in ("kind=lineage_end", "task_id=research-943",
                                         "task_type=discuss", "status=completed",
                                         "lineage_head=research-943", "issue=943"))
    assert "summary=" not in notices[0]
    assert "x" * 300 not in notices[0]


def test_B_successor_suppresses_parent_and_merged_leaf_carries_pr(harness, monkeypatch):
    app, queue, notices = harness
    _task(queue, "impl-943", "implement")
    _task(queue, "review-943", "review", prev_task_id="impl-943", pr_number=943)
    _task(queue, "test-943", "test", prev_task_id="review-943", pr_number=943,
          repo="owner/repo")
    monkeypatch.setattr("agent_crew.github.pr_head_sha", lambda *a, **k: "a" * 40)
    monkeypatch.setattr("agent_crew.github.pr_state", lambda *a, **k: "merged")
    with TestClient(app) as client:
        record_dispatch_provenance(queue, "impl-943")
        assert _result(client, "impl-943", pr_number=943).status_code == 200
        record_dispatch_provenance(queue, "review-943")
        assert _result(client, "review-943", verdict="approve", pr_number=943).status_code == 200
        record_dispatch_provenance(queue, "test-943")
        assert _result(client, "test-943", pr_number=943).status_code == 200
    assert notices == []
    assert queue.external_op_get("merge:pr:943")["state"] == "done"
    # #1441: merged-PR lineage_end is state-only (recorded posted=false, not posted).
    leaf_notices = [
        e for e in queue.get_exec_state("test-943")["events"]
        if e["event"] == "coordinator_notice" and e.get("kind") == "lineage_end"
    ]
    assert len(leaf_notices) == 1
    assert leaf_notices[0]["posted"] is False
    detail = leaf_notices[0]["detail"]
    assert "task_id=test-943" in detail
    assert "pr_number=943" in detail
    assert "lineage_head=impl-943" in detail
    for parent_id in ("impl-943", "review-943"):
        assert not [
            e for e in queue.get_exec_state(parent_id)["events"]
            if e["event"] == "coordinator_notice" and e.get("kind") == "lineage_end"
        ]


@pytest.mark.parametrize("status", ["needs_human", "failed"])
def test_C_terminal_without_retry_notifies(harness, monkeypatch, status):
    app, queue, notices = harness
    _task(queue, f"leaf-{status}")
    monkeypatch.setenv("AGENT_CREW_RETRY_IMPLEMENT_SELF_FAILED", "0")
    with TestClient(app) as client:
        record_dispatch_provenance(queue, f"leaf-{status}")
        assert _result(client, f"leaf-{status}", status).status_code == 200
    assert len(notices) == 1
    assert f"status={status}" in notices[0]


def test_C_cancelled_notifies(harness):
    app, queue, notices = harness
    _task(queue, "cancel-943")
    with TestClient(app) as client:
        assert client.delete("/tasks/cancel-943").status_code == 200
    assert len(notices) == 1
    assert "status=cancelled" in notices[0]


def test_D_retry_suppresses_end_until_exhaustion(harness):
    app, queue, notices = harness
    _task(queue, "impl-retry-943", "implement")
    with TestClient(app) as client:
        record_dispatch_provenance(queue, "impl-retry-943")
        assert _result(client, "impl-retry-943", "failed",
                       error_info={"kind": "transient"}).status_code == 200
    assert queue.get_task("retry-impl-retry-943-a1") is not None
    assert notices == []
    _task(queue, "exhausted-943", "implement", retry_attempt=2)
    with TestClient(app) as client:
        record_dispatch_provenance(queue, "exhausted-943")
        assert _result(client, "exhausted-943", "failed").status_code == 200
    assert queue.get_task("retry-exhausted-943-a3") is None
    assert len(notices) == 1 and "task_id=exhausted-943" in notices[0]


def test_E_duplicate_result_does_not_duplicate_notice(harness):
    app, queue, notices = harness
    _task(queue, "once-943")
    with TestClient(app) as client:
        record_dispatch_provenance(queue, "once-943")
        assert _result(client, "once-943").status_code == 200
        record_dispatch_provenance(queue, "once-943")
        assert _result(client, "once-943").status_code in (200, 409)
    assert len(notices) == 1


def test_F_exhausted_provider_failure_uses_lineage_end_once(harness):
    app, queue, notices = harness
    _task(queue, "test-failed-943", "test", retry_attempt=2)
    with TestClient(app) as client:
        record_dispatch_provenance(queue, "test-failed-943")
        assert _result(client, "test-failed-943", "failed",
                       error_info={"reason": "exit_1", "final": True}).status_code == 200
    assert len(notices) == 1
    assert "kind=lineage_end" in notices[0]
    assert "test_not_run_provider=true" in notices[0]


def test_C3_unknown_reason_and_summary_do_not_reach_notice_sink(harness, monkeypatch):
    app, queue, notices = harness
    secret = "SENTINEL_SECRET_943C3"
    _task(queue, "leaf-secret-943")
    monkeypatch.setenv("AGENT_CREW_RETRY_IMPLEMENT_SELF_FAILED", "0")
    with TestClient(app) as client:
        record_dispatch_provenance(queue, "leaf-secret-943")
        response = _result(client, "leaf-secret-943", "failed",
                           summary=f"provider wrote {secret}",
                           error_info={"reason": f"unexpected {secret}", "final": True})
    assert response.status_code == 200, response.text
    assert len(notices) == 1
    delivered = notices[0]  # harness captures the actual notify sink argument
    assert secret not in delivered
    assert "reason_code=other" in delivered
    assert "summary=" not in delivered
    fields = dict(part.split("=", 1) for part in delivered.split()
                  if "=" in part)
    assert set(fields) == {"kind", "task_id", "lineage_head", "task_type",
                           "status", "pr_number", "issue", "repo", "reason_code",
                           "test_not_run_provider",
                           # Code-made wake decision (notice_policy), no task text.
                           "wake", "why", "ev"}


def test_C3_known_reason_code_passes_through(harness):
    app, queue, notices = harness
    _task(queue, "known-reason-943")
    with TestClient(app) as client:
        record_dispatch_provenance(queue, "known-reason-943")
        response = _result(client, "known-reason-943", "failed",
                           error_info={"reason": "no_artifact", "final": True})
    assert response.status_code == 200, response.text
    assert len(notices) == 1
    assert "reason_code=no_artifact" in notices[0]


def test_C3_formatter_rejects_invalid_identity_and_untyped_values():
    from agent_crew.server import _lineage_end_detail
    detail = _lineage_end_detail(
        task_id="unsafe id\nSENTINEL_SECRET_943C3", lineage_head="root id with spaces",
        task_type="not-a-task-type", status="made_up", pr_number="not a PR",
        issue="private path /tmp/secret", reason="secret reason",
        provider_not_run=False)
    assert "SENTINEL_SECRET_943C3" not in detail
    assert "secret reason" not in detail
    assert "task_id= repo= lineage_head= " in detail
    assert "task_type=invalid" in detail and "status=invalid" in detail
    assert "pr_number= issue=" in detail
    assert "reason_code=other" in detail


def test_refused_review_fix_has_only_the_existing_successor_refused_notice(
        harness, monkeypatch):
    app, queue, notices = harness
    monkeypatch.setattr("agent_crew.github.pr_state", lambda *a, **k: "open")
    monkeypatch.setattr("agent_crew.github.post_review_comment", lambda *a, **k: False)
    queue.enqueue(TaskRequest(
        task_id="review-refused-943", task_type="review", description="review",
        branch="main", project="agent_crew",
        context={"risk_tier": 2, "issue": 943, "pr_number": 943,
                 "repo": "owner/repo"}), ingress="http.tasks")
    with TestClient(app) as client:
        record_dispatch_provenance(queue, "review-refused-943")
        response = _result(client, "review-refused-943", verdict="request_changes",
                           findings=["HIGH src/x.py:1 - fix required"], pr_number=943)
    assert response.status_code == 200, response.text
    assert queue.get_task("review-refused-943").context["lineage_terminal_reason"] == (
        "successor_refused: default_branch")
    assert len(notices) == 1
    assert "kind=successor_refused" in notices[0]


def test_review_fix_created_by_server_suppresses_end_notice(harness, monkeypatch):
    app, queue, notices = harness
    monkeypatch.setattr("agent_crew.github.pr_state", lambda *a, **k: "open")
    monkeypatch.setattr("agent_crew.github.post_review_comment", lambda *a, **k: False)
    _task(queue, "review-fix-943", "review", pr_number=943,
          repo="owner/repo", base_branch="main")
    with TestClient(app) as client:
        record_dispatch_provenance(queue, "review-fix-943")
        response = _result(client, "review-fix-943", verdict="request_changes",
                           findings=["HIGH src/x.py:1 - fix required"], pr_number=943)
    assert response.status_code == 200, response.text
    assert queue.get_task(fix_task_id("review-fix-943", 1)) is not None
    assert notices == []


@pytest.mark.parametrize("pr_number", [None, 943])
def test_test_pass_without_merge_successor_notifies(harness, monkeypatch, pr_number):
    app, queue, notices = harness
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0")
    ctx = {"pr_number": pr_number} if pr_number else {}
    _task(queue, "test-pass-943", "test", **ctx)
    with TestClient(app) as client:
        record_dispatch_provenance(queue, "test-pass-943")
        response = _result(client, "test-pass-943", pr_number=pr_number)
    assert response.status_code == 200, response.text
    assert len(notices) == 1
    assert "kind=lineage_end" in notices[0]


@pytest.mark.parametrize("status", ["failed", "needs_human"])
def test_dispatcher_ended_task_uses_lineage_end(harness, status):
    app, queue, notices = harness
    _task(queue, f"dispatcher-{status}")
    with sqlite3.connect(queue.db_path) as db:
        db.execute("UPDATE tasks SET status='in_progress' WHERE task_id=?",
                   (f"dispatcher-{status}",))
    with TestClient(app):
        assert app.state.fail_if_active(f"dispatcher-{status}", "provider stopped",
                                        status=status)
    assert queue.get_task_status(f"dispatcher-{status}") == status
    assert len(notices) == 1
    assert "kind=lineage_end" in notices[0]


def test_mcp_completed_leaf_notifies_and_fallback_continuation_does_not(
        harness, monkeypatch):
    _, queue, _ = harness
    _task(queue, "mcp-leaf-943")
    _task(queue, "mcp-continuing-943")
    sent = []
    monkeypatch.setattr("agent_crew.server._deliver_coordinator_notice",
                        lambda message: sent.append(message) or True)
    mcp = build_mcp_server(queue.db_path)
    submit = mcp._tool_manager._tools["submit_result"].fn
    record_dispatch_provenance(queue, "mcp-leaf-943")
    assert submit(task_id="mcp-leaf-943", status="completed",
                  summary="research complete")["acknowledged"]
    assert len(sent) == 1 and "kind=lineage_end" in sent[0]

    monkeypatch.setattr("agent_crew.mcp_server.auto_fallback_failed_task",
                        lambda *a, **k: True)
    record_dispatch_provenance(queue, "mcp-continuing-943")
    assert submit(task_id="mcp-continuing-943", status="failed",
                  summary="provider limited")["acknowledged"]
    assert len(sent) == 1

@pytest.mark.parametrize('expired', [False, True])
@pytest.mark.parametrize('outcome', ['cascade', 'refusal'])
def test_watchdog_retry_preserves_typed_payload(harness, expired, outcome):
    import time
    from agent_crew.server import notify_lineage_end
    app, queue, notices = harness
    _task(queue, 'retry-payload', repo='truhojunbot-tech/agent_crew')
    queue.cancel('retry-payload')
    original = []
    from agent_crew.pipeline import record_cascade_enqueue_failure, _record_successor_refused
    notify = lambda message: original.append(message) or False
    if outcome == 'cascade':
        record_cascade_enqueue_failure(queue, 'retry-payload', 'fix', RuntimeError('broken'), notify)
    else:
        _record_successor_refused(queue, 'retry-payload', 'fix_rounds_exhausted', 'round=2 max=1', notify)
    if expired:
        with queue._connect() as conn:
            conn.execute("DELETE FROM task_exec_events WHERE event='coordinator_notice_failed'")
            conn.execute("UPDATE task_exec_events SET at=? WHERE event='coordinator_notice'", (time.time()-60,))
    with TestClient(app):
        app.state.watchdog_tick(time.time())
        app.state.watchdog_tick(time.time())
    assert notices == original
    if outcome == 'cascade':
        assert 'task_id=retry-payload' in notices[0]
        assert 'lineage_head=retry-payload' in notices[0]
        assert 'issue=943' in notices[0]
        assert 'reason_code=cascade_enqueue_failed' in notices[0]
        assert 'repo=truhojunbot-tech/agent_crew' in notices[0]
    else:
        assert 'task=retry-payload' in notices[0]
        assert 'successor_refused: fix_rounds_exhausted' in notices[0]
        assert 'round=2 max=1' in notices[0]

@pytest.mark.parametrize('delivered', [False, True])
def test_legacy_refusal_replay_preserves_disposition(harness, delivered):
    from agent_crew.pipeline import _record_successor_refused
    app, queue, notices = harness
    _task(queue, 'legacy-refusal')
    queue.merge_task_context('legacy-refusal', {'lineage_terminal_reason': 'successor_refused: fix_rounds_exhausted'})
    assert queue.claim_coordinator_notice('legacy-refusal', 'successor_refused')
    queue.finish_coordinator_notice('legacy-refusal', 'successor_refused', delivered=delivered)
    _record_successor_refused(queue, 'legacy-refusal', 'fix_rounds_exhausted', 'round=2 max=1', lambda m: notices.append(m) or True)
    assert len(notices) == (0 if delivered else 1)
    _record_successor_refused(queue, 'legacy-refusal', 'pr_closed', 'fix successor stopped', lambda m: notices.append(m) or True)
    assert len(notices) == (1 if delivered else 2)


def test_watchdog_during_inflight_expired_delivery(harness):
    import time
    from agent_crew.server import notify_lineage_end
    app, queue, notices = harness
    _task(queue, 'inflight')
    queue.cancel('inflight')
    calls = []
    with TestClient(app):
        def deliver(message):
            calls.append(message)
            with queue._connect() as conn:
                conn.execute("UPDATE task_exec_events SET at=? WHERE event='coordinator_notice'", (time.time()-60,))
            app.state.watchdog_tick(time.time())
            return True
        notify_lineage_end(queue, 'inflight', notify_fn=deliver)
        app.state.watchdog_tick(time.time())
    assert len(calls) == 1
    assert notices == []


def test_watchdog_rebuilds_legacy_lineage_payload(harness):
    import time
    app, queue, notices = harness
    _task(queue, 'old-payload', repo='truhojunbot-tech/agent_crew')
    queue.cancel('old-payload')
    queue.record_exec_event('old-payload', 'coordinator_notice', at=time.time()-60, kind='lineage_end')
    with TestClient(app):
        app.state.watchdog_tick(time.time())
        app.state.watchdog_tick(time.time())
    assert len(notices) == 1
    assert 'task_id=old-payload' in notices[0]
    assert 'lineage_head=old-payload' in notices[0]
    assert 'issue=943' in notices[0]
    assert 'delivery retry' not in notices[0]
    assert 'repo=truhojunbot-tech/agent_crew' in notices[0]


@pytest.mark.parametrize("expired", [False, True])
def test_watchdog_legacy_refusal_delivers_before_typed_recovery(harness, expired):
    import time
    from agent_crew.pipeline import _record_successor_refused
    app, queue, notices = harness
    name = 'legacy-recovery'
    _task(queue, name)
    queue.merge_task_context(name, {'lineage_terminal_reason':
                                   'successor_refused: fix_rounds_exhausted'})
    assert queue.claim_coordinator_notice(name, 'successor_refused')
    if expired:
        with queue._connect() as conn:
            conn.execute("UPDATE task_exec_events SET at=? WHERE event='coordinator_notice'",
                         (time.time()-60,))
    else:
        queue.finish_coordinator_notice(name, 'successor_refused', delivered=False)
    with queue._connect() as conn:
        original = [tuple(r) for r in conn.execute(
            "SELECT * FROM task_exec_events WHERE task_id=?", (name,))]
    with TestClient(app):
        app.state.watchdog_tick(time.time())
        assert len(notices) == 1
        # A subsequent typed replay must not resend the recovered notice.
        queue.record_successor_refusal(name, 'fix_rounds_exhausted')
        queue.merge_task_context(name, {'lineage_terminal_reason': 'successor_refused: pr_closed'})
        app.state.watchdog_tick(time.time())
        app.state.watchdog_tick(time.time())
    assert len(notices) == 1
    assert 'successor_refused: fix_rounds_exhausted' in notices[0]
    with queue._connect() as conn:
        after = [tuple(r) for r in conn.execute(
            "SELECT * FROM task_exec_events WHERE task_id=? ORDER BY event_id", (name,))]
    assert after[:len(original)] == original
    _record_successor_refused(queue, name, 'fix_rounds_exhausted', 'replay',
                             lambda m: notices.append(m) or True)
    assert len(notices) == 1
    _record_successor_refused(queue, name, 'pr_closed', 'new outcome',
                             lambda m: notices.append(m) or True)
    assert len(notices) == 2


def test_different_replay_cannot_relabel_legacy_history(harness):
    from agent_crew.pipeline import _record_successor_refused
    app, queue, notices = harness
    name = 'legacy-different'
    _task(queue, name)
    queue.merge_task_context(name, {'lineage_terminal_reason':
                                   'successor_refused: fix_rounds_exhausted'})
    assert queue.claim_coordinator_notice(name, 'successor_refused')
    queue.finish_coordinator_notice(name, 'successor_refused', delivered=False)
    _record_successor_refused(queue, name, 'pr_closed', 'new outcome',
                             lambda m: notices.append(m) or True)
    assert len(notices) == 1
    assert queue.recovered_refusal_notice(name, 'successor_refused') == (
        'successor_refused', 'successor_refused: fix_rounds_exhausted')
    with queue._connect() as conn:
        fields = conn.execute(
            "SELECT fields FROM task_exec_events WHERE task_id=? "
            "AND event='coordinator_notice' ORDER BY event_id LIMIT 1", (name,),
        ).fetchone()[0]
    assert 'legacy_outcome' not in fields
    assert 'pr_closed' not in fields


@pytest.mark.parametrize("state", ["failed", "expired", "delivered"])
def test_legacy_refusal_a_b_a_with_watchdog(harness, state):
    """A historical claim keeps its own disposition even when B replays first."""
    import time
    from agent_crew.pipeline import _record_successor_refused

    app, queue, notices = harness
    name = "legacy-a-b-a"
    _task(queue, name)
    a = "fix_rounds_exhausted"
    b = "pr_closed"
    queue.merge_task_context(name, {"lineage_terminal_reason": f"successor_refused: {a}"})
    assert queue.claim_coordinator_notice(name, "successor_refused")
    if state == "expired":
        with queue._connect() as conn:
            conn.execute("UPDATE task_exec_events SET at=? WHERE task_id=? "
                         "AND event='coordinator_notice'", (time.time() - 60, name))
    else:
        queue.finish_coordinator_notice(name, "successor_refused",
                                        delivered=state == "delivered")
    with queue._connect() as conn:
        original = [tuple(row) for row in conn.execute(
            "SELECT * FROM task_exec_events WHERE task_id=? ORDER BY event_id", (name,))]
    notify = lambda message: notices.append(message) or True
    with TestClient(app):
        _record_successor_refused(queue, name, b, "different outcome", notify)
        app.state.watchdog_tick(time.time())
        _record_successor_refused(queue, name, a, "original outcome", notify)
        app.state.watchdog_tick(time.time())
        _record_successor_refused(queue, name, a, "duplicate", notify)
        app.state.watchdog_tick(time.time())
    assert sum(f"successor_refused: {b}" in message for message in notices) == 1
    assert sum(f"successor_refused: {a}" in message for message in notices) == (0 if state == "delivered" else 1)
    assert (name, "successor_refused") not in queue.retryable_coordinator_notices()
    with queue._connect() as conn:
        after = [tuple(row) for row in conn.execute(
            "SELECT * FROM task_exec_events WHERE task_id=? ORDER BY event_id", (name,))]
    assert after[:len(original)] == original
    assert queue.recovered_refusal_notice(name, f"successor_refused:{a}") == (
        "successor_refused", f"successor_refused: {a}")
    assert queue.recovered_refusal_notice(name, f"successor_refused:{b}") == (
        f"successor_refused:{b}", None)


@pytest.mark.parametrize("state", ["failed", "expired", "delivered"])
def test_unprovable_legacy_refusal_is_terminal_without_resend(harness, state):
    import time
    from agent_crew.pipeline import _record_successor_refused

    app, queue, notices = harness
    name = "legacy-unknown"
    _task(queue, name)
    assert queue.claim_coordinator_notice(name, "successor_refused")
    if state == "expired":
        with queue._connect() as conn:
            conn.execute("UPDATE task_exec_events SET at=? WHERE task_id=? "
                         "AND event='coordinator_notice'", (time.time() - 60, name))
    else:
        queue.finish_coordinator_notice(name, "successor_refused",
                                        delivered=state == "delivered")
    with TestClient(app):
        app.state.watchdog_tick(time.time())
        _record_successor_refused(queue, name, "pr_closed", "ambiguous replay",
                                  lambda message: notices.append(message) or True)
        app.state.watchdog_tick(time.time())
    assert notices == []
    assert (name, "successor_refused") not in queue.retryable_coordinator_notices()
    with queue._connect() as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM task_exec_events WHERE task_id=? "
            "AND event='legacy_refusal_unresolved' "
            "AND json_extract(fields, '$.reason')='original_refusal_identity_unproven'",
            (name,)).fetchone()[0]
    assert count == 1


@pytest.mark.parametrize("expired", [False, True])
def test_watchdog_only_delivers_proven_legacy_refusal(harness, expired):
    """No typed replay is needed to reconcile a proven historical claim."""
    import time

    app, queue, notices = harness
    name = "legacy-watchdog-only"
    _task(queue, name)
    queue.merge_task_context(name, {
        "lineage_terminal_reason": "successor_refused: fix_rounds_exhausted"})
    assert queue.claim_coordinator_notice(name, "successor_refused")
    if expired:
        with queue._connect() as conn:
            conn.execute("UPDATE task_exec_events SET at=? WHERE task_id=? "
                         "AND event='coordinator_notice'", (time.time() - 60, name))
    else:
        queue.finish_coordinator_notice(name, "successor_refused", delivered=False)
    with TestClient(app):
        for _ in range(3):
            app.state.watchdog_tick(time.time())
    assert len(notices) == 1
    assert "successor_refused: fix_rounds_exhausted" in notices[0]
    assert (name, "successor_refused") not in queue.retryable_coordinator_notices()
    with queue._connect() as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM task_exec_events WHERE task_id=? "
            "AND event='successor_refused'", (name,)).fetchone()[0] == 0


@pytest.mark.parametrize("root_link", ["lineage_root_task_id", "prev_task_id"])
@pytest.mark.parametrize("row_repo", [None, "", "truhojunbot-tech/agent_crew"])
def test_held_lineage_notice_repo_uses_row_then_root(harness, root_link, row_repo):
    from agent_crew.server import notify_lineage_end

    _, queue, notices = harness
    root_repo = "other/root" if row_repo else "truhojunbot-tech/agent_crew"
    _task(queue, "root-1222", repo=root_repo)
    context = {root_link: "root-1222", "cloud_session_url": "SECRET_SESSION"}
    if row_repo is not None:
        context["repo"] = row_repo
    _task(queue, "held-1222", **context)
    with queue._connect() as conn:
        conn.execute("UPDATE tasks SET status='needs_human' WHERE task_id='held-1222'")
    notify_lineage_end(queue, "held-1222",
                       notify_fn=lambda message: notices.append(message) or True)
    assert len(notices) == 1
    message = notices[0]
    assert "status=needs_human" in message
    assert "repo=truhojunbot-tech/agent_crew " in message
    assert "branch=" not in message and "session_url=" not in message
    assert "SECRET_SESSION" not in message


@pytest.mark.parametrize("repo", [None, "", 123, {"repo": "owner/repo"},
                                  "owner/repo session_url=SECRET", "owner/repo\nSECRET"])
def test_lineage_repo_is_typed_and_missing_repo_remains_empty(repo):
    from agent_crew.server import _lineage_end_detail

    detail = _lineage_end_detail(
        task_id="held-1222", lineage_head="root-1222", task_type="implement",
        status="needs_human", pr_number=None, issue=1222, reason=None,
        provider_not_run=False, repo=repo)
    # An empty repo still cannot bind on a shared target; never invent one.
    assert "repo= " in detail
    assert "SECRET" not in detail


@pytest.mark.parametrize("task_id, binds", [
    ("x" * 257, False),
    ("malformed!id", False),
    ("unsafe id\nSECRET", False),
    ("ordinary-id", True),
    ("review:owner/repo-r1", True),
    ("x" * 256, True),
    ("invalid", True),
])
def test_lineage_identity_sink_consumer_binding(harness, capsys, task_id, binds):
    """Unsupported identities must not close a distinct valid 'invalid' row."""
    import runpy
    import subprocess
    from pathlib import Path
    from agent_crew.server import notify_lineage_end

    consumer = runpy.run_path(str(
        Path(__file__).parents[1] / "fixtures" / "alfred_crew_notice_consumer.py"))
    _, queue, messages = harness
    repo = "truhojunbot-tech/agent_crew"
    _task(queue, task_id, repo=repo)
    if task_id != "invalid":
        _task(queue, "invalid", repo=repo)
    with queue._connect() as conn:
        conn.execute("UPDATE tasks SET status='needs_human', status_changed_at=1")
        rows = [dict(row) for row in conn.execute("SELECT * FROM tasks")]
    notify_lineage_end(queue, task_id,
                       notify_fn=lambda message: messages.append(message) or True)
    assert len(messages) == 1
    # Pure projection from Alfred crew_notice_bb.sh at c26680bd: retain the
    # whole notice up to 1000 bytes, flatten newlines, remove trailing newline.
    # Never execute the sink's blackboard post or wake a live coordinator.
    topic = subprocess.run(
        ["bash", "-c", "head -c 1000 | tr '\\n' ' '"], input=messages[0],
        text=True, capture_output=True, check=True).stdout.rstrip("\n")
    parsed = consumer["_crew_notices"]([{
        "id": "identity-regression", "from": "agent-crew-notice", "for": "alfred",
        "topic": topic, "ts": "2026-12-12T21:00:00Z", "status": "done",
    }])
    for row in rows:
        row["owner"] = "alfred"
        assert consumer["_closed_by_crew_notice"](
            row, parsed, shared_targets={"alfred"}) is (
                binds and row["task_id"] == task_id)
    if binds:
        assert f"task_id={task_id} repo={repo} " in topic
        assert parsed[0]["task_id"] == task_id
        assert parsed[0]["repo"] == repo
        assert "CREW_NOTICE_MALFORMED" not in capsys.readouterr().err
    else:
        assert f"task_id= repo={repo} lineage_head= " in topic
        assert "task_id=invalid" not in topic
        assert parsed == []
        assert "CREW_NOTICE_MALFORMED" in capsys.readouterr().err


@pytest.mark.parametrize("task_id, expected_topic_repo", [
    ("fix-review-impl-1216-integrated-r3-supersede-1217-cx-r0-r1",
     "truhojunbot-tech/agent_crew"),
    ("test-review-fix-review-impl-1219-health-vector-cache-cx-r0-r1-r1",
     "truhojunbot-tech/agent_crew"),
    ("fix-review-" + "x" * 104, "truhojunbot-tech/agent_"),
    ("x" * 140, None),
    ("x" * 256, None),
])
def test_existing_external_topic_cut_cannot_carry_all_supported_ids(
        harness, task_id, expected_topic_repo):
    """Characterize #1223's external blocker, not successful long-ID binding.

    Read from Alfred instances/agent_crew/bin/crew_notice_bb.sh on 2026-12-12:
    t=$(printf '%s' "$m" | tr '\n' ' ' | cut -c1-200)
    Alfred must correct/dispose this existing producer contract; shortening
    identities or relaxing its shared-target repo comparison is not safe.
    """
    import re
    import subprocess
    from agent_crew.server import notify_lineage_end

    _, queue, notices = harness
    repo = "truhojunbot-tech/agent_crew"
    _task(queue, task_id, repo=repo)
    with queue._connect() as conn:
        conn.execute("UPDATE tasks SET status='needs_human' WHERE task_id=?", (task_id,))
    notify_lineage_end(queue, task_id,
                       notify_fn=lambda message: notices.append(message) or True)
    assert len(notices) == 1
    message = notices[0]
    assert f"task_id={task_id} repo={repo} " in message
    # Execute only the sink's pure topic transformation; never invoke posting.
    topic = subprocess.run(
        ["bash", "-c", "tr '\\n' ' ' | cut -c1-200"],
        input=message, text=True, capture_output=True, check=True).stdout.rstrip("\n")
    match = re.search(r"\brepo=(\S*)", topic)  # Alfred CREW_NOTICE_REPO
    assert (match.group(1) if match else None) == expected_topic_repo
    if expected_topic_repo != repo:
        assert f"task_id={task_id} repo={repo}" not in topic


@pytest.mark.parametrize("delivery_state", ["failed", "expired", "delivered"])
def test_pre_upgrade_saved_repo_less_payload_preserves_original_evidence(
        harness, delivery_state):
    import time
    from agent_crew.server import _lineage_end_detail

    app, queue, notices = harness
    name = "pre-upgrade-1222"
    _task(queue, name, repo="truhojunbot-tech/agent_crew")
    with queue._connect() as conn:
        conn.execute("UPDATE tasks SET status='needs_human' WHERE task_id=?", (name,))
    saved = _lineage_end_detail(
        task_id=name, lineage_head=name, task_type="discuss", status="needs_human",
        pr_number=None, issue=1222, reason=None, provider_not_run=False
    ).replace("repo= ", "")
    assert "repo=" not in saved
    assert queue.claim_coordinator_notice(name, "lineage_end", detail=saved)
    if delivery_state == "expired":
        with queue._connect() as conn:
            conn.execute("UPDATE task_exec_events SET at=? WHERE task_id=? "
                         "AND event='coordinator_notice'", (time.time() - 60, name))
    else:
        queue.finish_coordinator_notice(
            name, "lineage_end", delivered=delivery_state == "delivered")
    with TestClient(app):
        app.state.watchdog_tick(time.time())
        app.state.watchdog_tick(time.time())
    assert queue.coordinator_notice_detail(name, "lineage_end") == saved
    if delivery_state == "delivered":
        assert notices == []  # Never replay a closed delivery to add routing.
    else:
        assert len(notices) == 1
        assert notices[0].startswith(f"agent_crew coordinator notice: kind=lineage_end {saved} fix: ")
        assert " wake=" in notices[0]
        # This stays unresolved for a shared target, unlike a legacy claim
        # with no saved detail (which can be reconstructed from task context).
        assert "repo=" not in notices[0]


def test_withheld_review_verdict_wakes_the_coordinator(harness, monkeypatch):
    # PR 1452 crew review P1: the PR head is unreadable, so the server
    # withholds the approval and enqueues no tester or review. main sent a
    # plain lineage_end; the wake policy must not file it as a record.
    app, queue, notices = harness
    monkeypatch.setattr("agent_crew.github.pr_state", lambda *a, **k: "open")
    monkeypatch.setattr("agent_crew.github.pr_head_sha", lambda *a, **k: None)
    posted = []
    monkeypatch.setattr("agent_crew.github.post_review_comment",
                        lambda *a, **k: posted.append(a) or True)
    _task(queue, "review-pub-943", "review", pr_number=943, repo="owner/repo",
          base_branch="main", reviewed_sha="b" * 40)
    with TestClient(app) as client:
        record_dispatch_provenance(queue, "review-pub-943")
        response = _result(client, "review-pub-943", verdict="approve", pr_number=943)
    assert response.status_code == 200, response.text
    assert queue.get_task("review-pub-943").context["review_publication"] == "unknown"
    assert [task.task_id for task in queue.list_tasks()] == ["review-pub-943"]
    assert posted == []
    assert len(notices) == 1
    assert "kind=lineage_end" in notices[0]
    assert "status=completed" in notices[0]
    assert "wake=coordinator why=review_unpublished" in notices[0]


@pytest.mark.parametrize("fail_first", [False, True])
def test_mismatched_review_wakes_once_across_restart(harness, monkeypatch, fail_first):
    import time
    from agent_crew.server import notify_lineage_end

    _, queue, notices = harness
    monkeypatch.delenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", raising=False)
    monkeypatch.delenv("AGENT_CREW_NOTICE_WAKE_POLICY", raising=False)
    monkeypatch.setattr("agent_crew.github.pr_state",
                        lambda pr, **kw: "merged" if pr == 1 else "open")
    name = "review-mismatch-1441"
    _task(queue, name, "review", pr_number=1090, repo="owner/repo",
          reviewed_sha="b" * 40)
    queue.external_op_reserve("merge:pr:1", 1)
    queue.external_op_mark("merge:pr:1", "done", merge_repo="owner/repo")

    def restart(sink):
        return create_app(queue._db_path, project="agent_crew", pane_map={},
                          identity_required=False, watchdog_disabled=True,
                          anomaly_disabled=True, coordinator_notify_fn=sink)

    def record(message):
        notices.append(message)
        return True

    with TestClient(restart((lambda message: False) if fail_first else record)) as client:
        record_dispatch_provenance(queue, name)
        response = _result(client, name, verdict="approve", pr_number=1)
        assert response.status_code == 200, response.text
        assert response.json()["held"] == "pr_number_mismatch"
    stored = queue.get_task(name)
    assert (stored.status, stored.pr_number, stored.context["pr_number"]) == (
        "needs_human", 1, 1090)
    assert not any(e.get("posted") is False for e in queue.get_exec_state(name)["events"])
    assert len(notices) == (0 if fail_first else 1)
    app = restart(record)
    with TestClient(app):
        app.state.watchdog_tick(time.time())
        app.state.watchdog_tick(time.time())
    reopened = TaskQueue(queue._db_path)
    notify_lineage_end(reopened, name, notify_fn=record)
    assert len(notices) == 1
    assert "status=needs_human" in notices[0]
    assert "wake=coordinator" in notices[0]
    assert reopened.retryable_coordinator_notices() == []
