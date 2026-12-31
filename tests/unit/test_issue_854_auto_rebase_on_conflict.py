"""#854: a script-test squash conflict gets one reviewed rebase round."""

import json
import sqlite3
import subprocess
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from agent_crew.lineage_human_gate import LineageHumanGateError
from agent_crew.pipeline import verify_rebase_artifact
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.dispatch_provenance import record_dispatch_provenance


PR = 854
HEAD_1 = "a" * 40
HEAD_2 = "b" * 40
CAP_NOTICE = "successor_refused:conflict_rebase:fix_budget_exhausted"


@pytest.fixture
def harness(tmp_path, monkeypatch):
    from tests.unit.test_issue_1081cr_lineage_admission import signer_map
    signer_map(tmp_path, monkeypatch)
    monkeypatch.setenv("AGENT_CREW_AUTO_REBASE_ON_CONFLICT", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    import agent_crew.github as github
    import agent_crew.script_tester as script_tester
    monkeypatch.setattr(script_tester, "pr_base_branch", lambda *args, **kwargs: "main")
    monkeypatch.setattr(github, "pr_state", lambda *args, **kwargs: "open")
    head = {"sha": HEAD_1}
    monkeypatch.setattr(github, "pr_head_sha", lambda *args, **kwargs: head["sha"])
    db = str(tmp_path / "tasks.db")
    notices = []
    app = _app(db, notices)
    queue = TaskQueue(db)
    queue.enqueue(TaskRequest(
        task_id="test-original", task_type="test", description="Test PR",
        branch="fix/854-conflict", project="agent_crew",
        context={"pr_number": PR, "reviewed_sha": HEAD_1,
                 "base_branch": "main", "repo": "owner/repo", "issue": 854,
                 "risk_tier": 2, "implementer_agent": "codex",
                 "reviewer_agent": "claude"}), ingress="http.tasks")
    with TestClient(app) as client:
        yield client, queue, notices, head


def _app(db, notices=None, *, notify_fn=None):
    return create_app(db, project="agent_crew", pane_map={},
                      watchdog_disabled=True, anomaly_disabled=True,
                      identity_required=False,
                      coordinator_notify_fn=(notify_fn if notices is None else
                                             lambda message: notices.append(message) or True))


def _conflict(client, task_id="test-original", head=HEAD_1, reason="merge_conflict", binding=None):
    return client.post(f"/tasks/{task_id}/result", json={
        "task_id": task_id, "status": "failed", "executor_binding": binding,
        "summary": f"script test FAILED ({reason})", "pr_number": PR,
        "error_info": {"reason": f"script_test_{reason}", "final": True,
                       "script_test": {"outcome": "FAILED", "reason": reason,
                                       "head_sha": head, "base_sha": "b" * 40}},
    })


def _rebase_rounds(queue):
    return [task for task in queue.list_tasks()
            if task.task_type == "implement"
            and isinstance(task.context, dict)
            and task.context.get("auto_rebase_of")]


def _refusals(queue):
    return [event["terminal_reason"] for event in queue.get_exec_state("test-original")["events"]
            if event["event"] == "successor_refused"]


def _exhaust_budget(queue):
    context = {"repo": "owner/repo", "issue": 854, "pr_number": PR, "risk_tier": 2}
    queue.enqueue(TaskRequest(
        task_id="review-earlier", task_type="review", description="Earlier review",
        branch="fix/854-conflict", project="agent_crew", context=context))
    queue.submit_result("review-earlier", TaskResult(
        task_id="review-earlier", status="completed", summary="Review", pr_number=PR,
        verdict="request_changes", findings=["HIGH file.py:1 - conflict"]))
    queue.merge_task_context("test-original", {"prev_task_id": "review-earlier"})
    queue.record_successor_refusal("review-earlier", "fix_rounds_exhausted")

    return context


def _assert_refusal_and_grant(queue, notices, context):
    from tests.unit.test_issue_1081cr_lineage_admission import GRANT, RCA

    assert queue.outbox_get("test-original")["state"] == "applied"
    terminal = "successor_refused: fix_budget_exhausted"
    assert _rebase_rounds(queue) == []
    assert queue.get_task("test-original").context["lineage_terminal_reason"] == terminal
    assert _refusals(queue) == [terminal]
    assert len(notices) == 1 and "kind=successor_refused" in notices[0]
    assert "fix_budget_exhausted" in notices[0]
    assert queue.retryable_coordinator_notices() == []

    grant = {**GRANT, "issue": "owner/repo#854",
             "failure_rca": {**RCA, "evidence_ref": "test-original"}}
    assert queue.enqueue(TaskRequest(
        task_id="merge-main", task_type="implement", description="Merge main",
        branch="fix/854-conflict", project="agent_crew",
        context={**context, "prev_task_id": "test-original",
                 "technical_extra_round": grant})) == "merge-main"


def test_conflict_budget_refusal_survives_replay_and_allows_extra_round(harness):
    client, queue, notices, _ = harness
    context = _exhaust_budget(queue)
    for _ in range(2):
        record_dispatch_provenance(queue, "test-original")
        response = _conflict(client)
        assert response.status_code == 200, response.text
    _assert_refusal_and_grant(queue, notices, context)


def test_receipt_lock_exhaustion_keeps_exact_conflict_pending_until_replay(harness, monkeypatch):
    client, queue, notices, _ = harness
    context = _exhaust_budget(queue)
    attempts = []

    def locked(self, task_id, reason, **kwargs):
        attempts.append((task_id, reason))
        raise sqlite3.OperationalError("database is locked")

    assert queue.dequeue(role="tester", agent="codex").task_id == "test-original"
    nonce, = record_dispatch_provenance(queue, "test-original", agent="codex")
    binding = {"nonce": nonce, "presenter": "codex"}
    started = client.post("/tasks/test-original/start", json=binding).json()
    assert started["go"] and started["nonce_spent"]
    with monkeypatch.context() as patch:
        patch.setattr(TaskQueue, "record_successor_refusal", locked)
        response = _conflict(client, binding=binding)
        assert response.status_code == 503, response.text
        assert attempts == [("test-original", "fix_budget_exhausted")] * 3
        stored = queue.outbox_get("test-original")
        assert stored["state"] == "pending"
        assert nonce not in stored["result_json"]
        task = queue.get_task("test-original")
        assert task.status == "failed"
        assert json.loads(stored["result_json"])["error_info"] == task.error_info
        assert task.error_info["script_test"]["head_sha"] == HEAD_1
        assert client.post("/admin/replay-suppressed").json()["replayed"] == []
        assert len(attempts) == 6
        assert queue.outbox_get("test-original")["state"] == "pending"
        assert _refusals(queue) == []
        assert "lineage_terminal_reason" not in queue.get_task("test-original").context
        assert notices == []

    # The worker's CEA nonce is spent. Only the cascade may run again.
    def no_resubmit(*args, **kwargs):
        pytest.fail("replay attempted to submit the terminal result again")

    monkeypatch.setattr(TaskQueue, "submit_result", no_resubmit)
    assert client.post("/admin/replay-suppressed").json()["replayed"] == ["test-original"]
    assert client.post("/admin/replay-suppressed").json()["replayed"] == []
    assert queue.outbox_get("test-original")["result_json"] == stored["result_json"]
    _assert_refusal_and_grant(queue, notices, context)


@pytest.mark.parametrize("delivered", [False, True])
def test_restart_between_receipt_and_outbox_completion(harness, monkeypatch, delivered):
    from agent_crew import server

    client, queue, notices, head = harness
    context = _exhaust_budget(queue)
    record_dispatch_provenance(queue, "test-original")
    send = server.coordinator_notice_once

    def interrupt(*args, **kwargs):
        if delivered:
            send(*args, **kwargs)
        raise RuntimeError("interrupted during notice delivery")

    with monkeypatch.context() as patch:
        if delivered:
            patch.setattr(server, "coordinator_notice_once", interrupt)
        else:
            patch.setattr(TaskQueue, "claim_coordinator_notice", interrupt)
        response = _conflict(client)
        assert response.status_code == 503, response.text
    assert _refusals(queue) == ["successor_refused: fix_budget_exhausted"]
    assert len(notices) == int(delivered)
    notice = ("test-original", "successor_refused:conflict_rebase:fix_budget_exhausted")
    assert queue.retryable_coordinator_notices() == ([] if delivered else [notice])
    assert queue.outbox_get("test-original")["state"] == "pending"

    # Only delivery is owed, even if the PR has since moved.
    head["sha"] = HEAD_2
    with TestClient(_app(queue.db_path, notices)) as restarted:
        assert restarted.post("/admin/replay-suppressed").json()["replayed"] == []
    _assert_refusal_and_grant(queue, notices, context)


@pytest.mark.parametrize("reason", ["fix_budget_exhausted", "UNKNOWN_LINEAGE:fix_round"])
@pytest.mark.parametrize("fault", ["first_ack", "ack_unavailable", "lost_ack"])
def test_conflict_notice_after_send(harness, monkeypatch, reason, fault):
    from agent_crew.cea import store

    client, queue, notices, _ = harness
    assert queue.dequeue(role="tester", agent="codex").task_id == "test-original"
    nonce, = record_dispatch_provenance(queue, "test-original", agent="codex")
    binding = {"nonce": nonce, "presenter": "codex"}
    assert client.post("/tasks/test-original/start", json=binding).json()["nonce_spent"]
    monkeypatch.setattr(store, "consume_nonce", lambda *a, **kw: pytest.fail("nonce reused"))
    admissions = []

    def refuse(self, task, **kwargs):
        admissions.append(task.task_id)
        raise LineageHumanGateError("earlier", reason)

    monkeypatch.setattr(TaskQueue, "enqueue", refuse)
    kind = f"successor_refused:conflict_rebase:{reason}"
    append = TaskQueue._append_exec_event_on
    acks = []

    def interrupt_ack(conn, task_id, event, at, **fields):
        if event == "coordinator_notice_delivered" and fields["kind"] == kind:
            assert notices
            acks.append(task_id)
            if fault == "lost_ack":
                # Leave exactly the durable state at process death after sending.
                return
            if fault == "ack_unavailable" or len(acks) == 1:
                conn.execute("""
                    CREATE TEMP TRIGGER abort_ack BEFORE INSERT ON task_exec_events
                    WHEN NEW.event='coordinator_notice_delivered'
                    BEGIN SELECT RAISE(ABORT, 'ack failed'); END
                """)
        append(conn, task_id, event, at, **fields)

    with monkeypatch.context() as patch:
        patch.setattr(TaskQueue, "_append_exec_event_on", staticmethod(interrupt_ack))
        if fault == "lost_ack":
            # Interrupt before the outbox is applied, so startup replays it too.
            patch.setattr(TaskQueue, "outbox_mark_applied", lambda *a: False)
        response = _conflict(client, binding=binding)
        assert response.status_code == (503 if fault == "lost_ack" else 200), response.text
    assert acks and len(notices) == 1
    with sqlite3.connect(queue.db_path) as conn:
        conn.execute("UPDATE task_exec_events SET at=at-31 WHERE event='coordinator_notice'")
    pending = [("test-original", kind)] if fault == "ack_unavailable" else []
    assert queue.retryable_coordinator_notices() == pending

    with TestClient(_app(queue.db_path, notices)) as restarted:
        restarted.app.state.watchdog_tick(time.time())
        restarted.app.state.watchdog_tick(time.time())
        assert restarted.post("/admin/replay-suppressed").json()["replayed"] == []
    assert len(notices) == 1 and "kind=successor_refused" in notices[0] and reason in notices[0]
    assert len(admissions) == 1 and not _rebase_rounds(queue)
    assert _refusals(queue) == ([] if reason.startswith("UNKNOWN_LINEAGE")
                                else [f"successor_refused: {reason}"])
    assert queue.outbox_get("test-original")["state"] == "applied"
    assert queue.retryable_coordinator_notices() == []
    events = [e["event"] for e in queue.get_exec_state("test-original")["events"]
              if e.get("kind") == kind]
    assert events.count("coordinator_notice") == 1
    assert "coordinator_notice_failed" not in events
    if fault == "lost_ack":
        assert events.count("coordinator_notice_unresolved") == 1
        assert "coordinator_notice_delivered" not in events
    else:
        assert events.count("coordinator_notice_delivered") == 1


@pytest.mark.parametrize("lost_responses", [1, 2])
def test_conflict_notice_ack_retry_after_commit_is_idempotent(harness, monkeypatch, lost_responses):
    client, queue, notices, _ = harness
    _exhaust_budget(queue)
    record_dispatch_provenance(queue, "test-original")
    finish = TaskQueue.finish_coordinator_notice

    def lost_response(self, task_id, kind, *, delivered):
        nonlocal lost_responses
        lost_responses -= 1
        if not lost_responses:
            monkeypatch.setattr(TaskQueue, "finish_coordinator_notice", finish)
        finish(self, task_id, kind, delivered=delivered)
        raise RuntimeError("ack committed but response lost")

    monkeypatch.setattr(TaskQueue, "finish_coordinator_notice", lost_response)
    assert _conflict(client).status_code == 200
    assert lost_responses == 0
    assert queue.retryable_coordinator_notices() == []
    with TestClient(_app(queue.db_path, notices)) as restarted:
        restarted.app.state.watchdog_tick(time.time())
    assert len(notices) == 1
    events = [e["event"] for e in queue.get_exec_state("test-original")["events"]]
    assert events.count("coordinator_notice_delivered") == 1
    assert "coordinator_notice_failed" not in events
    assert "coordinator_notice_ack_pending" not in events


def test_stale_ack_pending_after_delivered_needs_no_watchdog_work(harness):
    client, queue, notices, _ = harness
    _exhaust_budget(queue)
    record_dispatch_provenance(queue, "test-original")
    assert _conflict(client).status_code == 200
    queue.record_exec_event("test-original", "coordinator_notice_ack_pending", kind=CAP_NOTICE)
    with TestClient(_app(queue.db_path, notices)) as restarted:
        for _ in range(2):
            assert queue.retryable_coordinator_notices() == []
            restarted.app.state.watchdog_tick(time.time())
    assert len(notices) == 1
    events = queue.get_exec_state("test-original")["events"]
    assert sum(e["event"] == "coordinator_notice_delivered" for e in events) == 1


@pytest.mark.parametrize("recover", [True, False])
def test_conflict_callback_explicit_not_sent_allows_bounded_retry(harness, recover):
    from agent_crew.notify import DeliveryOutcome

    _, queue, _, _ = harness
    _exhaust_budget(queue)
    record_dispatch_provenance(queue, "test-original")
    attempts = []

    def pre_write_check(message):
        attempts.append(message)
        if recover and len(attempts) > 1:
            return True
        return DeliveryOutcome.NOT_SENT

    with TestClient(_app(queue.db_path, notify_fn=pre_write_check)) as client:
        assert _conflict(client).status_code == 200
        assert queue.retryable_coordinator_notices() == [("test-original", CAP_NOTICE)]
        for _ in range(4):
            client.app.state.watchdog_tick(time.time())
    assert len(attempts) == (2 if recover else 3)
    assert len(set(attempts)) == 1
    assert queue.retryable_coordinator_notices() == []
    events = [e["event"] for e in queue.get_exec_state("test-original")["events"]
              if e.get("kind") == CAP_NOTICE]
    assert events.count("coordinator_notice_failed") == (1 if recover else 3)
    assert events[-1] == ("coordinator_notice_delivered" if recover else "coordinator_notice_gave_up")
    assert _refusals(queue) == ["successor_refused: fix_budget_exhausted"]


@pytest.mark.parametrize("reason", ["fix_budget_exhausted", "UNKNOWN_LINEAGE:fix_round"])
def test_notice_write_failure_rolls_back_the_whole_refusal(harness, monkeypatch, reason):
    client, queue, notices, _ = harness

    def refuse(*args, **kwargs):
        raise LineageHumanGateError("earlier", reason)

    monkeypatch.setattr(TaskQueue, "enqueue", refuse)
    record_dispatch_provenance(queue, "test-original")
    with sqlite3.connect(queue.db_path) as conn:
        conn.execute("""
            CREATE TRIGGER interrupt_notice BEFORE INSERT ON task_exec_events
            WHEN NEW.event='coordinator_notice_pending'
            BEGIN SELECT RAISE(ABORT, 'notice storage failed'); END
        """)
    assert _conflict(client).status_code == 503
    assert queue.outbox_get("test-original")["state"] == "pending"
    context = queue.get_task_context("test-original")
    assert "lineage_terminal_reason" not in context and "cascade_outcome" not in context
    assert _refusals(queue) == [] and notices == []
    with sqlite3.connect(queue.db_path) as conn:
        conn.execute("DROP TRIGGER interrupt_notice")
    assert client.post("/admin/replay-suppressed").json()["replayed"] == ["test-original"]
    assert len(notices) == 1 and reason in notices[0]
    assert _refusals(queue) == ([] if reason.startswith("UNKNOWN_LINEAGE")
                                else [f"successor_refused: {reason}"])


def test_unreleased_lease_rechecks_stop_and_head_before_retry(harness, monkeypatch):
    client, queue, notices, head = harness
    _exhaust_budget(queue)
    record_dispatch_provenance(queue, "test-original")

    def unavailable(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    with monkeypatch.context() as patch:
        patch.setattr(TaskQueue, "record_successor_refusal", unavailable)
        patch.setattr(TaskQueue, "outbox_finish_claim", unavailable)
        assert _conflict(client).status_code == 503
    assert queue.outbox_get("test-original")["state"] == "replaying"
    assert client.post("/admin/replay-suppressed").json()["replayed"] == []
    with sqlite3.connect(queue.db_path) as conn:
        conn.execute("UPDATE cascade_outbox SET lease_expires_at=0 WHERE parent_task_id='test-original'")
    queue.set_stop_epoch(True)
    assert client.post("/admin/replay-suppressed").json()["status"] == "skipped"
    assert notices == []
    epoch = queue.get_stop_epoch()["epoch"]
    assert queue.resume_stop(generation=epoch + 1, who="owner:test", decision_id="D-51-9")["resumed"]
    head["sha"] = ""
    assert client.post("/admin/replay-suppressed").json()["replayed"] == []
    assert queue.outbox_get("test-original")["state"] == "pending"
    assert notices == []
    head["sha"] = HEAD_2
    client.post("/admin/replay-suppressed")
    assert _refusals(queue) == ["successor_refused: test_not_run:head_moved"]
    assert _rebase_rounds(queue) == []
    assert len(notices) == 1 and "lineage_end" in notices[0]


@pytest.mark.parametrize("reason", ["fix_rounds_exhausted", "fix_grant_exhausted",
                                    "UNKNOWN_LINEAGE:fix_round"])
def test_conflict_gate_notifies_but_only_caps_leave_receipts(harness, monkeypatch, reason):
    client, queue, notices, _ = harness

    def refuse(*args, **kwargs):
        raise LineageHumanGateError("earlier", reason)

    monkeypatch.setattr(TaskQueue, "enqueue", refuse)
    record_dispatch_provenance(queue, "test-original")
    response = _conflict(client)

    assert response.status_code == 200, response.text
    assert _rebase_rounds(queue) == []
    terminal = None if reason.startswith("UNKNOWN_LINEAGE") else f"successor_refused: {reason}"
    assert queue.get_task("test-original").context.get("lineage_terminal_reason") == terminal
    assert _refusals(queue) == ([terminal] if terminal else [])
    assert len(notices) == 1 and "kind=successor_refused" in notices[0]
    assert reason in notices[0]


def test_conflict_enqueues_one_rebase_round_without_failure_notice(harness):
    client, queue, notices, _ = harness

    record_dispatch_provenance(queue, "test-original")
    response = _conflict(client)

    assert response.status_code == 200, response.text
    rounds = _rebase_rounds(queue)
    assert len(rounds) == 1
    task = rounds[0]
    assert task.branch == "fix/854-conflict"
    assert task.context["pr_number"] == PR
    assert task.context["prev_task_id"] == "test-original"
    assert task.context["auto_rebase_of"] == "test-original"
    assert task.context["artifact_kind"] == "rebase"
    assert task.context["rebase_onto"] == "main"
    assert task.context["rebase_source_sha"] == HEAD_1
    assert task.context["rebase_onto_sha"] == "b" * 40  # #908 dispatch floor
    assert task.context["issue"] == 854
    assert task.context["repo"] == "owner/repo"
    assert task.context["risk_tier"] == 2
    assert "origin/main" in task.description
    assert "force-push" in task.description
    assert _refusals(queue) == []
    assert notices == []

    record_dispatch_provenance(queue, "test-original")
    replay = _conflict(client)
    assert replay.status_code == 200, replay.text
    assert len(_rebase_rounds(queue)) == 1
    assert notices == []


@pytest.mark.parametrize("pr_state", ["merged", "closed", None])
def test_terminal_or_unknown_pr_does_not_enqueue_rebase(harness, monkeypatch, pr_state):
    import agent_crew.github as github

    client, queue, notices, _ = harness
    monkeypatch.setattr(github, "pr_state", lambda *args, **kwargs: pr_state)

    record_dispatch_provenance(queue, "test-original")
    response = _conflict(client)

    assert response.status_code == 200, response.text
    assert _rebase_rounds(queue) == []
    assert len(notices) == 1 and "lineage_end" in notices[0]


@pytest.mark.parametrize("current_head", [HEAD_2, ""])
def test_moved_or_unreadable_pr_head_does_not_enqueue_rebase(harness, current_head):
    client, queue, notices, head = harness
    head["sha"] = current_head

    record_dispatch_provenance(queue, "test-original")
    response = _conflict(client)

    assert response.status_code == 200, response.text
    assert _rebase_rounds(queue) == []
    assert len(notices) == 1 and "lineage_end" in notices[0]


def test_second_conflict_on_rebase_lineage_notifies_without_new_round(harness):
    client, queue, notices, head = harness
    record_dispatch_provenance(queue, "test-original")
    assert _conflict(client).status_code == 200
    rebase_id = _rebase_rounds(queue)[0].task_id
    queue.enqueue(TaskRequest(
        task_id="review-rebase", task_type="review", description="review rebased PR",
        branch="fix/854-conflict", project="agent_crew",
        context={"prev_task_id": rebase_id, "pr_number": PR,
                 "repo": "owner/repo", "issue": 854, "risk_tier": 2,
                 "reviewed_sha": HEAD_2}), ingress="http.tasks")
    with sqlite3.connect(queue.db_path) as conn:
        conn.execute("UPDATE tasks SET status='completed' WHERE task_id='review-rebase'")
    queue.enqueue(TaskRequest(
        task_id="test-second", task_type="test", description="test rebased PR",
        branch="fix/854-conflict", project="agent_crew",
        context={"prev_task_id": "review-rebase", "pr_number": PR,
                 "repo": "owner/repo", "issue": 854, "risk_tier": 2,
                 "reviewed_sha": HEAD_2}), ingress="http.tasks")
    head["sha"] = HEAD_2

    record_dispatch_provenance(queue, "test-second")
    response = _conflict(client, "test-second", HEAD_2)

    assert response.status_code == 200, response.text
    assert len(_rebase_rounds(queue)) == 1
    assert len(notices) == 1
    assert "lineage_end" in notices[0]


def test_kill_switch_preserves_old_terminal_notice(harness, monkeypatch):
    client, queue, notices, _ = harness
    monkeypatch.setenv("AGENT_CREW_AUTO_REBASE_ON_CONFLICT", "0")

    record_dispatch_provenance(queue, "test-original")
    response = _conflict(client)

    assert response.status_code == 200, response.text
    assert _rebase_rounds(queue) == []
    assert len(notices) == 1 and "lineage_end" in notices[0]


def test_other_not_run_reason_is_unchanged(harness):
    client, queue, notices, _ = harness

    record_dispatch_provenance(queue, "test-original")
    response = _conflict(client, reason="exit_code_2")

    assert response.status_code == 200, response.text
    assert _rebase_rounds(queue) == []
    assert len(notices) == 1 and "lineage_end" in notices[0]


def test_rebase_round_commit_passes_existing_artifact_verifier(tmp_path):
    def git(cwd, *args):
        return subprocess.run(
            ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
             *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()

    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "-q", "--bare", str(origin))
    work = tmp_path / "work"
    git(tmp_path, "clone", "-q", str(origin), str(work))
    git(work, "checkout", "-q", "-b", "main")
    (work / "base.txt").write_text("base\n")
    git(work, "add", "base.txt")
    git(work, "commit", "-q", "-m", "base")
    git(work, "push", "-q", "origin", "main")
    git(work, "checkout", "-q", "-b", "fix/854-conflict")
    (work / "feature.txt").write_text("feature\n")
    git(work, "add", "feature.txt")
    git(work, "commit", "-q", "-m", "feature")
    source = git(work, "rev-parse", "HEAD")
    git(work, "push", "-q", "origin", "fix/854-conflict")
    verifier = tmp_path / "verifier"
    git(tmp_path, "clone", "-q", str(origin), str(verifier))
    git(work, "checkout", "-q", "main")
    (work / "main.txt").write_text("main moved\n")
    git(work, "add", "main.txt")
    git(work, "commit", "-q", "-m", "main moved")
    git(work, "push", "-q", "origin", "main")
    git(work, "checkout", "-q", "fix/854-conflict")
    git(work, "rebase", "-q", "main")
    commit = git(work, "rev-parse", "HEAD")
    git(work, "push", "-q", "--force", "origin", "fix/854-conflict")
    task = TaskRequest(
        task_id="rebase-pr854", task_type="implement", description="rebase",
        branch="fix/854-conflict", context={"rebase_onto": "main",
                                            "rebase_source_sha": source})
    result = TaskResult(task_id=task.task_id, status="completed", summary="rebased",
                        branch=task.branch, commit=commit)

    passed, detail = verify_rebase_artifact(task, result, repo_cwd=str(verifier))

    assert passed, detail
    assert "origin/main" in detail


def _assert_unresolved(client, queue):
    events = client.get("/tasks/test-original").json()["execution"]["events"]
    scoped = [e for e in events if e.get("kind") == CAP_NOTICE]
    assert [e["event"] for e in scoped] == [
        "coordinator_notice_pending", "coordinator_notice", "coordinator_notice_unresolved"]
    assert scoped[-1]["disposition"] == "UNRESOLVED"
    assert scoped[-1]["outcome"] == "AMBIGUOUS"
    assert scoped[-1]["claim_event_id"] == scoped[1]["event_id"]
    assert queue.retryable_coordinator_notices() == []
    assert _refusals(queue) == ["successor_refused: fix_budget_exhausted"]
    assert not _rebase_rounds(queue)


@pytest.mark.parametrize("fault", ["command_timeout", "command_nonzero", "telegram_timeout",
                                   "telegram_write_error", "telegram_bad_response"])
def test_ambiguous_sink_never_falls_back_or_retries(harness, monkeypatch, fault):
    _, queue, _, _ = harness
    _exhaust_budget(queue)
    record_dispatch_provenance(queue, "test-original")
    accepted = []
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "test")
    if fault.startswith("command"):
        monkeypatch.setenv("AGENT_CREW_COORDINATOR_NOTICE_CMD", "test-sink")
        run = subprocess.run

        def command(argv, **kwargs):
            if argv != ["test-sink"]:
                return run(argv, **kwargs)
            accepted.append(kwargs["input"])
            if fault == "command_timeout":
                raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
            return subprocess.CompletedProcess(argv, 1)

        monkeypatch.setattr(subprocess, "run", command)

    def telegram(url, *, json, timeout):
        accepted.append(json["text"])
        if fault == "telegram_timeout":
            raise httpx.ReadTimeout("accepted but response lost")
        if fault == "telegram_write_error":
            raise httpx.WriteError("connection dropped")
        return httpx.Response(200, text="missing confirmation")

    monkeypatch.setattr(httpx, "post", telegram)
    with TestClient(_app(queue.db_path)) as client:
        assert _conflict(client).status_code == 200
        _assert_unresolved(client, queue)
    with TestClient(_app(queue.db_path)) as restarted:
        for _ in range(2):
            restarted.app.state.watchdog_tick(time.time())
            restarted.app.state.coordinator_notice("test-original", CAP_NOTICE)
        _assert_unresolved(restarted, queue)
    assert len(accepted) == 1 and "fix_budget_exhausted" in accepted[0]


@pytest.mark.parametrize("sent", [False, True])
def test_expired_conflict_claim_reconciled_once_without_resend(harness, monkeypatch, sent):
    client, queue, notices, _ = harness
    _exhaust_budget(queue)
    record_dispatch_provenance(queue, "test-original")
    claim = TaskQueue.claim_coordinator_notice

    def crash(self, task_id, kind, **kwargs):
        assert claim(self, task_id, kind, **kwargs)
        if sent:
            notices.append(kwargs["detail"])
        raise RuntimeError("process interrupted without recording outcome")

    with monkeypatch.context() as patch:
        patch.setattr(TaskQueue, "claim_coordinator_notice", crash)
        assert _conflict(client).status_code == 503
    assert queue.retryable_coordinator_notices() == []
    assert _refusals(queue) == ["successor_refused: fix_budget_exhausted"]

    def expire_claim():
        with sqlite3.connect(queue.db_path) as conn:
            conn.execute("UPDATE task_exec_events SET at=at-31 WHERE event='coordinator_notice'")

    # Exercise both recovery paths. A lease can expire before startup
    # replay or after replay has handed delivery over to the watchdog.
    if sent:
        expire_claim()
    with TestClient(_app(queue.db_path, notices)) as restarted:
        assert len(notices) == int(sent)
        if sent:
            _assert_unresolved(restarted, queue)
        else:
            expire_claim()
        for _ in range(2):
            restarted.app.state.watchdog_tick(time.time())
        _assert_unresolved(restarted, queue)
        assert len(notices) == int(sent)


@pytest.mark.parametrize("sink", ["missing", "refused", "confirmed", "command_missing"])
def test_conflict_sink_proof_controls_retry(harness, monkeypatch, sink):
    _, queue, _, _ = harness
    _exhaust_budget(queue)
    record_dispatch_provenance(queue, "test-original")
    posts = []
    if sink != "missing":
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test")
        monkeypatch.setenv("TELEGRAM_CHAT_ID", "test")
    if sink == "command_missing":
        monkeypatch.setenv("AGENT_CREW_COORDINATOR_NOTICE_CMD", "/nonexistent/test-sink")

    def telegram(url, *, json, timeout):
        posts.append(json["text"])
        if sink == "refused":
            raise httpx.ConnectError("connection refused")
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(httpx, "post", telegram)
    with TestClient(_app(queue.db_path)) as client:
        assert _conflict(client).status_code == 200
        for _ in range(4):
            client.app.state.watchdog_tick(time.time())
    assert _refusals(queue) == ["successor_refused: fix_budget_exhausted"]
    events = [e["event"] for e in queue.get_exec_state("test-original")["events"]
              if e.get("kind") == CAP_NOTICE]
    assert queue.retryable_coordinator_notices() == []
    if sink in ("missing", "refused"):
        assert len(posts) == (0 if sink == "missing" else 3)
        assert events.count("coordinator_notice_failed") == 3
        assert events[-1] == "coordinator_notice_gave_up"
    else:
        assert len(posts) == 1
        assert events.count("coordinator_notice_delivered") == 1
        assert "coordinator_notice_failed" not in events


@pytest.mark.parametrize("receipt_error", [ConnectionRefusedError, OSError, None])
def test_uncertain_custom_sink_waits_for_receiver_confirmation(harness, monkeypatch, receipt_error):
    from agent_crew import server

    _, queue, notices, _ = harness
    _exhaust_budget(queue)
    record_dispatch_provenance(queue, "test-original")
    admissions = []
    enqueue = TaskQueue.enqueue

    def track_enqueue(self, task, **kwargs):
        admissions.append(task.task_id)
        return enqueue(self, task, **kwargs)

    def accepted(message):
        notices.append(message)
        if len(notices) > 1:
            return True  # A blind retry would cause a second acceptance.
        if receipt_error:
            raise receipt_error("receipt lookup failed after write")
        return False  # Legacy boolean failure gives no proof of non-delivery.

    def no_fallback(message):
        pytest.fail("attempted a second sink after callback acceptance")

    monkeypatch.setattr(TaskQueue, "enqueue", track_enqueue)
    monkeypatch.setattr(server, "_command_notice_outcome", no_fallback)
    monkeypatch.setattr(server, "conflict_telegram_outcome", no_fallback)
    with TestClient(_app(queue.db_path, notify_fn=accepted)) as client:
        # Interrupt after the callback so startup has a real cascade to replay.
        with monkeypatch.context() as patch:
            patch.setattr(TaskQueue, "outbox_mark_applied", lambda *args: False)
            assert _conflict(client).status_code == 503
        assert queue.outbox_get("test-original")["state"] == "pending"
        evidence = _refusals(queue)
        assert evidence == ["successor_refused: fix_budget_exhausted"]

    with TestClient(_app(queue.db_path, notify_fn=accepted)) as restarted:
        assert queue.outbox_get("test-original")["state"] == "applied"
        assert restarted.post("/admin/replay-suppressed").json()["replayed"] == []
        for _ in range(3):
            restarted.app.state.watchdog_tick(time.time())
        assert len(notices) == 1
        assert len(admissions) == 1
        assert _refusals(queue) == evidence
        _assert_unresolved(restarted, queue)

        # Repeated receiver confirmations must close the uncertainty only once.
        for _ in range(2):
            queue.finish_coordinator_notice("test-original", CAP_NOTICE, delivered=True)
            restarted.app.state.coordinator_notice("test-original", CAP_NOTICE)
    events = [e["event"] for e in queue.get_exec_state("test-original")["events"]
              if e.get("kind") == CAP_NOTICE]
    assert events[-2:] == ["coordinator_notice_unresolved", "coordinator_notice_delivered"]
    assert len(notices) == 1
    assert queue.retryable_coordinator_notices() == []
