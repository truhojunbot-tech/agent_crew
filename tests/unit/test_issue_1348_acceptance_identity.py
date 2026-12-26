"""#1348 corrective round (c8085078708 & review-fix-1348-dr-cx-r0 c7886815036).

Covers:
- Direct causal result acceptance identity recorded atomically in submit_result
  (task, claim/lease, attempt, dispatch agent/channel, result event/time, exact
  commit, acceptance kind).
- Refused / rolled-back / stale-lease results write nothing.
- Multiple / reclaimed dispatch records only the accepted attempt's identity
  (including channel/lease), never latest dispatch or requested context.
- Recovered and legacy rows (no backfill).
- Same-head replay idempotence.
- HEAD movement after supplemented review approval (HTTP & MCP requeue_review_at_head)
  plus rejection of stale pre-supersession acceptance_id.
- New head B with inherited approval at A kept distinct in the frozen request
  (both post-approval fix and HEAD-moved review).
- Provider capacity RE_ADMIT recovery on a child of a corrected parent (preserving
  inherited prev_task_id while refusing unverified/stale retries).
- Reviewer mismatch, #1179 independence guard, and request sealing at freeze boundary.
"""

from __future__ import annotations

import sqlite3
import types
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from agent_crew import chatgpt_review as cr
from agent_crew.cea.engine import EngineConfig
from agent_crew.mcp_server import build_mcp_server
from agent_crew.pipeline import requeue_review_at_head
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import (
    AdmissionRefused,
    LateResultRejected,
    SupersededAcceptance,
    StaleDispatchReservation,
    TaskQueue,
    _CEA_SYSTEM_SUCCESSOR_PROVENANCE,
)
from agent_crew.server import create_app
from tests.dispatch_provenance import record_dispatch_provenance
from tests.unit.test_sev0_cea_s2c_writer_callsites import ADVISORY, WIRED, admitted

ENFORCE = {"mode": "enforce"}


REPO = "truhojunbot-tech/agent_crew"
PR = 1351
BASE = "0" * 40
SHA_A = "a" * 40
SHA_B = "b" * 40
PULL_B = {
    "html_url": f"https://github.com/{REPO}/pull/{PR}",
    "base": {"sha": BASE},
    "head": {"sha": SHA_B},
    "body": "12 passed",
}
FILES = ["src/agent_crew/queue.py", "src/agent_crew/chatgpt_review.py"]


@pytest.fixture
def tmp_db(tmp_path):
    return str(tmp_path / "tasks.db")


@pytest.fixture
def queue(tmp_db):
    return TaskQueue(tmp_db)


def _add(queue: TaskQueue, task_id: str, task_type: str, desc: str, *, project: str = "agent_crew", **ctx):
    context = {"pr_number": PR, "repo": REPO, "base_branch": "main",
               "issue": 1348, "risk_tier": 2, **ctx}
    queue.enqueue(TaskRequest(
        task_id=task_id, task_type=task_type, description=desc,
        branch="agent/1348-producer-binding", context=context, project=project,
    ))


def _dispatch_impl(queue: TaskQueue, task_id: str, *, agent: str, channel: str,
                   target: str, lease_owner: str | None, skip: set[str] | None = None):
    claimed = queue.dequeue(agent=agent, role="implementer", claim_source="dispatcher",
                            skip_task_ids=skip or set())
    assert claimed is not None and claimed.task_id == task_id
    nonce = queue.record_dispatch(
        task_id, channel=channel, agent=agent, target=target, lease_owner=lease_owner,
    )
    assert nonce
    assert queue.start_execution(task_id, nonce, presenter=agent)["go"] is True
    return nonce


def _render(queue: TaskQueue, review_id: str, sha: str = SHA_B) -> dict:
    task = queue.get_task(review_id)
    assert task is not None
    pull = {**PULL_B, "head": {"sha": sha}}
    return cr._request_body(
        queue, task, REPO, PR, sha, pull, FILES,
        {"repo": REPO, "number": PR}, "truhojunbot-tech", 1000.0,
    )


# ---------------------------------------------------------------------------
# 1. Direct causal acceptance identity written atomically in submit_result
# ---------------------------------------------------------------------------

@pytest.fixture(params=["http", "mcp"])
def submit_impl(request, tmp_db, monkeypatch):
    """Use the worker ingress. Each test controls when to create the review."""
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setattr("agent_crew.server._pipeline_auto_enqueue_review", lambda *a, **k: None)
    monkeypatch.setattr("agent_crew.mcp_server.auto_enqueue_review", lambda *a, **k: None)

    def submit(task_id, nonce, **binding):
        payload = dict(task_id=task_id, status="completed", summary="fixed",
                       branch="agent/1348-producer-binding", commit=SHA_B, pr_number=PR,
                       executor_binding={"nonce": nonce, **binding})
        if request.param == "mcp":
            tool = build_mcp_server(tmp_db)._tool_manager._tools["submit_result"].fn
            reply = tool(**payload)
            assert reply["acknowledged"], reply
        else:
            app = create_app(tmp_db, watchdog_disabled=True, anomaly_disabled=True,
                             pane_map={}, coordinator_notify_fn=lambda _: True)
            with TestClient(app) as client:
                response = client.post(f"/tasks/{task_id}/result", json=payload)
                assert response.status_code == 200, response.text
                reply = response.json()
        assert not reply.get("held"), reply
    return submit


@pytest.mark.parametrize("fault", ["event", "ignored_event", "link"])
def test_result_event_and_link_are_required(tmp_db, queue, submit_impl, fault):
    _add(queue, "impl-event", "implement", "spec")
    nonce = _dispatch_impl(queue, "impl-event", agent="codex", channel="codex_exec",
                           target="pid:42", lease_owner="codex:pid:42")
    with sqlite3.connect(tmp_db) as conn:
        receipts = conn.execute("SELECT * FROM authorization_receipts").fetchall()
        trigger = ("INSERT ON task_exec_events WHEN NEW.event='result'"
                   if fault != "link" else "UPDATE OF result_event_id ON result_acceptances")
        action = "RAISE(ABORT, 'event refused')" if fault == "event" else "RAISE(IGNORE)"
        conn.execute(f"CREATE TRIGGER refuse BEFORE {trigger} BEGIN SELECT {action}; END")
    with pytest.raises(sqlite3.IntegrityError):
        submit_impl("impl-event", nonce)
    with sqlite3.connect(tmp_db) as conn:
        assert conn.execute("SELECT * FROM authorization_receipts").fetchall() == receipts
        assert conn.execute("SELECT status, lease_owner, result_posted_at, summary FROM tasks").fetchone() == (
            "in_progress", "codex:pid:42", None, None)
        assert not conn.execute("SELECT 1 FROM result_acceptances").fetchall()
        assert not conn.execute("SELECT 1 FROM cascade_outbox").fetchall()
        assert not conn.execute("SELECT 1 FROM task_exec_events WHERE event='result'").fetchall()
        conn.execute("DROP TRIGGER refuse")
    submit_impl("impl-event", nonce)
    result = TaskQueue(tmp_db).get_result("impl-event")
    assert result.producer_lease_owner == "codex:pid:42"
    with sqlite3.connect(tmp_db) as conn:
        assert conn.execute("SELECT event_id, at FROM task_exec_events WHERE event='result'").fetchall() == [
            (result.result_event_id, result.accepted_at)]
        assert conn.execute("SELECT acceptance_id FROM cascade_outbox").fetchall() == [(result.acceptance_id,)]
        assert conn.execute("SELECT lease_owner, result_posted_at FROM tasks").fetchone() == (
            None, result.accepted_at)


@pytest.mark.parametrize("window", ["before", "after", "double", "ended"])
def test_pid_bind_is_exclusive_to_its_reservation(tmp_db, submit_impl, window):
    q = TaskQueue(tmp_db, cea_config=EngineConfig(**ADVISORY, default_max_attempts=2),
                  cea_providers=dict(WIRED))
    _add(q, "fix-bind", "implement", "fix", **admitted({"fix_round": 1}))

    def reserve():
        assert q.dequeue(agent="codex", role="implementer", claim_source="dispatcher")
        return q.record_dispatch("fix-bind", channel="codex_exec", agent="codex",
                                 reserve_target=True)

    def bind(reservation, pid):
        q.bind_dispatch_target("fix-bind", reservation=reservation,
                               target=f"pid:{pid}", lease_owner=f"codex:pid:{pid}",
                               raise_on_error=True)

    first = reserve()
    q.requeue("fix-bind")
    second = reserve()
    assert first.nonce and second.nonce and first.nonce != second.nonce
    if window == "before":
        for invalid in (first, replace(second, receipt_id="wrong"), replace(second, nonce=first.nonce)):
            with pytest.raises(StaleDispatchReservation):
                bind(invalid, 101)
        # The last attempt matched the task row but failed the nonce update.
        assert q.get_exec_state("fix-bind")["dispatch_target"] == "codex:pending"
    bind(second, 202)
    if window in ("after", "double"):
        with pytest.raises(StaleDispatchReservation):
            bind(first if window == "after" else second, 303)
    q = TaskQueue(tmp_db, cea_config=EngineConfig(mode="off"))
    assert q.start_execution("fix-bind", second.nonce)["nonce_spent"]
    submit_impl("fix-bind", second.nonce)
    if window == "ended":
        with pytest.raises(StaleDispatchReservation):
            bind(second, 404)
    with sqlite3.connect(tmp_db) as conn:
        assert conn.execute("SELECT dispatch_target, lease_owner FROM tasks").fetchone() == ("pid:202", None)
        assert conn.execute("SELECT lease_owner FROM dispatch_nonces ORDER BY dispatch_attempt").fetchall() == [
            ("codex:pending",), ("codex:pid:202",)]
    result = q.get_result("fix-bind")
    assert (result.producer_attempt, result.producer_lease_owner) == ("2", "codex:pid:202")
    _add(q, "review-bind", "review", "Review PR #1351 for task fix-bind.",
         prev_task_id="fix-bind", reviewed_sha=SHA_B, fix_round=1)
    assert q.dequeue(role="reviewer", agent="chatgpt")
    q.record_dispatch("review-bind", channel=cr.DISPATCH_CHANNEL, agent="chatgpt",
                      target=f"{REPO}#{PR}", lease_owner="chatgpt:review-bind")
    req = _render(q, "review-bind")
    _, frozen = q.freeze_review_request(
        "review-bind", event=cr.REVIEW_REQUEST_FROZEN_EVENT, sha=SHA_B,
        artifact=cr._artifact_snapshot(q.get_task("review-bind"), SHA_B),
        request=req, attempt=1, at=1000.0, extra={})
    evidence = frozen["producer_evidence"]
    assert evidence["producer_attempt"] == "2"
    assert evidence["producer_lease_owner"] == "codex:pid:202"
    assert evidence["result_event_id"] == result.result_event_id


def test_worker_reports_before_first_pid_bind(queue, submit_impl):
    _add(queue, "fast", "implement", "spec")
    assert queue.dequeue(agent="codex", role="implementer", claim_source="dispatcher")
    reservation = queue.record_dispatch("fast", channel="codex_exec", agent="codex", reserve_target=True)
    assert queue.start_execution("fast", reservation.nonce)["nonce_spent"]
    submit_impl("fast", reservation.nonce)
    with pytest.raises(StaleDispatchReservation):
        queue.bind_dispatch_target("fast", reservation=reservation,
                                   target="pid:7", lease_owner="codex:pid:7")
    assert queue.get_exec_state("fast")["lease_owner"] is None
    result = queue.get_result("fast")
    assert result.producer_attempt == "1" and result.producer_agent == "codex"
    assert result.acceptance_kind == "direct_claim" and result.producer_lease_owner is None


def test_acceptance_identity_records_full_causal_fields_in_same_txn(queue, tmp_db):
    _add(queue, "impl-1", "implement", "root spec", implementer_agent="claude")
    nonce = _dispatch_impl(
        queue, "impl-1", agent="codex", channel="codex_exec",
        target="pid:42", lease_owner="codex:pid:42",
    )
    res = TaskResult(
        task_id="impl-1", status="completed", summary="fixed",
        branch="agent/1348-producer-binding", commit=SHA_B, pr_number=PR,
    )
    accepted = queue.submit_result("impl-1", res, nonce=nonce, presenter="claude", worker_entry=True)
    with sqlite3.connect(tmp_db) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM result_acceptances WHERE acceptance_id=?",
            (accepted.acceptance_id,),
        ).fetchone()
        ev = conn.execute(
            "SELECT event_id, event, at FROM task_exec_events WHERE event_id=?",
            (row["result_event_id"],),
        ).fetchone()
    assert row is not None
    assert row["task_id"] == "impl-1"
    assert row["dispatch_attempt"] == 1
    assert row["producer_attempt"] == "1"
    assert row["producer_agent"] == "codex"
    assert row["producer_channel"] == "codex_exec"
    assert row["producer_lease_owner"] == "codex:pid:42"
    assert row["submitted_commit"] == SHA_B
    assert row["acceptance_kind"] == "direct_lease"
    assert row["accepted_at"] == ev["at"]
    assert ev["event"] == "result"
    stored = queue.get_result("impl-1")
    assert stored is not None
    assert stored.producer_channel == "codex_exec"
    assert stored.producer_lease_owner == "codex:pid:42"
    assert stored.acceptance_kind == "direct_lease"
    assert stored.result_event_id == ev["event_id"]
    assert stored.accepted_at == ev["at"]


def test_reclaimed_dispatch_binds_accepted_attempt_channel_and_lease(queue, tmp_db):
    _add(queue, "impl-reclaim", "implement", "spec", implementer_agent="claude")
    first_nonce = _dispatch_impl(
        queue, "impl-reclaim", agent="codex", channel="codex_exec",
        target="pid:101", lease_owner="codex:pid:101",
    )
    queue.requeue("impl-reclaim")
    claimed2 = queue.dequeue(agent="claude", role="implementer", claim_source="dispatcher")
    assert claimed2 is not None and claimed2.task_id == "impl-reclaim"
    queue.record_dispatch(
        "impl-reclaim", channel="claude_p", agent="claude",
        target="pid:202", lease_owner="claude:pid:202",
    )
    res = TaskResult(
        task_id="impl-reclaim", status="completed", summary="done by attempt 1",
        branch="agent/1348-producer-binding", commit=SHA_B, pr_number=PR,
    )
    accepted = queue.submit_result(
        "impl-reclaim", res, nonce=first_nonce, presenter="claude", worker_entry=True,
    )
    stored = queue.get_result("impl-reclaim")
    assert stored is not None
    assert stored.acceptance_id == accepted.acceptance_id
    assert stored.producer_attempt == "1"
    assert stored.producer_agent == "codex"
    assert stored.producer_channel == "codex_exec"
    assert stored.producer_lease_owner == "codex:pid:101"


def test_refused_and_rolled_back_and_stale_lease_write_no_acceptance_row(tmp_db, monkeypatch):
    from agent_crew.cea import signed_receipt

    monkeypatch.setattr(signed_receipt, "load_public", lambda *_: object())
    monkeypatch.setattr(signed_receipt, "verify", lambda *_a, task_id, **_k: (True, task_id))
    monkeypatch.setenv("AGENT_CREW_CEA_MODE__DEMO", "test")
    q_admit = TaskQueue(tmp_db, cea_config=EngineConfig(**ADVISORY), cea_providers=dict(WIRED))
    q_admit.enqueue(TaskRequest(
        task_id="impl-enf", task_type="implement", description="spec",
        branch="agent/1348-producer-binding", project="demo",
        context=admitted({"pr_number": PR, "repo": REPO, "agent_override": "claude"}),
    ))
    monkeypatch.setenv("AGENT_CREW_CEA_MODE__DEMO", "enforce")
    q = TaskQueue(tmp_db, cea_config=EngineConfig(**ENFORCE), cea_providers=dict(WIRED))
    nonce = _dispatch_impl(
        q, "impl-enf", agent="claude", channel="claude_p",
        target="pid:55", lease_owner="claude:pid:55",
    )
    res = TaskResult(
        task_id="impl-enf", status="completed", summary="done",
        branch="agent/1348-producer-binding", commit=SHA_B, pr_number=PR,
    )
    # 1. Refused by CEA (wrong nonce)
    with pytest.raises(AdmissionRefused):
        q.submit_result("impl-enf", res, nonce="bad-nonce", presenter="claude", worker_entry=True)
    # 2. Rolled back via before_commit failure
    with pytest.raises(RuntimeError, match="boom"):
        q.submit_result(
            "impl-enf", res, nonce=nonce, presenter="claude", worker_entry=True,
            before_commit=lambda *_: (_ for _ in ()).throw(RuntimeError("boom")),
        )
    # 3. Cancelled / stale lease
    assert q.cancel("impl-enf")
    with pytest.raises(LateResultRejected):
        q.submit_result("impl-enf", res, nonce=nonce, presenter="claude", worker_entry=True)
    with sqlite3.connect(tmp_db) as conn:
        assert conn.execute(
            "SELECT count(*) FROM result_acceptances WHERE task_id='impl-enf'"
        ).fetchone() == (0,)


def test_same_head_replay_is_idempotent_and_keeps_original_event_and_time(queue, tmp_db):
    _add(queue, "impl-idem", "implement", "spec")
    nonce = _dispatch_impl(
        queue, "impl-idem", agent="codex", channel="codex_exec",
        target="pid:77", lease_owner="codex:pid:77",
    )
    res = TaskResult(
        task_id="impl-idem", status="completed", summary="done",
        branch="agent/1348-producer-binding", commit=SHA_B, pr_number=PR,
    )
    first = queue.submit_result("impl-idem", res, nonce=nonce, worker_entry=True)
    snap = queue.get_result("impl-idem")
    second = queue.submit_result(
        "impl-idem", res, nonce=nonce, worker_entry=True,
        before_commit=lambda *_: pytest.fail("same-head replay must not write"),
    )
    assert second.acceptance_id == first.acceptance_id
    assert queue.get_result("impl-idem") == snap
    with sqlite3.connect(tmp_db) as conn:
        assert conn.execute(
            "SELECT count(*) FROM result_acceptances WHERE task_id='impl-idem'"
        ).fetchone() == (1,)


# ---------------------------------------------------------------------------
# 2. review-fix-1348-dr-cx-r0 P1-1: HEAD movement after supplemented review
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("transport", ["http", "mcp"])
def test_head_movement_after_supplemented_review_approval_creates_new_review(
    tmp_db, monkeypatch, transport,
):
    """P1-1: review failed A -> supplemented to approve B -> HEAD moved to SHA_B.

    Both HTTP and MCP must pass B's acceptance_id + direct parent and enqueue the
    new head-anchored review, while rejecting a delayed requeue referencing A.
    """
    head = {"sha": SHA_A}
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setattr("agent_crew.github.pr_state", lambda *a, **k: "open")
    monkeypatch.setattr("agent_crew.github.pr_head_sha", lambda *a, **k: head["sha"])
    monkeypatch.setattr("agent_crew.github.post_review_comment", lambda **k: True)
    monkeypatch.setattr("agent_crew.pipeline._repo_default_branch", lambda repo: "main")

    q = TaskQueue(tmp_db)
    _add(q, "impl-root", "implement", "root spec")
    _add(q, "review-r0", "review", "Review PR #1351 for task impl-root.",
         prev_task_id="impl-root", reviewed_sha=SHA_A, reviewer_agent="chatgpt",
         retry_attempt=2)
    assert q.dequeue(role="reviewer")
    record_dispatch_provenance(q, "review-r0", agent="chatgpt")

    failure = dict(
        task_id="review-r0", status="failed", summary="review process exited without verdict",
        error_info={"kind": "config_error", "reason": "non_retryable"},
        pr_number=PR, executor_binding={"recovery_key": "d" * 32},
    )
    approval = dict(
        task_id="review-r0", status="completed", verdict="approve", findings=[],
        summary="Approved review-r0 at old head with no known findings remaining.",
        pr_number=PR,
    )

    if transport == "mcp":
        submit = build_mcp_server(tmp_db)._tool_manager._tools["submit_result"].fn
        r1 = submit(**failure)
        assert r1["acknowledged"] and r1.get("resubmission_token"), r1
        token = r1["resubmission_token"]
        old_acc = q.outbox_get("review-r0")["acceptance_id"]
        head["sha"] = SHA_B
        r2 = submit(**approval, executor_binding={"resubmission_token": token})
        assert r2["acknowledged"], r2
    else:
        app = create_app(tmp_db, watchdog_disabled=True, anomaly_disabled=True,
                         pane_map={}, coordinator_notify_fn=lambda _: True)
        with TestClient(app) as client:
            r1 = client.post("/tasks/review-r0/result", json=failure)
            assert r1.status_code == 200, r1.text
            token = r1.json()["resubmission_token"]
            old_acc = q.outbox_get("review-r0")["acceptance_id"]
            head["sha"] = SHA_B
            r2 = client.post("/tasks/review-r0/result", json={
                **approval, "executor_binding": {"resubmission_token": token},
            })
            assert r2.status_code == 200, r2.text

    reviews = [t for t in q.list_tasks() if t.task_type == "review" and t.task_id != "review-r0"]
    assert len(reviews) == 1, f"expected new head review after supplemented approval, got {reviews}"
    assert reviews[0].status == "pending"
    assert reviews[0].context["expected_head_sha"] == SHA_B
    assert reviews[0].context["prev_task_id"] == "review-r0"

    # A delayed requeue carrying the superseded acceptance A must be refused.
    other_head = "c" * 40
    stale_id = requeue_review_at_head(
        q, "review-r0", PR, other_head, q.get_task("review-r0").context,
        project="agent_crew", source_acceptance_id=old_acc,
    )
    assert stale_id is None
    assert not any(t.context.get("expected_head_sha") == other_head for t in q.list_tasks())


# ---------------------------------------------------------------------------
# 3. review-fix-1348-dr-cx-r0 P1-2: Capacity RE_ADMIT on child of corrected parent
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", ["normal", "rebase", "redispatched"])
def test_capacity_readmit_succeeds_for_review_of_corrected_impl_and_blocks_forged_retry(
    tmp_db, monkeypatch, submit_impl, case,
):
    """P1-2: impl I had a missing-ref hold corrected to completed -> review R created.

    When R hits provider capacity RE_ADMIT, retry-R-a1 inherits prev_task_id=I
    and has retry_of=R. Server capacity readmit must succeed without stripping
    prev_task_id, while an unverified ID-less retry or stale acceptance must fail.
    """
    from agent_crew.cea import signed_receipt, wiring

    monkeypatch.setattr(wiring, "install_from_env", lambda *a, **k: types.SimpleNamespace(
        providers=dict(WIRED), authority=None, mode="enforce", statuses=()))
    monkeypatch.setattr(signed_receipt, "load_public", lambda *_: object())
    monkeypatch.setattr(signed_receipt, "verify", lambda *_a, task_id, **_k: (True, task_id))

    monkeypatch.setenv("AGENT_CREW_CEA_MODE__DEMO", "test")
    q_admit = TaskQueue(tmp_db, cea_config=EngineConfig(**ADVISORY, default_max_attempts=1),
                        cea_providers=dict(WIRED))
    q_admit.enqueue(TaskRequest(
        task_id="impl-corr", task_type="implement", description="root spec",
        branch="agent/1348-producer-binding", project="demo",
        context=admitted({
            "pr_number": PR, "repo": REPO, "base_branch": "main",
            "issue": 1348, "risk_tier": 2,
            "agent_override": "claude", "implementer_agent": "claude",
        }),
    ))
    monkeypatch.setenv("AGENT_CREW_CEA_MODE__DEMO", "enforce")
    q = TaskQueue(tmp_db, cea_config=EngineConfig(**ENFORCE, default_max_attempts=1),
                  cea_providers=dict(WIRED))
    nonce = _dispatch_impl(
        q, "impl-corr", agent="claude", channel="claude_p",
        target="pid:90", lease_owner="claude:pid:90",
    )
    # Missing-ref hold (acceptance A1) -> corrected completed (acceptance A2).
    q.submit_result(
        "impl-corr",
        TaskResult("impl-corr", "failed", "missing refs", error_info={"reason": "no_artifact"}),
        nonce=nonce, presenter="claude", consume_receipt=False,
        issue_resubmission=nonce, worker_entry=True,
    )
    old_impl_acc = q.outbox_get("impl-corr")["acceptance_id"]
    monkeypatch.setenv("AGENT_CREW_CEA_MODE__DEMO", "off")
    submit_impl("impl-corr", nonce, resubmission_token=nonce)
    inherited = {"auto_rebase_of": "impl-corr"} if case == "rebase" else {}
    cur_impl_acc = q.outbox_get("impl-corr")["acceptance_id"]
    assert cur_impl_acc != old_impl_acc

    # Enqueue review R bound to I's current acceptance A2.
    monkeypatch.setenv("AGENT_CREW_CEA_MODE__DEMO", "test")
    q_admit.enqueue(
        TaskRequest(
            task_id="review-corr", task_type="review",
            description="Review PR #1351 for task impl-corr.",
            branch="agent/1348-producer-binding", project="demo",
            context=admitted({
                "pr_number": PR, "repo": REPO, "base_branch": "main",
                "issue": 1348, "risk_tier": 2,
                "prev_task_id": "impl-corr", "reviewed_sha": SHA_B, **inherited,
                "reviewer_agent": "codex", "agent_override": "codex",
            }),
        ),
        ingress="cascade.review",
        _source_acceptance_id=cur_impl_acc,
    )
    monkeypatch.setenv("AGENT_CREW_CEA_MODE__DEMO", "enforce")
    claimed = q.dequeue(agent="codex", role="reviewer", claim_source="dispatcher")
    assert claimed is not None and claimed.task_id == "review-corr"
    r_nonce = q.record_dispatch(
        "review-corr", channel="codex_exec", agent="codex",
        target=f"{REPO}#{PR}", lease_owner="codex:review-corr",
    )
    assert r_nonce

    # Unverified ID-less retry of review-corr BEFORE capacity readmit must still fail.
    monkeypatch.setenv("AGENT_CREW_CEA_MODE__DEMO", "test")
    forged = TaskRequest(
        task_id="retry-forged", task_type="review", description="forged",
        branch="agent/1348-producer-binding", project="demo",
        context=admitted({
            "pr_number": PR, "repo": REPO, "risk_tier": 2,
            "prev_task_id": "impl-corr",
            "retry_of": "review-corr", "original_task_id": "review-corr",
            "reviewed_sha": SHA_B,
        }),
    )
    with pytest.raises(SupersededAcceptance):
        q_admit.enqueue(forged, ingress="retry.failed_task",
                        _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)

    # Real capacity refusal under enforce triggers RE_ADMIT -> provider_capacity_readmit.
    monkeypatch.setenv("AGENT_CREW_CEA_MODE__DEMO", "enforce")
    cap = q.defer_provider_capacity(
        "review-corr", delay_s=30.0, blocked_after_s=3600.0, provider_tag="codex_capacity",
    )
    assert cap is not None and cap["readmit"] is True

    # Server's capacity readmit successor keeps inherited prev_task_id=impl-corr and retry_of=review-corr.
    monkeypatch.setenv("AGENT_CREW_CEA_MODE__DEMO", "test")
    succ = TaskRequest(
        task_id="retry-review-corr-a1", task_type="review",
        description="Review PR #1351 for task impl-corr.",
        branch="agent/1348-producer-binding", project="demo",
        context=admitted({
            "pr_number": PR, "repo": REPO, "base_branch": "main",
            "issue": 1348, "risk_tier": 2,
            "prev_task_id": "impl-corr", "reviewed_sha": SHA_B, **inherited,
            "retry_of": "review-corr", "original_task_id": "review-corr",
            "push_refusal_reason": "codex_capacity",
            "provider_capacity_root": "review-corr", "provider_capacity_count": 1,
            "provider_capacity_since": cap["since"],
            "reviewer_agent": "chatgpt", "agent_override": "chatgpt",
        }),
    )
    retry = dict(ingress="retry.failed_task", _source_parent_task_id="review-corr",
                 _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
    if case == "redispatched":
        other = TaskQueue(tmp_db, cea_config=EngineConfig(mode="off"))
        other.record_dispatch("review-corr", channel="codex_exec", agent="codex",
                              target="pid:222", lease_owner="codex:pid:222", raise_on_error=True)
        assert other.get_exec_state("review-corr")["dispatch_attempt"] == 2
        with pytest.raises(SupersededAcceptance):
            q_admit.enqueue(succ, **retry)
        return
    if case == "normal":
        with pytest.raises(SupersededAcceptance):
            q_admit.enqueue(succ, **{**retry, "_source_parent_task_id": None})
        with pytest.raises(SupersededAcceptance):
            q_admit.enqueue(forged, **retry)
        with pytest.raises(SupersededAcceptance):
            q_admit.enqueue(succ, **{**retry, "ingress": "cascade.review"})
        for change in ({"provider_capacity_count": 2}, {"provider_capacity_since": 0},
                       {"prev_task_id": "other"},
                       {"original_task_id": "other"}, {"push_refusal_reason": "other"},
                       {"provider_capacity_root": "other"}, {"auto_rebase_of": "impl-corr"}):
            with pytest.raises(SupersededAcceptance):
                q_admit.enqueue(replace(succ, context={**succ.context, **change}), **retry)
    assert q_admit.enqueue(succ, **retry) == "retry-review-corr-a1"
    with pytest.raises(SupersededAcceptance):
        q_admit.enqueue(replace(succ, task_id="retry-review-corr-a2"), **retry)
    stored = q.get_task("retry-review-corr-a1")
    assert stored is not None
    assert stored.context["prev_task_id"] == "impl-corr"
    assert stored.context["retry_of"] == "review-corr"
    if case == "rebase":
        assert stored.context["auto_rebase_of"] == "impl-corr"

    # A stale acceptance_id (old_impl_acc) is still rejected even when retry_of is set.
    with pytest.raises(SupersededAcceptance):
        q_admit.enqueue(
            TaskRequest(
                task_id="retry-review-corr-a2", task_type="review",
                description="stale", branch="agent/1348-producer-binding",
                project="demo", context=admitted({
                    "pr_number": PR, "repo": REPO, "risk_tier": 2,
                    "prev_task_id": "impl-corr", "retry_of": "review-corr",
                    "reviewed_sha": SHA_B,
                }),
            ),
            ingress="retry.failed_task",
            _source_acceptance_id=old_impl_acc,
            _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE,
        )


# ---------------------------------------------------------------------------
# 4. New head B with inherited approval at A kept distinct in frozen request
# ---------------------------------------------------------------------------

def test_request_keeps_direct_acceptance_at_b_and_inherited_approval_at_a_distinct(queue):
    """Post-approval test failure -> fix produces B -> review at B shows both distinctly."""
    _add(queue, "impl-root", "implement", "root spec")
    nonce0 = _dispatch_impl(
        queue, "impl-root", agent="claude", channel="claude_p",
        target="pid:1", lease_owner="claude:pid:1",
    )
    queue.submit_result(
        "impl-root",
        TaskResult("impl-root", "completed", "initial", branch="agent/1348-producer-binding",
                   commit=SHA_A, pr_number=PR),
        nonce=nonce0, worker_entry=True,
    )
    _add(queue, "review-a", "review", "Review PR #1351 for task impl-root.",
         prev_task_id="impl-root", reviewed_sha=SHA_A)
    assert queue.dequeue(role="reviewer").task_id == "review-a"
    r_nonce = queue.record_dispatch("review-a", channel="chatgpt_pr_comment", agent="chatgpt",
                                    target=f"{REPO}#{PR}", lease_owner="chatgpt:review-a")
    queue.submit_result(
        "review-a",
        TaskResult("review-a", "completed", "LGTM at A", verdict="approve", findings=[], pr_number=PR),
        nonce=r_nonce, worker_entry=True,
    )
    _add(queue, "test-a", "test", "Test PR #1351", prev_task_id="review-a", reviewed_sha=SHA_A)
    _add(queue, "fix-b", "implement", "Fix test failure", prev_task_id="test-a", fix_round=1,
         implementer_agent="claude")
    nonce_b = _dispatch_impl(
        queue, "fix-b", agent="codex", channel="codex_exec",
        target="pid:2", lease_owner="codex:pid:2",
    )
    queue.submit_result(
        "fix-b",
        TaskResult("fix-b", "completed", "fixed test at B", branch="agent/1348-producer-binding",
                   commit=SHA_B, pr_number=PR),
        nonce=nonce_b, worker_entry=True,
    )
    _add(queue, "review-b", "review", "Review PR #1351 for task fix-b.",
         prev_task_id="fix-b", reviewed_sha=SHA_B, fix_round=1)

    req = _render(queue, "review-b", sha=SHA_B)
    body = req["body"]
    assert "result-producing attempt/agent: attempt 1, agent codex" in body
    assert "evidence binding: bound: the completed result reports the current head" in body
    assert "inherited prior approval: task review-a" in body
    assert SHA_A in body and SHA_B in body
    assert req["producer_evidence"]["direct_task_id"] == "fix-b"
    assert req["producer_evidence"]["exact_head_match"] is True
    assert req["producer_evidence"]["producer_agent"] == "codex"
    assert req["producer_evidence"]["producer_channel"] == "codex_exec"
    assert req["producer_evidence"]["inherited_approval"] == {
        "task_id": "review-a", "reviewed_sha": SHA_A, "verdict": "approve",
    }


def test_head_moved_review_at_b_shows_inherited_approval_at_a_without_claiming_direct_b(queue):
    """Root approved at A, HEAD moved to B with no new impl result at B."""
    _add(queue, "impl-root", "implement", "root spec")
    nonce0 = _dispatch_impl(
        queue, "impl-root", agent="codex", channel="codex_exec",
        target="pid:1", lease_owner="codex:pid:1",
    )
    queue.submit_result(
        "impl-root",
        TaskResult("impl-root", "completed", "initial at A", branch="agent/1348-producer-binding",
                   commit=SHA_A, pr_number=PR),
        nonce=nonce0, worker_entry=True,
    )
    _add(queue, "review-a", "review", "Review PR #1351 for task impl-root.",
         prev_task_id="impl-root", reviewed_sha=SHA_A)
    assert queue.dequeue(role="reviewer").task_id == "review-a"
    r_nonce = queue.record_dispatch("review-a", channel="chatgpt_pr_comment", agent="chatgpt",
                                    target=f"{REPO}#{PR}", lease_owner="chatgpt:review-a")
    queue.submit_result(
        "review-a",
        TaskResult("review-a", "completed", "approved A", verdict="approve", findings=[], pr_number=PR),
        nonce=r_nonce, worker_entry=True,
    )
    _add(queue, "review-moved-b", "review",
         f"Review PR #{PR} at {SHA_B[:12]} (re-dispatched: review-a reviewed an older head)",
         prev_task_id="review-a", superseded_review="review-a",
         reviewed_sha=SHA_B, expected_head_sha=SHA_B)

    req = _render(queue, "review-moved-b", sha=SHA_B)
    body = req["body"]
    assert "inherited prior approval: task review-a" in body
    assert f"UNBOUND: the result reports {SHA_A}, not the current head {SHA_B}" in body
    assert req["producer_evidence"]["exact_head_match"] is False
    assert req["producer_evidence"]["inherited_approval"]["reviewed_sha"] == SHA_A


# ---------------------------------------------------------------------------
# 5. Reviewer mismatch & request sealing at the freeze boundary
# ---------------------------------------------------------------------------

def test_freeze_rejects_reviewer_lease_mismatch_and_tampered_seal(queue):
    _add(queue, "impl-root", "implement", "root spec")
    _add(queue, "review-seal", "review", "Review PR #1351 for task impl-root.",
         prev_task_id="impl-root", reviewed_sha=SHA_B)
    assert queue.dequeue(agent="chatgpt", role="reviewer").task_id == "review-seal"
    queue.record_dispatch(
        "review-seal", channel=cr.DISPATCH_CHANNEL, agent=cr.PROVIDER_NAME,
        target=f"{REPO}#{PR}", lease_owner="chatgpt:review-seal",
    )
    req = _render(queue, "review-seal", sha=SHA_B)
    assert cr._valid_request(req)
    assert req["reviewer_lease"] == {
        "lease_owner": "chatgpt:review-seal",
        "dispatch_agent": "chatgpt",
        "dispatch_attempt": 1,
    }
    artifact = cr._artifact_snapshot(queue.get_task("review-seal"), SHA_B)

    # Tampering with sealed reviewer_lease or producer_evidence breaks verification.
    tampered_lease = dict(req, reviewer_lease={**req["reviewer_lease"], "lease_owner": "other:lease"})
    assert not cr._valid_request(tampered_lease)
    with pytest.raises(cr.RequestBindingConflict):
        queue.freeze_review_request(
            "review-seal", event=cr.REVIEW_REQUEST_FROZEN_EVENT, sha=SHA_B,
            artifact=artifact, request=tampered_lease, attempt=1, at=1000.0, extra={},
        )

    # Re-sealing with a mismatched reviewer lease that disagrees with live DB must also fail.
    mismatched = cr._seal(
        {k: v for k, v in req.items()
         if k not in ("body", "body_digest", "identity_digest", "payload_digest", "rid")}
        | {"reviewer_lease": {**req["reviewer_lease"], "lease_owner": "chatgpt:wrong"}},
        req["body"].replace("req=" + req["rid"], "req=" + cr._SLOT),
    )
    assert cr._valid_request(mismatched)
    with pytest.raises(cr.RequestBindingConflict):
        queue.freeze_review_request(
            "review-seal", event=cr.REVIEW_REQUEST_FROZEN_EVENT, sha=SHA_B,
            artifact=artifact, request=mismatched, attempt=1, at=1000.0, extra={},
        )
    # Nothing frozen on refusal.
    assert queue.review_request_state("review-seal", SHA_B) == (None, None, {})

    # Legitimate request freezes cleanly.
    outcome, frozen = queue.freeze_review_request(
        "review-seal", event=cr.REVIEW_REQUEST_FROZEN_EVENT, sha=SHA_B,
        artifact=artifact, request=req, attempt=1, at=1000.0, extra={},
    )
    assert outcome == "newly_created" and frozen == req


def test_recovered_result_and_legacy_row_and_1179_independence_guard(tmp_db):
    q = TaskQueue(tmp_db)
    _add(q, "impl-rec", "implement", "root spec", implementer_agent="claude")
    claimed = q.dequeue(agent="codex", role="implementer", claim_source="dispatcher")
    assert claimed is not None and claimed.task_id == "impl-rec"
    q.record_dispatch(
        "impl-rec", channel="codex_exec", agent="codex", target="pid:88", lease_owner=None,
    )
    q.submit_result(
        "impl-rec",
        TaskResult("impl-rec", "completed", "recovered work",
                   branch="agent/1348-producer-binding", commit=SHA_B, pr_number=PR),
        worker_entry=True,
    )
    stored = q.get_result("impl-rec")
    assert stored is not None
    assert stored.producer_attempt == "recovered"
    assert stored.producer_agent == "codex"
    assert stored.producer_channel == "codex_exec"
    assert stored.producer_lease_owner is None
    assert stored.acceptance_kind == "recovered"

    # #1179 independence guard remains intact: same-family reviewer is refused.
    _add(q, "review-same", "review", "Review PR #1351 for task impl-rec.",
         prev_task_id="impl-rec", reviewed_sha=SHA_B, implementer_agent="codex")
    app = create_app(tmp_db, watchdog_disabled=True, anomaly_disabled=True, pane_map={})
    with TestClient(app):
        assert app.state.refuse_self_review(q.get_task("review-same"), "codex") is True
        assert app.state.refuse_self_review(q.get_task("review-same"), "chatgpt") is False

