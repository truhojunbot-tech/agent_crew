"""#1509: a head-moved re-review keeps its predecessor's inputs and pins."""

import time

import pytest

from agent_crew import chatgpt_review, claude_cloud
from agent_crew.cea.cascade_contract import record_shadow
from agent_crew.lineage_human_gate import _checked_review_sha
from agent_crew.notice_policy import lineage_wake_fields
from agent_crew.pipeline import (
    requeue_review_at_head,
    stale_review_task_id,
    verify_design_artifact,
)
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import notify_lineage_end

OLD, NEW = "a" * 40, "b" * 40
PR = 1651
BRANCH = "docs/1382-report"
BINDING = {"kind": "pr", "pr_number": PR, "head_sha": OLD, "artifact_path": "docs/design/x.md"}


@pytest.fixture
def queue(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    return TaskQueue(str(tmp_path / "tasks.db"))


def rereview(queue, run_state=None, *, branch=BRANCH, **inputs):
    """Requeue ``prior`` at NEW; ``run_state`` is what its own run recorded."""
    context = {"pr_number": PR, "repo": "o/r", "risk_tier": 2, "reviewed_sha": OLD, **inputs}
    queue.enqueue(TaskRequest(
        task_id="prior", task_type="review", description="review", branch=branch,
        context={k: v for k, v in context.items() if v is not None}))
    if run_state:
        queue.patch_context("prior", run_state)
    context = queue.get_task_context("prior")
    queue.cancel("prior")
    task_id = requeue_review_at_head(queue, "prior", PR, NEW, context, project="")
    assert task_id == stale_review_task_id(PR, NEW)
    return queue.get_task(task_id)


def test_design_review_keeps_its_contract_and_moves_its_pins(queue):
    task = rereview(queue, {
        TaskQueue.FROZEN_REQUEST_KEY: {"task_id": "prior", "sha": OLD, "kind": "design",
                                       "pr_number": PR, "scope": {"design_binding": BINDING}},
        "chatgpt_request_pending_sha": OLD, "chatgpt_request_comment_id": 5,
        "chatgpt_reposted_at": 1.0,
    }, artifact_kind="design", design_binding=BINDING, agent_override="chatgpt",
        reviewer_agent="chatgpt", issue=1382)

    assert chatgpt_review._pinned(task) == (PR, NEW)
    assert task.branch == BRANCH
    assert task.context["artifact_kind"] == "design"
    assert task.context["design_binding"] == {**BINDING, "head_sha": NEW}
    assert task.context["issue"] == 1382
    assert task.context["superseded_review"] == task.context["prev_task_id"] == "prior"
    # The frozen request of the old head would refuse the new verdict.
    result = TaskResult(task.task_id, "completed", "ok", verdict="approve", pr_number=PR)
    assert verify_design_artifact(task, result)[0]
    # The predecessor row still describes the head it reviewed.
    assert queue.get_task_context("prior")["design_binding"] == BINDING


@pytest.mark.parametrize("old_pin", [OLD, None])
def test_code_review_is_pinned_to_the_new_head_on_its_own_branch(queue, old_pin):
    task = rereview(queue, branch="agent/x", reviewed_sha=old_pin)
    assert task.branch == "agent/x"
    assert task.context["reviewed_sha"] == task.context["expected_head_sha"] == NEW


def test_old_head_sha_does_not_conflict_with_the_new_pin(queue):
    task = rereview(queue, head_sha=OLD)
    assert _checked_review_sha(task.context) == NEW


def test_same_head_seen_twice_makes_one_successor(queue):
    task = rereview(queue)
    again = requeue_review_at_head(queue, "prior", PR, NEW, queue.get_task_context("prior"),
                                   project="")
    assert again == task.task_id
    assert [t.task_id for t in queue.list_tasks(status="pending")] == [task.task_id]


def admit(queue, op_id):
    queue.admit_work_intent({
        "external_operation_id": op_id, "project": "p", "repo": "o/r", "issue": 1382,
        "coordinator_identity": "coord", "coordinator_session": "s", "priority": 3,
        "risk_tier": 2, "execution_slo_s": 60})


def set_intent(queue, state):
    """Move op:1 to ``state``; ``None`` removes it."""
    if state in ("REJECTED", "SUPERSEDED"):
        queue.decide_work_intent("op:1", state, reason="r", authority="a")
        return
    conn = queue._connect()
    try:
        if state is None:
            conn.execute("DELETE FROM work_intents WHERE external_operation_id='op:1'")
        else:
            conn.execute("UPDATE work_intents SET state=? WHERE external_operation_id='op:1'",
                         (state,))
        conn.commit()
    finally:
        conn.close()


@pytest.fixture
def bound(queue):
    """A finished review ``prior`` bound to the open intent op:1."""
    admit(queue, "op:1")
    queue.enqueue(TaskRequest(
        task_id="prior", task_type="review", description="review", branch=BRANCH, project="p",
        context={"pr_number": PR, "repo": "o/r", "issue": 1382, "risk_tier": 2,
                 "reviewed_sha": OLD, "external_operation_id": "op:1"}))
    queue.cancel("prior")
    return queue


def requeue(queue, notices=None):
    notify = None if notices is None else lambda message: notices.append(message) or True
    return requeue_review_at_head(queue, "prior", PR, NEW, queue.get_task_context("prior"),
                                  project="p", coordinator_notify_fn=notify)


def assert_refused(queue, reason, notices):
    assert queue.get_task(stale_review_task_id(PR, NEW)) is None
    assert queue.list_tasks(status="pending") == []
    assert queue.get_task_context("prior")["cascade_outcome"] == f"successor_refused: {reason}"
    assert len(notices) == 1
    assert reason in notices[0] and "op:1" in notices[0]


def test_open_intent_gets_exactly_one_bound_successor(bound):
    new_id = stale_review_task_id(PR, NEW)
    assert [requeue(bound), requeue(bound)] == [new_id, new_id]
    assert bound.get_work_intent("op:1")["task_ids"] == ["prior", new_id]
    assert bound.get_task_context(new_id)["external_operation_id"] == "op:1"
    # A replay after the decision still finds the successor it already made.
    set_intent(bound, "REJECTED")
    assert requeue(bound) == new_id
    assert "cascade_outcome" not in bound.get_task_context("prior")


@pytest.mark.parametrize("state,reason", [
    ("REJECTED", "work_intent_terminal"), ("SUPERSEDED", "work_intent_terminal"),
    ("SUCCESS", "work_intent_terminal"), (None, "work_intent_missing")])
def test_closed_or_missing_intent_refuses_the_successor(bound, state, reason):
    set_intent(bound, state)
    notices = []
    assert [requeue(bound, notices), requeue(bound, notices)] == [None, None]
    assert_refused(bound, reason, notices)
    if state:
        assert bound.get_work_intent("op:1")["task_ids"] == ["prior"]


def before_enqueue(queue, monkeypatch, change):
    """Run ``change`` after the caller captured the context, before the write."""
    enqueue = queue.enqueue_with_receipt

    def changed_first(*args, **kwargs):
        change()
        return enqueue(*args, **kwargs)

    monkeypatch.setattr(queue, "enqueue_with_receipt", changed_first)


def unbind_prior(queue, rebind_to=None):
    queue.unbind_work_intent("op:1", ["prior"], reason="r", authority="a", rebind_to=rebind_to)


@pytest.fixture
def movable(bound):
    """``bound`` plus a finished sibling, so op:1 may give up ``prior``."""
    bound.enqueue(TaskRequest(
        task_id="other", task_type="review", description="review", branch="agent/o", project="p",
        context={"pr_number": 9, "repo": "o/r", "issue": 1382, "risk_tier": 2,
                 "reviewed_sha": OLD, "external_operation_id": "op:1"}))
    bound.cancel("other")
    admit(bound, "op:2")
    return bound


def test_intent_closed_just_before_enqueue_leaves_no_unbound_review(bound, monkeypatch):
    before_enqueue(bound, monkeypatch, lambda: set_intent(bound, "REJECTED"))
    notices = []
    assert requeue(bound, notices) is None
    assert_refused(bound, "work_intent_terminal", notices)


def test_rebind_just_before_enqueue_binds_the_new_intent(movable, monkeypatch):
    before_enqueue(movable, monkeypatch, lambda: unbind_prior(movable, "op:2"))
    new_id = requeue(movable)
    assert movable.get_work_intent("op:2")["task_ids"] == ["prior", new_id]
    assert movable.get_work_intent("op:1")["task_ids"] == ["other"]
    context = movable.get_task_context(new_id)
    assert context["external_operation_id"] == "op:2"
    assert context["reviewed_sha"] == NEW


def test_unbind_just_before_enqueue_refuses_the_successor(movable, monkeypatch):
    before_enqueue(movable, monkeypatch, lambda: unbind_prior(movable))
    notices = []
    assert requeue(movable, notices) is None
    assert_refused(movable, "work_intent_missing", notices)
    assert movable.get_work_intent("op:1")["task_ids"] == ["other"]


def test_unbind_before_the_context_was_read_refuses_too(movable):
    unbind_prior(movable)
    notices = []
    assert [requeue(movable, notices), requeue(movable, notices)] == [None, None]
    assert_refused(movable, "work_intent_missing", notices)


def test_review_that_never_had_an_intent_is_requeued_without_one(queue):
    assert "external_operation_id" not in rereview(queue).context


def test_explicit_rebind_lets_a_refused_requeue_continue(movable):
    set_intent(movable, "SUPERSEDED")
    assert requeue(movable, []) is None
    unbind_prior(movable, "op:2")
    new_id = requeue(movable)
    assert movable.get_work_intent("op:2")["task_ids"] == ["prior", new_id]


# One test per kind of run state that is dropped: each one, inherited, breaks
# the successor.


def test_cloud_cost_of_the_predecessor_does_not_settle_the_successor(queue, monkeypatch):
    task = rereview(queue, {"cloud_cost_finalized_at": 1.0, "cloud_cost_pending_at": 1.0})
    recorded = []
    monkeypatch.setattr(queue, "record_cloud_cost", lambda *a, **k: recorded.append(a[0]))
    claude_cloud._record_reconciled_cloud_cost(queue, task)
    assert recorded == [task.task_id]


def test_push_deferral_does_not_hide_the_successor(queue):
    task = rereview(queue, {"push_not_before": time.time() + 3600, "push_refusals": {"x": 4},
                            "push_refusal_reason": "integration_review"})
    claimable = chatgpt_review._claimable(queue, time.time())
    assert [t.task_id for t in claimable] == [task.task_id]


def test_capacity_streak_starts_over(queue):
    task = rereview(queue, {"provider_capacity_count": 4, "provider_capacity_since": 1.0})
    queue.dequeue(role="reviewer")
    outcome = queue.defer_provider_capacity(task.task_id, delay_s=60, provider_tag="codex_capacity",
                                            blocked_after_s=3600)
    assert (outcome["count"], outcome["blocked"]) == (1, False)


def test_spent_retries_do_not_block_the_successors_first_retry(queue):
    task = rereview(queue, {"retry_attempt": 99})
    queue.cancel(task.task_id)
    claude_cloud._enqueue_cloud_retry_once(queue, task, "submit failed")
    assert queue.get_task(f"retry-{task.task_id}-a1") is not None


def test_unpublished_verdict_mark_is_not_inherited(queue):
    task = rereview(queue, {"review_publication": "stale", "review_publication_reason": "moved"})
    assert lineage_wake_fields(queue, task, "lineage_end") == {}
    assert "review_publication_reason" not in task.context


@pytest.mark.parametrize("key", ["cascade_outcome", "lineage_terminal_reason"])
def test_predecessors_refusal_does_not_silence_the_successors_end(queue, key):
    task = rereview(queue, {key: "successor_refused: fix_rounds_exhausted"})
    queue.cancel(task.task_id)
    notices = []
    notify_lineage_end(queue, task.task_id,
                       notify_fn=lambda *a, **k: notices.append(a) or True)
    assert notices


def test_predecessors_result_is_not_reported_as_the_successors(queue):
    task = rereview(queue, {"result_branch": "old", "result_commit": OLD})
    queue.submit_result(task.task_id, TaskResult(task.task_id, "completed", "ok", verdict="approve",
                                                 pr_number=PR))
    assert (queue.get_result(task.task_id).branch, queue.get_result(task.task_id).commit) == ("", "")


def test_risk_receipts_start_over(queue):
    task = rereview(queue, {"risk_tier_shadow": [{"task_id": "prior"}]})
    record_shadow(queue, task, "test_enqueued")
    assert len(queue.get_task_context(task.task_id)["risk_tier_shadow"]) == 1
