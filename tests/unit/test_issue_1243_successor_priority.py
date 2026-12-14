"""#1243: an urgent implementation keeps its place through correction rounds."""

import pytest

from agent_crew.pipeline import (auto_enqueue_fix, auto_enqueue_review,
                                 auto_enqueue_test, requeue_review_at_head)
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue


def _open(_):
    return "open"


@pytest.mark.parametrize("priority", [1, 3, 5])
def test_correction_round_and_test_inherit_priority(tmp_db, priority):
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest("root", "implement", "change", branch="feature",
                              priority=priority, context={"risk_tier": 1}))
    queue.submit_result("root", TaskResult("root", "completed", "done", pr_number=51))
    review = auto_enqueue_review(queue, "root", pr_number=51, pr_state_fn=_open)
    queue.submit_result(review, TaskResult(
        review, "completed", "fix it", verdict="request_changes",
        findings=["Add the missing test"], pr_number=51))
    fix = auto_enqueue_fix(queue, review, pr_state_fn=_open, repo="owner/repo")
    queue.submit_result(fix, TaskResult(fix, "completed", "fixed", pr_number=51))
    rereview = auto_enqueue_review(queue, fix, pr_number=51, pr_state_fn=_open)
    queue.submit_result(rereview, TaskResult(
        rereview, "completed", "approved", verdict="approve", pr_number=51))
    test = auto_enqueue_test(queue, rereview, pr_state_fn=_open)
    for task_id in ("root", review, fix, rereview, test):
        assert queue.get_task(task_id).priority == priority, task_id


def test_stale_review_recovers_priority_from_root(tmp_db):
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest("root", "implement", "change", priority=1))
    ctx = {"risk_tier": 1, "prev_task_id": "root", "lineage_root_task_id": "root", "pr_number": 51}
    queue.enqueue(TaskRequest("old", "review", "old head", priority=3, context=ctx))
    queue.submit_result("old", TaskResult(
        "old", "completed", "approved", verdict="approve", pr_number=51))
    new = requeue_review_at_head(queue, "old", 51, "b" * 40, ctx, project="")
    assert queue.get_task(new).priority == 1
    assert queue.get_task("old").priority == 3


def test_loop_successors_follow_previous_ids_without_explicit_root(tmp_db):
    from agent_crew.loop import enqueue_implement, enqueue_review, enqueue_test

    queue = TaskQueue(tmp_db)
    ctx = {"risk_tier": 1}
    queue.enqueue(TaskRequest("root", "implement", "change", priority=1, context=ctx))
    review = enqueue_review(queue, "review", "feature", "root", context=ctx)
    test = enqueue_test(queue, "test", "feature", review, context=ctx)
    retry = enqueue_implement(queue, "retry", "feature", context={**ctx, "prev_task_id": test})
    for task_id in (review, test, retry):
        assert queue.get_task(task_id).priority == 1
