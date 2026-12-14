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


@pytest.mark.parametrize("hint", ["root", "old"])
def test_stale_review_recovers_priority_from_root(tmp_db, hint):
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest("root", "implement", "change", priority=1))
    ctx = {"risk_tier": 1, "prev_task_id": "root", "lineage_root_task_id": hint, "pr_number": 51}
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


@pytest.mark.parametrize("hint,previous,root_priority,expected", [
    ("other", "middle", 3, 3),
    ("middle", "middle", 1, 1),
    ("parent", "middle", 1, 1),
    ("missing", "middle", 1, 1),
    ("other", "missing", 3, 3),
    ("other", "cycle", 3, 3),
    ("other", None, 3, 3),
    ("root", "middle", 1, 1),
])
def test_loop_uses_stored_ancestry(tmp_db, hint, previous, root_priority, expected):
    from agent_crew.loop import enqueue_test

    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest("root", "implement", "change", priority=root_priority))
    queue.enqueue(TaskRequest("other", "implement", "unrelated", priority=1))
    queue.enqueue(TaskRequest("middle", "implement", "fix", context={"prev_task_id": "root"}))
    queue.enqueue(TaskRequest("cycle", "implement", "cycle", context={"prev_task_id": "parent"}))
    ctx = {"lineage_root_task_id": hint}
    if previous:
        ctx["prev_task_id"] = previous
    queue.enqueue(TaskRequest("parent", "review", "review", context=ctx))
    child = enqueue_test(queue, "test", "feature", "parent", context={"risk_tier": 1})
    assert queue.get_task(child).priority == expected
    assert queue.get_task("root").priority == root_priority
    assert queue.get_task("parent").priority == 3


def test_quarantined_ancestor_keeps_parent_priority(tmp_db, caplog):
    import sqlite3
    from agent_crew.loop import enqueue_test

    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest("root", "implement", "change", priority=1))
    queue.enqueue(TaskRequest("parent", "review", "review", priority=4,
                              context={"prev_task_id": "root"}))
    with sqlite3.connect(tmp_db) as conn:
        conn.execute("UPDATE tasks SET quarantine_field='context' WHERE task_id='root'")
    child = enqueue_test(queue, "test", "feature", "parent", context={"risk_tier": 1})
    assert queue.get_task(child).priority == 4
    assert "malformed_ancestor" in caplog.text


def test_http_loop_uses_legacy_retry_edge_over_unrelated_hint(tmp_db):
    import json
    from unittest.mock import patch
    from agent_crew.loop import enqueue_review
    from agent_crew.queue import _CEA_SYSTEM_SUCCESSOR_PROVENANCE

    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest("root", "implement", "work", priority=2))
    queue.enqueue(TaskRequest("other", "implement", "unrelated", priority=1))
    queue.enqueue(TaskRequest("retry", "implement", "retry", priority=3,
                              context={"retry_of": "root", "risk_tier": 1,
                                       "lineage_root_task_id": "other"}),
                  ingress="retry.failed_task",
                  _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
    with patch("agent_crew.loop.urllib.request.urlopen") as send:
        send.return_value.__enter__.return_value.read.return_value = b'{"task_id":"child"}'
        enqueue_review(queue, "review", "feature", "retry", port=8101)
    assert json.loads(send.call_args.args[0].data)["priority"] == 2
