"""#1307 — only newly enqueued, unpinned successors inherit priority."""

import io
import json

import pytest
from click.testing import CliRunner

from agent_crew.claude_cloud import _enqueue_cloud_retry_once
from agent_crew.cli import crew
from agent_crew.loop import _post_task_http
from agent_crew.pipeline import auto_enqueue_fix, auto_enqueue_review, auto_enqueue_test
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import _CEA_SYSTEM_SUCCESSOR_PROVENANCE


def _open(pr):
    return "open"


def test_p0_review_precedes_older_p3_reviews_and_carries_through_fix_and_test(task_queue):
    q = task_queue
    for name in ("older", "newer"):
        q.enqueue(TaskRequest(name, "review", name, branch=name, priority=3))
    q.enqueue(TaskRequest("root", "implement", "work", branch="agent/urgent", priority=1))
    q.submit_result("root", TaskResult("root", "completed", "done", pr_number=1307))

    review = auto_enqueue_review(q, "root", 1307, pr_state_fn=_open)
    assert q.get_task(review).priority == 1
    assert [t.task_id for t in q.list_tasks(status="pending")] == [review, "older", "newer"]
    q.submit_result(review, TaskResult(review, "completed", "revise", pr_number=1307,
                                      verdict="request_changes", findings=["fix the priority"]))
    fix = auto_enqueue_fix(q, review, pr_state_fn=_open)
    assert q.get_task(fix).priority == 1
    q.submit_result(fix, TaskResult(fix, "completed", "fixed", pr_number=1307))
    second = auto_enqueue_review(q, fix, 1307, pr_state_fn=_open)
    assert q.get_task(second).priority == 1
    q.submit_result(second, TaskResult(second, "completed", "ok", verdict="approve",
                                       pr_number=1307))
    test = auto_enqueue_test(q, second, pr_state_fn=_open)
    assert q.get_task(test).priority == 1


@pytest.mark.parametrize("root,parent,expected", [(1, 3, 1), (4, 2, 2), (5, 4, 4), (3, 3, 3)])
def test_only_parent_and_root_determine_priority(task_queue, root, parent, expected):
    q = task_queue
    q.enqueue(TaskRequest("root", "implement", "work", priority=root))
    q.enqueue(TaskRequest("middle", "review", "review", priority=1,
                          context={"prev_task_id": "root"}))
    q.enqueue(TaskRequest("parent", "implement", "fix", priority=parent,
                          context={"prev_task_id": "middle"}))
    assert q.get_task("parent").priority == parent
    q.enqueue(TaskRequest("child", "review", "review", context={"prev_task_id": "parent"}))
    assert q.get_task("child").priority == expected


@pytest.mark.parametrize("foreign", [False, True])
def test_no_local_parent_keeps_default_even_with_root_hint(task_queue, foreign):
    q = task_queue
    q.enqueue(TaskRequest("root", "implement", "work", priority=1, project="here"))
    if foreign:
        q.enqueue(TaskRequest("parent", "implement", "work", priority=1, project="elsewhere"))
    q.enqueue(TaskRequest("child", "review", "review", project="here",
                          context={"prev_task_id": "parent", "lineage_root_task_id": "root"}))
    assert q.get_task("child").priority == 3


@pytest.mark.parametrize("pin", [None, 3, 5])
def test_http_distinguishes_omitted_priority_from_operator_pin(
        task_queue, test_client, monkeypatch, pin):
    task_queue.enqueue(TaskRequest("root", "implement", "work", priority=1))
    request = TaskRequest("child", "review", "review", pr_number=1307,
                          context={"prev_task_id": "root", "risk_tier": 1,
                                   "reviewed_sha": "a" * 40},
                          **({"priority": pin} if pin is not None else {}))

    def send(req, timeout):
        response = test_client.post("/tasks", json=json.loads(req.data))
        assert response.status_code == 201, response.text
        return io.BytesIO(response.content)

    monkeypatch.setattr("agent_crew.loop.urllib.request.urlopen", send)
    assert _post_task_http(8105, request) == "child"
    assert task_queue.get_task("child").priority == (pin or 1)


@pytest.mark.parametrize("options,expected", [([], 1), (["--priority", "3"], 3)])
def test_cli_priority_pin(task_queue, tmp_db, options, expected):
    task_queue.enqueue(TaskRequest("root", "implement", "work", priority=1))
    result = CliRunner().invoke(crew, [
        "enqueue", "review", "review", "--db", tmp_db, "--task-id", "child",
        "--pr", "1307", "--reviewed-sha", "a" * 40, "--prev-task-id", "root", *options])
    assert result.exit_code == 0, result.output
    assert task_queue.get_task("child").priority == expected


@pytest.mark.parametrize("priority", [1, 5])
def test_retry_inherits_even_at_priority_limit(task_queue, priority):
    task_queue.enqueue(TaskRequest("root", "implement", "work", priority=priority))
    retry = _enqueue_cloud_retry_once(task_queue, task_queue.get_task("root"), "timeout")
    assert task_queue.get_task(retry).priority == priority


def test_retry_uses_retried_row_before_previous_stage(task_queue):
    q = task_queue
    q.enqueue(TaskRequest("root", "implement", "work", priority=4))
    q.enqueue(TaskRequest("parent", "implement", "fix", priority=1,
                          context={"prev_task_id": "root"}))
    q.enqueue(TaskRequest("retry", "implement", "retry",
                          context={"retry_of": "parent", "prev_task_id": "root"}),
              ingress="retry.failed_task", _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
    assert q.get_task("retry").priority == 1


def test_missing_retry_parent_keeps_original_fallback(task_queue):
    missing = TaskRequest("missing", "implement", "work", priority=3, context={"risk_tier": 1})
    retry = _enqueue_cloud_retry_once(task_queue, missing, "timeout")
    assert task_queue.get_task(retry).priority == 4


@pytest.mark.parametrize("stage", ["review", "test"])
def test_automatic_successor_outranks_priority_two_waiter(task_queue, tmp_path, monkeypatch, stage):
    from agent_crew.host_suite import host_suite_slot

    q = task_queue
    q.enqueue(TaskRequest("root", "implement", "root", priority=1))
    parent_type = "implement" if stage == "review" else "review"
    q.enqueue(TaskRequest("parent", parent_type, "parent", branch="agent/urgent", priority=3,
                          context={"prev_task_id": "root", "pr_number": 1307}))
    q.submit_result("parent", TaskResult("parent", "completed", "done", pr_number=1307,
                                        verdict="approve" if stage == "test" else None))
    child_id = (auto_enqueue_review(q, "parent", 1307, pr_state_fn=_open) if stage == "review"
                else auto_enqueue_test(q, "parent", pr_state_fn=_open))
    assert q.get_task("parent").priority == 3
    child = q.get_task(child_id)
    assert child.priority == 1

    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(tmp_path / "suite.lock"))
    monkeypatch.delenv("AGENT_CREW_HOST_SUITE_PROJECT_WEIGHT", raising=False)
    positions = []

    def observe(receipt):
        positions.append(receipt["ticket_position"])
        raise InterruptedError

    def register_child(_):
        with host_suite_slot(kind="script_test", task_id=child_id, priority=child.priority,
                             on_check=observe):
            pytest.fail("holder still owns the lock")

    with host_suite_slot(kind="holder"), pytest.raises(InterruptedError):
        with host_suite_slot(kind="script_test", task_id="older", priority=2, sleep=register_child):
            pytest.fail("holder still owns the lock")
    assert positions == [1]
