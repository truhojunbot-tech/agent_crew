"""alfred#405 O01 §12 items 5-6 — successor, retry, rebase, re-dispatch and replay ints (§7.3).

The §7.3 int rule is live at S1 (mode off): every successor keeps its parent's
int and binding with ``inherited_from`` = parent, never 3 and never parent+1.
Real pipeline functions and the real HTTP result route; GitHub stubbed.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from agent_crew import claude_cloud, pause
from agent_crew.pipeline import (auto_enqueue_fix, auto_enqueue_review, auto_enqueue_test,
                                 requeue_review_at_head)
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.dispatch_provenance import record_dispatch_provenance
from tests.unit.alfred405_o01_helpers import binding, harness, set_mode  # noqa: F401

ROUTINE = {"safety_or_live_change": False, "broad_architecture_change": False,
           "bounded_routine_fix": True, "human_gate_required": False}
REPO = "truhojunbot-tech/agent_crew"
P0 = binding("P0")


def _root(queue, task_id="root", *, level="P0", priority=1, branch="feature/p0", **ctx):
    queue.enqueue(TaskRequest(
        task_id, "implement", "implement the task", branch=branch, priority=priority,
        context={"risk_tier": 1, "risk_declaration": ROUTINE, "repo": REPO, "issue": 1,
                 "work_priority": binding(level), **ctx}))
    return task_id


def _assert_inherits(queue, task_id, parent, *, priority=1, level="P0"):
    task = queue.get_task(task_id)
    assert task.priority == priority, (task_id, task.priority)
    wp = task.context["work_priority"]
    assert (wp["level"], wp["inherited_from"]) == (level, parent)


@pytest.fixture
def queue(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    return TaskQueue(tmp_db)


def test_s1_s2_s3_s4_cascade_successors_keep_parent_int(queue):
    """Case 23 (review/test/fix) and case 22 (re-dispatched review)."""
    _root(queue)
    queue.submit_result("root", TaskResult("root", "completed", "done", pr_number=51))
    review_id = auto_enqueue_review(queue, "root", pr_number=51, pr_state_fn=lambda _: "open")
    _assert_inherits(queue, review_id, "root")
    queue.submit_result(review_id, TaskResult(
        review_id, "completed", "fix it", verdict="request_changes",
        findings=["Add the missing test"], pr_number=51))
    fix_id = auto_enqueue_fix(queue, review_id, pr_state_fn=lambda _: "open", repo=REPO)
    _assert_inherits(queue, fix_id, review_id)
    # S4: the review saw an older head; its re-dispatch keeps the int (was 3).
    redispatched = requeue_review_at_head(queue, review_id, 51, "c" * 40,
                                          queue.get_task(review_id).context, project="")
    assert isinstance(redispatched, str)
    _assert_inherits(queue, redispatched, review_id)


def test_s2_test_successor_keeps_review_int(queue):
    _root(queue)
    queue.submit_result("root", TaskResult("root", "completed", "done", pr_number=51))
    review_id = auto_enqueue_review(queue, "root", pr_number=51, pr_state_fn=lambda _: "open")
    queue.submit_result(review_id, TaskResult(
        review_id, "completed", "approved", verdict="approve", pr_number=51))
    test_id = auto_enqueue_test(queue, review_id, pr_state_fn=lambda _: "open")
    _assert_inherits(queue, test_id, review_id)


def test_s5_pr_open_retry_is_parent_int_not_plus_one(queue, monkeypatch):
    import agent_crew.github as github
    monkeypatch.setattr(github, "pr_number_for_branch", lambda *a, **k: None)
    _root(queue, priority=2, level="P1")
    queue.submit_result("root", TaskResult("root", "completed", "done"))
    assert auto_enqueue_review(queue, "root", pr_number=None,
                               pr_state_fn=lambda _: "open") is None
    _assert_inherits(queue, "retry-root-a1", "root", priority=2, level="P1")


def test_s9_cloud_retry_is_parent_int_not_plus_one(queue):
    _root(queue)
    retry_id = claude_cloud._enqueue_cloud_retry_once(queue, queue.get_task("root"), "stale")
    _assert_inherits(queue, retry_id, "root")


def test_legacy_parent_without_binding_stays_legacy_but_keeps_int(queue):
    queue.enqueue(TaskRequest("legacy", "implement", "x", branch="f", priority=4,
                              context={"risk_tier": 1, "risk_declaration": ROUTINE}))
    retry_id = claude_cloud._enqueue_cloud_retry_once(queue, queue.get_task("legacy"), "stale")
    task = queue.get_task(retry_id)
    assert task.priority == 4 and "work_priority" not in task.context


def _server(tmp_db, monkeypatch, project="agent_crew"):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    return create_app(tmp_db, project=project, pane_map={}, watchdog_disabled=True,
                      anomaly_disabled=True, identity_required=False)


def test_s8_server_retry_is_parent_int_not_plus_one(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_RETRY_IMPLEMENT_SELF_FAILED", "1")
    queue = TaskQueue(tmp_db)
    _root(queue)
    with TestClient(_server(tmp_db, monkeypatch)) as client:
        record_dispatch_provenance(queue, "root")
        response = client.post("/tasks/root/result", json={
            "task_id": "root", "status": "failed", "summary": "usage limit hit",
            "findings": [], "error_info": {"kind": "transient"}})
    assert response.status_code == 200, response.text
    _assert_inherits(queue, "retry-root-a1", "root")


def test_s6_rebase_successor_is_parent_int_not_three(tmp_db, monkeypatch):
    import agent_crew.github as github
    import agent_crew.script_tester as script_tester
    monkeypatch.setattr(script_tester, "pr_base_branch", lambda *a, **k: "main")
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: "open")
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: "a" * 40)
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(
        task_id="test-p0", task_type="test", description="Test PR", branch="fix/p0",
        project="agent_crew", priority=1,
        context={"pr_number": 854, "reviewed_sha": "a" * 40, "base_branch": "main",
                 "repo": REPO, "issue": 1, "risk_tier": 2, "implementer_agent": "codex",
                 "reviewer_agent": "claude", "work_priority": P0}), ingress="http.tasks")
    with TestClient(_server(tmp_db, monkeypatch)) as client:
        record_dispatch_provenance(queue, "test-p0")
        response = client.post("/tasks/test-p0/result", json={
            "task_id": "test-p0", "status": "failed", "pr_number": 854,
            "summary": "script test FAILED (merge_conflict)",
            "error_info": {"reason": "script_test_merge_conflict", "final": True,
                           "script_test": {"outcome": "FAILED", "reason": "merge_conflict",
                                           "head_sha": "a" * 40, "base_sha": "b" * 40}}})
    assert response.status_code == 200, response.text
    rebase = [t for t in queue.list_tasks() if (t.context or {}).get("auto_rebase_of")]
    assert len(rebase) == 1
    _assert_inherits(queue, rebase[0].task_id, "test-p0")


def test_s11_loop_review_and_test_keep_parent_int(queue):
    from agent_crew import loop
    _root(queue)
    review_id = loop.enqueue_review(queue, "review it", "feature/p0", prev_task_id="root",
                                    context={"pr_number": 51, "risk_tier": 1})
    _assert_inherits(queue, review_id, "root")
    test_id = loop.enqueue_test(queue, "test it", "feature/p0", prev_task_id=review_id,
                                context={"pr_number": 51, "risk_tier": 1})
    _assert_inherits(queue, test_id, review_id)


def test_case_22_23_p0_lineage_claimed_before_p1_p2(harness, monkeypatch):
    """The inherited int wins the role's dequeue against competing P1/P2 rows, in
    off (S1 live: stored ints) and in enforce (effective ints agree)."""
    h = harness
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    q = h.q
    _root(q)
    q.submit_result("root", TaskResult("root", "completed", "done", pr_number=51))
    h.add("rv-p1", task_type="review", priority=2, issue=2, binding=binding("P1"))
    h.add("rv-p2", task_type="review", priority=3, issue=3, binding=binding("P2"))
    review_id = auto_enqueue_review(q, "root", pr_number=51, pr_state_fn=lambda _: "open")
    h.set("agent_crew#1", "ACTIVE", "P0")
    h.set("agent_crew#2", "ACTIVE", "P1")
    h.set("agent_crew#3", "ACTIVE", "P2")
    for mode in ("off", "enforce"):
        set_mode(monkeypatch, mode)
        claimed = q.dequeue(role="reviewer")
        assert claimed.task_id == review_id, mode
        q.requeue(review_id)
    set_mode(monkeypatch, "off")
    assert q.dequeue(role="reviewer").task_id == review_id
    q.submit_result(review_id, TaskResult(review_id, "completed", "looks fine at the old head",
                                          verdict="approve", pr_number=51))
    # Case 22: re-dispatched review at a moved head is P0 again, not 3 (today: P1 won).
    redispatched = requeue_review_at_head(q, review_id, 51, "d" * 40,
                                          q.get_task(review_id).context, project="")
    assert q.dequeue(role="reviewer").task_id == redispatched


# ── item 6: replay (case 18) ─────────────────────────────────────────────

def test_case_18_outbox_replay_successor_inherits_from_stored_parent(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setattr(pause, "GLOBAL_PAUSE_FILE", str(tmp_path / "global-pause.json"))
    project_dir = tmp_path / "testproj"
    project_dir.mkdir()
    queue = TaskQueue(str(project_dir / "tasks.db"))
    queue.enqueue(TaskRequest(
        task_id="impl-18", task_type="implement", description="implement",
        branch="agent/18", project="testproj", priority=1,
        context={"risk_tier": 2, "crew_run_branch": True, "repo": REPO, "issue": 18,
                 "work_priority": P0}))
    assert queue.dequeue(role="implementer") is not None
    queue.set_stop_epoch(True)
    queue.submit_result("impl-18", TaskResult(task_id="impl-18", status="completed",
                                              summary="done"))
    assert queue.outbox_get("impl-18")["state"] == "pending"
    epoch = queue.get_stop_epoch()["epoch"]
    assert queue.resume_stop(generation=epoch + 1, who="owner:test", decision_id="D-51-9")["resumed"]
    with TestClient(create_app(queue._db_path, project="testproj", pane_map={}, worktree_map={},
                               watchdog_disabled=True, anomaly_disabled=True)):
        reviews = [t for t in queue.list_tasks() if t.task_type == "review"]
    assert len(reviews) == 1
    _assert_inherits(queue, reviews[0].task_id, "impl-18")


def test_case_18_replayed_successor_held_by_park_review_allowed(harness, monkeypatch):
    """After supersession (#44 now PARK): the replayed implement successor keeps the
    parent int and is held; review of the existing artifact is allowed (enforce)."""
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set("agent_crew#18", "PARK", "P0")
    h.add("impl-18", priority=1, issue=18, binding=P0, status="completed")
    h.add("fix-18", priority=1, issue=18, binding=binding("P0", inherited_from="impl-18"))
    h.add("rv-18", task_type="review", priority=1, issue=18,
          binding=binding("P0", inherited_from="impl-18"))
    assert h.q.dequeue(role="implementer") is None
    assert h.events("claim_held", "fix-18")[-1]["reason"] == "CLAIM_HELD_PARK"
    assert h.q.dequeue(role="reviewer").task_id == "rv-18"
