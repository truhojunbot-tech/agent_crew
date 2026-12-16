"""#1243: successor TaskRequests inherit min(parent.priority, lineage_root.priority)."""

from __future__ import annotations

import logging
import sqlite3
import time

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.usefixtures("pinned_task_transport")

from agent_crew.chatgpt_review import _claimable
from agent_crew.claude_cloud import _enqueue_cloud_retry_once
from agent_crew.loop import enqueue_review, enqueue_test
from agent_crew.pipeline import (
    auto_enqueue_fix,
    auto_enqueue_review,
    auto_enqueue_test,
    requeue_review_at_head,
)
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import (
    MalformedStoredRow,
    TaskQueue,
    inherited_successor_priority,
)
from agent_crew.server import create_app
from tests.dispatch_provenance import record_dispatch_provenance


BRANCH = "agent/gemini/1243-test"
HEAD_1 = "1" * 40
HEAD_2 = "2" * 40
BASE_SHA = "b" * 40
PR = 1243


def _open(_pr, **_kwargs):
    return "open"


def _root_impl(
    queue: TaskQueue,
    task_id: str,
    *,
    priority: int,
    pr_number: int = PR,
    branch: str = BRANCH,
    project: str = "agent_crew",
    context: dict | None = None,
) -> str:
    ctx = {
        "repo": "owner/repo",
        "base_branch": "main",
        "issue": 1243,
        "risk_tier": 1,
        "pr_number": pr_number,
        "implementer_agent": "codex",
        "reviewer_agent": "chatgpt",
    }
    if context:
        ctx.update(context)
    queue.enqueue(
        TaskRequest(
            task_id=task_id,
            task_type="implement",
            description="Implement #1243",
            branch=branch,
            priority=priority,
            context=ctx,
            project=project,
        ),
        ingress="http.tasks",
    )
    return task_id


def _complete_impl(
    queue: TaskQueue,
    task_id: str,
    *,
    pr_number: int | None = PR,
    branch: str = BRANCH,
    commit: str = HEAD_1,
) -> TaskResult:
    record_dispatch_provenance(queue, task_id)
    res = TaskResult(
        task_id=task_id,
        status="completed",
        summary=f"done branch: {branch} commit: {commit}",
        pr_number=pr_number,
        branch=branch,
        commit=commit,
    )
    queue.submit_result(task_id, res)
    return res


def _complete_review(
    queue: TaskQueue,
    task_id: str,
    *,
    verdict: str,
    pr_number: int = PR,
    findings: list[str] | None = None,
) -> None:
    record_dispatch_provenance(queue, task_id)
    queue.submit_result(
        task_id,
        TaskResult(
            task_id=task_id,
            status="completed",
            summary=f"review verdict {verdict}",
            verdict=verdict,
            findings=findings if findings is not None else (
                ["HIGH src/agent_crew/pipeline.py:1 - fix priority"]
                if verdict == "request_changes" else []
            ),
            pr_number=pr_number,
        ),
    )


def _run_full_cascade(tmp_db: str, root_priority: int) -> tuple[TaskQueue, dict[str, str]]:
    queue = TaskQueue(tmp_db)
    root_id = _root_impl(queue, f"impl-p{root_priority}", priority=root_priority)
    res1 = _complete_impl(queue, root_id, commit=HEAD_1)

    review_id = auto_enqueue_review(
        queue, root_id, pr_number=PR, result=res1, pr_state_fn=_open
    )
    assert review_id is not None

    _complete_review(queue, review_id, verdict="request_changes")
    fix_id = auto_enqueue_fix(
        queue, review_id, pr_state_fn=_open, head_sha_fn=lambda _pr, **_kw: HEAD_1
    )
    assert fix_id is not None

    res2 = _complete_impl(queue, fix_id, commit=HEAD_2)
    rereview_id = auto_enqueue_review(
        queue, fix_id, pr_number=PR, result=res2, pr_state_fn=_open
    )
    assert rereview_id is not None

    _complete_review(queue, rereview_id, verdict="approve", findings=[])
    test_id = auto_enqueue_test(queue, rereview_id, pr_state_fn=_open)
    assert test_id is not None

    return queue, {
        "root": root_id,
        "review": review_id,
        "fix": fix_id,
        "rereview": rereview_id,
        "test": test_id,
    }


def test_priority_1_implement_cascades_priority_1_to_review_fix_rereview_and_test(tmp_db):
    queue, ids = _run_full_cascade(tmp_db, root_priority=1)

    for stage in ("root", "review", "fix", "rereview", "test"):
        task = queue.get_task(ids[stage])
        assert task is not None
        assert task.priority == 1, f"{stage} ({ids[stage]}) got priority {task.priority}"


def test_priority_3_root_still_cascades_priority_3(tmp_db):
    queue, ids = _run_full_cascade(tmp_db, root_priority=3)

    for stage in ("root", "review", "fix", "rereview", "test"):
        task = queue.get_task(ids[stage])
        assert task is not None
        assert task.priority == 3, f"{stage} ({ids[stage]}) got priority {task.priority}"


def test_successor_of_priority_2_fix_under_priority_1_root_gets_min_priority_1(tmp_db):
    queue = TaskQueue(tmp_db)
    root_id = _root_impl(queue, "impl-p1-root", priority=1)
    res1 = _complete_impl(queue, root_id, commit=HEAD_1)

    review_id = auto_enqueue_review(
        queue, root_id, pr_number=PR, result=res1, pr_state_fn=_open
    )
    assert review_id is not None
    _complete_review(queue, review_id, verdict="request_changes")

    # Simulate a priority-2 fix row under the priority-1 root lineage.
    fix_id = "fix-manual-p2"
    queue.enqueue(
        TaskRequest(
            task_id=fix_id,
            task_type="implement",
            description="Fix review findings",
            branch=BRANCH,
            priority=2,
            context={
                "prev_task_id": review_id,
                "lineage_root_task_id": root_id,
                "fix_round": 1,
                "pr_number": PR,
                "repo": "owner/repo",
                "base_branch": "main",
                "risk_tier": 1,
            },
            project="agent_crew",
        ),
        ingress="http.tasks",
    )
    res2 = _complete_impl(queue, fix_id, commit=HEAD_2)

    rereview_id = auto_enqueue_review(
        queue, fix_id, pr_number=PR, result=res2, pr_state_fn=_open
    )
    assert rereview_id is not None
    rereview = queue.get_task(rereview_id)
    assert rereview is not None
    assert rereview.priority == 1


def test_min_parent_and_root_also_honors_higher_priority_parent(tmp_db):
    queue = TaskQueue(tmp_db)
    root_id = _root_impl(queue, "impl-p3-root", priority=3)
    _complete_impl(queue, root_id, commit=HEAD_1)
    child_id = "fix-pinned-p1"
    queue.enqueue(
        TaskRequest(
            task_id=child_id,
            task_type="implement",
            description="Urgent fix",
            branch=BRANCH,
            priority=1,
            context={"prev_task_id": root_id, "risk_tier": 1, "pr_number": PR},
            project="agent_crew",
        ),
        ingress="http.tasks",
    )
    child = queue.get_task(child_id)
    assert inherited_successor_priority(queue, child) == 1


def test_fifo_order_within_same_priority_and_priority_1_preempts_older_priority_3(tmp_db):
    queue = TaskQueue(tmp_db)

    # Create two older priority-3 lineages and cascade their reviews first.
    p3_reviews = []
    for idx in (1, 2):
        impl_id = _root_impl(
            queue, f"impl-p3-{idx}", priority=3, pr_number=200 + idx, branch=f"feat/p3-{idx}"
        )
        res = _complete_impl(
            queue, impl_id, pr_number=200 + idx, branch=f"feat/p3-{idx}", commit=f"{idx}" * 40
        )
        rev_id = auto_enqueue_review(
            queue, impl_id, pr_number=200 + idx, result=res, pr_state_fn=_open
        )
        assert rev_id is not None
        p3_reviews.append(rev_id)
        time.sleep(0.01)

    # Create a newer priority-1 lineage and cascade its review AFTER the p3 reviews.
    p1_impl_a = _root_impl(queue, "impl-p1-a", priority=1, pr_number=301, branch="feat/p1-a")
    res_a = _complete_impl(queue, p1_impl_a, pr_number=301, branch="feat/p1-a", commit="a" * 40)
    p1_rev_a = auto_enqueue_review(
        queue, p1_impl_a, pr_number=301, result=res_a, pr_state_fn=_open
    )
    time.sleep(0.01)
    p1_impl_b = _root_impl(queue, "impl-p1-b", priority=1, pr_number=302, branch="feat/p1-b")
    res_b = _complete_impl(queue, p1_impl_b, pr_number=302, branch="feat/p1-b", commit="c" * 40)
    p1_rev_b = auto_enqueue_review(
        queue, p1_impl_b, pr_number=302, result=res_b, pr_state_fn=_open
    )
    assert p1_rev_a is not None and p1_rev_b is not None

    # ChatGPT pool (_claimable) and pending list order priority ASC, then created_at ASC (FIFO).
    expected_order = [p1_rev_a, p1_rev_b, p3_reviews[0], p3_reviews[1]]
    assert [t.task_id for t in _claimable(queue, time.time())] == expected_order

    # waiting_pool list_tasks also orders priority ASC, FIFO within each priority.
    for tid in expected_order:
        assert queue.park_pool_hold(tid, reason="quota_hold", rule="HOLD", code="POOL_HOLD")
    assert [t.task_id for t in queue.list_tasks(status="waiting_pool")] == expected_order

    # Resume and verify dequeue order is identical (p1 FIFO, then p3 FIFO).
    for tid in expected_order:
        assert queue.resume_pool_hold(tid, rule="OPEN", reason="open")
    dequeued = []
    for _ in expected_order:
        task = queue.dequeue(agent="chatgpt", role="reviewer")
        assert task is not None
        dequeued.append(task.task_id)
    assert dequeued == expected_order


def test_requeue_review_at_head_inherits_lineage_priority(tmp_db):
    queue = TaskQueue(tmp_db)
    root_id = _root_impl(queue, "impl-stale-p1", priority=1)
    _complete_impl(queue, root_id, commit=HEAD_1)

    # Simulate an older priority-2 review under the priority-1 root that finished on HEAD_1.
    stale_rev_id = "review-stale-p2"
    queue.enqueue(
        TaskRequest(
            task_id=stale_rev_id,
            task_type="review",
            description="Review stale head",
            branch=BRANCH,
            priority=2,
            context={
                "prev_task_id": root_id,
                "lineage_root_task_id": root_id,
                "pr_number": PR,
                "reviewed_sha": HEAD_1,
                "repo": "owner/repo",
                "risk_tier": 1,
            },
            project="agent_crew",
        ),
        ingress="http.tasks",
    )
    _complete_review(queue, stale_rev_id, verdict="approve", findings=[])
    stale_rev = queue.get_task(stale_rev_id)
    assert stale_rev is not None

    new_id = requeue_review_at_head(
        queue,
        stale_rev_id,
        PR,
        HEAD_2,
        stale_rev.context,
        project="agent_crew",
    )
    assert new_id is not None
    redispatched = queue.get_task(new_id)
    assert redispatched is not None
    assert redispatched.priority == 1


def test_auto_rebase_inherits_min_parent_and_root_priority(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    import agent_crew.github as github
    import agent_crew.script_tester as script_tester

    monkeypatch.setattr(script_tester, "pr_base_branch", lambda *a, **kw: "main")
    monkeypatch.setattr(github, "pr_state", lambda *a, **kw: "open")
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **kw: HEAD_1)

    db = str(tmp_path / "tasks.db")
    app = create_app(
        db,
        project="agent_crew",
        pane_map={},
        watchdog_disabled=True,
        anomaly_disabled=True,
        identity_required=False,
    )
    queue = TaskQueue(db)
    root_id = _root_impl(queue, "impl-rebase-p1", priority=1)
    _complete_impl(queue, root_id, commit=HEAD_1)
    test_id = "test-rebase-p2"
    queue.enqueue(
        TaskRequest(
            task_id=test_id,
            task_type="test",
            description="Test PR",
            branch=BRANCH,
            priority=2,
            project="agent_crew",
            context={
                "prev_task_id": root_id,
                "lineage_root_task_id": root_id,
                "pr_number": PR,
                "reviewed_sha": HEAD_1,
                "base_branch": "main",
                "repo": "owner/repo",
                "issue": 1243,
                "risk_tier": 1,
                "implementer_agent": "codex",
                "reviewer_agent": "chatgpt",
            },
        ),
        ingress="http.tasks",
    )

    with TestClient(app) as client:
        record_dispatch_provenance(queue, test_id)
        resp = client.post(
            f"/tasks/{test_id}/result",
            json={
                "task_id": test_id,
                "status": "failed",
                "summary": "script test FAILED (merge_conflict)",
                "pr_number": PR,
                "error_info": {
                    "reason": "script_test_merge_conflict",
                    "final": True,
                    "script_test": {
                        "outcome": "FAILED",
                        "reason": "merge_conflict",
                        "head_sha": HEAD_1,
                        "base_sha": BASE_SHA,
                    },
                },
            },
        )
        assert resp.status_code == 200, resp.text

    rebase = queue.get_task(f"rebase-pr{PR}-{HEAD_1}")
    assert rebase is not None
    assert rebase.priority == 1


def test_auto_retry_and_no_pr_retry_and_cloud_retry_inherit_priority_without_demotion(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")

    db = str(tmp_path / "tasks.db")
    app = create_app(
        db,
        project="agent_crew",
        pane_map={},
        watchdog_disabled=True,
        anomaly_disabled=True,
        identity_required=False,
    )
    queue = TaskQueue(db)

    # 1. Server auto-retry on a priority-5 root must stay 5 (not 5+1 ValueError),
    # and on a priority-1 root must stay 1 (not demoted to 2).
    for prio in (1, 5):
        tid = _root_impl(queue, f"impl-retry-p{prio}", priority=prio, pr_number=400 + prio)
        with TestClient(app) as client:
            record_dispatch_provenance(queue, tid)
            resp = client.post(
                f"/tasks/{tid}/result",
                json={
                    "task_id": tid,
                    "status": "failed",
                    "summary": "transient timeout",
                    "error_info": {"kind": "transient", "reason": "timeout"},
                },
            )
            assert resp.status_code == 200, resp.text
        retry = queue.get_task(f"retry-{tid}-a1")
        assert retry is not None
        assert retry.priority == prio

    # 2. Cloud retry on a priority-2 child under a priority-1 root inherits 1,
    # and priority-5 root stays 5.
    root_p1 = _root_impl(queue, "impl-cloud-root-p1", priority=1, pr_number=501)
    _complete_impl(queue, root_p1, pr_number=501, commit=HEAD_1)
    child_p2 = "fix-cloud-child-p2"
    queue.enqueue(
        TaskRequest(
            task_id=child_p2,
            task_type="implement",
            description="Cloud child fix",
            branch=BRANCH,
            priority=2,
            context={"prev_task_id": root_p1, "risk_tier": 1, "pr_number": 501},
            project="agent_crew",
        ),
        ingress="http.tasks",
    )
    record_dispatch_provenance(queue, child_p2)
    queue.submit_result(
        child_p2,
        TaskResult(task_id=child_p2, status="failed", summary="cloud stale"),
    )
    cloud_retry_id = _enqueue_cloud_retry_once(queue, queue.get_task(child_p2), "stale")
    assert cloud_retry_id == f"retry-{child_p2}-a1"
    assert queue.get_task(cloud_retry_id).priority == 1

    root_p5 = _root_impl(queue, "impl-cloud-root-p5", priority=5, pr_number=505)
    record_dispatch_provenance(queue, root_p5)
    queue.submit_result(
        root_p5,
        TaskResult(task_id=root_p5, status="failed", summary="cloud stale"),
    )
    cloud_retry_p5 = _enqueue_cloud_retry_once(queue, queue.get_task(root_p5), "stale")
    assert cloud_retry_p5 == f"retry-{root_p5}-a1"
    assert queue.get_task(cloud_retry_p5).priority == 5

    # 3. No-PR retry inside auto_enqueue_review inherits priority 1 (and handles priority 5).
    import agent_crew.github as github
    monkeypatch.setattr(github, "pr_number_for_branch", lambda *_a, **_kw: None)
    for prio in (1, 5):
        tid = _root_impl(
            queue, f"impl-nopr-p{prio}", priority=prio, pr_number=None,
            branch=f"feat/nopr-{prio}", context={"pr_number": None},
        )
        res = _complete_impl(
            queue, tid, pr_number=None, branch=f"feat/nopr-{prio}", commit=HEAD_1
        )
        review_id = auto_enqueue_review(
            queue,
            tid,
            result=res,
            pr_state_fn=_open,
        )
        assert review_id is None
        nopr_retry = queue.get_task(f"retry-{tid}-a1")
        assert nopr_retry is not None
        assert nopr_retry.priority == prio


def test_loop_enqueue_review_and_test_inherit_lineage_priority(tmp_db):
    queue = TaskQueue(tmp_db)
    root_id = _root_impl(queue, "impl-loop-p1", priority=1, pr_number=601)
    rev_id = enqueue_review(
        queue,
        "Review PR #601",
        BRANCH,
        prev_task_id=root_id,
        context={"pr_number": 601, "risk_tier": 1, "reviewed_sha": HEAD_1},
        project="agent_crew",
    )
    assert queue.get_task(rev_id).priority == 1

    test_id = enqueue_test(
        queue,
        "Test PR #601",
        BRANCH,
        prev_task_id=rev_id,
        context={"pr_number": 601, "risk_tier": 1, "reviewed_sha": HEAD_1},
        project="agent_crew",
    )
    assert queue.get_task(test_id).priority == 1

    # Standalone loop test without a parent keeps default 3.
    standalone_id = enqueue_test(
        queue,
        "Standalone test",
        "feat/standalone",
        prev_task_id="",
        context={"risk_tier": 1},
        project="agent_crew",
    )
    assert queue.get_task(standalone_id).priority == 3


def test_unverified_lineage_root_hint_cannot_hijack_priority_and_cycles_terminate(tmp_db):
    queue = TaskQueue(tmp_db)
    _root_impl(queue, "unrelated-p1", priority=1, pr_number=701)
    real_root = _root_impl(queue, "real-root-p3", priority=3, pr_number=702)
    child = "child-spoofed-hint"
    queue.enqueue(
        TaskRequest(
            task_id=child,
            task_type="review",
            description="Spoofed hint",
            branch=BRANCH,
            priority=3,
            context={
                "prev_task_id": real_root,
                "lineage_root_task_id": "unrelated-p1",
                "risk_tier": 1,
            },
            project="agent_crew",
        ),
        ingress="http.tasks",
    )
    assert inherited_successor_priority(queue, queue.get_task(child)) == 3

    # Self-root hint must not mask a real priority-1 ancestor.
    p1_root = _root_impl(queue, "real-root-p1", priority=1, pr_number=703)
    self_hint_child = "child-self-hint"
    queue.enqueue(
        TaskRequest(
            task_id=self_hint_child,
            task_type="review",
            description="Self hint",
            branch=BRANCH,
            priority=3,
            context={
                "prev_task_id": p1_root,
                "lineage_root_task_id": self_hint_child,
                "risk_tier": 1,
            },
            project="agent_crew",
        ),
        ingress="http.tasks",
    )
    assert inherited_successor_priority(queue, queue.get_task(self_hint_child)) == 1

    # Cycle in prev_task_id terminates cleanly.
    a = TaskRequest(
        task_id="cyc-a", task_type="review", description="a", priority=2,
        context={"prev_task_id": "cyc-b"},
    )
    b = TaskRequest(
        task_id="cyc-b", task_type="implement", description="b", priority=3,
        context={"prev_task_id": "cyc-a"},
    )
    assert inherited_successor_priority(queue, a, tasks_by_id={"cyc-a": a, "cyc-b": b}) == 2


def test_missing_or_unreadable_parent_falls_back_to_default_and_logs(tmp_db, caplog):
    queue = TaskQueue(tmp_db)

    with caplog.at_level(logging.WARNING):
        prio = inherited_successor_priority(queue, parent_task_id="does-not-exist")
    assert prio == 3
    assert any("does-not-exist" in r.getMessage() for r in caplog.records)

    caplog.clear()

    class _ExplodingQueue:
        def get_task(self, _task_id, compact=True):
            raise sqlite3.OperationalError("database is locked")

    with caplog.at_level(logging.WARNING):
        prio_err = inherited_successor_priority(_ExplodingQueue(), parent_task_id="locked-parent")
    assert prio_err == 3
    assert any("locked-parent" in r.getMessage() for r in caplog.records)

    # Malformed ancestor mid-chain keeps parent priority and logs instead of raising.
    caplog.clear()

    class _MalformedAncestorQueue:
        def get_task(self, _task_id, compact=True):
            raise MalformedStoredRow("quarantined context")

    valid_parent = TaskRequest(
        task_id="child-p2",
        task_type="review",
        description="child",
        priority=2,
        context={"prev_task_id": "quarantined-root"},
    )
    with caplog.at_level(logging.WARNING):
        prio_partial = inherited_successor_priority(_MalformedAncestorQueue(), valid_parent)
    assert prio_partial == 2
    assert any("quarantined-root" in r.getMessage() for r in caplog.records)


def test_manual_coordinator_rows_with_explicit_priority_keep_it(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    db = str(tmp_path / "tasks.db")
    app = create_app(
        db,
        project="agent_crew",
        pane_map={},
        watchdog_disabled=True,
        anomaly_disabled=True,
        identity_required=False,
    )
    queue = TaskQueue(db)
    root_id = _root_impl(queue, "impl-manual-root-p1", priority=1, pr_number=801)

    # Coordinator explicitly pins a manual follow-up row to priority 4 via HTTP POST /tasks.
    with TestClient(app) as client:
        resp = client.post(
            "/tasks",
            json={
                "task_id": "manual-pinned-p4",
                "task_type": "implement",
                "description": "Manually pinned priority 4 follow-up",
                "branch": "feat/manual-p4",
                "priority": 4,
                "project": "agent_crew",
                "context": {
                    "prev_task_id": root_id,
                    "repo": "owner/repo",
                    "risk_tier": 1,
                    "risk_declaration": {
                        "safety_or_live_change": False,
                        "broad_architecture_change": False,
                        "bounded_routine_fix": True,
                        "human_gate_required": False,
                        "declaration_source": "explicit",
                        "confidence": "high",
                    },
                },
            },
        )
        assert resp.status_code in (200, 201), resp.text

    pinned = queue.get_task("manual-pinned-p4")
    assert pinned is not None
    assert pinned.priority == 4
