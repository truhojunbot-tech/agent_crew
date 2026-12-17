"""#1243: successor TaskRequests inherit min(parent.priority, lineage_root.priority)."""

from __future__ import annotations

import json
import logging
import sqlite3
import time

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

pytestmark = pytest.mark.usefixtures("pinned_task_transport")

from agent_crew.chatgpt_review import _claimable
from agent_crew.claude_cloud import _enqueue_cloud_retry_once
from agent_crew.cli import crew
from agent_crew.lineage_human_gate import LineageHumanGateError, LineageSiblingActiveError
from agent_crew.loop import (
    enqueue_implement,
    enqueue_implement_with_feedback,
    enqueue_review,
    enqueue_test,
    handle_review_result,
)
from agent_crew.pipeline import (
    auto_enqueue_fix,
    auto_enqueue_review,
    auto_enqueue_test,
    auto_fallback_failed_task,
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


def test_unverified_lineage_root_hint_cannot_hijack_priority_and_cycles_fallback(tmp_db, caplog):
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
    with caplog.at_level(logging.WARNING):
        assert inherited_successor_priority(queue, queue.get_task(child)) == 3
    assert any("conflicting" in r.getMessage() for r in caplog.records)

    # Self-root hint must not mask a real priority-1 ancestor.
    caplog.clear()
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

    # Cycle in prev_task_id identifies ambiguity, logs, and falls back to default 3
    # instead of returning a partially traversed row.
    caplog.clear()
    a = TaskRequest(
        task_id="cyc-a", task_type="review", description="a", priority=2,
        context={"prev_task_id": "cyc-b"}, project="agent_crew",
    )
    b = TaskRequest(
        task_id="cyc-b", task_type="implement", description="b", priority=1,
        context={"prev_task_id": "cyc-a"}, project="agent_crew",
    )
    with caplog.at_level(logging.WARNING):
        assert inherited_successor_priority(queue, a, tasks_by_id={"cyc-a": a, "cyc-b": b}) == 3
    assert any("cycle" in r.getMessage() for r in caplog.records)

    # Self-referencing parent link also triggers logged fallback to 3.
    caplog.clear()
    self_loop = TaskRequest(
        task_id="self-a", task_type="review", description="self", priority=1,
        context={"prev_task_id": "self-a"}, project="agent_crew",
    )
    with caplog.at_level(logging.WARNING):
        assert inherited_successor_priority(queue, self_loop, tasks_by_id={"self-a": self_loop}) == 3
    assert any("self-referencing" in r.getMessage() for r in caplog.records)

    # Depth exhaustion identifies ambiguity, logs, and falls back to 3 (not a partial row).
    caplog.clear()
    deep_tasks: dict[str, TaskRequest] = {
        "deep-0": TaskRequest(
            task_id="deep-0", task_type="implement", description="root",
            priority=1, context={"risk_tier": 1}, project="agent_crew",
        )
    }
    for idx in range(1, 70):
        deep_tasks[f"deep-{idx}"] = TaskRequest(
            task_id=f"deep-{idx}", task_type="review", description=f"n{idx}",
            priority=2, context={"prev_task_id": f"deep-{idx - 1}"}, project="agent_crew",
        )
    with caplog.at_level(logging.WARNING):
        assert inherited_successor_priority(queue, deep_tasks["deep-69"], tasks_by_id=deep_tasks) == 3
    assert any("depth" in r.getMessage() for r in caplog.records)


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

    # Unreadable or missing ancestor mid-chain cannot verify root -> logged fallback to 3.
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
        project="agent_crew",
    )
    with caplog.at_level(logging.WARNING):
        prio_partial = inherited_successor_priority(_MalformedAncestorQueue(), valid_parent)
    assert prio_partial == 3
    assert any("quarantined-root" in r.getMessage() for r in caplog.records)

    caplog.clear()
    dangling_parent = TaskRequest(
        task_id="child-dangling",
        task_type="review",
        description="child",
        priority=2,
        context={"prev_task_id": "missing-ancestor-row"},
        project="agent_crew",
    )
    with caplog.at_level(logging.WARNING):
        prio_dangling = inherited_successor_priority(queue, dangling_parent)
    assert prio_dangling == 3
    assert any("missing-ancestor-row" in r.getMessage() for r in caplog.records)


def test_parent_task_id_alias_conflicting_parents_and_cross_project_boundaries(tmp_db, caplog):
    queue = TaskQueue(tmp_db)

    # 1. parent_task_id alias: stored priority-3 parent with only valid parent_task_id
    # to a same-project priority-1 root resolves to 1.
    root_p1 = _root_impl(queue, "alias-root-p1", priority=1, pr_number=901)
    queue.enqueue(
        TaskRequest(
            task_id="alias-parent-p3",
            task_type="review",
            description="Parent via parent_task_id alias",
            branch=BRANCH,
            priority=3,
            context={"parent_task_id": root_p1, "risk_tier": 1},
            project="agent_crew",
        ),
        ingress="http.tasks",
    )
    assert inherited_successor_priority(queue, queue.get_task("alias-parent-p3")) == 1
    alias_impl = enqueue_implement(
        queue,
        "Linked via parent_task_id",
        BRANCH,
        context={"parent_task_id": "alias-parent-p3", "risk_tier": 1},
        project="agent_crew",
    )
    assert queue.get_task(alias_impl).priority == 1

    # 2. Same-project multi-edge convergent retry chain resolves cleanly.
    rev_id = "conv-rev-p2"
    fix_id = "conv-fix-p2"
    retry_id = "conv-retry-p3"
    conv_tasks = {
        root_p1: queue.get_task(root_p1),
        rev_id: TaskRequest(
            task_id=rev_id, task_type="review", description="rev", priority=2,
            context={"prev_task_id": root_p1, "lineage_root_task_id": root_p1},
            project="agent_crew",
        ),
        fix_id: TaskRequest(
            task_id=fix_id, task_type="implement", description="fix", priority=2,
            context={"prev_task_id": rev_id, "lineage_root_task_id": root_p1},
            project="agent_crew",
        ),
        retry_id: TaskRequest(
            task_id=retry_id, task_type="implement", description="retry", priority=3,
            context={
                "prev_task_id": rev_id,
                "original_task_id": fix_id,
                "retry_of": fix_id,
                "lineage_root_task_id": root_p1,
            },
            project="agent_crew",
        ),
    }
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert inherited_successor_priority(queue, conv_tasks[retry_id], tasks_by_id=conv_tasks) == 1
    assert not caplog.records

    # 3. Contradictory prev_task_id vs retry_of across lineages cannot borrow urgency.
    root_p3 = _root_impl(queue, "other-root-p3", priority=3, pr_number=902)
    conflict_cross_lineage = TaskRequest(
        task_id="conflict-xlineage",
        task_type="review",
        description="conflict",
        priority=3,
        context={"prev_task_id": root_p1, "retry_of": root_p3},
        project="agent_crew",
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert inherited_successor_priority(queue, conflict_cross_lineage) == 3
    assert any("conflicting" in r.getMessage() for r in caplog.records)

    # 4. Contradictory incomparable sibling parents under the same root also fall back to 3.
    sib_root = TaskRequest(
        task_id="sib-root", task_type="implement", description="r", priority=3,
        context={"risk_tier": 1}, project="agent_crew",
    )
    sib_a = TaskRequest(
        task_id="sib-a", task_type="review", description="a", priority=3,
        context={"prev_task_id": "sib-root"}, project="agent_crew",
    )
    sib_b = TaskRequest(
        task_id="sib-b", task_type="review", description="b", priority=1,
        context={"prev_task_id": "sib-root"}, project="agent_crew",
    )
    conflict_siblings = TaskRequest(
        task_id="conflict-sib",
        task_type="implement",
        description="c",
        priority=2,
        context={"prev_task_id": "sib-a", "retry_of": "sib-b"},
        project="agent_crew",
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert inherited_successor_priority(
            queue, conflict_siblings,
            tasks_by_id={"sib-root": sib_root, "sib-a": sib_a, "sib-b": sib_b, "conflict-sib": conflict_siblings},
        ) == 3
    assert any("conflicting" in r.getMessage() for r in caplog.records)

    # 5. Cross-project parent or ancestor cannot borrow another project's priority.
    other_proj_root = _root_impl(
        queue, "other-proj-root-p1", priority=1, pr_number=903, project="other_project"
    )
    cross_proj_parent = TaskRequest(
        task_id="cross-proj-child",
        task_type="review",
        description="cross project",
        priority=3,
        context={"prev_task_id": other_proj_root},
        project="agent_crew",
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert inherited_successor_priority(queue, cross_proj_parent) == 3
    assert any("cross-project" in r.getMessage() for r in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        cross_loop_id = enqueue_implement(
            queue,
            "Cross project linked implement",
            "feat/cross",
            context={"prev_task_id": other_proj_root, "risk_tier": 1},
            project="agent_crew",
        )
    assert queue.get_task(cross_loop_id).priority == 3
    assert any("cross-project" in r.getMessage() for r in caplog.records)


def test_loop_priority_source_matches_persisted_lineage_on_context_override(tmp_db, caplog):
    queue = TaskQueue(tmp_db)
    p1_impl = _root_impl(queue, "loop-align-p1", priority=1, pr_number=910, branch="feat/align-1")
    p3_impl = _root_impl(queue, "loop-align-p3", priority=3, pr_number=911, branch="feat/align-3")

    # Counterexample from review: positional prev_task_id=p1, context.prev_task_id=p3.
    # Persisted lineage is p3, so computed priority MUST also come from p3 (3, not 1).
    rev_id = enqueue_review(
        queue,
        "Review with overridden prev_task_id",
        "feat/align-3",
        prev_task_id=p1_impl,
        context={"prev_task_id": p3_impl, "pr_number": 911, "risk_tier": 1, "reviewed_sha": HEAD_1},
        project="agent_crew",
    )
    rev_row = queue.get_task(rev_id)
    assert rev_row is not None
    assert rev_row.context["prev_task_id"] == p3_impl
    assert rev_row.priority == 3

    # Same alignment check for enqueue_test.
    p1_rev = enqueue_review(
        queue, "Review p1", "feat/align-1", prev_task_id=p1_impl,
        context={"pr_number": 910, "risk_tier": 1, "reviewed_sha": HEAD_1},
        project="agent_crew",
    )
    test_id = enqueue_test(
        queue,
        "Test with overridden prev_task_id",
        "feat/align-3",
        prev_task_id=p1_rev,
        context={"prev_task_id": rev_id, "pr_number": 911, "risk_tier": 1, "reviewed_sha": HEAD_1},
        project="agent_crew",
    )
    test_row = queue.get_task(test_id)
    assert test_row is not None
    assert test_row.context["prev_task_id"] == rev_id
    assert test_row.priority == 3

    # Contradictory parent keys in loop context (prev_task_id vs parent_task_id) fall back to 3.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        conflict_test_id = enqueue_test(
            queue,
            "Conflicting parent keys",
            "feat/conflict-test",
            prev_task_id=p1_rev,
            context={"parent_task_id": rev_id, "risk_tier": 1},
            project="agent_crew",
        )
    assert queue.get_task(conflict_test_id).priority == 3
    assert any("conflicting" in r.getMessage() for r in caplog.records)


def test_loop_legacy_helpers_bind_parent_and_inherit_priority(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DEFAULT_RISK_TIER", "1")
    queue = TaskQueue(tmp_db)
    root_id = _root_impl(queue, "legacy-root-p1", priority=1, pr_number=920, branch="feat/legacy")
    rev_id = enqueue_review(
        queue, "Review legacy", "feat/legacy", prev_task_id=root_id,
        context={"pr_number": 920, "risk_tier": 1, "reviewed_sha": HEAD_1},
        project="agent_crew",
    )
    assert queue.get_task(rev_id).priority == 1

    # 1. handle_review_result(approve) binds prev_task_id=result.task_id and inherits priority 1.
    outcome = handle_review_result(
        TaskResult(task_id=rev_id, status="completed", summary="LGTM", verdict="approve", findings=[]),
        iteration=1,
        max_iter=5,
        no_tester=False,
        queue=queue,
        task_desc="Test legacy",
        branch="feat/legacy",
        project="agent_crew",
    )
    assert outcome == "approved"
    tests = [t for t in queue.list_tasks() if t.task_type == "test"]
    assert len(tests) == 1
    assert tests[0].context.get("prev_task_id") == rev_id
    assert tests[0].priority == 1

    # 2. enqueue_implement_with_feedback binds prev_task_id=review_result.task_id and inherits priority 1.
    _complete_impl(queue, root_id, pr_number=920, branch="feat/legacy", commit=HEAD_1)
    fb_id = enqueue_implement_with_feedback(
        queue,
        "Fix review feedback",
        "feat/legacy",
        TaskResult(
            task_id=rev_id, status="completed", summary="Fix edge case",
            verdict="request_changes", findings=["code_quality: handle null"],
        ),
        project="agent_crew",
    )
    fb_row = queue.get_task(fb_id)
    assert fb_row is not None
    assert fb_row.context.get("prev_task_id") == rev_id
    assert fb_row.priority == 1

    # 3. Standalone enqueue_implement keeps default 3 and explicit manual priority.
    standalone_default = enqueue_implement(
        queue, "Standalone root", "feat/standalone-default",
        context={"risk_tier": 1}, project="agent_crew",
    )
    assert queue.get_task(standalone_default).priority == 3
    standalone_manual = enqueue_implement(
        queue, "Standalone pinned", "feat/standalone-p4",
        context={"risk_tier": 1}, project="agent_crew", priority=4,
    )
    assert queue.get_task(standalone_manual).priority == 4


@pytest.mark.parametrize("root_priority", [1, 3, 5])
def test_cli_run_test_failure_retry_inherits_lineage_priority_and_persists_row(
    tmp_path, monkeypatch, root_priority
):
    """End-to-end CLI `crew run` test-failure -> enqueue_implement -> persisted SQLite row."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DEFAULT_RISK_TIER", "1")
    monkeypatch.setattr("agent_crew.cli._require_run_admission", lambda *_a, **_kw: {})

    db_dir = tmp_path / f"proj_p{root_priority}"
    db_dir.mkdir()
    db_path = str(db_dir / "tasks.db")
    queue = TaskQueue(db_path)
    proj = queue.project_identity
    task_desc = f"CLI test-failure retry p{root_priority}"
    branch = f"feat/cli-retry-p{root_priority}"
    pr_num = 950 + root_priority

    # Pre-seed an in-flight root with the target priority so `crew run` adopts it.
    root_id = f"impl-cli-p{root_priority}"
    queue.enqueue(
        TaskRequest(
            task_id=root_id,
            task_type="implement",
            description=task_desc,
            branch=branch,
            priority=root_priority,
            context={
                "repo": "owner/repo",
                "base_branch": "main",
                "issue": 1243,
                "risk_tier": 1,
                "pr_number": pr_num,
            },
            project=proj,
        ),
        ingress="http.tasks",
    )
    # Complete root and seed the pipeline's review + test rows on the same lineage.
    rev_id = f"review-{root_id}-r0"
    test_id = f"test-{rev_id}"
    queue.enqueue(
        TaskRequest(
            task_id=rev_id,
            task_type="review",
            description="Review",
            branch=branch,
            priority=root_priority,
            context={
                "prev_task_id": root_id,
                "lineage_root_task_id": root_id,
                "pr_number": pr_num,
                "reviewed_sha": HEAD_1,
                "risk_tier": 1,
            },
            project=proj,
        ),
        ingress="http.tasks",
    )
    queue.enqueue(
        TaskRequest(
            task_id=test_id,
            task_type="test",
            description="Test",
            branch=branch,
            priority=root_priority,
            context={
                "prev_task_id": rev_id,
                "lineage_root_task_id": root_id,
                "pr_number": pr_num,
                "reviewed_sha": HEAD_1,
                "risk_tier": 1,
            },
            project=proj,
        ),
        ingress="http.tasks",
    )

    # Supply results progressively: impl1 completes -> review approves -> test fails ->
    # CLI enqueues retry impl2 -> impl2 completes -> review2 approves -> test2 passes.
    orig_get_result = TaskQueue.get_result
    completed_first = set()

    def scripted_get_result(self, tid):
        if tid == root_id:
            if tid not in completed_first:
                completed_first.add(tid)
                record_dispatch_provenance(self, root_id)
                self.submit_result(
                    root_id,
                    TaskResult(
                        task_id=root_id, status="completed", summary="done",
                        pr_number=pr_num, branch=branch, commit=HEAD_1,
                    ),
                )
            return orig_get_result(self, tid)
        if tid == rev_id:
            return TaskResult(
                task_id=rev_id, status="completed", summary="approved",
                verdict="approve", findings=[], pr_number=pr_num,
            )
        if tid == test_id:
            return TaskResult(
                task_id=test_id, status="failed", summary="unit test failed",
                error_info={"kind": "test_failure"}, pr_number=pr_num,
            )
        # Second iteration (the CLI-enqueued retry): stop cleanly by returning failed impl.
        return TaskResult(task_id=tid, status="failed", summary="stop after retry observed")

    monkeypatch.setattr(TaskQueue, "get_result", scripted_get_result)

    result = CliRunner().invoke(
        crew,
        [
            "run", task_desc,
            "--db", db_path,
            "--branch", branch,
            "--issue", "1243",
            "--risk-tier", "1",
            "--max-iter", "2",
            "--timeout", "5",
        ],
    )
    assert result.exit_code == 0, result.output

    retries = [
        t for t in queue.list_tasks()
        if t.task_type == "implement"
        and isinstance(t.context, dict)
        and t.context.get("prev_task_id") == test_id
    ]
    assert len(retries) == 1
    retry_row = retries[0]
    assert retry_row.priority == root_priority
    assert retry_row.context.get("lineage_root_task_id") == root_id
    assert retry_row.context.get("retry") is True


def test_cli_retry_missing_parent_fallback_and_existing_sibling_cap_preserved(tmp_db, caplog):
    queue = TaskQueue(tmp_db)
    # 1. Missing parent in linked enqueue_implement falls back to 3 and logs warning.
    with caplog.at_level(logging.WARNING):
        missing_retry_id = enqueue_implement(
            queue,
            "Retry with missing test parent",
            "feat/missing-parent",
            context={"retry": True, "prev_task_id": "test-does-not-exist", "risk_tier": 1},
            project="agent_crew",
        )
    assert queue.get_task(missing_retry_id).priority == 3
    assert any("test-does-not-exist" in r.getMessage() for r in caplog.records)

    # 2. Existing sibling-active guard is still enforced on linked enqueue_implement.
    root_id = _root_impl(queue, "cap-root-p1", priority=1, pr_number=960, branch="feat/cap")
    _complete_impl(queue, root_id, pr_number=960, branch="feat/cap", commit=HEAD_1)
    rev_id = enqueue_review(
        queue, "Review cap", "feat/cap", prev_task_id=root_id,
        context={"pr_number": 960, "risk_tier": 1, "reviewed_sha": HEAD_1},
        project="agent_crew",
    )
    test_id = enqueue_test(
        queue, "Test cap", "feat/cap", prev_task_id=rev_id,
        context={"pr_number": 960, "risk_tier": 1, "reviewed_sha": HEAD_1},
        project="agent_crew",
    )
    first_retry = enqueue_implement(
        queue,
        "First test-failure retry",
        "feat/cap",
        context={
            "retry": True,
            "prev_task_id": test_id,
            "lineage_root_task_id": root_id,
            "risk_tier": 1,
        },
        project="agent_crew",
    )
    assert queue.get_task(first_retry).priority == 1

    # A second concurrent retry for the same test finding is refused by the existing
    # LineageSiblingActiveError gate.
    with pytest.raises((LineageSiblingActiveError, LineageHumanGateError)):
        enqueue_implement(
            queue,
            "Duplicate test-failure retry",
            "feat/cap",
            context={
                "retry": True,
                "prev_task_id": test_id,
                "lineage_root_task_id": root_id,
                "risk_tier": 1,
            },
            project="agent_crew",
        )


def test_cli_discuss_then_run_follows_server_fix_without_creating_second_root(
    tmp_path, monkeypatch
):
    """`crew discuss --then-run` reuses the lineage fix instead of minting a second root."""
    import agent_crew.discussion as discussion

    monkeypatch.setenv("AGENT_CREW_DEFAULT_RISK_TIER", "1")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setattr(discussion, "enqueue_panel_tasks", lambda *a, **k: [])

    db_dir = tmp_path / "discuss_proj"
    db_dir.mkdir()
    db_path = str(db_dir / "tasks.db")
    queue = TaskQueue(db_path)
    proj = queue.project_identity

    created_impls: list[str] = []
    orig_enqueue_implement = enqueue_implement

    def tracking_enqueue_implement(q, desc, branch, context=None, port=0, project="", priority=None):
        tid = orig_enqueue_implement(
            q, desc, branch, context=context or {}, port=port, project=project, priority=priority
        )
        created_impls.append(tid)
        return tid

    monkeypatch.setattr("agent_crew.loop.enqueue_implement", tracking_enqueue_implement)

    def scripted_get_result(self, tid):
        if tid == created_impls[0]:
            # Seed server review successor on first impl completion.
            if self.get_task("review-discuss-r0") is None:
                self.enqueue(
                    TaskRequest(
                        task_id="review-discuss-r0",
                        task_type="review",
                        description="Review discuss impl",
                        branch="main",
                        priority=1,
                        context={
                            "prev_task_id": tid,
                            "lineage_root_task_id": tid,
                            "pr_number": 970,
                            "risk_tier": 1,
                        },
                        project=proj,
                    ),
                    ingress="http.tasks",
                )
            return TaskResult(
                task_id=tid, status="completed", summary="done",
                pr_number=970, branch="main", commit=HEAD_1,
            )
        if tid == "review-discuss-r0":
            # Complete review-discuss-r0 in SQLite and seed server fix successor
            # with inherited priority 1 on request_changes.
            if self.get_task("fix-review-discuss-r0-r1") is None:
                record_dispatch_provenance(self, "review-discuss-r0")
                self.submit_result(
                    "review-discuss-r0",
                    TaskResult(
                        task_id="review-discuss-r0", status="completed",
                        summary="changes requested", verdict="request_changes",
                        findings=["code_quality: fix bug"], pr_number=970,
                    ),
                )
                self.enqueue(
                    TaskRequest(
                        task_id="fix-review-discuss-r0-r1",
                        task_type="implement",
                        description="Fix discuss review",
                        branch="main",
                        priority=1,
                        context={
                            "prev_task_id": "review-discuss-r0",
                            "lineage_root_task_id": created_impls[0],
                            "fix_round": 1,
                            "pr_number": 970,
                            "risk_tier": 1,
                        },
                        project=proj,
                    ),
                    ingress="http.tasks",
                )
            return TaskResult(
                task_id=tid, status="completed", summary="changes requested",
                verdict="request_changes", findings=["code_quality: fix bug"], pr_number=970,
            )
        if tid == "fix-review-discuss-r0-r1":
            if self.get_task("review-discuss-r1") is None:
                self.enqueue(
                    TaskRequest(
                        task_id="review-discuss-r1",
                        task_type="review",
                        description="Re-review discuss fix",
                        branch="main",
                        priority=1,
                        context={
                            "prev_task_id": tid,
                            "lineage_root_task_id": created_impls[0],
                            "pr_number": 970,
                            "risk_tier": 1,
                        },
                        project=proj,
                    ),
                    ingress="http.tasks",
                )
            return TaskResult(
                task_id=tid, status="completed", summary="fixed",
                pr_number=970, branch="main", commit=HEAD_2,
            )
        if tid == "review-discuss-r1":
            return TaskResult(
                task_id=tid, status="completed", summary="LGTM",
                verdict="approve", findings=[], pr_number=970,
            )
        return None

    monkeypatch.setattr(TaskQueue, "get_result", scripted_get_result)

    res = CliRunner().invoke(
        crew,
        [
            "discuss", "Discuss topic",
            "--then-run",
            "--risk-tier", "1",
            "--db", db_path,
            "--branch", "main",
            "--agents", "claude",
            "--output", str(tmp_path / "synthesis.md"),
            "--timeout", "5",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Loop complete: approved." in res.output
    # Only the single initial root implement was enqueued; the feedback round reused
    # the server's linked fix rather than minting a second unlinked root.
    assert len(created_impls) == 1
    assert queue.get_task("fix-review-discuss-r0-r1").priority == 1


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


# ═══════════════════════════════════════════════════════════════════════════
# Round 2 P1 acceptance & class-sweep tests (ChatGPT c7781345288 / grant c7781461439)
# ═══════════════════════════════════════════════════════════════════════════


def _install_http_transport_to_app(monkeypatch, app):
    """Route loop._post_task_http's urllib calls straight to a real FastAPI TestClient."""
    import io
    import urllib.error

    client_cm = TestClient(app)
    client = client_cm.__enter__()

    class _FakeResp:
        def __init__(self, body: bytes):
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _urlopen(req, timeout=None):
        method = req.get_method()
        url = req.full_url
        path = "/" + url.split("://", 1)[1].split("/", 1)[1]
        headers = dict(req.header_items())
        data = req.data
        resp = client.request(method, path, content=data, headers=headers)
        if resp.status_code >= 400:
            raise urllib.error.HTTPError(
                url, resp.status_code, "Error", dict(resp.headers), io.BytesIO(resp.content)
            )
        return _FakeResp(resp.content)

    monkeypatch.setattr("agent_crew.loop.urllib.request.urlopen", _urlopen)
    return client_cm


def _row_receipt_id(queue: TaskQueue, task_id: str) -> str | None:
    conn = queue._connect()
    try:
        row = conn.execute("SELECT receipt_id FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        return row["receipt_id"] if row is not None else None
    finally:
        conn.close()


def _http_app_for_db(db_path: str, monkeypatch, project: str = "agent_crew"):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    return create_app(
        db_path,
        project=project,
        pane_map={},
        watchdog_disabled=True,
        anomaly_disabled=True,
        identity_required=False,
    )


@pytest.mark.parametrize("helper_name", ["implement", "review", "test"])
@pytest.mark.parametrize("transport", ["direct", "http"])
@pytest.mark.parametrize(
    "stripped_key",
    ["retry_of", "fallback_of", "fallback_from_task_id", "original_task_id"],
)
def test_p1_1_inferred_priority_ignores_stripped_missing_alias_direct_and_http(
    tmp_path, monkeypatch, helper_name, transport, stripped_key
):
    """Failure case (a): prev_task_id=X(p1) + untrusted missing alias yields priority 1,
    matching the persisted context after non-system admission strips the alias."""
    db_path = str(tmp_path / "tasks.db")
    queue = TaskQueue(db_path)
    parent_id = _root_impl(
        queue, f"parent-p1-{helper_name}-{transport}-{stripped_key}", priority=1, pr_number=1101
    )

    risk_ctx = {
        "risk_tier": 1,
        "risk_declaration": {
            "safety_or_live_change": False,
            "broad_architecture_change": False,
            "bounded_routine_fix": True,
            "human_gate_required": False,
            "declaration_source": "explicit",
            "confidence": "high",
        },
        "repo": "owner/repo",
        stripped_key: "missing-task-id",
    }

    port = 8105 if transport == "http" else 0
    cm = None
    if transport == "http":
        cm = _install_http_transport_to_app(monkeypatch, _http_app_for_db(db_path, monkeypatch))
    try:
        if helper_name == "implement":
            tid = enqueue_implement(
                queue, "Linked impl", "feat/p1-a",
                context={**risk_ctx, "prev_task_id": parent_id},
                port=port, project="agent_crew",
            )
        elif helper_name == "review":
            tid = enqueue_review(
                queue, "Linked review", "feat/p1-a",
                prev_task_id=parent_id,
                context={**risk_ctx, "pr_number": 1101, "reviewed_sha": HEAD_1},
                port=port, project="agent_crew",
            )
        else:
            tid = enqueue_test(
                queue, "Linked test", "feat/p1-a",
                prev_task_id=parent_id,
                context={**risk_ctx, "pr_number": 1101, "reviewed_sha": HEAD_1},
                port=port, project="agent_crew",
            )
    finally:
        if cm is not None:
            cm.__exit__(None, None, None)

    row = queue.get_task(tid)
    assert row is not None
    assert row.context.get("prev_task_id") == parent_id
    assert stripped_key not in row.context
    assert row.priority == 1


@pytest.mark.parametrize("helper_name", ["implement", "review", "test"])
@pytest.mark.parametrize("transport", ["direct", "http"])
def test_p1_1_inferred_priority_ignores_stripped_descendant_alias_direct_and_http(
    tmp_path, monkeypatch, helper_name, transport
):
    """Failure case (b): R=3, D=1 with D.prev_task_id=R; prev_task_id=R + retry_of=D
    persists only R and must yield priority 3 (not 1)."""
    db_path = str(tmp_path / "tasks.db")
    queue = TaskQueue(db_path)
    root_id = _root_impl(queue, f"root-p3-{helper_name}-{transport}", priority=3, pr_number=1102)
    desc_id = f"desc-p1-{helper_name}-{transport}"
    queue.enqueue(
        TaskRequest(
            task_id=desc_id,
            task_type="implement",
            description="Priority-1 descendant",
            branch="feat/p1-b",
            priority=1,
            context={"prev_task_id": root_id, "risk_tier": 1, "repo": "owner/repo"},
            project="agent_crew",
        )
    )

    risk_ctx = {
        "risk_tier": 1,
        "risk_declaration": {
            "safety_or_live_change": False,
            "broad_architecture_change": False,
            "bounded_routine_fix": True,
            "human_gate_required": False,
            "declaration_source": "explicit",
            "confidence": "high",
        },
        "repo": "owner/repo",
        "retry_of": desc_id,
    }

    port = 8105 if transport == "http" else 0
    cm = None
    if transport == "http":
        cm = _install_http_transport_to_app(monkeypatch, _http_app_for_db(db_path, monkeypatch))
    try:
        if helper_name == "implement":
            tid = enqueue_implement(
                queue, "Linked impl on R", "feat/p1-b",
                context={**risk_ctx, "prev_task_id": root_id},
                port=port, project="agent_crew",
            )
        elif helper_name == "review":
            tid = enqueue_review(
                queue, "Linked review on R", "feat/p1-b",
                prev_task_id=root_id,
                context={**risk_ctx, "pr_number": 1102, "reviewed_sha": HEAD_1},
                port=port, project="agent_crew",
            )
        else:
            tid = enqueue_test(
                queue, "Linked test on R", "feat/p1-b",
                prev_task_id=root_id,
                context={**risk_ctx, "pr_number": 1102, "reviewed_sha": HEAD_1},
                port=port, project="agent_crew",
            )
    finally:
        if cm is not None:
            cm.__exit__(None, None, None)

    row = queue.get_task(tid)
    assert row is not None
    assert row.context.get("prev_task_id") == root_id
    assert "retry_of" not in row.context
    assert row.priority == 3


def test_p1_1_controls_manual_pin_trusted_internal_and_missing_persisted_parent(
    tmp_db, caplog
):
    """Projection preserves manual pins, trusted internal successors, standalone stripped-only
    aliases (priority 3), and logged fallback for a genuinely missing persisted parent."""
    queue = TaskQueue(tmp_db)
    p1_id = _root_impl(queue, "ctrl-root-p1", priority=1, pr_number=1103)

    # 1. Explicit manual pin preserved despite prev_task_id=p1 + retry_of=missing.
    pinned_id = enqueue_implement(
        queue, "Manual pin", "feat/ctrl",
        context={"prev_task_id": p1_id, "retry_of": "missing", "risk_tier": 1},
        project="agent_crew", priority=4,
    )
    pinned = queue.get_task(pinned_id)
    assert pinned.priority == 4
    assert "retry_of" not in pinned.context

    # 2. Only untrusted retry_of (no surviving parent link) yields standalone default 3.
    unlinked_id = enqueue_implement(
        queue, "Unlinked stripped retry_of", "feat/ctrl",
        context={"retry_of": p1_id, "risk_tier": 1},
        project="agent_crew",
    )
    unlinked = queue.get_task(unlinked_id)
    assert unlinked.priority == 3
    assert "retry_of" not in unlinked.context

    # 3. Genuinely missing persisted parent still falls back to 3 and logs warning.
    with caplog.at_level(logging.WARNING):
        missing_id = enqueue_implement(
            queue, "Missing persisted parent", "feat/ctrl",
            context={"prev_task_id": "genuinely-missing-parent", "risk_tier": 1},
            project="agent_crew",
        )
    assert queue.get_task(missing_id).priority == 3
    assert any("genuinely-missing-parent" in rec.getMessage() for rec in caplog.records)

    # 4. Trusted internal retry successor retains retry_of and inherits priority 1.
    from agent_crew.queue import _CEA_SYSTEM_SUCCESSOR_PROVENANCE

    p1_parent = queue.get_task(p1_id)
    queue.submit_result(
        p1_id, TaskResult(task_id=p1_id, status="failed", summary="provider failed")
    )
    retry_id = "retry-ctrl-root-p1-1"
    queue.enqueue(
        TaskRequest(
            task_id=retry_id,
            task_type="implement",
            description="Trusted internal retry",
            branch="feat/ctrl",
            priority=inherited_successor_priority(queue, p1_parent),
            context={
                "retry_of": p1_id,
                "original_task_id": p1_id,
                "lineage_root_task_id": p1_id,
                "risk_tier": 1,
            },
            project="agent_crew",
        ),
        ingress="retry.failed_task",
        _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE,
    )
    retry_row = queue.get_task(retry_id)
    assert retry_row is not None
    assert retry_row.priority == 1
    assert retry_row.context.get("retry_of") == p1_id


def test_p1_2_early_adoption_refuses_conflicting_lineage_and_cross_project(tmp_db):
    """Repeating an existing review for R with conflicting parent_task_id=X,
    conflicting lineage_root_task_id=X, or mismatched project must NOT adopt or mutate R's review."""
    from agent_crew.queue import DuplicateReviewError

    queue = TaskQueue(tmp_db)
    r_id = _root_impl(queue, "adopt-r-p3", priority=3, pr_number=1201, branch="feat/adopt-early")
    _complete_impl(queue, r_id, pr_number=1201, branch="feat/adopt-early", commit=HEAD_1)
    x_id = _root_impl(queue, "adopt-x-p1", priority=1, pr_number=1291, branch="feat/adopt-x")

    rev_r = enqueue_review(
        queue, "Review R", "feat/adopt-early", prev_task_id=r_id,
        context={"pr_number": 1201, "reviewed_sha": HEAD_1, "risk_tier": 1},
        project="agent_crew",
    )
    before = queue.get_task(rev_r)
    assert before.priority == 3
    assert before.context.get("prev_task_id") == r_id
    before_receipt = _row_receipt_id(queue, rev_r)

    # 1. Conflicting parent_task_id=X on early adoption must not adopt or store parent_task_id.
    with pytest.raises(DuplicateReviewError):
        enqueue_review(
            queue, "Review R with conflicting parent_task_id", "feat/adopt-early",
            prev_task_id=r_id,
            context={
                "parent_task_id": x_id,
                "pr_number": 1201,
                "reviewed_sha": HEAD_1,
                "risk_tier": 1,
            },
            project="agent_crew",
        )
    after = queue.get_task(rev_r)
    assert "parent_task_id" not in after.context
    assert after.context.get("prev_task_id") == r_id
    assert after.priority == 3
    assert _row_receipt_id(queue, rev_r) == before_receipt
    assert len([t for t in queue.list_tasks() if t.task_type == "review"]) == 1

    # 2. Conflicting lineage_root_task_id=X on early adoption must not adopt or mutate.
    with pytest.raises(DuplicateReviewError):
        enqueue_review(
            queue, "Review R with conflicting root", "feat/adopt-early",
            prev_task_id=r_id,
            context={
                "lineage_root_task_id": x_id,
                "pr_number": 1201,
                "reviewed_sha": HEAD_1,
                "risk_tier": 1,
            },
            project="agent_crew",
        )
    after2 = queue.get_task(rev_r)
    assert "lineage_root_task_id" not in after2.context
    assert after2.context.get("prev_task_id") == r_id
    assert after2.priority == 3
    assert _row_receipt_id(queue, rev_r) == before_receipt
    assert len([t for t in queue.list_tasks() if t.task_type == "review"]) == 1

    # 3. Cross-project early lookup must not adopt another project's review.
    from agent_crew.loop import _existing_successor_id

    assert _existing_successor_id(
        queue, "review", r_id,
        {"pr_number": 1201, "reviewed_sha": HEAD_1},
        project="other_project",
    ) is None


@pytest.mark.parametrize("transport", ["direct", "http"])
@pytest.mark.parametrize("stage", ["review", "test"])
def test_p1_2_duplicate_adoption_refuses_different_parent_on_same_head_direct_and_http(
    tmp_path, monkeypatch, transport, stage
):
    """Failure case (c): On same PR/SHA with a different parent (R p3 vs X p1), neither
    DuplicateReviewError nor HTTP 409 may adopt on head match alone or patch prev_task_id."""
    import urllib.error
    from agent_crew.queue import DuplicateReviewError

    db_path = str(tmp_path / "tasks.db")
    queue = TaskQueue(db_path)
    r_id = _root_impl(queue, "dup-r-p3", priority=3, pr_number=1202, branch="feat/dup-head")
    _complete_impl(queue, r_id, pr_number=1202, branch="feat/dup-head", commit=HEAD_1)
    x_id = _root_impl(queue, "dup-x-p1", priority=1, pr_number=1292, branch="feat/dup-x")

    enqueue_fn = enqueue_review if stage == "review" else enqueue_test
    existing_id = enqueue_fn(
        queue, f"Existing {stage} for R", "feat/dup-head", prev_task_id=r_id,
        context={"pr_number": 1202, "reviewed_sha": HEAD_1, "risk_tier": 1, "repo": "owner/repo"},
        project="agent_crew",
    )
    before = queue.get_task(existing_id)
    assert before.priority == 3
    assert before.context.get("prev_task_id") == r_id
    before_receipt = _row_receipt_id(queue, existing_id)

    caller_ctx = {
        "prev_task_id": x_id,
        "lineage_root_task_id": x_id,
        "pr_number": 1202,
        "reviewed_sha": HEAD_1,
        "risk_tier": 1,
        "risk_declaration": {
            "safety_or_live_change": False,
            "broad_architecture_change": False,
            "bounded_routine_fix": True,
            "human_gate_required": False,
            "declaration_source": "explicit",
            "confidence": "high",
        },
        "repo": "owner/repo",
    }
    if transport == "direct":
        caller_ctx["parent_task_id"] = x_id

    port = 8105 if transport == "http" else 0
    cm = None
    if transport == "http":
        cm = _install_http_transport_to_app(monkeypatch, _http_app_for_db(db_path, monkeypatch))
    expected_exc = urllib.error.HTTPError if transport == "http" else DuplicateReviewError
    try:
        with pytest.raises(expected_exc) as raised:
            enqueue_fn(
                queue, f"Competing {stage} for X", "feat/dup-head", prev_task_id=x_id,
                context=caller_ctx, port=port, project="agent_crew",
            )
        if transport == "http":
            assert raised.value.code == 409
    finally:
        if cm is not None:
            cm.__exit__(None, None, None)

    after = queue.get_task(existing_id)
    assert after.context.get("prev_task_id") == r_id
    assert "parent_task_id" not in after.context
    assert "lineage_root_task_id" not in after.context
    assert after.priority == 3
    assert _row_receipt_id(queue, existing_id) == before_receipt
    assert len([t for t in queue.list_tasks() if t.task_type == stage]) == 1


@pytest.mark.parametrize("mode", ["early", "duplicate_error", "http_409"])
def test_p1_2_idempotent_same_parent_adoption_succeeds_with_safe_patch_only(
    tmp_path, monkeypatch, mode
):
    """Idempotent same-parent adoption succeeds across early, DuplicateReviewError, and HTTP 409,
    patching only safe non-lineage keys with unchanged receipt/priority and no extra row or round."""
    db_path = str(tmp_path / "tasks.db")
    queue = TaskQueue(db_path)
    x_id = _root_impl(queue, "idem-x-p1", priority=1, pr_number=1203, branch="feat/idem")

    rev_id = enqueue_review(
        queue, "Initial review for X", "feat/idem", prev_task_id=x_id,
        context={
            "pr_number": 1203,
            "reviewed_sha": HEAD_1,
            "risk_tier": 1,
            "fix_round": 0,
            "repo": "owner/repo",
        },
        project="agent_crew",
    )
    before = queue.get_task(rev_id)
    assert before.priority == 1
    before_receipt = _row_receipt_id(queue, rev_id)

    if mode in ("duplicate_error", "http_409"):
        # Simulate race where initial list_tasks missed the server-created review.
        real_list = queue.list_tasks
        stale_once = {"done": False}

        def _stale_list():
            if not stale_once["done"]:
                stale_once["done"] = True
                return []
            return real_list()

        monkeypatch.setattr(queue, "list_tasks", _stale_list)

    caller_ctx = {
        "pr_number": 1203,
        "reviewed_sha": HEAD_1,
        "no_tester": True,
        "agent_override": "claude",
        "risk_tier": 1,
        "risk_declaration": {
            "safety_or_live_change": False,
            "broad_architecture_change": False,
            "bounded_routine_fix": True,
            "human_gate_required": False,
            "declaration_source": "explicit",
            "confidence": "high",
        },
        "repo": "owner/repo",
        # Untrusted alias stripped by non-system admission; must never be patched onto row.
        "retry_of": "some-other-task",
    }

    port = 8105 if mode == "http_409" else 0
    cm = None
    if mode == "http_409":
        cm = _install_http_transport_to_app(monkeypatch, _http_app_for_db(db_path, monkeypatch))
    try:
        adopted_id = enqueue_review(
            queue, "Repeated review for X", "feat/idem", prev_task_id=x_id,
            context=caller_ctx, port=port, project="agent_crew",
        )
    finally:
        if cm is not None:
            cm.__exit__(None, None, None)

    assert adopted_id == rev_id
    after = queue.get_task(rev_id)
    assert after.priority == 1
    assert _row_receipt_id(queue, rev_id) == before_receipt
    assert after.context.get("prev_task_id") == x_id
    assert after.context.get("fix_round") == 0
    assert after.context.get("no_tester") is True
    assert after.context.get("agent_override") == "claude"
    assert "retry_of" not in after.context
    assert len([t for t in queue.list_tasks() if t.task_type == "review"]) == 1


def test_p1_2_sweep_queue_blocked_review_adoption_guards_conflicting_lineage(tmp_db):
    """Class sweep: queue._adopt_blocked_review_lineage_in_txn refuses to mutate survivor when
    the blocked duplicate review carries conflicting lineage_root_task_id or parent_task_id."""
    from agent_crew.queue import DuplicateReviewError

    queue = TaskQueue(tmp_db)
    r_id = _root_impl(queue, "qadopt-r", priority=3, pr_number=1204, branch="feat/qadopt")
    _complete_impl(queue, r_id, pr_number=1204, branch="feat/qadopt", commit=HEAD_1)
    x_id = _root_impl(queue, "qadopt-x", priority=1, pr_number=1294, branch="feat/qadopt-x")

    queue.enqueue(
        TaskRequest(
            task_id="rev-survivor-qadopt",
            task_type="review",
            description="Survivor review",
            branch="feat/qadopt",
            priority=3,
            context={
                "prev_task_id": r_id,
                "lineage_root_task_id": r_id,
                "pr_number": 1204,
                "reviewed_sha": HEAD_1,
                "risk_tier": 1,
            },
            project="agent_crew",
        )
    )

    with pytest.raises(DuplicateReviewError):
        queue.enqueue(
            TaskRequest(
                task_id="rev-blocked-conflict",
                task_type="review",
                description="Blocked conflicting review",
                branch="feat/qadopt",
                priority=1,
                context={
                    "prev_task_id": r_id,
                    "lineage_root_task_id": x_id,
                    "pr_number": 1204,
                    "reviewed_sha": HEAD_1,
                    "risk_tier": 2,
                    "fix_round": 2,
                },
                project="agent_crew",
            )
        )

    survivor = queue.get_task("rev-survivor-qadopt")
    assert survivor.context.get("lineage_root_task_id") == r_id
    assert survivor.context.get("duplicate_review_lineage_from") is None
    assert survivor.context.get("fix_round") is None
    assert survivor.context.get("risk_tier") == 1


def test_p1_3_capped_cloud_reroute_preserves_root_and_priority_through_next_review(
    tmp_path, monkeypatch
):
    """Failure case (d): Capped-cloud local reroute must keep same-row reroute attribution in
    non-ancestry metadata, preserve real parent links, keep lineage_human_gate._parsed_root
    and inherited_successor_priority working through completion and next review."""
    from agent_crew import claude_cloud as cloud
    from agent_crew.lineage_human_gate import _parsed_root, refresh_project_rows

    db_path = str(tmp_path / "tasks.db")
    queue = TaskQueue(db_path)

    state_file = tmp_path / "state.json"
    state_file.write_text(
        json.dumps(
            {
                "project": "agent_crew",
                "role_agents": {
                    "implementer": "claude_cloud",
                    "reviewer": "claude",
                    "tester": "script",
                },
                "roles": [
                    {"role": "implementer", "agent": "codex", "worktree": str(tmp_path / "codex")},
                    {"role": "reviewer", "agent": "claude", "worktree": str(tmp_path / "claude")},
                ],
                "worktrees": {
                    "codex": str(tmp_path / "codex"),
                    "claude": str(tmp_path / "claude"),
                },
            }
        )
    )

    # 1. Root priority-1 task C rerouted from capped cloud to local codex.
    c_id = _root_impl(queue, "cloud-cap-c-p1", priority=1, pr_number=1301, branch="feat/cloud-c")
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CLOUD_MAX_PER_DAY", "1")
    monkeypatch.setattr(queue, "count_cloud_implements_started_since", lambda _: 1)

    res = cloud.dispatch_cloud_for_role(
        queue, role="implementer", task_type="implement", state_path=str(state_file),
    )
    assert res.skipped_reason == "daily_cap"

    rerouted = queue.get_task(c_id)
    assert rerouted.status == "pending"
    assert rerouted.context.get("agent_override") == "codex"
    assert "fallback_from_task_id" not in rerouted.context
    assert rerouted.context.get("cloud_cap_rerouted_from_task_id") == c_id

    # Both priority resolver and lineage_human_gate._parsed_root resolve C cleanly.
    assert inherited_successor_priority(queue, rerouted) == 1
    conn = queue._connect()
    try:
        parsed = refresh_project_rows(conn, "agent_crew", None)
        by_id = {row["task_id"]: (row, ctx, links, err) for row, ctx, links, err in parsed}
        assert _parsed_root(by_id, c_id) == c_id
    finally:
        conn.close()

    # Complete rerouted C locally and cascade to next review -> priority 1 inherited.
    claimed = queue.dequeue(agent="codex", role="implementer")
    assert claimed is not None and claimed.task_id == c_id
    _complete_impl(queue, c_id, pr_number=1301, branch="feat/cloud-c", commit=HEAD_1)
    rev_id = auto_enqueue_review(
        queue, c_id, pr_number=1301, pr_state_fn=lambda _: "open",
        result=queue.get_result(c_id),
    )
    assert rev_id is not None
    assert queue.get_task(rev_id).priority == 1

    # 2. Child task with an existing real parent/fallback link keeps its real parent link intact.
    from agent_crew.queue import _CEA_SYSTEM_SUCCESSOR_PROVENANCE

    parent_root = _root_impl(
        queue, "cloud-real-root-p1", priority=1, pr_number=1302, branch="feat/cloud-child"
    )
    parent_row = queue.get_task(parent_root)
    queue.submit_result(
        parent_root, TaskResult(task_id=parent_root, status="failed", summary="failed once")
    )
    child_id = "fallback-cloud-child-p1"
    queue.enqueue(
        TaskRequest(
            task_id=child_id,
            task_type="implement",
            description="Fallback child routed to cloud",
            branch="feat/cloud-child",
            priority=inherited_successor_priority(queue, parent_row),
            context={
                "retry_of": parent_root,
                "fallback_from_task_id": parent_root,
                "prev_task_id": parent_root,
                "lineage_root_task_id": parent_root,
                "pr_number": 1302,
                "risk_tier": 1,
            },
            project="agent_crew",
        ),
        ingress="retry.failed_task",
        _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE,
    )
    assert queue.get_task(child_id).context.get("fallback_from_task_id") == parent_root

    cloud.dispatch_cloud_for_role(
        queue, role="implementer", task_type="implement", state_path=str(state_file),
    )
    rerouted_child = queue.get_task(child_id)
    assert rerouted_child.context.get("fallback_from_task_id") == parent_root
    assert rerouted_child.context.get("cloud_cap_rerouted_from_task_id") == child_id
    assert inherited_successor_priority(queue, rerouted_child) == 1
    conn = queue._connect()
    try:
        parsed = refresh_project_rows(conn, "agent_crew", None)
        by_id = {row["task_id"]: (row, ctx, links, err) for row, ctx, links, err in parsed}
        assert _parsed_root(by_id, child_id) == parent_root
    finally:
        conn.close()


@pytest.mark.parametrize("self_key", ["fallback_from_task_id", "prev_task_id"])
def test_p1_3_corrupt_self_cycle_still_refused_without_relaxing_cycle_checks(
    tmp_db, caplog, self_key
):
    """Corrupt self-referencing ancestry links are still refused by both
    inherited_successor_priority (fallback 3 + warning) and lineage_human_gate._parsed_root (None)."""
    from agent_crew.lineage_human_gate import _parsed_root, refresh_project_rows

    queue = TaskQueue(tmp_db)
    cid = _root_impl(queue, f"corrupt-self-{self_key}", priority=1, pr_number=1303)
    queue.patch_context(cid, {self_key: cid})

    with caplog.at_level(logging.WARNING):
        assert inherited_successor_priority(queue, queue.get_task(cid)) == 3
    assert any("self-referencing" in rec.getMessage() for rec in caplog.records)

    conn = queue._connect()
    try:
        parsed = refresh_project_rows(conn, "agent_crew", None)
        by_id = {row["task_id"]: (row, ctx, links, err) for row, ctx, links, err in parsed}
        assert _parsed_root(by_id, cid) is None
    finally:
        conn.close()


@pytest.mark.parametrize("outbox_mode", ["missing", "expired"])
@pytest.mark.parametrize("repo_source", ["review_and_checkout", "checkout_only"])
def test_p1_4_discuss_then_run_fallback_uses_bound_review_and_checkout_not_post_to(
    tmp_path, monkeypatch, outbox_mode, repo_source
):
    """Failure case (e): For a/project#7 and --post-to b/reports#99 with missing or expired
    outbox and no pre-existing fix, both pr_state and pr_head_sha must target a/project#7
    (never b/reports#7) so the current review creates its priority-1 fix."""
    import agent_crew.discussion as discussion
    import agent_crew.github as gh

    monkeypatch.setenv("AGENT_CREW_DEFAULT_RISK_TIER", "1")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setattr(discussion, "enqueue_panel_tasks", lambda *a, **k: [])
    monkeypatch.setattr("agent_crew.cli._sync_worktrees_to_main", lambda *a, **k: {})

    base_dir = tmp_path / "crew_base"
    proj_dir = base_dir / "proj_a"
    proj_dir.mkdir(parents=True)
    wt_dir = tmp_path / "wt_proj_a"
    wt_dir.mkdir()
    db_path = str(proj_dir / "tasks.db")
    (proj_dir / "state.json").write_text(
        json.dumps(
            {
                "project": "proj_a",
                "db": db_path,
                "agents": ["claude"],
                "pane_map": {"claude": "%1", "implementer": "%1"},
                "worktrees": {"claude": str(wt_dir)},
                "role_agents": {"implementer": "claude", "reviewer": "codex", "tester": "script"},
            }
        )
    )

    queue = TaskQueue(db_path)

    # Mock GitHub calls: record targets and return open/HEAD_1 ONLY for a/project#7.
    post_calls: list[tuple[int, str | None]] = []
    state_calls: list[tuple[int, str | None]] = []
    head_calls: list[tuple[int, str | None]] = []

    monkeypatch.setattr(
        gh, "get_repo",
        lambda cwd=None: "a/project" if cwd == str(wt_dir) else "wrong/cwd",
    )
    monkeypatch.setattr(
        gh, "post_discussion_comment",
        lambda issue, topic, body, repo=None: post_calls.append((issue, repo)) or True,
    )

    def _fake_pr_state(pr, repo=None, cwd=None):
        state_calls.append((pr, repo))
        return "open" if repo == "a/project" and pr == 7 else "open"

    def _fake_pr_head_sha(pr, repo=None, cwd=None):
        head_calls.append((pr, repo))
        # b/reports#7 has a different HEAD so targeting it makes the review look stale!
        return HEAD_1 if repo == "a/project" and pr == 7 else "9" * 40

    monkeypatch.setattr(gh, "pr_state", _fake_pr_state)
    monkeypatch.setattr(gh, "pr_head_sha", _fake_pr_head_sha)

    created_impls: list[str] = []
    orig_enqueue_implement = enqueue_implement

    def tracking_enqueue_implement(q, desc, branch, context=None, port=0, project="", priority=None):
        tid = orig_enqueue_implement(
            q, desc, branch, context=context or {}, port=port, project=project,
            priority=1 if priority is None else priority,
        )
        created_impls.append(tid)
        return tid

    monkeypatch.setattr("agent_crew.loop.enqueue_implement", tracking_enqueue_implement)
    monkeypatch.setattr("agent_crew.cli.time.sleep", lambda *_a, **_k: None)

    orig_get_result = TaskQueue.get_result

    def scripted_get_result(self, tid):
        if created_impls and tid == created_impls[0]:
            if self.get_task("review-p1-4-r0") is None:
                rev_ctx = {
                    "prev_task_id": tid,
                    "lineage_root_task_id": tid,
                    "pr_number": 7,
                    "reviewed_sha": HEAD_1,
                    "risk_tier": 1,
                }
                if repo_source == "review_and_checkout":
                    rev_ctx["repo"] = "a/project"
                self.enqueue(
                    TaskRequest(
                        task_id="review-p1-4-r0",
                        task_type="review",
                        description="Review a/project#7",
                        branch="feat/fix-7",
                        priority=1,
                        context=rev_ctx,
                        project="proj_a",
                    ),
                    ingress="http.tasks",
                )
            return TaskResult(
                task_id=tid, status="completed", summary="done",
                pr_number=7, branch="feat/fix-7", commit=HEAD_1,
            )
        if tid == "review-p1-4-r0":
            if orig_get_result(self, tid) is None:
                record_dispatch_provenance(self, tid)
                self.submit_result(
                    tid,
                    TaskResult(
                        task_id=tid, status="completed",
                        summary="changes requested", verdict="request_changes",
                        findings=["code_quality: fix bug"], pr_number=7,
                    ),
                )
                if outbox_mode == "expired":
                    conn = self._connect()
                    try:
                        conn.execute(
                            "INSERT OR REPLACE INTO cascade_outbox "
                            "(parent_task_id, task_type, result_json, stop_epoch, state, created_at, updated_at) "
                            "VALUES (?, 'review', '{}', 0, 'expired', 0, 0)",
                            (tid,),
                        )
                        conn.commit()
                    finally:
                        conn.close()
            return orig_get_result(self, tid)
        if tid.startswith("fix-review-p1-4-r0"):
            if self.get_task("review-p1-4-r1") is None:
                self.enqueue(
                    TaskRequest(
                        task_id="review-p1-4-r1",
                        task_type="review",
                        description="Re-review fix",
                        branch="feat/fix-7",
                        priority=1,
                        context={
                            "prev_task_id": tid,
                            "lineage_root_task_id": created_impls[0],
                            "pr_number": 7,
                            "reviewed_sha": HEAD_2,
                            "repo": "a/project",
                            "risk_tier": 1,
                        },
                        project="proj_a",
                    ),
                    ingress="http.tasks",
                )
            return TaskResult(
                task_id=tid, status="completed", summary="fixed",
                pr_number=7, branch="feat/fix-7", commit=HEAD_2,
            )
        if tid == "review-p1-4-r1":
            return TaskResult(
                task_id=tid, status="completed", summary="LGTM",
                verdict="approve", findings=[], pr_number=7,
            )
        return None

    monkeypatch.setattr(TaskQueue, "get_result", scripted_get_result)
    # Speed up missing-outbox poll deadline in _await_review_fix while still running real fallback.
    import agent_crew.cli as cli_mod
    real_await = cli_mod._await_review_fix

    def fast_await(q, rid, *, repo="", repo_cwd="", timeout=300.0, poll_interval=1.0):
        return real_await(
            q, rid, repo=repo, repo_cwd=repo_cwd,
            timeout=0.0 if outbox_mode == "missing" else timeout,
            poll_interval=0.0,
        )

    monkeypatch.setattr(cli_mod, "_await_review_fix", fast_await)

    res = CliRunner().invoke(
        crew,
        [
            "discuss", "Discuss PR #7",
            "--then-run",
            "--risk-tier", "1",
            "--project", "proj_a",
            "--base", str(base_dir),
            "--branch", "feat/fix-7",
            "--agents", "claude",
            "--post-to", "b/reports#99",
            "--output", str(tmp_path / "synthesis.md"),
            "--timeout", "5",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Loop complete: approved." in res.output
    # Synthesis still posted to --post-to b/reports#99 (when synthesis text existed),
    # while BOTH fix PR state and HEAD lookups targeted a/project#7 — NEVER b/reports!
    assert state_calls == [(7, "a/project")]
    assert head_calls == [(7, "a/project")]
    fixes = [
        t for t in queue.list_tasks()
        if t.task_type == "implement"
        and isinstance(t.context, dict)
        and t.context.get("prev_task_id") == "review-p1-4-r0"
    ]
    assert len(fixes) == 1
    assert fixes[0].priority == 1


def test_p1_4_discuss_then_run_stops_on_conflicting_repo_identity(tmp_path, monkeypatch):
    """Conflicting identity between bound review repo (a/project) and verified project checkout
    (c/other) stops discuss --then-run without touching GitHub or creating a fix."""
    import agent_crew.discussion as discussion
    import agent_crew.github as gh

    monkeypatch.setenv("AGENT_CREW_DEFAULT_RISK_TIER", "1")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setattr(discussion, "enqueue_panel_tasks", lambda *a, **k: [])
    monkeypatch.setattr("agent_crew.cli._sync_worktrees_to_main", lambda *a, **k: {})

    base_dir = tmp_path / "crew_base"
    proj_dir = base_dir / "proj_conflict"
    proj_dir.mkdir(parents=True)
    wt_dir = tmp_path / "wt_conflict"
    wt_dir.mkdir()
    db_path = str(proj_dir / "tasks.db")
    (proj_dir / "state.json").write_text(
        json.dumps(
            {
                "project": "proj_conflict",
                "db": db_path,
                "agents": ["claude"],
                "pane_map": {"claude": "%1", "implementer": "%1"},
                "worktrees": {"claude": str(wt_dir)},
                "role_agents": {"implementer": "claude", "reviewer": "codex", "tester": "script"},
            }
        )
    )
    queue = TaskQueue(db_path)

    monkeypatch.setattr(gh, "get_repo", lambda cwd=None: "c/other" if cwd == str(wt_dir) else None)
    monkeypatch.setattr(gh, "post_discussion_comment", lambda *a, **k: True)
    monkeypatch.setattr(
        gh, "pr_state", lambda *a, **k: pytest.fail("pr_state must not be called on repo conflict")
    )
    monkeypatch.setattr(
        gh, "pr_head_sha", lambda *a, **k: pytest.fail("pr_head_sha must not be called on repo conflict")
    )

    created_impls: list[str] = []
    orig_enqueue_implement = enqueue_implement

    def tracking_enqueue_implement(q, desc, branch, context=None, port=0, project="", priority=None):
        tid = orig_enqueue_implement(
            q, desc, branch, context=context or {}, port=port, project=project, priority=priority
        )
        created_impls.append(tid)
        return tid

    monkeypatch.setattr("agent_crew.loop.enqueue_implement", tracking_enqueue_implement)

    def scripted_get_result(self, tid):
        if created_impls and tid == created_impls[0]:
            if self.get_task("review-conflict-r0") is None:
                self.enqueue(
                    TaskRequest(
                        task_id="review-conflict-r0",
                        task_type="review",
                        description="Review a/project#7",
                        branch="feat/fix-7",
                        priority=1,
                        context={
                            "prev_task_id": tid,
                            "lineage_root_task_id": tid,
                            "pr_number": 7,
                            "reviewed_sha": HEAD_1,
                            "repo": "a/project",
                            "risk_tier": 1,
                        },
                        project="proj_conflict",
                    ),
                    ingress="http.tasks",
                )
            return TaskResult(
                task_id=tid, status="completed", summary="done",
                pr_number=7, branch="feat/fix-7", commit=HEAD_1,
            )
        if tid == "review-conflict-r0":
            return TaskResult(
                task_id=tid, status="completed",
                summary="changes requested", verdict="request_changes",
                findings=["code_quality: fix bug"], pr_number=7,
            )
        return None

    monkeypatch.setattr(TaskQueue, "get_result", scripted_get_result)

    res = CliRunner().invoke(
        crew,
        [
            "discuss", "Discuss conflict",
            "--then-run",
            "--risk-tier", "1",
            "--project", "proj_conflict",
            "--base", str(base_dir),
            "--branch", "feat/fix-7",
            "--agents", "claude",
            "--post-to", "b/reports#99",
            "--output", str(tmp_path / "synthesis.md"),
            "--timeout", "5",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "conflict" in res.output.lower()
    fixes = [
        t for t in queue.list_tasks()
        if t.task_type == "implement"
        and isinstance(t.context, dict)
        and t.context.get("prev_task_id") == "review-conflict-r0"
    ]
    assert fixes == []


def test_p1_4_discuss_then_run_preexisting_fix_with_distinct_post_to(tmp_path, monkeypatch):
    """When the server already created the fix, discuss --then-run with --post-to b/reports#99
    adopts the pre-existing fix for a/project#7 without invoking fallback GitHub lookups."""
    import agent_crew.discussion as discussion
    import agent_crew.github as gh

    monkeypatch.setenv("AGENT_CREW_DEFAULT_RISK_TIER", "1")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setattr(discussion, "enqueue_panel_tasks", lambda *a, **k: [])
    monkeypatch.setattr("agent_crew.cli._sync_worktrees_to_main", lambda *a, **k: {})

    base_dir = tmp_path / "crew_base"
    proj_dir = base_dir / "proj_pre"
    proj_dir.mkdir(parents=True)
    wt_dir = tmp_path / "wt_pre"
    wt_dir.mkdir()
    db_path = str(proj_dir / "tasks.db")
    (proj_dir / "state.json").write_text(
        json.dumps(
            {
                "project": "proj_pre",
                "db": db_path,
                "agents": ["claude"],
                "pane_map": {"claude": "%1", "implementer": "%1"},
                "worktrees": {"claude": str(wt_dir)},
                "role_agents": {"implementer": "claude", "reviewer": "codex", "tester": "script"},
            }
        )
    )
    queue = TaskQueue(db_path)

    monkeypatch.setattr(gh, "get_repo", lambda cwd=None: "a/project" if cwd == str(wt_dir) else None)
    monkeypatch.setattr(gh, "post_discussion_comment", lambda *a, **k: True)
    monkeypatch.setattr(
        gh, "pr_state", lambda *a, **k: pytest.fail("pr_state not needed when fix already exists")
    )
    monkeypatch.setattr(
        gh, "pr_head_sha", lambda *a, **k: pytest.fail("pr_head_sha not needed when fix already exists")
    )

    created_impls: list[str] = []
    orig_enqueue_implement = enqueue_implement

    def tracking_enqueue_implement(q, desc, branch, context=None, port=0, project="", priority=None):
        tid = orig_enqueue_implement(
            q, desc, branch, context=context or {}, port=port, project=project, priority=1
        )
        created_impls.append(tid)
        return tid

    monkeypatch.setattr("agent_crew.loop.enqueue_implement", tracking_enqueue_implement)

    def scripted_get_result(self, tid):
        if created_impls and tid == created_impls[0]:
            if self.get_task("review-pre-r0") is None:
                self.enqueue(
                    TaskRequest(
                        task_id="review-pre-r0",
                        task_type="review",
                        description="Review a/project#7",
                        branch="feat/fix-7",
                        priority=1,
                        context={
                            "prev_task_id": tid,
                            "lineage_root_task_id": tid,
                            "pr_number": 7,
                            "reviewed_sha": HEAD_1,
                            "repo": "a/project",
                            "risk_tier": 1,
                        },
                        project="proj_pre",
                    ),
                    ingress="http.tasks",
                )
            return TaskResult(
                task_id=tid, status="completed", summary="done",
                pr_number=7, branch="feat/fix-7", commit=HEAD_1,
            )
        if tid == "review-pre-r0":
            if self.get_task("fix-pre-r1") is None:
                self.enqueue(
                    TaskRequest(
                        task_id="fix-pre-r1",
                        task_type="implement",
                        description="Pre-existing server fix",
                        branch="feat/fix-7",
                        priority=1,
                        context={
                            "prev_task_id": tid,
                            "lineage_root_task_id": created_impls[0],
                            "fix_round": 1,
                            "pr_number": 7,
                            "repo": "a/project",
                            "risk_tier": 1,
                        },
                        project="proj_pre",
                    ),
                    ingress="http.tasks",
                )
            return TaskResult(
                task_id=tid, status="completed",
                summary="changes requested", verdict="request_changes",
                findings=["code_quality: fix bug"], pr_number=7,
            )
        if tid == "fix-pre-r1":
            if self.get_task("review-pre-r1") is None:
                self.enqueue(
                    TaskRequest(
                        task_id="review-pre-r1",
                        task_type="review",
                        description="Re-review fix",
                        branch="feat/fix-7",
                        priority=1,
                        context={
                            "prev_task_id": tid,
                            "lineage_root_task_id": created_impls[0],
                            "pr_number": 7,
                            "reviewed_sha": HEAD_2,
                            "repo": "a/project",
                            "risk_tier": 1,
                        },
                        project="proj_pre",
                    ),
                    ingress="http.tasks",
                )
            return TaskResult(
                task_id=tid, status="completed", summary="fixed",
                pr_number=7, branch="feat/fix-7", commit=HEAD_2,
            )
        if tid == "review-pre-r1":
            return TaskResult(
                task_id=tid, status="completed", summary="LGTM",
                verdict="approve", findings=[], pr_number=7,
            )
        return None

    monkeypatch.setattr(TaskQueue, "get_result", scripted_get_result)

    res = CliRunner().invoke(
        crew,
        [
            "discuss", "Discuss pre-existing fix",
            "--then-run",
            "--risk-tier", "1",
            "--project", "proj_pre",
            "--base", str(base_dir),
            "--branch", "feat/fix-7",
            "--agents", "claude",
            "--post-to", "b/reports#99",
            "--output", str(tmp_path / "synthesis.md"),
            "--timeout", "5",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Loop complete: approved." in res.output
    assert len(created_impls) == 1
    assert queue.get_task("fix-pre-r1").priority == 1



# --- xr2 (c7789138999): one duplicate-review adoption predicate -------------------------

XR2_PR = 1305
XR2_BRANCH = "feat/xr2"


def _xr2_review(queue: TaskQueue, task_id: str, *, priority: int, context: dict,
                branch: str = "main") -> str:
    queue.enqueue(TaskRequest(
        task_id=task_id, task_type="review", description="review PR", branch=branch,
        priority=priority, project="agent_crew",
        context={"pr_number": XR2_PR, "reviewed_sha": HEAD_1, "risk_tier": 1,
                 "repo": "owner/repo", **context},
    ))
    return task_id


def _xr2_snapshot(queue: TaskQueue, task_id: str) -> tuple:
    task = queue.get_task(task_id)
    return task.priority, dict(task.context), _row_receipt_id(queue, task_id), task.status


def _xr2_block(queue: TaskQueue, path: str, blocked_id: str, *, survivor_id: str,
               priority: int, context: dict) -> None:
    """Drive the *real* duplicate caller: enqueue refusal or record_prepared_review_base."""
    from agent_crew.queue import DuplicateReviewError

    blocked_ctx = {"pr_number": XR2_PR, "reviewed_sha": HEAD_1, "risk_tier": 1,
                   "repo": "owner/repo", **context}
    if path == "enqueue":
        with pytest.raises(DuplicateReviewError) as raised:
            queue.enqueue(TaskRequest(
                task_id=blocked_id, task_type="review", description="pipeline review",
                branch=XR2_BRANCH, priority=priority, project="agent_crew",
                context=blocked_ctx,
            ))
        assert raised.value.existing_task_id == survivor_id
        assert queue.get_task(blocked_id) is None
        return
    # Prepared path: the survivor is claimed and pinned first, then the blocked review
    # (admitted before the head was known) is refused at dispatch.
    blocked_ctx.pop("reviewed_sha")
    queue.enqueue(TaskRequest(
        task_id=blocked_id, task_type="review", description="pipeline review",
        branch=XR2_BRANCH, priority=priority, project="agent_crew", context=blocked_ctx,
    ))
    claimed = []
    while True:
        task = queue.dequeue(role="reviewer")
        if task is None:
            break
        claimed.append(task.task_id)
        if task.task_id == survivor_id:
            assert queue.record_prepared_review_base(survivor_id, {"reviewed_sha": HEAD_1})
    assert blocked_id in claimed
    assert not queue.record_prepared_review_base(blocked_id, {"reviewed_sha": HEAD_1})
    assert queue.get_task_status(blocked_id) == "blocked"


def _xr2_refusal_fields(queue: TaskQueue, blocked_id: str) -> dict:
    conn = queue._connect()
    try:
        rows = conn.execute(
            "SELECT fields FROM task_exec_events WHERE task_id=? "
            "AND event='duplicate_review_refused' ORDER BY event_id",
            (blocked_id,),
        ).fetchall()
    finally:
        conn.close()
    assert rows
    merged: dict = {}
    for row in rows:  # the refusal audit plus the prepared path's end record
        merged.update(json.loads(row["fields"]))
    return merged


def _xr2_reviews(queue: TaskQueue) -> list[str]:
    return sorted(t.task_id for t in queue.list_tasks() if t.task_type == "review")


@pytest.fixture
def xr2_queue(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    return TaskQueue(tmp_db)


@pytest.mark.parametrize("path", ["enqueue", "prepared"])
def test_xr2_a_parentless_survivor_adopts_route_with_inherited_priority(xr2_queue, path):
    """(a) V(p3, no parent) adopting prev_task_id=P(p1) must carry P's lineage priority
    atomically with the route; receipt is kept and no extra review slot is created."""
    queue = xr2_queue
    p_id = _root_impl(queue, "xr2a-p1", priority=1, pr_number=XR2_PR, branch=XR2_BRANCH)
    _complete_impl(queue, p_id, pr_number=XR2_PR, branch=XR2_BRANCH, commit=HEAD_1)
    v_id = _xr2_review(queue, "xr2a-survivor", priority=3,
                       context={"coordinator_managed": True})
    _, _, receipt, _ = _xr2_snapshot(queue, v_id)

    _xr2_block(queue, path, "xr2a-blocked", survivor_id=v_id, priority=1,
               context={"prev_task_id": p_id, "fix_round": 0})

    v = queue.get_task(v_id)
    assert v.context.get("prev_task_id") == p_id
    assert v.context.get("duplicate_review_lineage_from") == "xr2a-blocked"
    assert v.priority == 1
    assert v.context.get("fix_round") == 0
    assert _row_receipt_id(queue, v_id) == receipt
    expected = [v_id] if path == "enqueue" else sorted([v_id, "xr2a-blocked"])
    assert _xr2_reviews(queue) == expected


@pytest.mark.parametrize("path", ["enqueue", "prepared"])
@pytest.mark.parametrize("pin", [2, 4])
def test_xr2_c_parentless_manual_pin_is_never_overwritten(xr2_queue, path, pin):
    """(c) A genuine (non-default) manual pin on the parentless survivor survives adoption."""
    queue = xr2_queue
    p_id = _root_impl(queue, "xr2pin-p1", priority=1, pr_number=XR2_PR, branch=XR2_BRANCH)
    _complete_impl(queue, p_id, pr_number=XR2_PR, branch=XR2_BRANCH, commit=HEAD_1)
    v_id = _xr2_review(queue, "xr2pin-survivor", priority=pin, context={})

    _xr2_block(queue, path, "xr2pin-blocked", survivor_id=v_id, priority=1,
               context={"prev_task_id": p_id})

    v = queue.get_task(v_id)
    assert v.priority == pin
    assert v.context.get("prev_task_id") == p_id


@pytest.mark.parametrize("path", ["enqueue", "prepared"])
def test_xr2_b_conflicting_rounds_refuse_without_committing_mutation(xr2_queue, path):
    """(b) Same parent, V.fix_round=0 vs B.fix_round=2: no round mutation, no adoption,
    typed conflict recorded on the refusal; the refusal never commits a survivor write."""
    queue = xr2_queue
    p_id = _root_impl(queue, "xr2b-p1", priority=1, pr_number=XR2_PR, branch=XR2_BRANCH)
    _complete_impl(queue, p_id, pr_number=XR2_PR, branch=XR2_BRANCH, commit=HEAD_1)
    v_id = _xr2_review(queue, "xr2b-survivor", priority=1,
                       context={"prev_task_id": p_id, "fix_round": 0})
    before = _xr2_snapshot(queue, v_id)

    _xr2_block(queue, path, "xr2b-blocked", survivor_id=v_id, priority=1,
               context={"prev_task_id": p_id, "fix_round": 2, "risk_tier": 2})

    after = _xr2_snapshot(queue, v_id)
    assert after[0] == before[0]
    assert after[2] == before[2]
    assert after[1] == before[1]  # context byte-identical: no round, tier or route write
    assert _xr2_refusal_fields(queue, "xr2b-blocked").get("lineage_conflict") == "conflicting_fix_round"


@pytest.mark.parametrize("path", ["enqueue", "prepared"])
def test_xr2_c_stored_contradictory_root_omitted_by_incoming_is_refused(xr2_queue, path):
    """C: V.prev_task_id=P but V.lineage_root_task_id=X (unrelated); B declares only P.
    The stored link set must be verified too; V stays unchanged."""
    queue = xr2_queue
    p_id = _root_impl(queue, "xr2c-p", priority=1, pr_number=XR2_PR, branch=XR2_BRANCH)
    _complete_impl(queue, p_id, pr_number=XR2_PR, branch=XR2_BRANCH, commit=HEAD_1)
    x_id = _root_impl(queue, "xr2c-x", priority=2, pr_number=1395, branch="feat/xr2-x")
    v_id = _xr2_review(queue, "xr2c-survivor", priority=1, context={"prev_task_id": p_id})
    queue.patch_context(v_id, {"lineage_root_task_id": x_id})
    before = _xr2_snapshot(queue, v_id)

    _xr2_block(queue, path, "xr2c-blocked", survivor_id=v_id, priority=1,
               context={"prev_task_id": p_id, "fix_round": 1})

    assert _xr2_snapshot(queue, v_id) == (*before[:3], _xr2_snapshot(queue, v_id)[3])
    assert "duplicate_review_lineage_from" not in queue.get_task(v_id).context
    assert _xr2_refusal_fields(queue, "xr2c-blocked").get("lineage_conflict") == "unverified_stored_lineage"


@pytest.mark.parametrize("path", ["enqueue", "prepared"])
def test_xr2_missing_parent_row_is_refused_for_parentless_survivor(xr2_queue, path):
    queue = xr2_queue
    v_id = _xr2_review(queue, "xr2m-survivor", priority=3, context={})
    before = _xr2_snapshot(queue, v_id)

    _xr2_block(queue, path, "xr2m-blocked", survivor_id=v_id, priority=1,
               context={"prev_task_id": "xr2m-missing-parent"})

    assert _xr2_snapshot(queue, v_id)[:3] == before[:3]
    assert _xr2_refusal_fields(queue, "xr2m-blocked").get("lineage_conflict") == "unverified_proposed_lineage"


@pytest.mark.parametrize("path", ["enqueue", "prepared"])
def test_xr2_incoming_root_must_be_verified_root_of_parent(xr2_queue, path):
    """B declares prev_task_id=P and an unrelated lineage_root_task_id=X: refuse."""
    queue = xr2_queue
    p_id = _root_impl(queue, "xr2r-p", priority=1, pr_number=XR2_PR, branch=XR2_BRANCH)
    _complete_impl(queue, p_id, pr_number=XR2_PR, branch=XR2_BRANCH, commit=HEAD_1)
    x_id = _root_impl(queue, "xr2r-x", priority=1, pr_number=1396, branch="feat/xr2r-x")
    v_id = _xr2_review(queue, "xr2r-survivor", priority=3, context={})
    before = _xr2_snapshot(queue, v_id)

    _xr2_block(queue, path, "xr2r-blocked", survivor_id=v_id, priority=1,
               context={"prev_task_id": p_id, "lineage_root_task_id": x_id})

    assert _xr2_snapshot(queue, v_id)[:3] == before[:3]


@pytest.mark.parametrize("path", ["enqueue", "prepared"])
def test_xr2_compatible_same_parent_control_still_deduplicates(xr2_queue, path):
    """Control: same parent, absent survivor round (verified-absent legacy field) is filled;
    priority/receipt untouched; one adoption."""
    queue = xr2_queue
    p_id = _root_impl(queue, "xr2ok-p", priority=2, pr_number=XR2_PR, branch=XR2_BRANCH)
    _complete_impl(queue, p_id, pr_number=XR2_PR, branch=XR2_BRANCH, commit=HEAD_1)
    v_id = _xr2_review(queue, "xr2ok-survivor", priority=2, context={"prev_task_id": p_id})
    _, _, receipt, _ = _xr2_snapshot(queue, v_id)

    _xr2_block(queue, path, "xr2ok-blocked", survivor_id=v_id, priority=2,
               context={"prev_task_id": p_id, "lineage_root_task_id": p_id,
                        "fix_round": 1, "issue": 1305})

    v = queue.get_task(v_id)
    assert v.context.get("duplicate_review_lineage_from") == "xr2ok-blocked"
    assert v.context.get("fix_round") == 1
    assert v.context.get("lineage_root_task_id") == p_id
    assert v.context.get("issue") == 1305
    assert v.priority == 2
    assert _row_receipt_id(queue, v_id) == receipt
    assert "lineage_conflict" not in _xr2_refusal_fields(queue, "xr2ok-blocked")


def test_xr2_completed_survivor_with_successor_is_not_rerouted(xr2_queue):
    queue = xr2_queue
    p_id = _root_impl(queue, "xr2done-p", priority=1, pr_number=XR2_PR, branch=XR2_BRANCH)
    _complete_impl(queue, p_id, pr_number=XR2_PR, branch=XR2_BRANCH, commit=HEAD_1)
    v_id = _xr2_review(queue, "xr2done-survivor", priority=3, context={})
    record_dispatch_provenance(queue, v_id)
    queue.submit_result(v_id, TaskResult(task_id=v_id, status="completed",
                                         summary="reviewed", verdict="approve",
                                         findings=[], pr_number=XR2_PR))
    queue.enqueue(TaskRequest(task_id="xr2done-test", task_type="test", description="t",
                              branch="main", project="agent_crew",
                              context={"prev_task_id": v_id, "pr_number": XR2_PR,
                                       "reviewed_sha": HEAD_1, "repo": "owner/repo"}))
    before = _xr2_snapshot(queue, v_id)
    from agent_crew.queue import DuplicateReviewError

    if queue.get_task_status(v_id) == "completed":
        try:
            queue.enqueue(TaskRequest(
                task_id="xr2done-blocked", task_type="review", description="pipeline",
                branch=XR2_BRANCH, priority=1, project="agent_crew",
                context={"prev_task_id": p_id, "pr_number": XR2_PR,
                         "reviewed_sha": HEAD_1, "repo": "owner/repo"}))
        except DuplicateReviewError:
            pass
    assert _xr2_snapshot(queue, v_id) == before


@pytest.mark.parametrize("mode", ["early", "duplicate_error", "http_409"])
def test_xr2_loop_refuses_stored_contradictory_root_before_any_mutation(
    tmp_path, monkeypatch, mode
):
    """Loop early / DuplicateReviewError / HTTP 409 adoption must check the survivor's stored
    links, and the queue refusal it reacts to must not have committed a mutation."""
    import urllib.error
    from agent_crew.loop import _can_adopt_successor
    from agent_crew.queue import DuplicateReviewError

    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    db_path = str(tmp_path / "tasks.db")
    queue = TaskQueue(db_path)
    p_id = _root_impl(queue, "xr2l-p", priority=1, pr_number=XR2_PR, branch=XR2_BRANCH)
    _complete_impl(queue, p_id, pr_number=XR2_PR, branch=XR2_BRANCH, commit=HEAD_1)
    x_id = _root_impl(queue, "xr2l-x", priority=2, pr_number=1397, branch="feat/xr2l-x")
    v_id = enqueue_review(queue, "Review P", XR2_BRANCH, prev_task_id=p_id,
                          context={"pr_number": XR2_PR, "reviewed_sha": HEAD_1,
                                   "risk_tier": 1, "repo": "owner/repo"},
                          project="agent_crew")
    queue.patch_context(v_id, {"lineage_root_task_id": x_id})
    before = _xr2_snapshot(queue, v_id)

    caller_ctx = {"pr_number": XR2_PR, "reviewed_sha": HEAD_1, "risk_tier": 1,
                  "repo": "owner/repo", "no_tester": True}
    assert not _can_adopt_successor(queue, queue.get_task(v_id), "review", p_id,
                                    {**caller_ctx, "prev_task_id": p_id},
                                    project="agent_crew")

    if mode in ("duplicate_error", "http_409"):
        real_list = queue.list_tasks
        stale_once = {"done": False}

        def _stale_list():
            if not stale_once["done"]:
                stale_once["done"] = True
                return []
            return real_list()

        monkeypatch.setattr(queue, "list_tasks", _stale_list)

    port = 8105 if mode == "http_409" else 0
    cm = None
    if mode == "http_409":
        cm = _install_http_transport_to_app(monkeypatch, _http_app_for_db(db_path, monkeypatch))
    try:
        with pytest.raises((DuplicateReviewError, urllib.error.HTTPError)):
            enqueue_review(queue, "Repeat review P", XR2_BRANCH, prev_task_id=p_id,
                           context=caller_ctx, port=port, project="agent_crew")
    finally:
        if cm is not None:
            cm.__exit__(None, None, None)

    after = _xr2_snapshot(queue, v_id)
    assert after[:3] == before[:3]
    assert "no_tester" not in after[1]
    monkeypatch.undo()
    assert _xr2_reviews(TaskQueue(db_path)) == [v_id]


@pytest.mark.parametrize("mode", ["direct", "http_409"])
def test_xr2_loop_parentless_survivor_adopted_with_inherited_priority(
    tmp_path, monkeypatch, mode
):
    """Loop DuplicateReviewError / HTTP 409 after the queue's legacy route transfer: the
    adopted survivor carries the lineage priority, never priority 3 under a p1 parent."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    db_path = str(tmp_path / "tasks.db")
    queue = TaskQueue(db_path)
    p_id = _root_impl(queue, "xr2lp-p", priority=1, pr_number=XR2_PR, branch=XR2_BRANCH)
    _complete_impl(queue, p_id, pr_number=XR2_PR, branch=XR2_BRANCH, commit=HEAD_1)
    v_id = _xr2_review(queue, "xr2lp-survivor", priority=3, context={})
    receipt = _row_receipt_id(queue, v_id)

    port = 8105 if mode == "http_409" else 0
    cm = None
    if mode == "http_409":
        cm = _install_http_transport_to_app(monkeypatch, _http_app_for_db(db_path, monkeypatch))
    try:
        adopted = enqueue_review(
            queue, "Pipeline review P", XR2_BRANCH, prev_task_id=p_id,
            context={"pr_number": XR2_PR, "reviewed_sha": HEAD_1, "risk_tier": 1,
                     "repo": "owner/repo"},
            port=port, project="agent_crew")
    finally:
        if cm is not None:
            cm.__exit__(None, None, None)

    assert adopted == v_id
    v = queue.get_task(v_id)
    assert v.context.get("prev_task_id") == p_id
    assert v.priority == 1
    assert _row_receipt_id(queue, v_id) == receipt
    assert _xr2_reviews(queue) == [v_id]
