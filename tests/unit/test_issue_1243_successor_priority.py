"""#1243: successor TaskRequests inherit min(parent.priority, lineage_root.priority)."""

from __future__ import annotations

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
