"""#1441: post only actionable coordinator notices; state kinds go to the log."""

import json
import logging
import sqlite3
import threading
import time

import pytest
from fastapi.testclient import TestClient

from agent_crew import server
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import CONFLICT_REBASE_NOTICE_PREFIX, TaskQueue


def _queue(tmp_path):
    return TaskQueue(str(tmp_path / "tasks.db"))


def _enqueue(queue, task_id, task_type="implement", *, pr_number=None,
             status=None, context=None):
    ctx = {"repo": "truhojunbot-tech/agent_crew", "risk_tier": 2}
    if pr_number is not None:
        ctx["pr_number"] = pr_number
    if context:
        ctx.update(context)
    queue.enqueue(TaskRequest(
        task_id=task_id, task_type=task_type, description=f"task {task_id}",
        branch="agent/1441-test", project="agent_crew", pr_number=pr_number,
        context=ctx,
    ))
    if status is not None:
        with sqlite3.connect(queue._db_path) as conn:
            conn.execute("UPDATE tasks SET status=? WHERE task_id=?", (status, task_id))


def _notice_events(queue, task_id):
    with sqlite3.connect(queue._db_path) as conn:
        rows = conn.execute(
            "SELECT event, fields FROM task_exec_events "
            "WHERE task_id=? AND event LIKE 'coordinator_notice%' ORDER BY event_id",
            (task_id,),
        ).fetchall()
    return [(event, json.loads(fields)) for event, fields in rows]


# ── Failure case 1: state kinds record posted=false and do not post ─────────

@pytest.mark.parametrize("kind,detail", [
    ("pool_hold_parked", "reason=hold slow projection 104.2% at reset"),
    ("chatgpt_review_reposted", "https://github.com/o/r/pull/1#c1 -> https://github.com/o/r/pull/1#c2"),
    ("superseded_by_union", "cancelled by union test-union-1"),
])
def test_state_kinds_record_posted_false_log_and_do_not_post(
        tmp_path, monkeypatch, caplog, kind, detail):
    monkeypatch.delenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", raising=False)
    queue = _queue(tmp_path)
    _enqueue(queue, "task-state-1", "review")
    posted = []
    with caplog.at_level(logging.INFO, logger="agent_crew.server"):
        server.coordinator_notice_once(
            queue, "task-state-1", kind, detail,
            notify_fn=lambda msg: posted.append(msg) or True,
        )
        # Repeat call stays deduplicated and never posts.
        server.coordinator_notice_once(
            queue, "task-state-1", kind, detail,
            notify_fn=lambda msg: posted.append(msg) or True,
        )

    assert posted == []
    events = _notice_events(queue, "task-state-1")
    assert len(events) == 1
    event_name, fields = events[0]
    assert event_name == "coordinator_notice"
    assert fields["kind"] == kind
    assert fields["posted"] is False
    assert any(kind in r.getMessage() and "task-state-1" in r.getMessage()
               for r in caplog.records)

    # Even after lease window elapses, watchdog must not retry a posted=false row.
    with sqlite3.connect(queue._db_path) as conn:
        conn.execute(
            "UPDATE task_exec_events SET at=? WHERE task_id=? AND event='coordinator_notice'",
            (time.time() - 120, "task-state-1"),
        )
    assert queue.retryable_coordinator_notices() == []


# ── Failure case 2: lineage_end gating (merged PR / live successor vs unmerged leaf)

def test_lineage_end_with_merged_pr_is_not_posted(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", raising=False)
    queue = _queue(tmp_path)
    _enqueue(queue, "test-merged-1441", "test", pr_number=1441, status="completed")
    queue.external_op_reserve("merge:pr:1441", 1441)
    queue.external_op_mark("merge:pr:1441", "done", merge_repo="truhojunbot-tech/agent_crew")
    posted = []

    with caplog.at_level(logging.INFO, logger="agent_crew.server"):
        server.notify_lineage_end(
            queue, "test-merged-1441",
            notify_fn=lambda msg: posted.append(msg) or True,
        )

    assert posted == []
    events = _notice_events(queue, "test-merged-1441")
    assert len(events) == 1
    assert events[0][0] == "coordinator_notice"
    assert events[0][1]["kind"] == "lineage_end"
    assert events[0][1]["posted"] is False
    assert any("lineage_end" in r.getMessage() and "test-merged-1441" in r.getMessage()
               for r in caplog.records)


@pytest.mark.parametrize("successor_status", ["pending", "in_progress", "waiting_pool"])
def test_lineage_end_with_live_successor_is_not_posted(
        tmp_path, monkeypatch, successor_status):
    monkeypatch.delenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", raising=False)
    queue = _queue(tmp_path)
    _enqueue(queue, "impl-live-1441", "implement", pr_number=1442, status="completed")
    _enqueue(queue, "review-live-1441", "review", pr_number=1442,
             status=successor_status, context={"prev_task_id": "impl-live-1441"})
    posted = []

    server.coordinator_notice_once(
        queue, "impl-live-1441", "lineage_end",
        "task_id=impl-live-1441 repo=truhojunbot-tech/agent_crew status=completed",
        notify_fn=lambda msg: posted.append(msg) or True,
    )

    assert posted == []
    events = _notice_events(queue, "impl-live-1441")
    assert len(events) == 1
    assert events[0][0] == "coordinator_notice"
    assert events[0][1]["posted"] is False


def test_lineage_end_with_transitive_live_successor_is_not_posted(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", raising=False)
    queue = _queue(tmp_path)
    _enqueue(queue, "impl-tr-1441", "implement", pr_number=1443, status="completed")
    _enqueue(queue, "review-tr-1441", "review", pr_number=1443, status="completed",
             context={"prev_task_id": "impl-tr-1441"})
    _enqueue(queue, "fix-tr-1441", "implement", pr_number=1443, status="in_progress",
             context={"prev_task_id": "review-tr-1441"})
    posted = []

    server.coordinator_notice_once(
        queue, "impl-tr-1441", "lineage_end",
        "task_id=impl-tr-1441 repo=truhojunbot-tech/agent_crew status=completed",
        notify_fn=lambda msg: posted.append(msg) or True,
    )

    assert posted == []
    events = _notice_events(queue, "impl-tr-1441")
    assert events[0][1]["posted"] is False


def test_lineage_end_unmerged_without_successor_is_posted_with_fix_hint(
        tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", raising=False)
    queue = _queue(tmp_path)
    _enqueue(queue, "impl-unmerged-1441", "implement", pr_number=1444, status="failed")
    posted = []

    server.notify_lineage_end(
        queue, "impl-unmerged-1441",
        notify_fn=lambda msg: posted.append(msg) or True,
    )

    assert len(posted) == 1
    assert "kind=lineage_end" in posted[0]
    assert " fix: " in posted[0]
    assert "\n" not in posted[0]


def test_lineage_end_unmerged_with_only_terminal_successor_is_posted(
        tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", raising=False)
    queue = _queue(tmp_path)
    _enqueue(queue, "impl-dead-succ", "implement", pr_number=1445, status="completed")
    _enqueue(queue, "review-dead-succ", "review", pr_number=1445, status="cancelled",
             context={"prev_task_id": "impl-dead-succ"})
    posted = []

    server.coordinator_notice_once(
        queue, "impl-dead-succ", "lineage_end",
        "task_id=impl-dead-succ repo=truhojunbot-tech/agent_crew status=completed",
        notify_fn=lambda msg: posted.append(msg) or True,
    )

    assert len(posted) == 1
    assert " fix: " in posted[0]


# ── Failure case 3: actionable posts carry fix: hint derived from reason code

def test_successor_refused_fix_rounds_exhausted_names_next_ladder_rung(
        tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", raising=False)
    queue = _queue(tmp_path)
    _enqueue(queue, "review-cap-1441", "review", pr_number=1446, status="completed",
             context={"fix_round": 3})
    posted = []

    server.coordinator_notice_once(
        queue, "review-cap-1441", "successor_refused:fix_rounds_exhausted",
        "successor_refused: fix_rounds_exhausted round=4 max=3 — successor not enqueued",
        notify_fn=lambda msg: posted.append(msg) or True,
    )

    assert len(posted) == 1
    msg = posted[0]
    assert "kind=successor_refused" in msg
    assert " fix: " in msg
    fix_part = msg.split(" fix: ", 1)[1]
    assert "\n" not in fix_part
    assert "x1 grant" in fix_part or "design round" in fix_part or "corrective_round+model_escalation" in fix_part


def test_successor_refused_fix_grant_exhausted_escalates_ladder_hint(
        tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", raising=False)
    queue = _queue(tmp_path)
    _enqueue(queue, "review-grant-1441", "review", pr_number=1447, status="completed",
             context={"fix_round": 4, "fix_round_grant": 1})
    posted = []

    server.coordinator_notice_once(
        queue, "review-grant-1441", "successor_refused:fix_grant_exhausted",
        "successor_refused: fix_grant_exhausted — successor not enqueued",
        notify_fn=lambda msg: posted.append(msg) or True,
    )

    assert len(posted) == 1
    fix_part = posted[0].split(" fix: ", 1)[1]
    assert "design round" in fix_part
    assert "corrective_round+model_escalation" in fix_part


@pytest.mark.parametrize("kind", [
    "same_base_publication_blocked",
    "merge_test_pass_missing",
])
def test_base_changed_fix_hint_is_update_branch_and_delta_review(
        tmp_path, monkeypatch, kind):
    monkeypatch.delenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", raising=False)
    queue = _queue(tmp_path)
    _enqueue(queue, f"task-{kind}", "implement", pr_number=1448, status="needs_human")
    posted = []

    server.coordinator_notice_once(
        queue, f"task-{kind}", kind, "base_changed",
        notify_fn=lambda msg: posted.append(msg) or True,
    )

    assert len(posted) == 1
    assert " fix: update-branch + delta review" in posted[0]


@pytest.mark.parametrize("kind", [
    "same_base_publication_blocked",
    "merge_test_pass_missing",
    "chatgpt_review_missing_pinned_pr_or_sha",
    "dispatcher_idle_timeout",
    "dispatcher_timeout",
    "cascade_enqueue_locked_review",
])
def test_all_listed_actionable_kinds_post_with_fix_hint(tmp_path, monkeypatch, kind):
    monkeypatch.delenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", raising=False)
    queue = _queue(tmp_path)
    _enqueue(queue, f"act-{kind}", "review", pr_number=1449)
    posted = []

    server.coordinator_notice_once(
        queue, f"act-{kind}", kind, "some detail",
        notify_fn=lambda msg: posted.append(msg) or True,
    )

    assert len(posted) == 1
    assert f"kind={kind}" in posted[0]
    assert " fix: " in posted[0]
    assert "\n" not in posted[0]
    assert len(posted[0]) <= 1000


# ── Failure case 4: flag 0 restores posting every kind ──────────────────────

@pytest.mark.parametrize("kind", [
    "pool_hold_parked",
    "chatgpt_review_reposted",
    "superseded_by_union",
])
def test_flag_zero_posts_state_kinds_as_before(tmp_path, monkeypatch, kind):
    monkeypatch.setenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", "0")
    queue = _queue(tmp_path)
    _enqueue(queue, f"flag0-{kind}", "review")
    posted = []

    server.coordinator_notice_once(
        queue, f"flag0-{kind}", kind, "state detail",
        notify_fn=lambda msg: posted.append(msg) or True,
    )

    assert len(posted) == 1
    assert f"kind={kind}" in posted[0]


def test_flag_zero_posts_merged_lineage_end_as_before(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", "0")
    queue = _queue(tmp_path)
    _enqueue(queue, "test-merged-flag0", "test", pr_number=1450, status="completed")
    queue.external_op_reserve("merge:pr:1450", 1450)
    queue.external_op_mark("merge:pr:1450", "done", merge_repo="truhojunbot-tech/agent_crew")
    posted = []

    server.notify_lineage_end(
        queue, "test-merged-flag0",
        notify_fn=lambda msg: posted.append(msg) or True,
    )

    assert len(posted) == 1
    assert "kind=lineage_end" in posted[0]


# ── Failure case 5: unknown new kind fails open to actionable ───────────────

def test_unknown_new_kind_fails_open_to_actionable(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", raising=False)
    queue = _queue(tmp_path)
    _enqueue(queue, "task-unknown-kind", "implement")
    posted = []

    server.coordinator_notice_once(
        queue, "task-unknown-kind", "brand_new_future_kind", "unexpected condition",
        notify_fn=lambda msg: posted.append(msg) or True,
    )

    assert len(posted) == 1
    assert "kind=brand_new_future_kind" in posted[0]
    assert " fix: " in posted[0]


# ── State-transition & reconciliation regressions (PR #1462 r0 review) ──────

def test_same_key_live_to_terminal_unmerged_reconciles_across_restart(
        tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", raising=False)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    db = str(tmp_path / "tasks.db")
    queue = TaskQueue(db)
    _enqueue(queue, "parent-live-term", "implement", pr_number=1460, status="completed")
    _enqueue(queue, "child-live-term", "review", pr_number=1460, status="in_progress",
             context={"prev_task_id": "parent-live-term"})
    posted = []

    server.coordinator_notice_once(
        queue, "parent-live-term", "lineage_end",
        "task_id=parent-live-term repo=truhojunbot-tech/agent_crew status=completed",
        notify_fn=lambda msg: posted.append(msg) or True,
    )
    # Repeated suppression while still live stays deduplicated.
    server.coordinator_notice_once(
        queue, "parent-live-term", "lineage_end",
        "task_id=parent-live-term repo=truhojunbot-tech/agent_crew status=completed",
        notify_fn=lambda msg: posted.append(msg) or True,
    )
    assert posted == []
    events = _notice_events(queue, "parent-live-term")
    assert len(events) == 1
    assert events[0][0] == "coordinator_notice"
    assert events[0][1]["posted"] is False
    assert events[0][1]["state_reason"] == "live_successor"
    assert queue.retryable_coordinator_notices() == []

    # Child becomes terminal without merge.
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE tasks SET status='failed' WHERE task_id='child-live-term'")

    # Simulate restart with a fresh app & queue on the same SQLite DB.
    restarted_queue = TaskQueue(db)
    assert restarted_queue.retryable_coordinator_notices() == [
        ("parent-live-term", "lineage_end"),
    ]
    restarted_posts = []
    app = server.create_app(
        db, project="agent_crew", pane_map={}, identity_required=False,
        watchdog_disabled=True, anomaly_disabled=True,
        coordinator_notify_fn=lambda msg: restarted_posts.append(msg) or True,
    )
    with TestClient(app):
        app.state.watchdog_tick(time.time())
        # Second tick and explicit repeat call must not duplicate delivery.
        app.state.watchdog_tick(time.time())
        server.coordinator_notice_once(
            restarted_queue, "parent-live-term", "lineage_end",
            "task_id=parent-live-term repo=truhojunbot-tech/agent_crew status=completed",
            notify_fn=lambda msg: restarted_posts.append(msg) or True,
        )

    assert len(restarted_posts) == 1
    assert "kind=lineage_end" in restarted_posts[0]
    assert "task_id=parent-live-term" in restarted_posts[0]
    assert " fix: " in restarted_posts[0]
    assert restarted_queue.retryable_coordinator_notices() == []
    event_names = [e for e, _ in _notice_events(restarted_queue, "parent-live-term")]
    assert event_names == [
        "coordinator_notice",           # initial suppressed observation
        "coordinator_notice",           # actionable delivery claim
        "coordinator_notice_delivered", # permanent delivery fence
    ]


def test_same_key_live_to_terminal_unmerged_explicit_call_and_no_duplicate(
        tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", raising=False)
    queue = _queue(tmp_path)
    _enqueue(queue, "parent-explicit", "implement", pr_number=1461, status="completed")
    _enqueue(queue, "child-explicit", "review", pr_number=1461, status="pending",
             context={"prev_task_id": "parent-explicit"})
    posted = []

    server.coordinator_notice_once(
        queue, "parent-explicit", "lineage_end",
        "task_id=parent-explicit repo=truhojunbot-tech/agent_crew status=completed",
        notify_fn=lambda msg: posted.append(msg) or True,
    )
    assert posted == []

    with sqlite3.connect(queue._db_path) as conn:
        conn.execute("UPDATE tasks SET status='cancelled' WHERE task_id='child-explicit'")

    server.coordinator_notice_once(
        queue, "parent-explicit", "lineage_end",
        "task_id=parent-explicit repo=truhojunbot-tech/agent_crew status=completed",
        notify_fn=lambda msg: posted.append(msg) or True,
    )
    assert len(posted) == 1
    assert " fix: " in posted[0]

    # Neither flag=1 nor flag=0 may post again after actual delivery.
    server.coordinator_notice_once(
        queue, "parent-explicit", "lineage_end",
        "task_id=parent-explicit repo=truhojunbot-tech/agent_crew status=completed",
        notify_fn=lambda msg: posted.append(msg) or True,
    )
    monkeypatch.setenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", "0")
    server.coordinator_notice_once(
        queue, "parent-explicit", "lineage_end",
        "task_id=parent-explicit repo=truhojunbot-tech/agent_crew status=completed",
        notify_fn=lambda msg: posted.append(msg) or True,
    )
    assert len(posted) == 1
    assert queue.retryable_coordinator_notices() == []


def test_same_key_live_to_terminal_concurrent_callers_post_once(
        tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", raising=False)
    db = str(tmp_path / "tasks.db")
    queue = TaskQueue(db)
    _enqueue(queue, "parent-race", "implement", pr_number=1462, status="completed")
    _enqueue(queue, "child-race", "review", pr_number=1462, status="in_progress",
             context={"prev_task_id": "parent-race"})
    server.coordinator_notice_once(
        queue, "parent-race", "lineage_end",
        "task_id=parent-race repo=truhojunbot-tech/agent_crew status=completed",
        notify_fn=lambda msg: True,
    )

    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE tasks SET status='failed' WHERE task_id='child-race'")

    # Bypass in-process _notice_inflight by invoking _coordinator_notice_once
    # across distinct TaskQueue connections (simulating concurrent processes /
    # reconcilers racing on SQLite BEGIN IMMEDIATE).
    workers = 4
    barrier = threading.Barrier(workers)
    posted = []
    lock = threading.Lock()
    errors = []

    def worker():
        local_q = TaskQueue(db)
        try:
            barrier.wait(timeout=5)
            server._coordinator_notice_once(
                local_q, "parent-race", "lineage_end",
                "task_id=parent-race repo=truhojunbot-tech/agent_crew status=completed",
                notify_fn=lambda msg: (lock.acquire(), posted.append(msg), lock.release(), True)[-1],
            )
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert errors == []
    assert len(posted) == 1
    assert queue.retryable_coordinator_notices() == []


def test_same_key_still_live_and_live_to_merged_stay_silent(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", raising=False)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    db = str(tmp_path / "tasks.db")
    queue = TaskQueue(db)

    # Case A: child stays live.
    _enqueue(queue, "parent-still-live", "implement", pr_number=1463, status="completed")
    _enqueue(queue, "child-still-live", "review", pr_number=1463, status="in_progress",
             context={"prev_task_id": "parent-still-live"})

    # Case B: child carries PR and merges it before becoming terminal.
    _enqueue(queue, "parent-to-merged", "implement", pr_number=None, status="completed")
    _enqueue(queue, "child-to-merged", "test", pr_number=1464, status="in_progress",
             context={"prev_task_id": "parent-to-merged"})

    posted = []
    for pid in ("parent-still-live", "parent-to-merged"):
        server.coordinator_notice_once(
            queue, pid, "lineage_end",
            f"task_id={pid} repo=truhojunbot-tech/agent_crew status=completed",
            notify_fn=lambda msg: posted.append(msg) or True,
        )
    assert posted == []

    # Merge PR #1464 and complete child-to-merged; child-still-live stays live.
    queue.external_op_reserve("merge:pr:1464", 1464)
    queue.external_op_mark("merge:pr:1464", "done", merge_repo="truhojunbot-tech/agent_crew")
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE tasks SET status='completed' WHERE task_id='child-to-merged'")

    restarted_q = TaskQueue(db)
    assert restarted_q.retryable_coordinator_notices() == []
    app = server.create_app(
        db, project="agent_crew", pane_map={}, identity_required=False,
        watchdog_disabled=True, anomaly_disabled=True,
        coordinator_notify_fn=lambda msg: posted.append(msg) or True,
    )
    with TestClient(app):
        app.state.watchdog_tick(time.time())
        for pid in ("parent-still-live", "parent-to-merged"):
            server.coordinator_notice_once(
                restarted_q, pid, "lineage_end",
                f"task_id={pid} repo=truhojunbot-tech/agent_crew status=completed",
                notify_fn=lambda msg: posted.append(msg) or True,
            )

    assert posted == []
    assert restarted_q.retryable_coordinator_notices() == []


@pytest.mark.parametrize("kind,mode", [
    ("pool_hold_parked", "static"),
    ("lineage_end", "live_child"),
    ("lineage_end", "merged_pr"),
])
def test_flag_one_to_zero_posts_previously_suppressed_key_once(
        tmp_path, monkeypatch, kind, mode):
    monkeypatch.setenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", "1")
    queue = _queue(tmp_path)
    _enqueue(queue, "parent-flag-flip", "implement", pr_number=1465, status="completed")
    if mode == "live_child":
        _enqueue(queue, "child-flag-flip", "review", pr_number=1465, status="in_progress",
                 context={"prev_task_id": "parent-flag-flip"})
    elif mode == "merged_pr":
        queue.external_op_reserve("merge:pr:1465", 1465)
        queue.external_op_mark("merge:pr:1465", "done", merge_repo="truhojunbot-tech/agent_crew")
    posted = []

    server.coordinator_notice_once(
        queue, "parent-flag-flip", kind, "initial state detail",
        notify_fn=lambda msg: posted.append(msg) or True,
    )
    assert posted == []
    assert _notice_events(queue, "parent-flag-flip")[0][1]["posted"] is False

    # Flip flag 1 -> 0: an explicit call on the same key must now post once.
    monkeypatch.setenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", "0")
    server.coordinator_notice_once(
        queue, "parent-flag-flip", kind, "explicit flag-zero detail",
        notify_fn=lambda msg: posted.append(msg) or True,
    )
    assert len(posted) == 1
    assert f"kind={kind}" in posted[0]
    assert "explicit flag-zero detail" in posted[0]

    # Subsequent calls (flag 0 or flag 1) must stay deduplicated after delivery.
    server.coordinator_notice_once(
        queue, "parent-flag-flip", kind, "duplicate under flag 0",
        notify_fn=lambda msg: posted.append(msg) or True,
    )
    monkeypatch.setenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", "1")
    server.coordinator_notice_once(
        queue, "parent-flag-flip", kind, "duplicate under flag 1",
        notify_fn=lambda msg: posted.append(msg) or True,
    )
    assert len(posted) == 1
    assert queue.retryable_coordinator_notices() == []


def test_suppressed_observations_excluded_from_attempts_and_fences_retained(
        tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", raising=False)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    db = str(tmp_path / "tasks.db")
    queue = TaskQueue(db)
    _enqueue(queue, "parent-attempts", "implement", pr_number=1466, status="completed")
    _enqueue(queue, "child-attempts", "review", pr_number=1466, status="in_progress",
             context={"prev_task_id": "parent-attempts"})

    # Record initial suppressed observation.
    server.coordinator_notice_once(
        queue, "parent-attempts", "lineage_end",
        "task_id=parent-attempts repo=truhojunbot-tech/agent_crew status=completed",
        notify_fn=lambda msg: True,
    )
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE tasks SET status='failed' WHERE task_id='child-attempts'")

    # Delivery fails 3 times: the earlier posted=false observation must NOT
    # consume any of the 3 delivery attempts.
    attempts = []
    app = server.create_app(
        db, project="agent_crew", pane_map={}, identity_required=False,
        watchdog_disabled=True, anomaly_disabled=True,
        coordinator_notify_fn=lambda msg: attempts.append(msg) or False,
    )
    with TestClient(app):
        for _ in range(5):
            app.state.watchdog_tick(time.time())
    assert len(attempts) == 3
    events = _notice_events(queue, "parent-attempts")
    assert sum(1 for e, f in events if e == "coordinator_notice" and f.get("posted") is False) == 1
    assert sum(1 for e, f in events if e == "coordinator_notice" and f.get("posted") is not False) == 3
    assert sum(1 for e, _ in events if e == "coordinator_notice_failed") == 3
    assert sum(1 for e, _ in events if e == "coordinator_notice_gave_up") == 1
    assert queue.retryable_coordinator_notices() == []
    # gave_up fence blocks both actionable and suppressed claims.
    assert not queue.claim_coordinator_notice("parent-attempts", "lineage_end", posted=True)
    assert not queue.claim_coordinator_notice("parent-attempts", "lineage_end", posted=False)

    # Uncertain (unresolved) and delivered fences must also hold against both
    # posted=False and posted=True claims.
    _enqueue(queue, "task-unresolved", "test", pr_number=1467, status="failed")
    conflict_kind = f"{CONFLICT_REBASE_NOTICE_PREFIX}fix_budget_exhausted"
    assert queue.claim_coordinator_notice("task-unresolved", conflict_kind, detail="x")
    queue.record_unresolved_conflict_notice("task-unresolved", conflict_kind)
    assert not queue.claim_coordinator_notice("task-unresolved", conflict_kind, posted=False)
    assert not queue.claim_coordinator_notice("task-unresolved", conflict_kind, posted=True)
    assert queue.retryable_coordinator_notices() == []

    _enqueue(queue, "task-delivered", "implement", pr_number=1468, status="failed")
    assert queue.claim_coordinator_notice("task-delivered", "lineage_end", detail="x")
    queue.finish_coordinator_notice("task-delivered", "lineage_end", delivered=True)
    assert not queue.claim_coordinator_notice("task-delivered", "lineage_end", posted=False)
    assert not queue.claim_coordinator_notice("task-delivered", "lineage_end", posted=True)
    assert queue.retryable_coordinator_notices() == []


@pytest.mark.parametrize("task_type,kind,context,why", [
    ("review", "lineage_end:cascade_enqueue_failed:test",
     {"cascade_outcome": "cascade_enqueue_failed:test"}, "lineage_end_failure"),
    ("review", "lineage_end", {"review_publication": "unknown"}, "review_unpublished"),
    ("test", "lineage_end", {}, "merge_failed"),
])
def test_explicit_wake_precedes_merged_marker_and_live_child(
        tmp_path, task_type, kind, context, why):
    queue = _queue(tmp_path)
    _enqueue(queue, "unresolved", task_type, pr_number=1090, status="completed",
             context={"pr_state": "merged", **context})
    _enqueue(queue, "child", context={"prev_task_id": "unresolved"})
    if task_type == "test":
        queue.external_op_reserve("merge:pr:1090", 1090)
        queue.external_op_mark("merge:pr:1090", "failed", last_error="CI red")
    assert queue.claim_coordinator_notice("unresolved", kind, posted=False,
                                          state_reason="merged_pr")
    assert queue.retryable_coordinator_notices() == [("unresolved", kind)]
    posted = []
    for _ in range(2):
        server.notify_lineage_end(queue, "unresolved",
                                  notify_fn=lambda msg: posted.append(msg) or True)
    assert len(posted) == 1
    assert f"wake=coordinator why={why}" in posted[0]
    assert queue.retryable_coordinator_notices() == []


@pytest.mark.parametrize("child_pr,child_repo", [
    (1, "truhojunbot-tech/agent_crew"), (1090, "other/repo"), (1090, ""),
])
def test_unrelated_descendant_merge_does_not_block_retry(tmp_path, child_pr, child_repo):
    queue = _queue(tmp_path)
    _enqueue(queue, "parent", pr_number=1090, status="completed")
    _enqueue(queue, "child", pr_number=child_pr, status="completed",
             context={"prev_task_id": "parent", "repo": child_repo, "pr_state": "merged"})
    assert queue.claim_coordinator_notice("parent", "lineage_end", posted=False,
                                          state_reason="live_successor")
    assert not queue.lineage_pr_is_merged("parent")
    assert _queue(tmp_path).retryable_coordinator_notices() == [("parent", "lineage_end")]


@pytest.mark.parametrize("repo,receipt_repo", [
    ("owner/repo", None), ("owner/repo", "other/repo"), ("", "owner/repo"),
])
def test_receipt_without_matching_repository_cannot_silence_notice(
        tmp_path, repo, receipt_repo):
    queue = _queue(tmp_path)
    _enqueue(queue, "held", "review", pr_number=1, status="needs_human",
             context={"repo": repo})
    queue.external_op_reserve("merge:pr:1", 1)
    queue.external_op_mark("merge:pr:1", "done", merge_repo=receipt_repo)
    assert not queue.lineage_pr_is_merged("held")
    notices = []
    server.notify_lineage_end(queue, "held", notify_fn=lambda msg: notices.append(msg) or True)
    assert len(notices) == 1 and "wake=coordinator" in notices[0]


@pytest.mark.parametrize("merged", [1, 1090])
def test_restart_recovers_old_merged_suppression_of_held_review(tmp_path, merged):
    queue = _queue(tmp_path)
    _enqueue(queue, "held", "review", pr_number=1090, status="needs_human",
             context={"pr_state": "merged"})
    with sqlite3.connect(queue._db_path) as conn:
        conn.execute("UPDATE tasks SET pr_number=1 WHERE task_id='held'")
    queue.external_op_reserve(f"merge:pr:{merged}", merged)
    queue.external_op_mark(f"merge:pr:{merged}", "done", merge_repo="truhojunbot-tech/agent_crew")
    assert queue.claim_coordinator_notice("held", "lineage_end", posted=False,
                                          state_reason="merged_pr")
    reopened = _queue(tmp_path)
    assert not reopened.lineage_pr_is_merged("held")
    assert reopened.retryable_coordinator_notices() == [("held", "lineage_end")]
    notices = []
    for _ in range(2):
        server.coordinator_notice_once(reopened, "held", "lineage_end", "delivery retry",
                                       notify_fn=lambda msg: notices.append(msg) or True)
    assert len(notices) == 1 and "wake=coordinator" in notices[0]
    assert _queue(tmp_path).retryable_coordinator_notices() == []
