"""#1441: post only actionable coordinator notices; state kinds go to the log."""

import json
import logging
import sqlite3
import time

import pytest

from agent_crew import server
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue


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
    queue.external_op_mark("merge:pr:1441", "done")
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
    queue.external_op_mark("merge:pr:1450", "done")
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
