"""Terminal replay safety decisions and STOP serialize with timeout outcomes."""
import os
import sqlite3
import time

import pytest

from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from tests.unit.test_issue_1117_timed_out_submit import (
    transport, seed, reach_round, resume, fallback_events,
)
from tests.unit.test_issue_1120_obligation_disposition import run_child

pytestmark = pytest.mark.gemini_policy


def crash_after_commit(submit, task_id):
    original = TaskQueue.submit_result
    def worker():
        def crash(self, *args, **kwargs):
            original(self, *args, **kwargs)
            os._exit(71)
        TaskQueue.submit_result = crash
        submit.fresh_submit(task_id)
    run_child(worker, 71)


@pytest.mark.parametrize("terminal", ["age", "closed", "merged", "cancelled", "superseded"])
def test_terminal_safety_refusal_survives_policy_reenable(transport, monkeypatch, terminal):
    queue, submit = transport
    seed(queue)
    crash_after_commit(submit, "impl")
    with monkeypatch.context() as policy:
        policy.setenv("AGENT_CREW_FALLBACK_DISABLED", "true")
        run_child(submit.fresh_replay)
        assert queue.outbox_get("impl")["state"] == "pending"
        assert fallback_events(queue, "impl") == []
        if terminal == "age":
            with sqlite3.connect(queue._db_path) as db:
                db.execute("UPDATE cascade_outbox SET created_at=?", (time.time() - 86401,))
        elif terminal in ("closed", "merged"):
            queue.patch_context("impl", {"pr_number": 1121, "repo": "owner/repo"})
            monkeypatch.setattr("agent_crew.github.pr_state", lambda *a, **kw: terminal)
        elif terminal == "cancelled":
            with sqlite3.connect(queue._db_path) as db:
                db.execute("UPDATE tasks SET status='cancelled' WHERE task_id='impl'")
        else:
            queue.enqueue(TaskRequest(task_id="new-review", task_type="review",
                description="replacement", branch="agent/1120", context={
                    "risk_tier": 1, "superseded_review": "impl"}))
        run_child(submit.fresh_replay)
    run_child(submit.fresh_replay)
    assert queue.outbox_get("impl")["state"] == "applied"
    events = fallback_events(queue, "impl")
    assert len(events) == 1
    assert events[0]["event"] == "gemini_implement_fallback_refused"
    assert events[0]["reason"] == {
        "age": "age_limit", "closed": "pr_closed", "merged": "pr_merged",
        "cancelled": "parent_cancelled_or_superseded",
        "superseded": "parent_cancelled_or_superseded",
    }[terminal]
    assert events[0]["policy_source"] == "outbox_replay_safety_gate"
    assert queue.get_task("impl-fallback-codex") is None
    # Restoring eligibility and reopening a lease cannot undo the refusal.
    if terminal == "age":
        with sqlite3.connect(queue._db_path) as db:
            db.execute("UPDATE cascade_outbox SET created_at=?", (time.time(),))
    elif terminal in ("closed", "merged"):
        monkeypatch.setattr("agent_crew.github.pr_state", lambda *a, **kw: "open")
    queue.outbox_reopen("impl")
    run_child(submit.fresh_replay)
    assert queue.outbox_get("impl")["state"] == "applied"
    assert fallback_events(queue, "impl") == events
    assert queue.get_task("impl-fallback-codex") is None


def test_stop_wins_at_terminal_receipt_boundary(transport):
    queue, submit = transport
    current = reach_round(queue, submit, 2)
    original = TaskQueue.record_exec_event_once
    def worker():
        def stop_before_receipt(self, task_id, event, **fields):
            if event == "gemini_implement_fallback_exhausted":
                self.set_stop_epoch(True, incident="receipt-boundary")
            return original(self, task_id, event, **fields)
        TaskQueue.record_exec_event_once = stop_before_receipt
        submit.fresh_submit(current)
        os._exit(72)
    run_child(worker, 72)
    assert queue.outbox_get(current)["state"] == "pending"
    assert fallback_events(queue, current) == []
    run_child(submit.fresh_replay)
    assert queue.outbox_get(current)["state"] == "pending"
    resume(queue)
    run_child(submit.fresh_replay)
    assert queue.outbox_get(current)["state"] == "applied"
    events = fallback_events(queue, current)
    assert len(events) == 1
    assert events[0]["event"] == "gemini_implement_fallback_exhausted"
    run_child(submit.fresh_replay)
    assert fallback_events(queue, current) == events


@pytest.mark.parametrize("boundary", ["stop", "receipt_crash"])
def test_terminal_refusal_is_atomic_and_stop_guarded(transport, boundary):
    queue, submit = transport
    seed(queue)
    crash_after_commit(submit, "impl")
    with sqlite3.connect(queue._db_path) as db:
        db.execute("UPDATE cascade_outbox SET created_at=?", (time.time() - 86401,))

    def worker():
        if boundary == "stop":
            original = TaskQueue.outbox_refuse_timeout
            def stop_before_refusal(self, *args, **kwargs):
                self.set_stop_epoch(True, incident="refusal-boundary")
                return original(self, *args, **kwargs)
            TaskQueue.outbox_refuse_timeout = stop_before_refusal
        else:
            original = TaskQueue._append_exec_event_on
            def crash_after_receipt(conn, task_id, event, at, **fields):
                original(conn, task_id, event, at, **fields)
                if event == "gemini_implement_fallback_refused":
                    os._exit(73)
            TaskQueue._append_exec_event_on = staticmethod(crash_after_receipt)
        submit.fresh_replay()
        os._exit(74)
    run_child(worker, 74 if boundary == "stop" else 73)
    assert queue.outbox_get("impl")["state"] == (
        "pending" if boundary == "stop" else "replaying")
    assert fallback_events(queue, "impl") == []
    if boundary == "stop":
        resume(queue)
    else:
        # Real process death retains the lease until its normal expiry.
        with sqlite3.connect(queue._db_path) as db:
            db.execute("UPDATE cascade_outbox SET lease_expires_at=0")
    run_child(submit.fresh_replay)
    assert queue.outbox_get("impl")["state"] == "applied"
    events = fallback_events(queue, "impl")
    assert len(events) == 1
    assert events[0]["event"] == "gemini_implement_fallback_refused"
    assert queue.get_task("impl-fallback-codex") is None
    run_child(submit.fresh_replay)
    assert fallback_events(queue, "impl") == events


@pytest.mark.parametrize("terminal", ["age", "closed", "merged", "open"])
@pytest.mark.parametrize("valid", [True, False])
def test_committed_successor_recovered_before_gate(transport, monkeypatch, terminal, valid):
    queue, submit = transport
    seed(queue)
    original = TaskQueue.record_exec_event_once

    def worker():
        def crash(self, task_id, event, **fields):
            if event == "gemini_implement_fallback":
                os._exit(75)
            return original(self, task_id, event, **fields)
        TaskQueue.record_exec_event_once = crash
        submit.fresh_submit("impl")
    run_child(worker, 75)
    assert queue.get_task("impl-fallback-codex") is not None
    assert fallback_events(queue, "impl") == []
    if not valid:
        queue.patch_context("impl-fallback-codex", {"fallback_from_task_id": "wrong-parent"})
    if terminal == "age":
        with sqlite3.connect(queue._db_path) as db:
            db.execute("UPDATE cascade_outbox SET created_at=?", (time.time() - 86401,))
    elif terminal != "open":
        queue.patch_context("impl", {"pr_number": 1121, "repo": "owner/repo"})
        monkeypatch.setattr("agent_crew.github.pr_state", lambda *a, **kw: terminal)
    run_child(submit.fresh_replay)
    assert queue.outbox_get("impl")["state"] == "applied"
    events = fallback_events(queue, "impl")
    assert [e["event"] for e in events] == [
        "gemini_implement_fallback" if valid else "gemini_implement_fallback_provenance_conflict"]
    assert len(queue.list_tasks()) == 2
    run_child(submit.fresh_replay)
    assert fallback_events(queue, "impl") == events
    assert len(queue.list_tasks()) == 2


@pytest.mark.parametrize("winner", ["refusal", "successor"])
def test_transition_race_serializes_at_write(transport, monkeypatch, winner):
    queue, submit = transport
    seed(queue)
    crash_after_commit(submit, "impl")
    queue.outbox_claim("impl", "expired-owner", ttl=-1)
    original = TaskQueue.enqueue

    def refuse():
        assert queue.outbox_claim("impl", "new-owner")
        assert queue.outbox_refuse_timeout("impl", "new-owner", reason="age_limit", evidence={})

    def interleaved(self, task, **kwargs):
        if task.task_id == "impl-fallback-codex":
            if winner == "refusal":
                refuse()
            result = original(self, task, **kwargs)
            if winner == "successor":
                refuse()
            return result
        return original(self, task, **kwargs)

    monkeypatch.setattr(TaskQueue, "enqueue", interleaved)
    from agent_crew.pipeline import auto_fallback_failed_task
    from agent_crew.protocol import TaskResult
    from agent_crew.queue import PausedError
    try:
        auto_fallback_failed_task(queue, "impl", TaskResult(task_id="impl", status="timed_out",
            summary="ended", error_info={"kind": "timeout"}), "implement")
    except PausedError:
        assert winner == "refusal"
    events = fallback_events(queue, "impl")
    assert [e["event"] for e in events] == [
        "gemini_implement_fallback_refused" if winner == "refusal" else "gemini_implement_fallback"]
    assert (queue.get_task("impl-fallback-codex") is None) == (winner == "refusal")
    run_child(submit.fresh_replay)
    assert fallback_events(queue, "impl") == events
