"""Owner 20988/20996: coordinator notices carry a code-made wake decision."""

import sqlite3

import pytest

from agent_crew import notice_policy as policy
from agent_crew.pipeline import auto_enqueue_review
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import coordinator_notice_once


def _task(queue, task_id, *, branch="agent/notice", task_type="review", **context):
    queue.enqueue(TaskRequest(task_id=task_id, task_type=task_type, description="t",
                              branch=branch, project="agent_crew",
                              context={"risk_tier": 1, "repo": "o/r", **context}))


def _send(queue, task_id, kind, detail=""):
    sent = []
    coordinator_notice_once(queue, task_id, kind, detail,
                            lambda message: sent.append(message) or True)
    return sent


# ── pure decisions ───────────────────────────────────────────────────────

@pytest.mark.parametrize("status", ["completed", "cancelled"])
def test_finished_lineage_end_is_record_only(status):
    d = policy.decide("lineage_end", {"status": status}, policy.NoticeFacts())
    assert (d.wake, d.why) == (False, f"terminal_{status}")


def test_failed_lineage_end_on_open_pr_wakes_with_evidence():
    d = policy.decide("lineage_end", {"status": "failed", "pr_number": "7", "repo": "o/r"},
                      policy.NoticeFacts(pr_state="open", pr_head="abcdef0123"))
    assert d.wake and d.why == "first"
    assert "ev=pr:open@abcdef01,live:none" in d.tag()


@pytest.mark.parametrize("facts,why", [
    (policy.NoticeFacts(pr_state="merged"), "pr_merged"),
    (policy.NoticeFacts(pr_state="closed"), "pr_closed"),
    (policy.NoticeFacts(superseded_by="review-2"), "superseded_by=review-2"),
    (policy.NoticeFacts(duplicate_of="review-0"), "dup_of=review-0"),
])
def test_code_checkable_states_do_not_wake(facts, why):
    d = policy.decide("successor_refused", {"pr_number": "7"}, facts, detail="cap")
    assert (d.wake, d.why) == (False, why)


def test_chatgpt_repost_is_informational():
    assert not policy.decide("chatgpt_review_reposted", {}, policy.NoticeFacts()).wake
    assert policy.decide("chatgpt_review_timed_out", {}, policy.NoticeFacts()).wake


def test_pool_hold_key_ignores_numbers_and_task():
    a = policy.wake_key("pool_hold_parked", {}, "t1", "codex hold until 12:00Z (3 rows)")
    b = policy.wake_key("pool_hold_parked", {}, "t2", "codex hold until 14:30Z (9 rows)")
    c = policy.wake_key("pool_hold_parked", {}, "t3", "claude hold until 14:30Z (9 rows)")
    assert a == b != c


def test_malformed_row_always_wakes():
    assert policy.decide("malformed_stored_row", {}, policy.NoticeFacts(pr_state="merged")).wake


# ── through the emitter ──────────────────────────────────────────────────

def test_second_copy_of_same_hold_does_not_wake(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _task(queue, "review-a", branch="agent/a")
    _task(queue, "review-b", branch="agent/b")
    first = _send(queue, "review-a", "pool_hold_parked", "codex decision hold 2 rows")
    second = _send(queue, "review-b", "pool_hold_parked", "codex decision hold 5 rows")
    assert first[0].endswith("wake=coordinator why=first ev=pr:unknown,live:none")
    assert second[0].endswith("wake=none why=dup_of=review-a")


def test_dedupe_window_expires(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_NOTICE_DEDUPE_TTL_S", "0")
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _task(queue, "review-a", branch="agent/a")
    _task(queue, "review-b", branch="agent/b")
    _send(queue, "review-a", "pool_hold_parked", "hold")
    assert "wake=coordinator" in _send(queue, "review-b", "pool_hold_parked", "hold")[0]


def test_failed_delivery_records_no_wake_key(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _task(queue, "review-a", branch="agent/a")
    _task(queue, "review-b", branch="agent/b")
    coordinator_notice_once(queue, "review-a", "pool_hold_parked", "hold", lambda m: False)
    assert "wake=coordinator" in _send(queue, "review-b", "pool_hold_parked", "hold")[0]


def test_newer_live_row_on_same_branch_supersedes(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _task(queue, "impl-old", branch="agent/x", task_type="implement")
    _task(queue, "impl-new", branch="agent/x", task_type="implement")
    sent = _send(queue, "impl-old", "work_intent_stalled", "no progress 2h")
    assert sent[0].endswith("wake=none why=superseded_by=impl-new")
    # The newest row itself still wakes.
    assert "wake=coordinator" in _send(queue, "impl-new", "work_intent_stalled", "x")[0]


def test_merged_pr_does_not_wake(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_NOTICE_PR_LOOKUP", "1")
    asked = []
    monkeypatch.setattr(policy, "_default_pr_lookup",
                        lambda pr, repo: asked.append((pr, repo)) or {"state": "merged"})
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _task(queue, "review-m", pr_number=42)
    sent = _send(queue, "review-m", "successor_refused:review_round_cap", "cap 2")
    assert sent[0].endswith("wake=none why=pr_merged")
    assert asked == [(42, "")] or asked[0][0] == 42


def test_finished_lineage_end_skips_lookups(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_NOTICE_PR_LOOKUP", "1")
    monkeypatch.setattr(policy, "_default_pr_lookup",
                        lambda *a: pytest.fail("no lookup for a settled notice"))
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _task(queue, "review-c", pr_number=5)
    sent = _send(queue, "review-c", "lineage_end",
                 "task_id=review-c status=completed pr_number=5 repo=o/r")
    assert sent[0].endswith("wake=none why=terminal_completed")


def test_policy_off_leaves_message_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_NOTICE_WAKE_POLICY", "0")
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _task(queue, "review-a")
    assert "wake=" not in _send(queue, "review-a", "pool_hold_parked", "hold")[0]


def test_tagged_message_stays_within_limit(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _task(queue, "review-a", branch="agent/" + "b" * 400)
    sent = _send(queue, "review-a", "work_intent_stalled", "y" * 600)
    assert len(sent[0]) <= 1000 and "wake=coordinator" in sent[0]


def test_policy_error_fails_open(tmp_path, monkeypatch):
    monkeypatch.setattr(policy, "gather_facts", lambda *a, **k: 1 / 0)
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _task(queue, "review-a")
    sent = _send(queue, "review-a", "pool_hold_parked", "hold")
    assert len(sent) == 1 and "wake=" not in sent[0]


# ── B: locked cascade enqueue replays through the outbox ─────────────────

PR = 999817


def _impl_parent(queue, **context):
    queue.enqueue(TaskRequest(task_id="implement-lock", task_type="implement",
                              description="p", branch="agent/lock", project="agent_crew",
                              context={"pr_number": PR, "repo": "o/r", "risk_tier": 1,
                                       **context}))
    queue.submit_result("implement-lock", TaskResult(
        task_id="implement-lock", status="completed", summary="done", pr_number=PR))
    return "implement-lock"


def _locked_cascade(queue, monkeypatch):
    def locked(task, *a, **k):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(queue, "enqueue", locked)
    monkeypatch.setattr("agent_crew.pipeline.time.sleep", lambda s: None)
    sent = []
    assert auto_enqueue_review(queue, "implement-lock", PR, pr_state_fn=lambda _: "open",
                               coordinator_notify_fn=lambda m: sent.append(m) or True) is None
    return sent


def _outbox_state(queue, parent):
    conn = queue._connect()
    try:
        row = conn.execute("SELECT state FROM cascade_outbox WHERE parent_task_id=?",
                           (parent,)).fetchone()
        return row[0] if row else None
    finally:
        conn.close()


def test_cascade_lock_dry_run_by_default_still_wakes(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_AUTO_CASCADE_LOCK_REPLAY", raising=False)
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    parent = _impl_parent(queue)
    before = _outbox_state(queue, parent)
    sent = _locked_cascade(queue, monkeypatch)
    assert len(sent) == 1 and "auto_replay=dry_run" in sent[0]
    assert "wake=coordinator why=cascade_lock_no_replay" in sent[0]
    assert _outbox_state(queue, parent) == before
    assert "cascade_lock_reopens" not in queue.get_task(parent).context


def test_cascade_lock_replay_reopens_outbox_and_does_not_wake(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_AUTO_CASCADE_LOCK_REPLAY", "1")
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    parent = _impl_parent(queue)
    conn = queue._connect()
    conn.execute("UPDATE cascade_outbox SET state='applied' WHERE parent_task_id=?", (parent,))
    conn.commit()
    conn.close()
    sent = _locked_cascade(queue, monkeypatch)
    assert "auto_replay=reopened outbox_reopened=1" in sent[0]
    assert sent[0].endswith("wake=none why=auto_replay_outbox")
    assert _outbox_state(queue, parent) == "pending"
    assert queue.get_task(parent).context["cascade_lock_reopens"] == 1


def test_cascade_lock_replay_is_capped(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_AUTO_CASCADE_LOCK_REPLAY", "1")
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    parent = _impl_parent(queue, cascade_lock_reopens=3)
    sent = _locked_cascade(queue, monkeypatch)
    assert "auto_replay=cap" in sent[0] and "wake=coordinator" in sent[0]
