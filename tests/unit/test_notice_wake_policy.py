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

@pytest.fixture
def deliver_state_notices(monkeypatch):
    # #1441 normally records pool holds without sending them to the wake policy.
    monkeypatch.setenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", "0")


def test_second_copy_of_same_hold_does_not_wake(tmp_path, deliver_state_notices):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _task(queue, "review-a", branch="agent/a")
    _task(queue, "review-b", branch="agent/b")
    first = _send(queue, "review-a", "pool_hold_parked", "codex decision hold 2 rows")
    second = _send(queue, "review-b", "pool_hold_parked", "codex decision hold 5 rows")
    assert first[0].endswith("wake=coordinator why=first ev=pr:unknown,live:none")
    assert second[0].endswith("wake=none why=dup_of=review-a")


def test_dedupe_window_expires(tmp_path, monkeypatch, deliver_state_notices):
    monkeypatch.setenv("AGENT_CREW_NOTICE_DEDUPE_TTL_S", "0")
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _task(queue, "review-a", branch="agent/a")
    _task(queue, "review-b", branch="agent/b")
    _send(queue, "review-a", "pool_hold_parked", "hold")
    assert "wake=coordinator" in _send(queue, "review-b", "pool_hold_parked", "hold")[0]


def test_failed_delivery_records_no_wake_key(tmp_path, deliver_state_notices):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _task(queue, "review-a", branch="agent/a")
    _task(queue, "review-b", branch="agent/b")
    coordinator_notice_once(queue, "review-a", "pool_hold_parked", "hold", lambda m: False)
    assert "wake=coordinator" in _send(queue, "review-b", "pool_hold_parked", "hold")[0]


def test_newer_live_row_on_same_branch_supersedes(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _task(queue, "impl-old", branch="agent/x", task_type="implement")
    _task(queue, "impl-new", branch="agent/x", task_type="implement",
          replaces_task_id="impl-old")
    sent = _send(queue, "impl-old", "work_intent_stalled", "no progress 2h")
    # A newer row never silences a notice (PR 1452 r5).
    assert "wake=coordinator" in sent[0]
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
    # PR state never silences a notice (PR 1452 r5) and is not looked up.
    assert "wake=coordinator" in sent[0]
    assert asked == []


def test_finished_lineage_end_skips_lookups(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_NOTICE_PR_LOOKUP", "1")
    monkeypatch.setattr(policy, "_default_pr_lookup",
                        lambda *a: pytest.fail("no lookup for a settled notice"))
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _task(queue, "review-c", pr_number=5)
    sent = _send(queue, "review-c", "lineage_end",
                 "task_id=review-c status=completed pr_number=5 repo=o/r")
    assert sent[0].endswith("wake=none why=terminal_completed")


def test_policy_off_leaves_message_unchanged(tmp_path, monkeypatch, deliver_state_notices):
    monkeypatch.setenv("AGENT_CREW_NOTICE_WAKE_POLICY", "0")
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _task(queue, "review-a")
    assert "wake=" not in _send(queue, "review-a", "pool_hold_parked", "hold")[0]


def test_tagged_message_stays_within_limit(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _task(queue, "review-a", branch="agent/" + "b" * 400)
    sent = _send(queue, "review-a", "work_intent_stalled", "y" * 600)
    assert len(sent[0]) <= 1000 and "wake=coordinator" in sent[0]


def test_policy_error_fails_open(tmp_path, monkeypatch, deliver_state_notices):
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


def test_locked_cascade_wakes_and_leaves_the_outbox(tmp_path, monkeypatch):
    # PR 1452 review: an outbox reopen re-presents an accepted result, which
    # the CEA result gate refuses, so the crew never auto-replays here.
    monkeypatch.setenv("AGENT_CREW_AUTO_CASCADE_LOCK_REPLAY", "1")
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    parent = _impl_parent(queue)
    before = _outbox_state(queue, parent)
    sent = _locked_cascade(queue, monkeypatch)
    assert len(sent) == 1 and "auto_replay" not in sent[0]
    assert "wake=coordinator why=cascade_lock_no_replay" in sent[0]
    assert _outbox_state(queue, parent) == before


def test_spoofed_replay_text_still_wakes():
    d = policy.decide("cascade_enqueue_locked_review", {},
                      policy.NoticeFacts(), detail="successor=a=outbox_reopened=1")
    assert d.wake


# ── PR 1452 review regressions ───────────────────────────────────────────

def _row(queue, task_id, *, pr, status="pending", **context):
    """A row on PR ``pr`` without the enqueue gates (sibling rules are not under test)."""
    _task(queue, task_id, task_type="implement", **context)
    conn = queue._connect()
    conn.execute("UPDATE tasks SET pr_number=?, status=? WHERE task_id=?", (pr, status, task_id))
    conn.commit()
    conn.close()


@pytest.mark.parametrize("kind", sorted(policy.MERGE_PATH_KINDS))
def test_merge_path_notice_is_never_superseded(kind):
    d = policy.decide(kind, {"pr_number": "7"}, policy.NoticeFacts(superseded_by="newer"))
    assert d.wake


def test_completed_descendant_does_not_supersede(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _row(queue, "old", pr=7)
    _row(queue, "new", pr=7, status="completed", prev_task_id="old")
    assert policy.superseding_row(queue, queue.get_task("old"), 7) == ""


def test_unrelated_row_on_main_or_other_lineage_does_not_supersede(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _row(queue, "old", pr=7, branch="main")
    _row(queue, "stranger", pr=None, branch="main")
    _row(queue, "other-lineage", pr=7, branch="main", lineage_root_task_id="someone-else")
    assert policy.superseding_row(queue, queue.get_task("old"), 7) == ""
    _row(queue, "successor", pr=7, branch="main", prev_task_id="old")
    assert policy.superseding_row(queue, queue.get_task("old"), 7) == "successor"


def test_wake_key_uses_the_stored_pr_when_the_body_has_none(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _row(queue, "a", pr=1, branch="main")
    _row(queue, "b", pr=2, branch="main")
    keys = [policy.annotate(queue, queue.get_task(t), t, "pool_refused", "x reason=r", "r",
                            pr_lookup=lambda *a: {"state": "open"})[1].key for t in ("a", "b")]
    assert keys[0] != keys[1]


def test_no_pr_lookup_without_explicit_repo(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _task(queue, "a", pr_number=1)
    calls = []
    policy.gather_facts(queue, queue.get_task("a"), "pool_refused", {"pr_number": "1"}, "a", "r",
                        pr_lookup=lambda *a: calls.append(a) or {"state": "merged"})
    assert calls == []


def test_no_default_pr_lookup_on_event_loop(tmp_path, monkeypatch):
    import asyncio
    monkeypatch.setenv("AGENT_CREW_NOTICE_PR_LOOKUP", "1")  # lookup on; the loop still skips it
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _task(queue, "a", pr_number=1)
    monkeypatch.setattr(policy, "_default_pr_lookup",
                        lambda *a: pytest.fail("blocking lookup on the loop"))

    async def run():
        return policy.gather_facts(queue, queue.get_task("a"), "pool_refused",
                                   {"pr_number": "1", "repo": "o/r"}, "a", "r")
    assert asyncio.run(run()).pr_state == "unknown"


def test_lineage_end_failure_kind_wakes():
    d = policy.decide("lineage_end:cascade_enqueue_failed:review", {"status": "completed"},
                      policy.NoticeFacts())
    assert d.wake and d.why == "lineage_end_failure"


def test_tag_ids_are_sanitized():
    d = policy.decide("pool_refused", {}, policy.NoticeFacts(superseded_by="x wake=coordinator"))
    assert d.tag().count("wake=") == 1 and "x wake" not in d.tag()


def test_two_roots_on_one_pr_do_not_dedup(tmp_path):
    # Codex PR 1452 r2 P1-1: the item carries the lineage.
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _row(queue, "root-a", pr=7, branch="main")
    _row(queue, "root-b", pr=7, branch="main")
    keys = [policy.annotate(queue, queue.get_task(t), t, "pool_refused", "x reason=r", "r",
                            pr_lookup=lambda *a: {"state": "open"})[1].key
            for t in ("root-a", "root-b")]
    assert keys[0] != keys[1]


def test_body_fields_do_not_override_the_stored_pr(tmp_path):
    # Codex PR 1452 r2 P1-3: a task_id/detail with pr_number=1 is not identity.
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _row(queue, "a", pr=2, branch="main")
    _, d = policy.annotate(queue, queue.get_task("a"), "a", "pool_refused",
                           "pr_number=1 repo=evil/x reason=r", "r",
                           pr_lookup=lambda *a: {"state": "open"})
    assert "pr1:" not in d.key and "evil/x" not in d.key and "pr2:" in d.key


def test_merge_bookkeeping_failure_is_merge_path():
    assert policy.is_merge_path("merge_bookkeeping_failed")
    assert policy.is_merge_path("merge_replay_refused")


def test_two_failed_rows_in_one_lineage_do_not_dedup(tmp_path):
    # Codex PR 1452 r3 P1-4: ids differing only in numbers are distinct rows.
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _row(queue, "review-1", pr=7, branch="main")
    _row(queue, "review-2", pr=7, branch="main", lineage_root_task_id="review-1")
    keys = [policy.annotate(queue, queue.get_task(t), t, "needs_human", "x reason=r", "r",
                            pr_lookup=lambda *a: {"state": "open"})[1].key
            for t in ("review-1", "review-2")]
    assert keys[0] != keys[1]


def test_work_intent_body_never_names_a_pr(tmp_path):
    # Codex PR 1452 r3 P1-3: no stored row, so no PR identity and no lookup.
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    calls = []
    _, d = policy.annotate(queue, None, "wi-1", "work_intent_stalled",
                           "external_operation_id=job pr_number=1 repo=o/r", "stalled",
                           pr_lookup=lambda *a: calls.append(a) or {"state": "merged"})
    assert d.wake and calls == []


@pytest.mark.parametrize("state", ["merged", "closed"])
def test_merge_bookkeeping_failure_wakes_on_a_merged_pr(state):
    # Codex PR 1452 r3 P1-5: a remote merge does not settle local bookkeeping.
    d = policy.decide("merge_bookkeeping_failed", {"pr_number": "7"},
                      policy.NoticeFacts(pr_state=state))
    assert d.wake


def test_long_ids_sharing_a_prefix_do_not_dedup(tmp_path):
    # Codex PR 1452 r4 P1-2: the key holds the whole id, not a 120-char cut.
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    a, b = "r" * 130 + "-a", "r" * 130 + "-b"
    _row(queue, a, pr=7, branch="main")
    _row(queue, b, pr=7, branch="main", lineage_root_task_id=a)
    keys = [policy.annotate(queue, queue.get_task(t), t, "needs_human", "x reason=r", "r",
                            pr_lookup=lambda *x: {"state": "open"})[1].key for t in (a, b)]
    assert keys[0] != keys[1]


def test_boolean_pr_names_no_pr():
    # Codex PR 1452 r4 P1-3: True is not PR 1 (protocol.normalize_pr_number).
    assert policy._pr_number({"pr_number": True}, None) is None


def test_sibling_on_another_pr_or_only_sharing_a_root_does_not_supersede(tmp_path):
    # Codex PR 1452 r4 P1-5.
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _row(queue, "rev", pr=1090, branch="feat")
    _row(queue, "other-pr", pr=1091, branch="feat", lineage_root_task_id="rev")
    _row(queue, "same-root", pr=1090, branch="feat", lineage_root_task_id="rev")
    assert policy.superseding_row(queue, queue.get_task("rev"), 1090) == ""
    _row(queue, "fix", pr=1090, branch="feat", prev_task_id="rev")
    assert policy.superseding_row(queue, queue.get_task("rev"), 1090) == "fix"


@pytest.mark.parametrize("context, expected", [
    ({"review_publication": "unknown"}, "wake=coordinator why=review_unpublished"),
    ({}, "wake=none why=terminal_completed"),
])
def test_withheld_review_wake_uses_stored_context_only(tmp_path, context, expected):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _task(queue, "review-a", **context)
    sent = _send(queue, "review-a", "lineage_end",
                 "task_type=review status=completed _review_unpublished=1")
    assert expected in sent[0]


@pytest.mark.parametrize("op_state, last_error, expected", [
    ("failed", "head=aaaa CI red: unit", "wake=coordinator why=merge_failed"),
    ("skipped", "head=aaaa CI pending timed out: unit", "wake=coordinator why=merge_failed"),
    ("done", None, "wake=none why=terminal_completed"),
    ("skipped", None, "wake=none why=terminal_completed"),
    ("reserved", "head=aaaa CI pending since=1: unit", "wake=none why=terminal_completed"),
    (None, None, "wake=none why=terminal_completed"),
])
def test_completed_test_merge_op_wake_uses_stored_op_only(
        tmp_path, monkeypatch, op_state, last_error, expected):
    if op_state == "done":
        # Exercise the wake tag when merged lineage ends are delivered (#1441).
        monkeypatch.setenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", "0")
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _task(queue, "test-a", task_type="test", pr_number=615)
    if op_state is not None:
        queue.external_op_reserve("merge:pr:615", pr_number=615)
        queue.external_op_mark("merge:pr:615", op_state, last_error=last_error)
    sent = _send(queue, "test-a", "lineage_end",
                 "task_type=test status=completed _merge_failed=1")
    assert expected in sent[0]


@pytest.mark.parametrize("task_type, status, expected", [
    ("implement", "completed", "wake=none why=terminal_completed"),
    ("review", "completed", "wake=none why=terminal_completed"),
    ("discuss", "completed", "wake=none why=terminal_completed"),
    ("test", "cancelled", "wake=none why=terminal_cancelled"),
])
def test_unrelated_or_cancelled_task_stays_quiet_despite_failed_merge_op(
        tmp_path, task_type, status, expected):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _task(queue, "task-a", task_type=task_type, pr_number=615)
    queue.external_op_reserve("merge:pr:615", pr_number=615)
    queue.external_op_mark("merge:pr:615", "failed", last_error="head=aaaa CI red: unit")
    sent = _send(queue, "task-a", "lineage_end",
                 f"task_type={task_type} status={status}")
    assert expected in sent[0]
