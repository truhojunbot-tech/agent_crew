"""alfred#405 O01 §12 items 4, 7, 10, 11 — D* recheck at ``record_dispatch`` and
H1-H3 resume ordering, on a real ``TaskQueue``.

D*: every provider handoff goes through ``TaskQueue.record_dispatch`` (D1 tmux,
D2 MCP, D5 script tester, D6 HTTP, D7 cloud, D8 chatgpt all call it and already
branch on ``AdmissionRefused``); the recheck lives there, so one primitive
covers them. Resume: ``priority_resume_order`` is read-only — no repair writes,
no events — and the identity in mode off.
"""
from __future__ import annotations

import pytest

from agent_crew.protocol import TaskRequest
from agent_crew.queue import AdmissionRefused, PriorityDispatchRefused
from tests.unit.alfred405_o01_helpers import binding, harness, set_mode  # noqa: F401

CHANNELS = ("tmux_pane", "api", "claude_p")


ROUTINE = {"safety_or_live_change": False, "broad_architecture_change": False,
           "bounded_routine_fix": True, "human_gate_required": False}


def _enqueue(h, task_id, *, priority, issue, level, task_type="implement"):
    """A real enqueue (with its CEA receipt), so the refusal's ``requeue`` runs
    exactly as on a production row."""
    h.q.enqueue(TaskRequest(task_id, task_type, "x", branch="b", priority=priority,
                            context={"risk_tier": 1, "risk_declaration": ROUTINE,
                                     "repo": "truhojunbot-tech/agent_crew", "issue": issue,
                                     "work_priority": binding(level)}))


def _claim(h, task_id, role="implementer"):
    claimed = h.q.dequeue(role=role)
    assert claimed is not None and claimed.task_id == task_id
    return claimed


# ── item 4 / case 21b: STOP refreshed between claim and record_dispatch ──

@pytest.mark.parametrize("channel", CHANNELS)
def test_case_21b_stop_after_claim_refuses_handoff_and_recovers_row(harness, monkeypatch,
                                                                     channel):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set("agent_crew#7", "ACTIVE", "P1")
    _enqueue(h, "impl-7", priority=2, issue=7, level="P1")
    _claim(h, "impl-7")
    h.set("agent_crew#7", "STOP", "P1")
    h.advance(901)                                     # TTL: next prepare() refetches
    with pytest.raises(AdmissionRefused) as info:
        h.q.record_dispatch("impl-7", channel=channel, agent="codex", target="t")
    exc = info.value
    assert isinstance(exc, PriorityDispatchRefused)
    assert (exc.decision, exc.reason, exc.recovered) == ("refuse", "CLAIM_REFUSED_STOP", True)
    row = h.row("impl-7")
    assert row["status"] == "pending" and row["dispatched_at"] is None
    assert h.events("requeued", "impl-7") or h.row("impl-7")["claim_source"] == ""


def test_dispatch_hold_on_park_after_claim(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set("agent_crew#8", "ACTIVE", "P2")
    _enqueue(h, "impl-8", priority=3, issue=8, level="P2")
    _claim(h, "impl-8")
    h.set("agent_crew#8", "PARK", "P2")
    h.advance(901)
    with pytest.raises(PriorityDispatchRefused) as info:
        h.q.record_dispatch("impl-8", channel="tmux_pane", agent="codex", target="t")
    assert (info.value.decision, info.value.gate.outcome.value) == ("hold", "HELD")
    assert h.row("impl-8")["status"] == "pending"


def test_dispatch_observe_records_would_refuse_and_hands_off(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "observe")
    h.set("agent_crew#7", "ACTIVE", "P1")
    _enqueue(h, "impl-7", priority=2, issue=7, level="P1")
    _claim(h, "impl-7")
    h.set("agent_crew#7", "STOP", "P1")
    h.advance(901)
    h.q.record_dispatch("impl-7", channel="tmux_pane", agent="codex", target="t")
    assert h.row("impl-7")["dispatched_at"] is not None
    assert h.events("would_refuse", "impl-7")[-1]["point"] == "dispatch"


@pytest.mark.parametrize("mode", ["off", "enforce"])
def test_dispatch_allowed_row_hands_off_unchanged(harness, monkeypatch, mode):
    h = harness
    set_mode(monkeypatch, mode)
    h.set("agent_crew#7", "ACTIVE", "P1")
    _enqueue(h, "impl-7", priority=2, issue=7, level="P1")
    _claim(h, "impl-7")
    h.q.record_dispatch("impl-7", channel="tmux_pane", agent="codex", target="t")
    assert h.row("impl-7")["dispatched_at"] is not None
    assert not [e for e in h.events(task_id="impl-7") if e["event"].startswith("would_")]


def test_dispatch_off_ignores_stop(harness, monkeypatch):
    """Mode off: today's behaviour, the resolver is never consulted at D*."""
    h = harness
    set_mode(monkeypatch, "off")
    h.set("agent_crew#7", "STOP", "P1")
    _enqueue(h, "impl-7", priority=2, issue=7, level="P1")
    _claim(h, "impl-7")
    h.q.record_dispatch("impl-7", channel="tmux_pane", agent="codex", target="t")
    assert h.row("impl-7")["dispatched_at"] is not None


def test_dispatch_review_allowed_when_authority_stale(harness, monkeypatch):
    """Item 10: a review/test handoff is never held for missing authority."""
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set("agent_crew#9", "ACTIVE", "P0")
    _enqueue(h, "rv-9", task_type="review", priority=1, issue=9, level="P0")
    _claim(h, "rv-9", role="reviewer")
    h.fail = True
    h.advance(901)                                     # refresh fails → STALE
    h.q.record_dispatch("rv-9", channel="tmux_pane", agent="claude", target="t")
    assert h.row("rv-9")["dispatched_at"] is not None


def test_dispatch_snapshot_fetched_outside_txn_once_per_ttl(harness, monkeypatch):
    """Item 11 fake clock: within the TTL, claim + dispatch reuse one fetch."""
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set("agent_crew#7", "ACTIVE", "P1")
    _enqueue(h, "impl-7", priority=2, issue=7, level="P1")
    from agent_crew import work_priority
    _claim(h, "impl-7")
    h.advance(600)
    h.q.record_dispatch("impl-7", channel="tmux_pane", agent="codex", target="t")
    assert work_priority.SNAPSHOTS.fetches == 1
    h.advance(301)
    h.q.priority_resume_order([h.q.get_task("impl-7"), h.q.get_task("impl-7")])
    assert work_priority.SNAPSHOTS.fetches == 2


# ── item 7: resume ordering (H1-H3), read-only ───────────────────────────

def _resume_rows(h):
    h.set("agent_crew#1", "ACTIVE", "P0")
    h.set("agent_crew#2", "ACTIVE", "P3")
    h.add("a-p3-old", priority=1, issue=2, binding=binding("P0"))     # rebound down
    h.add("b-legacy", priority=3)
    h.add("c-p0", priority=4, issue=1, binding=binding("P3"))          # rebound up
    return [h.q.get_task(t) for t in ("a-p3-old", "b-legacy", "c-p0")]


def test_resume_off_is_identity(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "off")
    rows = _resume_rows(h)
    assert h.q.priority_resume_order(rows) is rows


@pytest.mark.parametrize("mode", ["observe", "enforce"])
def test_case_24_37_resume_orders_by_effective_without_writes(harness, monkeypatch, mode):
    h = harness
    set_mode(monkeypatch, mode)
    rows = _resume_rows(h)
    before = (h.snapshot_columns(), [h.row(r.task_id)["priority"] for r in rows],
              len(h.events()))
    ordered = h.q.priority_resume_order(rows)
    assert [t.task_id for t in ordered] == ["c-p0", "b-legacy", "a-p3-old"]
    after = (h.snapshot_columns(), [h.row(r.task_id)["priority"] for r in rows],
             len(h.events()))
    assert before == after                               # no repair, no event
    assert h.q.last_resume_pass["repairs"] == 0


def test_resume_dict_rows_via_task_id_of(harness, monkeypatch):
    """H3 passes sqlite row dicts; the key function is honoured."""
    h = harness
    set_mode(monkeypatch, "enforce")
    rows = [{"task_id": t.task_id} for t in _resume_rows(h)]
    ordered = h.q.priority_resume_order(rows, lambda r: r["task_id"])
    assert [r["task_id"] for r in ordered] == ["c-p0", "b-legacy", "a-p3-old"]
