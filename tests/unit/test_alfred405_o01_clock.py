"""alfred#405 O01 §6.3 step 1 — gates judge the pinned snapshot at the *actual* clock.

Review of a22f27d8 (P1 FRESH_SNAPSHOT_CLOCK / EXPIRED_PASS):
- a fresh fetch stamps ``fetched_at`` after the read, i.e. later than the
  moment the pass started; that snapshot is fresh, not "negative age" STALE;
- a pass that crosses the TTL mid-scan judges the remaining rows STALE at the
  real clock (pinned snapshot, no refresh under the lock); known STOP stays STOP.
Covered at K1 (dequeue), D* (record_dispatch) and H (resume order).
"""
from __future__ import annotations

import pytest

from agent_crew import work_priority
from agent_crew.protocol import TaskRequest
from agent_crew.queue import PriorityDispatchRefused
from tests.unit.alfred405_o01_helpers import binding, harness, set_mode  # noqa: F401

ROUTINE = {"safety_or_live_change": False, "broad_architecture_change": False,
           "bounded_routine_fix": True, "human_gate_required": False}


def _enqueue(h, task_id, *, issue=1, level="P0", priority=1, task_type="implement"):
    h.q.enqueue(TaskRequest(task_id, task_type, "x", branch="b", priority=priority,
                            context={"risk_tier": 1, "risk_declaration": ROUTINE,
                                     "repo": "truhojunbot-tech/agent_crew", "issue": issue,
                                     "work_priority": binding(level)}))


# ── fresh fetch stamped after the read ──────────────────────────────────

@pytest.mark.parametrize("mode", ["observe", "enforce"])
def test_k1_fresh_fetch_with_post_read_stamp_is_current(harness, monkeypatch, mode):
    h = harness
    set_mode(monkeypatch, mode)
    h.fetch_delay = 1.0
    h.set("agent_crew#1", "ACTIVE", "P0")
    h.add("impl", priority=1, issue=1, binding=binding("P0"))
    assert h.q.dequeue(role="implementer").task_id == "impl"
    assert not [e for e in h.events(task_id="impl")
                if e["event"] in ("claim_held", "would_hold")]


def test_dstar_fresh_fetch_with_post_read_stamp_hands_off(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set("agent_crew#1", "ACTIVE", "P0")
    _enqueue(h, "impl")
    assert h.q.dequeue(role="implementer").task_id == "impl"
    h.fetch_delay = 1.0
    h.advance(901)                                   # D* refetches; stamp is post-read
    h.q.record_dispatch("impl", channel="tmux_pane", agent="codex", target="t")
    assert h.row("impl")["dispatched_at"] is not None


def test_resume_fresh_fetch_with_post_read_stamp_orders_by_current_level(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.fetch_delay = 1.0
    h.set("agent_crew#1", "ACTIVE", "P0")
    h.set("agent_crew#2", "ACTIVE", "P3")
    h.add("a", priority=1, issue=2, binding=binding("P0"))
    h.add("b", priority=4, issue=1, binding=binding("P3"))
    rows = [h.q.get_task("a"), h.q.get_task("b")]
    assert [t.task_id for t in h.q.priority_resume_order(rows)] == ["b", "a"]


# ── the TTL expires during the pass ─────────────────────────────────────

def test_k1_snapshot_expiring_mid_scan_is_stale_at_the_claim(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set("agent_crew#1", "ACTIVE", "P0")
    h.set("agent_crew#2", "ACTIVE", "P1")
    h.add("first", priority=1, issue=1, binding=binding("P0"))
    assert h.q.dequeue(role="implementer").task_id == "first"   # fetch at t
    h.add("impl", priority=2, issue=2, binding=binding("P1"))
    h.advance(899)                                              # age 899 at prepare
    h.tick = 1.0                                                # the scan takes time
    fetches = work_priority.SNAPSHOTS.fetches
    assert h.q.dequeue(role="implementer") is None
    assert h.events("claim_held", "impl")[-1]["reason"] == "CLAIM_HELD_AUTHORITY_STALE"
    assert work_priority.SNAPSHOTS.fetches == fetches           # no refresh under the lock


def test_k1_expiring_mid_scan_keeps_known_stop(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set("agent_crew#1", "ACTIVE", "P0")
    h.set("agent_crew#2", "STOP", "P1")
    h.add("first", priority=1, issue=1, binding=binding("P0"))
    assert h.q.dequeue(role="implementer").task_id == "first"
    h.add("stopped", priority=2, issue=2, binding=binding("P1"))
    h.advance(899)
    h.tick = 1.0
    assert h.q.dequeue(role="implementer") is None
    assert h.events("claim_refused", "stopped")[-1]["reason"] == "CLAIM_REFUSED_STOP"


def test_dstar_snapshot_expiring_before_the_recheck_holds(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set("agent_crew#1", "ACTIVE", "P0")
    _enqueue(h, "impl")
    assert h.q.dequeue(role="implementer").task_id == "impl"
    h.advance(899)
    h.tick = 1.0
    with pytest.raises(PriorityDispatchRefused) as info:
        h.q.record_dispatch("impl", channel="tmux_pane", agent="codex", target="t")
    assert info.value.reason == "CLAIM_HELD_AUTHORITY_STALE"
    assert h.row("impl")["status"] == "pending"


def test_review_expiring_mid_scan_stays_allowed(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set("agent_crew#1", "ACTIVE", "P0")
    h.add("first", priority=1, issue=1, binding=binding("P0"))
    assert h.q.dequeue(role="implementer").task_id == "first"
    h.add("rv", task_type="review", priority=1, issue=1, binding=binding("P0"))
    h.advance(899)
    h.tick = 1.0
    assert h.q.dequeue(role="reviewer").task_id == "rv"
