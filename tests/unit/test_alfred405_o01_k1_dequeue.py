"""alfred#405 O01 §12 item 3 — K1 ``dequeue`` (and K2) under the work_priority resolver.

Design r6 (alfred cecd051a) cases by number. Real ``TaskQueue`` on temp SQLite,
real ``dequeue``; the resolver is the fixture file loaded by path. Mode off is
S1's live mode: the first tests prove it is today's order, byte for byte.
"""
from __future__ import annotations

import json
import math

import pytest

from agent_crew import work_priority
from tests.unit.alfred405_o01_helpers import (  # noqa: F401 — fixture
    NOW, binding, harness, set_mode)

PRIORITY_EVENTS = ("claim_held", "claim_refused", "would_hold", "would_refuse", "would_repair",
                   "would_select_differently", "priority_rebound", "priority_int_repaired",
                   "priority_claim", "priority_repair_cas_miss")


def K(n: int) -> str:
    return f"agent_crew#{n}"


def claim(h, **kw):
    task = h.q.dequeue(**kw)
    return task.task_id if task else None


def priority_events(h) -> list:
    return [e for e in h.events() if e["event"] in PRIORITY_EVENTS]


def _mixed_stage(h):
    """Rows that every non-off mode would reorder or hold."""
    h.set(K(1), "ACTIVE", "P0")
    h.set(K(2), "PARK", "P1")
    h.set(K(3), "STOP", "P2")
    h.set(K(4), "ACTIVE", "P4")
    h.set(K(5), "DEFER", "UNKNOWN")
    h.add("a-promoted", priority=5, issue=1, binding=binding("P4"))
    h.add("b-park", priority=1, issue=2)
    h.add("c-stop", priority=2, issue=3)
    h.add("d-demoted", priority=1, issue=4, binding=binding("P0"))
    h.add("e-nokey", priority=3)
    h.add("f-defer", priority=2, issue=5)
    h.add("g-forged", priority=1, issue=1, binding=binding("P0", inherited_from="nope"))
    h.add("h-old", priority=3, issue=4)


# ── S1: mode off is today's behaviour ─────────────────────────────────────

@pytest.mark.parametrize("unset_resolver", [False, True])
def test_off_mode_claim_order_is_todays_order(harness, monkeypatch, unset_resolver):
    h = harness
    if unset_resolver:
        monkeypatch.delenv(work_priority.RESOLVER_PATH_ENV)
    _mixed_stage(h)
    rows = {tid: h.row(tid) for tid in ("a-promoted", "b-park", "c-stop", "d-demoted",
                                       "e-nokey", "f-defer", "g-forged", "h-old")}
    expected = [tid for tid, _ in sorted(rows.items(),
                                         key=lambda kv: (kv[1]["priority"], kv[1]["created_at"]))]
    before = h.snapshot_columns()
    got = [claim(h, role="implementer") for _ in range(len(rows))]
    assert got == expected
    assert claim(h, role="implementer") is None
    assert priority_events(h) == []
    assert {tid: h.row(tid)["priority"] for tid in rows} == {t: r["priority"] for t, r in rows.items()}
    assert h.snapshot_columns() == before
    assert h.q.last_priority_pass is None
    assert work_priority.SNAPSHOTS.fetches == 0   # no #44 read at all in off


def test_off_mode_override_and_review_stages_are_todays_order(harness):
    h = harness
    _mixed_stage(h)
    h.add("ov-low", priority=4, issue=1, agent_override="codex")
    h.add("ov-high", priority=2, issue=2, agent_override="codex")
    h.add("rv-1", task_type="review", priority=3, issue=1, binding=binding("P0"))
    h.add("rv-2", task_type="review", priority=2, issue=3)
    assert claim(h, agent="codex", role="implementer") == "ov-high"
    assert claim(h, agent="codex", role="implementer") == "ov-low"
    assert claim(h, role="reviewer") == "rv-2"
    assert claim(h, role="reviewer") == "rv-1"
    assert priority_events(h) == []


def test_off_mode_discuss_claim_is_todays_order(harness):
    h = harness
    h.add("d1", task_type="discuss", priority=3, agent="claude")
    h.add("d2", task_type="discuss", priority=1, agent="claude")
    assert h.q.dequeue_discuss_for_agent("claude").task_id == "d2"
    assert priority_events(h) == []


def test_mode_parse_unset_off_unknown_fails_closed():
    assert work_priority.resolver_mode({}) == "off"
    assert work_priority.resolver_mode({work_priority.MODE_ENV: " OFF "}) == "off"
    assert work_priority.resolver_mode({work_priority.MODE_ENV: "observe"}) == "observe"
    assert work_priority.resolver_mode({work_priority.MODE_ENV: "enfroce"}) == "enforce"


# ── §11 cases at K1 (S4 enforce unless stated) ────────────────────────────

def test_case_2_priority_unknown_allowed_at_bound_int(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set(K(1), "ACTIVE", "UNKNOWN")
    h.add("t", priority=3, issue=1)
    assert claim(h, role="implementer") == "t"
    assert h.row("t")["priority"] == 3


def test_case_3_park_holds_implement_review_allowed_tail_claimed(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set(K(1), "PARK", "P0")
    h.set(K(2), "ACTIVE", "P3")
    h.add("impl-park", priority=1, issue=1)
    h.add("impl-ok", priority=4, issue=2)
    h.add("rv-park", task_type="review", priority=1, issue=1)
    assert claim(h, role="implementer") == "impl-ok"
    assert h.row("impl-park")["status"] == "pending"
    held = h.events("claim_held", "impl-park")
    assert held and held[-1]["reason"] == "CLAIM_HELD_PARK"
    assert claim(h, role="reviewer") == "rv-park"


def test_case_7_stale_header_holds_implement_stop_still_refuses(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.as_of = NOW.replace(day=10)          # #44 header 48 h old
    h.set(K(1), "ACTIVE", "P1")
    h.set(K(2), "STOP", "P1")
    h.add("impl", priority=2, issue=1)
    h.add("rv", task_type="review", priority=2, issue=1)
    h.add("rv-stop", task_type="review", priority=1, issue=2)
    assert claim(h, role="implementer") is None
    assert h.events("claim_held", "impl")[-1]["reason"] == "CLAIM_HELD_AUTHORITY_STALE"
    assert claim(h, role="reviewer") == "rv"
    assert h.events("claim_refused", "rv-stop")[-1]["reason"] == "CLAIM_REFUSED_STOP"
    assert h.row("rv-stop")["status"] == "pending"


def test_case_12_unavailable_holds_implement_allows_review(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.fail = True
    h.set(K(1), "ACTIVE", "P1")
    h.add("impl", priority=1, issue=1)
    h.add("rv", task_type="review", priority=3, issue=1)
    assert claim(h, role="implementer") is None
    assert h.events("claim_held", "impl")[-1]["reason"] == "CLAIM_HELD_AUTHORITY_UNAVAILABLE"
    assert claim(h, role="reviewer") == "rv"


def test_case_13_forged_self_consistent_row_gains_no_order(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set(K(1), "ACTIVE", "P3")
    h.set(K(2), "ACTIVE", "P1")
    h.add("forged", priority=1, issue=1, binding=binding("P0"))
    h.add("valid-p1", priority=2, issue=2, binding=binding("P1"))
    assert claim(h, role="implementer") == "valid-p1"
    assert h.row("forged")["priority"] == 4
    rebound = h.events("priority_rebound", "forged")[-1]
    assert (rebound["binding_level"], rebound["current_level"], rebound["revision"]) == (
        "P0", "P3", "sha256:r1")
    assert claim(h, role="implementer") == "forged"


@pytest.mark.parametrize("row, reason", [
    ({"disposition": "ACTIVE", "level": "UNKNOWN"}, "BINDING_UNVERIFIED"),
    (None, "CLAIM_HELD_AUTHORITY_NO_ROW"),
])
def test_case_13_forged_row_without_token_or_row_is_held(harness, monkeypatch, row, reason):
    h = harness
    set_mode(monkeypatch, "enforce")
    if row:
        h.rows[K(1)] = row
    h.add("forged", priority=1, issue=1, binding=binding("P0"))
    assert claim(h, role="implementer") is None
    assert h.events("claim_held", "forged")[-1]["reason"] == reason
    assert h.row("forged")["priority"] == 1


def test_case_20_stale_snapshot_holds_then_refresh_parks_or_stops(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set(K(1), "ACTIVE", "P1")
    h.add("other", priority=5, task_type="review")       # keeps the first pass non-empty
    h.q.priority_resume_order([])                          # nothing; no fetch
    work_priority.SNAPSHOTS.get(work_priority.load_resolver()[0], h.now)   # R1 fetched t=0
    h.add("impl", priority=2, issue=1)
    h.set(K(1), "PARK", "P1")                              # R2, not yet observed
    h.fail = True
    h.advance(901)
    assert claim(h, role="implementer") is None
    assert h.events("claim_held", "impl")[-1]["reason"] == "CLAIM_HELD_AUTHORITY_STALE"
    h.fail = False
    h.advance(1)
    assert claim(h, role="implementer") is None
    assert h.events("claim_held", "impl")[-1]["reason"] == "CLAIM_HELD_PARK"
    h.set(K(1), "STOP", "P1")
    h.advance(901)
    assert claim(h, role="implementer") is None
    assert h.events("claim_refused", "impl")[-1]["reason"] == "CLAIM_REFUSED_STOP"
    assert h.row("impl")["status"] == "pending"


def test_case_21b_stop_head_refused_other_key_claimed_same_call(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set(K(1), "STOP", "P0")
    h.set(K(2), "ACTIVE", "P2")
    h.add("head", priority=1, issue=1)
    h.add("behind", priority=3, issue=2)
    assert claim(h, role="implementer") == "behind"
    assert h.events("claim_refused", "head")[-1]["reason"] == "CLAIM_REFUSED_STOP"
    assert h.row("head")["status"] == "pending"


def test_case_25_park_defer_heads_held_then_released(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set(K(1), "PARK", "UNKNOWN")
    h.set(K(2), "DEFER", "UNKNOWN")
    h.set(K(3), "ACTIVE", "P2")
    h.add("park", priority=1, issue=1)
    h.add("defer", priority=1, issue=2)
    h.add("p2", priority=3, issue=3)
    assert claim(h, role="implementer") == "p2"
    assert {e["reason"] for e in h.events("claim_held")} == {"CLAIM_HELD_PARK", "CLAIM_HELD_DEFER"}
    assert (h.row("park")["status"], h.row("defer")["status"]) == ("pending", "pending")
    h.set(K(1), "ACTIVE", "UNKNOWN")
    h.set(K(2), "ACTIVE", "UNKNOWN")
    h.advance(901)
    assert claim(h, role="implementer") == "park"
    assert claim(h, role="implementer") == "defer"
    assert (h.row("park")["priority"], h.row("defer")["priority"]) == (1, 1)


@pytest.mark.parametrize("held", [32, 96])
def test_case_27_eligible_row_behind_held_pages_claimed_same_call(harness, monkeypatch, held):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set(K(1), "PARK", "P0")
    h.set(K(2), "ACTIVE", "P4")
    for i in range(held):
        h.add(f"held-{i:03d}", priority=1, issue=1)
    h.add("tail-1", priority=5, issue=2)
    h.add("tail-2", priority=5, issue=2)
    assert claim(h, role="implementer") == "tail-1"
    stats = h.q.last_priority_pass
    assert stats["n"] == held + 2 and stats["evaluations"] == held + 2
    assert stats["pages"] == math.ceil((held + 2) / 32) + (1 if (held + 2) % 32 == 0 else 0)
    assert claim(h, role="implementer") == "tail-2"    # progresses, never only the prefix
    assert claim(h, role="implementer") is None
    assert all(h.row(f"held-{i:03d}")["status"] == "pending" for i in range(held))


def test_case_28_stage_continuation_role_and_page_boundaries(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set(K(1), "PARK", "P0")
    h.set(K(2), "ACTIVE", "P3")
    h.set(K(3), "ACTIVE", "P0")
    for i in range(40):                                    # > 32 held overrides
        h.add(f"ov-held-{i:02d}", priority=1, issue=1, agent_override="codex")
    h.add("decoy-other-agent", priority=1, issue=3, agent_override="claude")
    h.add("decoy-role", task_type="review", priority=1, issue=3)
    h.add("decoy-deferred", priority=1, issue=3, push_refusal_reason="codex_capacity",
          push_not_before=9e12)
    for i in range(33):                                    # default stage, P3 prefix
        h.add(f"dflt-{i:02d}", priority=4, issue=2)
    h.add("dflt-promoted", priority=5, issue=3)            # page 2 of the default stage
    assert claim(h, agent="codex", role="implementer") == "dflt-promoted"
    stats = h.q.last_priority_pass
    assert stats["evaluations"] <= stats["n"]
    assert h.row("dflt-promoted")["priority"] == 1
    for decoy in ("decoy-other-agent", "decoy-role", "decoy-deferred"):
        assert h.row(decoy)["status"] == "pending"
    h.add("late", priority=1, issue=3)                     # concurrent insert: next call
    assert claim(h, agent="codex", role="implementer") == "late"


def test_case_28_independent_only_never_falls_through(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set(K(1), "STOP", "P0")
    h.set(K(2), "ACTIVE", "P1")
    bound = {"provider": "chatgpt"}
    for i in range(33):
        h.add(f"bound-{i:02d}", task_type="review", priority=1, issue=1,
              agent_override="chatgpt", independent_review_binding=bound)
    h.add("unbound", task_type="review", priority=1, issue=2)
    assert claim(h, agent="chatgpt", role="reviewer", independent_review_only=True) is None
    h.add("bound-ok", task_type="review", priority=5, issue=2, agent_override="chatgpt",
          independent_review_binding=bound)
    assert claim(h, agent="chatgpt", role="reviewer", independent_review_only=True) == "bound-ok"
    assert h.row("unbound")["status"] == "pending"


def _case_34(h):
    h.set(K(1), "ACTIVE", "P0")
    h.set(K(2), "ACTIVE", "P1")
    h.add("B", priority=2, issue=2, binding=binding("P1"))
    for i in range(40):
        h.add(f"p1-{i:02d}", priority=2, issue=2, binding=binding("P1"))
    h.add("A", priority=5, issue=1, binding=binding("P4"))


@pytest.mark.parametrize("mode", ["off", "observe", "enforce"])
def test_case_34_promoted_row_behind_valid_prefix(harness, monkeypatch, mode):
    h = harness
    set_mode(monkeypatch, mode)
    _case_34(h)
    before = h.snapshot_columns()
    got = claim(h, role="implementer")
    if mode == "enforce":
        assert got == "A"
        assert h.row("A")["priority"] == 1
        assert h.events("priority_rebound", "A")[-1]["current_level"] == "P0"
    else:
        assert got == "B"
        assert h.row("A")["priority"] == 5
    if mode == "observe":
        diff = h.events("would_select_differently")[-1]
        assert (diff["stored_winner"], diff["effective_winner"]) == ("B", "A")
        assert h.events("would_repair", "A")
        assert not h.events("priority_rebound") and not h.events("priority_int_repaired")
    if mode == "off":
        assert priority_events(h) == []
    assert h.snapshot_columns() == before                  # role/stage/binding untouched
    assert all(h.row(f"p1-{i:02d}")["status"] == "pending" for i in range(40))


def test_case_35_sustained_arrivals_never_displace_promoted_row(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    _case_34(h)
    got = []
    for i in range(10):
        h.add(f"arrival-{i}", priority=2, issue=2, binding=binding("P1"))
        got.append(claim(h, role="implementer"))
    assert got == ["A", "B"] + [f"p1-{i:02d}" for i in range(8)]


def test_case_36_matching_level_wrong_int_and_demotion(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set(K(1), "ACTIVE", "P0")
    h.set(K(2), "ACTIVE", "P2")
    h.add("D", priority=3, issue=2, binding=binding("P2"))
    h.add("C", priority=4, issue=1, binding=binding("P0"))
    assert claim(h, role="implementer") == "C"
    repaired = h.events("priority_int_repaired", "C")[-1]
    assert (repaired["stored_int"], repaired["effective_int"]) == (4, 1)
    # Variant: #44 demotes E (stored 1, now P3) while F is P1 int 2.
    h.set(K(3), "ACTIVE", "P3")
    h.set(K(4), "ACTIVE", "P1")
    h.add("E", priority=1, issue=3, binding=binding("P0"))
    h.add("F", priority=2, issue=4, binding=binding("P1"))
    h.advance(901)
    assert claim(h, role="implementer") == "F"
    assert h.row("E")["priority"] == 4


@pytest.mark.parametrize("mode", ["observe", "enforce"])
def test_case_37_held_promoted_row_override_stage_and_scope(harness, monkeypatch, mode):
    h = harness
    set_mode(monkeypatch, mode)
    h.set(K(1), "PARK", "P0")
    h.set(K(2), "ACTIVE", "P0")
    h.set(K(3), "ACTIVE", "P1")
    h.set(K(9), "ACTIVE", "P0")
    h.add("other-key-parent", priority=3, issue=8, status="completed")
    h.add("A", priority=5, issue=1, agent_override="codex")
    h.add("A2", priority=5, issue=2, agent_override="codex")
    h.add("scope-bad", priority=5, issue=9, agent_override="codex",
          binding=binding("P0", inherited_from="other-key-parent"))
    h.add("dflt-p1", priority=2, issue=3)
    got = claim(h, agent="codex", role="implementer")
    if mode == "enforce":
        assert got == "A2"
        assert h.row("A")["status"] == "pending" and h.row("A")["priority"] == 1
        assert h.events("claim_held", "A")[-1]["reason"] == "CLAIM_HELD_PARK"
    else:
        assert got == "A"                                  # stored order, nothing held
        assert h.row("A")["priority"] == 5
    assert h.row("scope-bad")["priority"] == 5             # never repaired
    held = "claim_held" if mode == "enforce" else "would_hold"
    assert h.events(held, "scope-bad")[-1]["reason"] == "TARGET_BINDING_UNVERIFIED"
    assert h.row("dflt-p1")["status"] == "pending"         # default stage not consulted


def _case_38(h, root_binding):
    h.set(K(9), "ACTIVE", "UNKNOWN")
    h.set(K(10), "ACTIVE", "UNKNOWN")
    h.add("R0", priority=4, issue=9, binding=root_binding, status="completed")
    h.add("Rv", task_type="review", priority=1, issue=9, binding=binding("P0", inherited_from="R0"))
    h.add("Q", task_type="review", priority=2, issue=10, binding=binding("UNKNOWN"))


@pytest.mark.parametrize("mode", ["observe", "enforce"])
def test_case_38_root_fallback(harness, monkeypatch, mode):
    h = harness
    set_mode(monkeypatch, mode)
    _case_38(h, binding("UNKNOWN"))
    first, second = claim(h, role="reviewer"), claim(h, role="reviewer")
    if mode == "enforce":
        assert (first, second) == ("Q", "Rv")
        ev = h.events("priority_int_repaired", "Rv")[-1]
        assert (ev["order"], ev["order_detail"], ev["stored_int"], ev["effective_int"]) == (
            "ORDER_ROOT_FALLBACK", "R0", 1, 4)
    else:
        assert (first, second) == ("Rv", "Q")
        assert h.events("would_repair", "Rv")[-1]["order"] == "ORDER_ROOT_FALLBACK"
        diff = h.events("would_select_differently")[0]
        assert (diff["stored_winner"], diff["effective_winner"]) == ("Rv", "Q")
        assert h.row("Rv")["priority"] == 1


@pytest.mark.parametrize("variant", ["root-claims-level", "missing-link", "over-16-hops"])
def test_case_38_control_no_valid_root_orders_at_stored_int(harness, monkeypatch, variant):
    h = harness
    set_mode(monkeypatch, "enforce")
    if variant == "root-claims-level":
        _case_38(h, binding("P1"))
    else:
        h.set(K(9), "ACTIVE", "UNKNOWN")
        h.set(K(10), "ACTIVE", "UNKNOWN")
        parent = "gone"
        if variant == "over-16-hops":
            parent = "hop-0"
            for i in range(17):
                h.add(f"hop-{i}", task_type="review", priority=3, issue=9, status="completed",
                      binding=binding("P0", inherited_from=f"hop-{i + 1}"))
        h.add("Rv", task_type="review", priority=1, issue=9,
              binding=binding("P0", inherited_from=parent))
        h.add("Q", task_type="review", priority=2, issue=10, binding=binding("UNKNOWN"))
    assert claim(h, role="reviewer") == "Rv"
    assert h.row("Rv")["priority"] == 1
    assert not h.events("priority_int_repaired", "Rv")


def test_case_38_implement_variant_is_held_not_reordered(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set(K(9), "ACTIVE", "UNKNOWN")
    h.add("R0", priority=4, issue=9, binding=binding("UNKNOWN"), status="completed")
    h.add("Iv", priority=1, issue=9, binding=binding("P0", inherited_from="R0"))
    assert claim(h, role="implementer") is None
    assert h.events("claim_held", "Iv")[-1]["reason"] == "BINDING_UNVERIFIED"
    assert h.row("Iv")["priority"] == 1


def test_k2_discuss_enforce_orders_by_effective_int(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set(K(1), "ACTIVE", "P0")
    h.add("d-nokey", task_type="discuss", priority=2, agent="claude")
    h.add("d-promoted", task_type="discuss", priority=5, issue=1, agent="claude")
    assert h.q.dequeue_discuss_for_agent("claude").task_id == "d-promoted"


# ── §12 item 3 cost acceptance: measured, not targets ─────────────────────

@pytest.mark.parametrize("n", [32, 96, 500])
@pytest.mark.parametrize("mode", ["observe", "enforce"])
def test_cost_measurement(harness, monkeypatch, mode, n, capsys):
    """(i) observe: read-only selection over N review rows that all take the
    branch (2) root fallback; (ii) enforce: N implement rows, every one
    mismatched (#44 P0, stored 5), so the claim transaction writes N repairs
    plus their events. Numbers are printed as measurements; only the
    structural bounds (evaluations <= N, pages of 32, N repairs) are asserted."""
    h = harness
    set_mode(monkeypatch, mode)
    if mode == "observe":
        h.set(K(9), "ACTIVE", "UNKNOWN")
        h.add("root", priority=4, issue=9, binding=binding("UNKNOWN"), status="completed")
        for i in range(n):
            h.add(f"r{i:03d}", task_type="review", priority=1, issue=9,
                  binding=binding("P0", inherited_from="root"))
        assert claim(h, role="reviewer") == "r000"
    else:
        h.set(K(1), "ACTIVE", "P0")
        for i in range(n):
            h.add(f"i{i:03d}", priority=5, issue=1, binding=binding("P0"))
        assert claim(h, role="implementer") == "i000"
    stats = h.q.last_priority_pass
    assert stats["n"] == n and stats["evaluations"] == n
    assert stats["pages"] == n // 32 + 1
    if mode == "enforce":
        assert stats["repairs"] == n
        assert len(h.events("priority_int_repaired")) == n
    else:
        assert stats["repairs"] == 0
        assert len(h.events("would_repair")) == n
        assert h.row("r001")["priority"] == 1
    with capsys.disabled():
        print("\nALFRED405_COST " + json.dumps({
            "mode": mode, "N": n, "evaluations": stats["evaluations"],
            "pages": stats["pages"], "branch2_root_lookups": stats["root_lookups"],
            "scope_parent_lookups": stats["scope_lookups"],
            "repairs": stats["repairs"], "events": stats["events"],
            "claim_txn_ms": round(stats["txn_s"] * 1000, 2)}))
