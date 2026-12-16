"""alfred#405 O01 K2 ``dequeue_discuss_for_agent`` — scope and bound (review of a22f27d8).

- Issue-free discuss (design r6 §3.2) is unchanged in every mode: same row,
  no events, no repairs.
- Issue-bearing discuss is ordered by ``effective_int`` when mode != off.
- Today's predicates are kept: ``context.agent`` and the push/capacity deferral.
- The non-off pass reads keyset pages of ``PAGE_SIZE`` with ``json_extract``
  columns, not every row's full context (§6.3 step 2) — shown by counting
  pages and by the statement trace.
"""
from __future__ import annotations

import time

import pytest

from tests.unit.alfred405_o01_helpers import binding, harness, set_mode  # noqa: F401


def _issue_free(h):
    h.add("d-old-p3", task_type="discuss", priority=3, agent="claude")
    h.add("d-p2", task_type="discuss", priority=2, agent="claude")
    h.add("d-other", task_type="discuss", priority=1, agent="codex")
    h.add("d-p2-late", task_type="discuss", priority=2, agent="claude")


@pytest.mark.parametrize("mode", ["off", "observe", "enforce"])
def test_issue_free_discuss_unchanged(harness, monkeypatch, mode):
    h = harness
    set_mode(monkeypatch, mode)
    _issue_free(h)
    order = [h.q.dequeue_discuss_for_agent("claude").task_id for _ in range(3)]
    assert order == ["d-p2", "d-p2-late", "d-old-p3"]
    assert h.q.dequeue_discuss_for_agent("claude") is None
    assert [h.row(t)["priority"] for t in ("d-old-p3", "d-p2", "d-p2-late")] == [3, 2, 2]
    assert not [e for e in h.events() if e["event"].startswith(("would_", "claim_", "priority_"))]


@pytest.mark.parametrize("mode", ["observe", "enforce"])
def test_deferred_discuss_still_skipped(harness, monkeypatch, mode):
    h = harness
    set_mode(monkeypatch, mode)
    h.add("d-deferred", task_type="discuss", priority=1, agent="claude",
          push_refusal_reason="codex_capacity", push_not_before=time.time() + 600)
    h.add("d-ready", task_type="discuss", priority=3, agent="claude")
    assert h.q.dequeue_discuss_for_agent("claude").task_id == "d-ready"
    h.add("d-pane", task_type="discuss", priority=1, agent="claude",
          push_not_before=time.time() + 600)
    assert h.q.dequeue_discuss_for_agent("claude", skip_deferred=True) is None


def test_issue_bearing_discuss_enforce_by_effective(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set("agent_crew#1", "ACTIVE", "P0")
    h.add("d-nokey", task_type="discuss", priority=2, agent="claude")
    h.add("d-promoted", task_type="discuss", priority=5, issue=1, agent="claude")
    assert h.q.dequeue_discuss_for_agent("claude").task_id == "d-promoted"


@pytest.mark.parametrize("mode", ["observe", "enforce"])
def test_k2_pass_is_paged_without_full_context_reads(harness, monkeypatch, mode):
    h = harness
    set_mode(monkeypatch, mode)
    h.set("agent_crew#1", "ACTIVE", "P1")
    for i in range(96):
        h.add(f"d{i:03d}", task_type="discuss", priority=2, issue=1, agent="claude",
              filler="x" * 2000)
    statements = []
    real_connect = h.q._connect

    def traced():
        conn = real_connect()
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(h.q, "_connect", traced)
    assert h.q.dequeue_discuss_for_agent("claude") is not None
    assert h.q.last_priority_pass["pages"] == 4
    scans = [s for s in statements if "task_type = 'discuss'" in s]
    assert scans and all(f"LIMIT {32}" in s or "LIMIT 1" in s for s in scans), scans
    assert not [s for s in scans if s.lstrip().upper().startswith("SELECT *")
                and "LIMIT" not in s.upper()], scans
