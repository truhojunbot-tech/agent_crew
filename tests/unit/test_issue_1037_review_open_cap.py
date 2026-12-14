"""#1037: per-provider open-review cap.

All reviews on a crew share one reviewer session (8114: one ChatGPT thread).
Nothing limited how many were open at once, so a burst of auto-enqueued
reviews queued behind it until the 43200 s timeout (11-18: 5 timed_out, 18
cancelled in 24 h). ``AGENT_CREW_REVIEW_OPEN_CAP`` parks the excess in the
#1033 ``waiting_pool`` state under ``REVIEW_OPEN_CAP`` and resumes FIFO,
exactly once, when a review of that provider reaches a terminal state.
"""

import logging
import time

import pytest
from fastapi.testclient import TestClient

from agent_crew import pool_signal
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.unit.test_issue_1033_pool_hold import (  # noqa: F401 (notices: fixture)
    _events, _signal, _state, _wait, notices)

ROLES = {"implementer": "claude", "reviewer": "codex", "tester": "script"}
CAP = pool_signal.REVIEW_OPEN_CAP_REASON


def _review(queue, task_id, *, auto=True, agent_override=None, priority=3, branch="main"):
    ctx = {"risk_tier": 1}
    if auto:
        ctx["prev_task_id"] = f"impl-{task_id}"
    if agent_override:
        ctx["agent_override"] = agent_override
    queue.enqueue(TaskRequest(task_id, "review", f"review {task_id}", branch=branch,
                              priority=priority, project="agent_crew", context=ctx))
    time.sleep(0.005)   # distinct created_at: FIFO is by creation order
    return task_id


def _statuses(queue, *ids):
    return [queue.get_task_status(t) for t in ids]


def _cap_app(tmp_path, monkeypatch, cap, roles=ROLES, *, loop=False):
    """App with the cap set. ``loop=False`` keeps the dispatcher loop off so a
    test drives ``app.state.apply_review_open_cap()`` itself (the sweep needs
    the started app for its queue); ``loop=True`` runs the real tick."""
    if cap is not None:
        monkeypatch.setenv(pool_signal.REVIEW_OPEN_CAP_ENV, str(cap))
    else:
        monkeypatch.delenv(pool_signal.REVIEW_OPEN_CAP_ENV, raising=False)
    _signal(tmp_path, monkeypatch, "open")
    # Same app as test_issue_1033_pool_hold._app, but the dispatcher switch is
    # read inside create_app, so it has to be set before the app is built.
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1" if loop else "0")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "0.02")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    app = create_app(queue._db_path, state_path=_state(tmp_path, roles), project="agent_crew",
                     pane_map={}, watchdog_disabled=True, anomaly_disabled=True)
    dispatched = []

    async def fake_dispatch(task, role, **kw):
        dispatched.append(task.task_id)

    app.state.dispatch_task = fake_dispatch
    return app, queue, dispatched


# ── env parsing (same idiom as claude_cloud.cloud_max_concurrency) ─────────

def test_unset_or_empty_cap_is_no_cap(monkeypatch):
    monkeypatch.delenv(pool_signal.REVIEW_OPEN_CAP_ENV, raising=False)
    assert pool_signal.review_open_cap() is None
    monkeypatch.setenv(pool_signal.REVIEW_OPEN_CAP_ENV, "  ")
    assert pool_signal.review_open_cap() is None


def test_valid_cap_parses(monkeypatch):
    monkeypatch.setenv(pool_signal.REVIEW_OPEN_CAP_ENV, " 2 ")
    assert pool_signal.review_open_cap() == 2


@pytest.mark.parametrize("raw", ["abc", "0", "-3", "1.5"])
def test_bad_cap_logs_and_falls_back_to_no_cap(monkeypatch, caplog, raw):
    monkeypatch.setenv(pool_signal.REVIEW_OPEN_CAP_ENV, raw)
    with caplog.at_level(logging.WARNING, logger="agent_crew.pool_signal"):
        assert pool_signal.review_open_cap() is None
    assert any(pool_signal.REVIEW_OPEN_CAP_ENV in r.getMessage() for r in caplog.records)


# ── sweep: park over the cap ──────────────────────────────────────────────

def test_cap_2_with_3_auto_reviews_parks_one_with_one_notice(tmp_path, monkeypatch, notices):
    app, queue, _ = _cap_app(tmp_path, monkeypatch, 2)
    with TestClient(app):
        r1, r2, r3 = (_review(queue, f"review-{i}") for i in (1, 2, 3))
        out = app.state.apply_review_open_cap()
        assert out["cap"] == 2 and out["parked"] == [r3] and out["resumed"] == []
        assert _statuses(queue, r1, r2, r3) == ["pending", "pending", "waiting_pool"]
        parked = _events(queue, r3, "pool_hold_parked")
        assert len(parked) == 1
        assert parked[0]["code"] == CAP and parked[0]["pool"] == "codex"
        assert parked[0]["rule"] == pool_signal.REVIEW_OPEN_CAP_RULE
        assert "codex open reviews 3 > cap 2" in parked[0]["reason"]
        assert len(notices) == 1 and notices[0][:2] == (r3, "review_open_cap_parked")
        assert CAP in notices[0][2]
        # Idempotent: a second sweep neither parks more nor re-notices.
        assert app.state.apply_review_open_cap() == {"cap": 2, "parked": [], "resumed": []}
        assert len(notices) == 1 and len(_events(queue, r3, "pool_hold_parked")) == 1


def test_unset_cap_is_unchanged_behaviour(tmp_path, monkeypatch, notices):
    app, queue, _ = _cap_app(tmp_path, monkeypatch, None)
    with TestClient(app):
        ids = [_review(queue, f"review-{i}") for i in range(1, 6)]
        assert app.state.apply_review_open_cap() == {"cap": None, "parked": [], "resumed": []}
        assert _statuses(queue, *ids) == ["pending"] * 5
        assert notices == []


def test_manual_review_is_counted_but_never_parked(tmp_path, monkeypatch, notices):
    app, queue, _ = _cap_app(tmp_path, monkeypatch, 1)
    with TestClient(app):
        manual = _review(queue, "review-manual", auto=False)
        auto = _review(queue, "review-auto")
        # 2 open > cap 1: the manual row holds its place, the auto row parks.
        assert app.state.apply_review_open_cap()["parked"] == [auto]
        assert _statuses(queue, manual, auto) == ["pending", "waiting_pool"]
        # Only manual rows over the cap: nothing to park, and nothing fails.
        _review(queue, "review-manual-2", auto=False, branch="feature/other")
        assert app.state.apply_review_open_cap()["parked"] == []


def test_only_the_named_provider_is_counted(tmp_path, monkeypatch, notices):
    app, queue, _ = _cap_app(tmp_path, monkeypatch, 2)
    with TestClient(app):
        codex = [_review(queue, f"review-codex-{i}") for i in (1, 2)]
        other = [_review(queue, f"review-claude-{i}", agent_override="claude") for i in (1, 2, 3)]
        out = app.state.apply_review_open_cap()
        # codex: 2 open, at the cap, none parked. claude: 3 open, newest parked.
        assert out["parked"] == [other[2]]
        assert _statuses(queue, *codex) == ["pending", "pending"]
        assert _statuses(queue, *other) == ["pending", "pending", "waiting_pool"]
        assert _events(queue, other[2], "pool_hold_parked")[0]["pool"] == "claude"


# ── sweep: resume FIFO, exactly once ──────────────────────────────────────

def test_terminal_review_resumes_the_parked_one_exactly_once(tmp_path, monkeypatch, notices):
    app, queue, _ = _cap_app(tmp_path, monkeypatch, 2)
    with TestClient(app):
        r1, r2, r3 = (_review(queue, f"review-{i}") for i in (1, 2, 3))
        assert app.state.apply_review_open_cap()["parked"] == [r3]
        assert queue.cancel(r1)   # one review of the provider reaches a terminal state
        out = app.state.apply_review_open_cap()
        assert out == {"cap": 2, "parked": [], "resumed": [r3]}
        assert _statuses(queue, r2, r3) == ["pending", "pending"]
        resumed = _events(queue, r3, "pool_hold_resumed")
        assert len(resumed) == 1 and resumed[0]["rule"] == pool_signal.REVIEW_OPEN_CAP_RULE
        assert "codex open reviews 1 < cap 2" in resumed[0]["reason"]
        # Exactly once: nothing left to resume, nothing re-parked.
        assert app.state.apply_review_open_cap() == {"cap": 2, "parked": [], "resumed": []}
        assert len(_events(queue, r3, "pool_hold_resumed")) == 1
        assert len(_events(queue, r3, "pool_hold_parked")) == 1


def test_resume_is_fifo_oldest_parked_first(tmp_path, monkeypatch, notices):
    app, queue, _ = _cap_app(tmp_path, monkeypatch, 1)
    with TestClient(app):
        r1, r2, r3 = (_review(queue, f"review-{i}") for i in (1, 2, 3))
        assert app.state.apply_review_open_cap()["parked"] == [r3, r2]
        assert _statuses(queue, r1, r2, r3) == ["pending", "waiting_pool", "waiting_pool"]
        assert queue.cancel(r1)
        assert app.state.apply_review_open_cap()["resumed"] == [r2]
        assert _statuses(queue, r2, r3) == ["pending", "waiting_pool"]
        assert queue.cancel(r2)
        assert app.state.apply_review_open_cap()["resumed"] == [r3]
        assert _statuses(queue, r3) == ["pending"]


def test_resume_counts_only_the_same_provider(tmp_path, monkeypatch, notices):
    app, queue, _ = _cap_app(tmp_path, monkeypatch, 1)
    with TestClient(app):
        codex1, codex2 = _review(queue, "review-codex-1"), _review(queue, "review-codex-2")
        gem1 = _review(queue, "review-claude-1", agent_override="claude")
        assert app.state.apply_review_open_cap()["parked"] == [codex2]
        assert queue.cancel(gem1)   # another provider's terminal state frees nothing here
        assert app.state.apply_review_open_cap()["resumed"] == []
        assert _statuses(queue, codex1, codex2) == ["pending", "waiting_pool"]


# ── #1033 pool hold on the same row still wins ────────────────────────────

def test_pool_hold_park_is_not_resumed_by_the_cap(tmp_path, monkeypatch, notices):
    app, queue, _ = _cap_app(tmp_path, monkeypatch, 2)
    with TestClient(app):
        held = _review(queue, "review-held")
        assert queue.park_pool_hold(held, reason="hold slow projection", rule="hold",
                                    code="POOL_HOLD", pool="claude")
        # Plenty of room under the cap, yet the POOL_HOLD park is not ours to lift.
        assert app.state.apply_review_open_cap() == {"cap": 2, "parked": [], "resumed": []}
        assert queue.get_task_status(held) == "waiting_pool"
        assert _events(queue, held, "pool_hold_resumed") == []


def test_pool_sweep_does_not_resume_a_cap_park(tmp_path, monkeypatch, notices):
    app, queue, _ = _cap_app(tmp_path, monkeypatch, 1)
    with TestClient(app):
        r1, r2 = _review(queue, "review-1"), _review(queue, "review-2")
        assert app.state.apply_review_open_cap()["parked"] == [r2]
        # The Claude pool signal is OPEN; before #1037 the pool sweep resumed
        # every waiting_pool row under the Claude pool. The cap park stays.
        out = app.state.apply_pool_signal()
        assert out["rule"] == "open" and out["resumed"] == []
        assert queue.get_task_status(r2) == "waiting_pool"
        held = _review(queue, "review-held")
        assert queue.park_pool_hold(held, reason="hold", rule="hold", code="POOL_HOLD")
        # A POOL_HOLD park still resumes on open, as before.
        assert app.state.apply_pool_signal()["resumed"] == [held]
        assert queue.get_task_status(r2) == "waiting_pool"


def test_parked_row_rows_reader_filters_on_latest_park_code(tmp_path, monkeypatch):
    app, queue, _ = _cap_app(tmp_path, monkeypatch, 1)
    with TestClient(app):
        a, b = _review(queue, "review-a"), _review(queue, "review-b")
        assert queue.park_pool_hold(a, reason="r", rule="hold", code="POOL_HOLD")
        assert queue.park_pool_hold(b, reason="r", rule=pool_signal.REVIEW_OPEN_CAP_RULE, code=CAP)
        assert [t.task_id for t in queue.waiting_pool_rows_by_park_code(CAP)] == [b]
        assert [t.task_id for t in queue.waiting_pool_rows_by_park_code("POOL_HOLD")] == [a]
        assert queue.resume_pool_hold(b, rule=pool_signal.REVIEW_OPEN_CAP_RULE)
        assert queue.waiting_pool_rows_by_park_code(CAP) == []
        assert queue.park_pool_hold(b, reason="new hold", code="POOL_HOLD")
        assert not queue.resume_pool_hold(b, rule=pool_signal.REVIEW_OPEN_CAP_RULE,
                                          expected_code=CAP)
        assert queue.get_task_status(b) == "waiting_pool"


# ── dispatcher tick integration ───────────────────────────────────────────

def test_dispatcher_tick_parks_then_resumes_on_terminal(tmp_path, monkeypatch, notices):
    app, queue, dispatched = _cap_app(tmp_path, monkeypatch, 2, loop=True)
    r1, r2, r3 = (_review(queue, f"review-{i}") for i in (1, 2, 3))
    with TestClient(app):
        assert _wait(lambda: queue.get_task_status(r3) == "waiting_pool")
        assert _wait(lambda: sorted(dispatched) == [r1, r2])
        time.sleep(0.2)
        assert r3 not in dispatched
        assert queue.cancel(r1)
        assert _wait(lambda: r3 in dispatched)
    assert dispatched.count(r3) == 1
    assert len(_events(queue, r3, "pool_hold_parked")) == 1
    assert len(_events(queue, r3, "pool_hold_resumed")) == 1
    assert [n[:2] for n in notices] == [(r3, "review_open_cap_parked")]


# ── disabling the cap releases its parks (review of PR #1071) ─────────────

def test_unset_cap_releases_cap_parked_reviews(tmp_path, monkeypatch, notices):
    """Documented rollback: unset ``AGENT_CREW_REVIEW_OPEN_CAP``. Rows parked
    under REVIEW_OPEN_CAP must not stay ``waiting_pool`` for ever: the pool
    sweep skips them (the cap owns that park) so the cap sweep drains them
    when it finds itself disabled."""
    app, queue, _ = _cap_app(tmp_path, monkeypatch, 1)
    with TestClient(app):
        r1, r2 = _review(queue, "review-1"), _review(queue, "review-2")
        assert app.state.apply_review_open_cap()["parked"] == [r2]
        monkeypatch.delenv(pool_signal.REVIEW_OPEN_CAP_ENV)
        assert queue.cancel(r1)
        assert app.state.apply_pool_signal()["resumed"] == []   # not the pool sweep's park
        out = app.state.apply_review_open_cap()
        assert out == {"cap": None, "parked": [], "resumed": [r2]}
        assert queue.get_task_status(r2) == "pending"
        resumed = _events(queue, r2, "pool_hold_resumed")
        assert len(resumed) == 1 and resumed[0]["rule"] == pool_signal.REVIEW_OPEN_CAP_RULE
        assert "cap disabled" in resumed[0]["reason"]
        # Exactly once, and no new parks while disabled.
        assert app.state.apply_review_open_cap() == {"cap": None, "parked": [], "resumed": []}
        assert len(_events(queue, r2, "pool_hold_resumed")) == 1
        assert len(notices) == 1   # the park notice only; nothing new on release


@pytest.mark.parametrize("raw", ["", "abc", "0"])
def test_empty_or_invalid_cap_also_releases_cap_parked_reviews(tmp_path, monkeypatch,
                                                                 notices, raw):
    """An empty or malformed value resolves to no cap: recovery is the same
    as unsetting the variable."""
    app, queue, _ = _cap_app(tmp_path, monkeypatch, 1)
    with TestClient(app):
        r1, r2 = _review(queue, "review-1"), _review(queue, "review-2")
        assert app.state.apply_review_open_cap()["parked"] == [r2]
        monkeypatch.setenv(pool_signal.REVIEW_OPEN_CAP_ENV, raw)
        assert app.state.apply_review_open_cap()["resumed"] == [r2]
        assert _statuses(queue, r1, r2) == ["pending", "pending"]


def test_unset_cap_release_leaves_pool_hold_parks_alone(tmp_path, monkeypatch, notices):
    app, queue, _ = _cap_app(tmp_path, monkeypatch, 1)
    with TestClient(app):
        r1, r2 = _review(queue, "review-1"), _review(queue, "review-2")
        assert app.state.apply_review_open_cap()["parked"] == [r2]
        held = _review(queue, "review-held")
        assert queue.park_pool_hold(held, reason="hold", rule="hold", code="POOL_HOLD")
        monkeypatch.delenv(pool_signal.REVIEW_OPEN_CAP_ENV)
        assert app.state.apply_review_open_cap()["resumed"] == [r2]
        assert _statuses(queue, r2, held) == ["pending", "waiting_pool"]


def test_unset_cap_release_respects_stop(tmp_path, monkeypatch, notices):
    app, queue, _ = _cap_app(tmp_path, monkeypatch, 1)
    with TestClient(app):
        r1, r2 = _review(queue, "review-1"), _review(queue, "review-2")
        assert app.state.apply_review_open_cap()["parked"] == [r2]
        monkeypatch.delenv(pool_signal.REVIEW_OPEN_CAP_ENV)
        with monkeypatch.context() as m:   # STOP active: the row stays parked
            m.setattr(TaskQueue, "_stop_active_in_txn", lambda self, conn, point=None: True)
            assert app.state.apply_review_open_cap()["resumed"] == []
        assert queue.get_task_status(r2) == "waiting_pool"
        assert app.state.apply_review_open_cap()["resumed"] == [r2]   # STOP lifted
        assert queue.get_task_status(r2) == "pending"


def test_dispatcher_tick_releases_cap_parks_after_unset(tmp_path, monkeypatch, notices):
    """Restart-with-the-variable-unset path: the real tick drains the park."""
    app, queue, dispatched = _cap_app(tmp_path, monkeypatch, 1, loop=True)
    r1, r2 = _review(queue, "review-1"), _review(queue, "review-2")
    with TestClient(app):
        assert _wait(lambda: queue.get_task_status(r2) == "waiting_pool")
        assert _wait(lambda: dispatched == [r1])
        monkeypatch.delenv(pool_signal.REVIEW_OPEN_CAP_ENV)
        assert _wait(lambda: r2 in dispatched)
    assert dispatched.count(r2) == 1
    assert len(_events(queue, r2, "pool_hold_resumed")) == 1


def test_waiting_reviews_dispatch_by_priority_then_fifo(tmp_path, monkeypatch, notices):
    app, queue, _ = _cap_app(tmp_path, monkeypatch, 1)
    with TestClient(app):
        blocker = _review(queue, "busy", priority=1)
        older = _review(queue, "older", priority=3)
        first = _review(queue, "first", priority=1)
        second = _review(queue, "second", priority=1)
        assert app.state.apply_review_open_cap()["parked"] == [older, second, first]
        assert queue.cancel(blocker)
        for expected in (first, second, older):
            assert app.state.apply_review_open_cap()["resumed"] == [expected]
            assert queue.dequeue(role="reviewer").task_id == expected
            assert queue.cancel(expected)


@pytest.mark.parametrize("parked_priority,pending_priority,parked_first,winner", [
    (1, 3, True, "parked"), (3, 1, True, "pending"), (3, 3, True, "parked"),
    (1, 3, False, "parked"), (3, 1, False, "pending"), (3, 3, False, "pending"),
])
def test_mixed_cap_dispatch(tmp_path, monkeypatch, notices,
                            parked_priority, pending_priority, parked_first, winner):
    app, queue, dispatched = _cap_app(tmp_path, monkeypatch, 1, loop=True)
    if not parked_first:
        _review(queue, "pending", priority=pending_priority)
    parked = _review(queue, "parked", priority=parked_priority)
    assert queue.park_pool_hold(parked, reason=CAP, code=CAP, pool="codex")
    if parked_first:
        _review(queue, "pending", priority=pending_priority)
    with TestClient(app):
        assert _wait(lambda: bool(dispatched))
        assert dispatched == [winner]
        loser = "pending" if winner == "parked" else "parked"
        assert queue.get_task_status(loser) == "waiting_pool"


def test_running_review_and_stop_keep_urgent_review_parked(tmp_path, monkeypatch, notices):
    app, queue, _ = _cap_app(tmp_path, monkeypatch, 1)
    with TestClient(app):
        running = _review(queue, "running", priority=3)
        assert queue.dequeue(role="reviewer").task_id == running
        urgent = _review(queue, "urgent", priority=1)
        assert app.state.apply_review_open_cap()["parked"] == [urgent]
        assert not queue.park_pool_hold(running, reason=CAP, code=CAP, pending_only=True)
        assert queue.get_task_status(running) == "in_progress"
        assert queue.cancel(running)
        pending = _review(queue, "later", priority=3)
        with monkeypatch.context() as m:
            m.setattr(TaskQueue, "_stop_active_in_txn", lambda self, conn, point=None: True)
            assert app.state.apply_review_open_cap()["resumed"] == []
            assert queue.get_task_status(urgent) == "waiting_pool"
        assert app.state.apply_review_open_cap()["resumed"] == [urgent]
        assert queue.get_task_status(pending) == "waiting_pool"
