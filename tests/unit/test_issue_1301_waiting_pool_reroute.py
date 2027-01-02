"""#1301. Rebind a never-claimed pool hold in place, before dispatch."""
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_crew import pool_signal
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from tests.conftest import gemini_pace_signal
from tests.unit.test_issue_1033_pool_hold import _events, _wait, notices  # noqa: F401
from tests.unit.test_issue_1047_pool_grant import _grant, _grants
from tests.unit.test_issue_1081cr_lineage_admission import exhausted, extra, signer_map
from tests.unit.test_issue_1171_gemini_implement_projects import _app, _post

pytestmark = pytest.mark.gemini_policy
PROJECT = "agent_crew"


def pace(codex="hold", claude="hold", gemini=.033):
    data = gemini_pace_signal(gemini)
    data["balance"] = {"numbers": {"admissions_effective": {
        "codex": codex, "claude": claude}}}
    Path(pool_signal.pool_signal_path()).write_text(json.dumps(data))


def setup_crew(tmp_path, monkeypatch, *, loop=False):
    signer_map(tmp_path, monkeypatch)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1" if loop else "0")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "0.03")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    app, db = _app(tmp_path, PROJECT)
    (tmp_path / PROJECT / "limits.json").write_text(json.dumps({"gemini_reserve_fraction": 0.6}))
    return app, TaskQueue(db)


def enqueue(q, agent="gemini", reviewer="codex", **ctx):
    q.enqueue(TaskRequest("fix", "implement", "fix", project=PROJECT,
                          context=dict(risk_tier=1, agent_override=agent,
                                       implementer_agent=agent, reviewer_agent=reviewer, **ctx)))


def moves(q):
    return _events(q, "fix", "provider_rerouted")


def test_http_gemini_park_moves_before_first_tick(tmp_path, monkeypatch):
    pace("open", "open")
    app, q = setup_crew(tmp_path, monkeypatch)
    with TestClient(app) as client:
        result = _post(client, PROJECT, "fix", "implement", dict(
            agent_override="gemini", implementer_agent="gemini", reviewer_agent="codex"))
        assert result.status_code == 201, result.text
        row = q.get_task("fix")
        assert row.status == "pending"
        assert row.context["agent_override"] == row.context["implementer_agent"] == "codex"
        assert row.context["reviewer_agent"] == "claude"
        event, = moves(q)
        assert (event["from"], event["to"]) == ("gemini", "codex")
        assert pool_signal.GEMINI_HOLD in event["reason"]
        assert event["pool_reading"]["codex"]["rule"] == "open"
        assert event["pool_reading"]["claude"]["rule"] == "open"
        assert q.dequeue(role="implementer", agent="gemini") is None
        assert q.dequeue(role="implementer", agent="codex").task_id == "fix"


def test_dispatcher_picks_up_preexisting_hold_and_spawns_once(tmp_path, monkeypatch, notices):
    pace()
    app, q = setup_crew(tmp_path, monkeypatch, loop=True)
    enqueue(q, reviewer="claude")
    launched = []

    async def dispatch(task, role, **kw):
        launched.append((task.task_id, task.context["agent_override"], role))

    app.state.dispatch_task = dispatch
    with TestClient(app):
        for _ in range(3):
            app.state.apply_pool_signal()
        assert q.get_task_status("fix") == "waiting_pool"
        assert not moves(q)
        pace("open", "open")
        assert _wait(lambda: launched)
    assert launched == [("fix", "codex", "implementer")]
    assert len(moves(q)) == 1
    assert not notices


def test_codex_hold_reroutes_on_parking_tick_without_notice(tmp_path, monkeypatch, notices):
    pace("hold", "open", .9)
    app, q = setup_crew(tmp_path, monkeypatch)
    enqueue(q, agent="codex", reviewer="claude")
    with TestClient(app):
        outcome = app.state.apply_pool_signal()
        assert outcome["resumed"] == ["fix"] and not outcome["parked"]
        assert q.get_task_status("fix") == "pending"
        event, = moves(q)
        assert event["from"] == "codex"
        assert event["to"] in ("gemini", "claude")
        row = q.get_task("fix")
        assert row.context["reviewer_agent"] != row.context["implementer_agent"]
        assert not notices


@pytest.mark.parametrize("case", ["pin", "collision", "invalid", "stop", "claimed",
                                  "dispatched", "blocked", "review_cap", "review"])
def test_no_ineligible_move_or_event_spam(tmp_path, monkeypatch, case, notices):
    pace("open", "open", .9)
    app, q = setup_crew(tmp_path, monkeypatch)
    if case.startswith("review"):
        q.enqueue(TaskRequest("fix", "review", "review", project=PROJECT, context={
            "agent_override": "gemini", "implementer_agent": "codex"}))
        code = (pool_signal.REVIEW_OPEN_CAP_REASON if case == "review_cap"
                else pool_signal.GEMINI_HOLD)
        assert q.park_pool_hold("fix", reason=code, code=code, pool="gemini")
    else:
        enqueue(q, **({"provider_pin": "gemini"} if case == "pin" else {}))
        if case in ("claimed", "dispatched", "blocked"):
            assert q.dequeue(agent="gemini", role="implementer")
        if case == "dispatched":
            q.record_dispatch("fix", agent="gemini", channel="dispatcher")
        if case == "blocked":
            assert q.park_codex_quota("fix", failed_at=time.time(), reset_at=None,
                                      account_fingerprint=None)
        else:
            assert q.park_pool_hold("fix", reason="low", code=pool_signal.GEMINI_HOLD,
                                    pool="gemini")
    pace("bad" if case == "invalid" else "open",
         "hold" if case in ("collision", "invalid") else "open")
    with TestClient(app):
        if case == "stop":
            monkeypatch.setattr(TaskQueue, "_stop_active_in_txn", lambda *a, **kw: True)
        for _ in range(3):
            app.state.apply_pool_signal()
        assert q.get_task_status("fix") == ("blocked" if case == "blocked" else "waiting_pool")
        assert q.get_task("fix").context["agent_override"] == "gemini"
        assert not moves(q)


def test_extra_round_grant_and_receipt_are_preserved(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_REVIEW_FIX_MAX_ROUNDS", "1")
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: "")
    app, q = setup_crew(tmp_path, monkeypatch)
    exhausted(q)
    pace("hold", "open")
    q.enqueue(extra("fix", agent_override="gemini", implementer_agent="gemini",
                    reviewer_agent="claude", lineage_root_task_id="root"))
    _grants(tmp_path, monkeypatch, _grant(pool="codex", task_id="fix"))

    def evidence():
        with q._connect() as conn:
            return [list(map(tuple, conn.execute(sql))) for sql in (
                "SELECT receipt_id FROM tasks WHERE task_id='fix'",
                "SELECT * FROM authorization_receipts WHERE task_id='fix'",
                "SELECT * FROM task_exec_events WHERE event LIKE 'lineage_extra_round_%'")]

    before = evidence()
    assert before[1] and len(before[2]) == 1
    with TestClient(app):
        app.state.apply_pool_signal()
        row = q.get_task("fix")
        assert row.status == "pending" and row.context["agent_override"] == "codex"
        assert row.context["lineage_root_task_id"] == "root"
        assert row.context["technical_extra_round"] == extra("fix").context["technical_extra_round"]
        assert q.count_pool_grant_uses("g-1") == 0
        assert moves(q)[0]["pool_reading"]["codex"]["grant_id"] == "g-1"
        assert evidence() == before


@pytest.mark.parametrize("winner", ["cancel", "tick", "pin", "lock"])
def test_change_during_route_selection_does_not_overwrite_winner(
        tmp_path, monkeypatch, winner):
    """Interleave a second connection between the tick's read and its write."""
    from agent_crew import server

    pace("open", "open")
    app, q = setup_crew(tmp_path, monkeypatch)
    enqueue(q)
    original = server._ancestor_tasks_by_id
    other = q._connect()
    other.execute("PRAGMA busy_timeout=0")
    seen = []

    def interleave(*args, **kwargs):
        result = original(*args, **kwargs)
        if not seen:
            seen.append(winner)
            if winner == "lock":
                other.execute("BEGIN IMMEDIATE")
            elif winner == "cancel":
                seen.append(q.cancel("fix", expected_status="waiting_pool"))
            elif winner == "pin":
                q.patch_context("fix", {"provider_pin": "gemini"})
            else:
                app.state.apply_pool_signal()
        return result

    with TestClient(app):
        monkeypatch.setattr(server, "_ancestor_tasks_by_id", interleave)
        try:
            app.state.apply_pool_signal()
        finally:
            other.close()
        assert seen
        if winner == "tick":
            assert q.get_task_status("fix") == "pending"
            assert len(moves(q)) == 1
        elif winner == "cancel":
            assert seen == ["cancel", True]
            assert q.get_task_status("fix") == "cancelled"
            assert not moves(q)
        else:
            assert q.get_task_status("fix") == "waiting_pool"
            assert not moves(q)
            if winner == "lock":
                app.state.apply_pool_signal()
                assert len(moves(q)) == 1


def test_grant_for_other_task_cannot_reroute(tmp_path, monkeypatch):
    pace("hold", "hold")
    app, q = setup_crew(tmp_path, monkeypatch)
    enqueue(q, reviewer="claude")
    with TestClient(app):
        _grants(tmp_path, monkeypatch, _grant(pool="codex", task_id="other"))
        app.state.apply_pool_signal()
        assert q.get_task_status("fix") == "waiting_pool"
        _grants(tmp_path, monkeypatch, _grant(pool="codex", task_id="fix"))
        app.state.apply_pool_signal()
        assert q.get_task("fix").context["agent_override"] == "codex"
        assert q.count_pool_grant_uses("g-1") == 0


def test_cannot_replace_reviewer_with_a_prior_implementer(tmp_path, monkeypatch):
    pace("open", "open")
    app, q = setup_crew(tmp_path, monkeypatch)
    q.enqueue(TaskRequest("root", "implement", "parent", project=PROJECT,
                          context={"risk_tier": 1, "agent_override": "claude"}))
    enqueue(q, prev_task_id="root")
    with TestClient(app):
        app.state.apply_pool_signal()
        # Claude can implement again, but cannot review the lineage.
        row = q.get_task("fix")
        assert row.status == "pending"
        assert row.context["implementer_agent"] == "claude"
        assert row.context["reviewer_agent"] == "codex"


def test_gemini_hold_at_pull_reroutes_before_claim(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DELIVERY", "both")
    pace("open", "open", .9)
    app, q = setup_crew(tmp_path, monkeypatch)
    enqueue(q)
    with TestClient(app) as client:
        pace("open", "open")
        result = client.get("/tasks/next?role=implementer&agent=gemini",
                            headers={"X-Agent-Crew-Project": PROJECT})
        assert result.status_code == 200 and result.json() is None
        assert not _events(q, "fix", "claimed")
        assert moves(q)[0]["to"] == "codex"
        assert q.dequeue(agent="codex", role="implementer").task_id == "fix"


def test_event_failure_rolls_back_route_and_status(tmp_path, monkeypatch):
    pace("open", "open")
    app, q = setup_crew(tmp_path, monkeypatch)
    enqueue(q)
    original = TaskQueue._append_exec_event_on

    def fail_event(conn, task_id, event, *args, **kwargs):
        if event == "provider_rerouted":
            raise RuntimeError("event write failed")
        original(conn, task_id, event, *args, **kwargs)

    with TestClient(app):
        with monkeypatch.context() as patch:
            patch.setattr(TaskQueue, "_append_exec_event_on", staticmethod(fail_event))
            app.state.apply_pool_signal()
            assert q.get_task_status("fix") == "waiting_pool"
            assert q.get_task("fix").context["agent_override"] == "gemini"
        app.state.apply_pool_signal()
        assert len(moves(q)) == 1
