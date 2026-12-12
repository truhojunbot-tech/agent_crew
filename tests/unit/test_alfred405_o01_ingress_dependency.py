"""alfred#405 O01 §12 items 8, 9 — ingress PRIORITY_MISMATCH (§7.2) and
dependency failure / rollback (cases 19, 29, 30)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from agent_crew import work_priority
from agent_crew.protocol import TaskRequest
from agent_crew.server import create_app
from tests.unit.alfred405_o01_helpers import binding, harness, set_mode  # noqa: F401

ROUTINE = {"safety_or_live_change": False, "broad_architecture_change": False,
           "bounded_routine_fix": True, "human_gate_required": False}


def _ctx(level="P0"):
    return {"risk_tier": 1, "risk_declaration": ROUTINE,
            "repo": "truhojunbot-tech/agent_crew", "issue": 1, "work_priority": binding(level)}


# ── item 8: ingress ─────────────────────────────────────────────────────

@pytest.mark.parametrize("bad", [0, 5, True, 2])
def test_enqueue_refuses_int_that_contradicts_binding(harness, bad):
    with pytest.raises(ValueError, match="PRIORITY_MISMATCH"):
        harness.q.enqueue(TaskRequest("t", "implement", "x", branch="b", priority=bad,
                                      context=_ctx("P0")))
    assert harness.row("t") == {}


@pytest.mark.parametrize("level,good", [("P0", 1), ("P2", 3), ("P4", 5)])
def test_enqueue_accepts_boundary_int(harness, level, good):
    harness.q.enqueue(TaskRequest("t", "implement", "x", branch="b", priority=good,
                                  context=_ctx(level)))
    assert harness.row("t")["priority"] == good


def test_enqueue_unknown_level_and_legacy_keep_caller_int(harness):
    harness.q.enqueue(TaskRequest("u", "implement", "x", branch="b", priority=3,
                                  context=_ctx("UNKNOWN")))
    harness.q.enqueue(TaskRequest("l", "implement", "x", branch="b", priority=2,
                                  context={"risk_tier": 1, "risk_declaration": ROUTINE}))
    assert (harness.row("u")["priority"], harness.row("l")["priority"]) == (3, 2)


@pytest.mark.parametrize("bad", [0, 5, True, False])
def test_post_tasks_refuses_mismatch(harness, monkeypatch, bad):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    app = create_app(harness.q._db_path, project="agent_crew", pane_map={},
                     watchdog_disabled=True, anomaly_disabled=True, identity_required=False)
    with TestClient(app) as client:
        response = client.post("/tasks", json={
            "task_id": "h", "task_type": "implement", "description": "x", "branch": "b",
            "priority": bad, "context": _ctx("P0")})
    assert 400 <= response.status_code < 500, response.text
    assert "PRIORITY_MISMATCH" in response.text
    assert harness.row("h") == {}


def _post(harness, monkeypatch, body):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    app = create_app(harness.q._db_path, project="agent_crew", pane_map={},
                     watchdog_disabled=True, anomaly_disabled=True, identity_required=False)
    with TestClient(app) as client:
        return client.post("/tasks", json={"task_type": "implement", "description": "x",
                                           "branch": "b", **body})


@pytest.mark.parametrize("good", [1, 3, 5, True])
def test_post_tasks_legacy_int_without_binding_unchanged(harness, monkeypatch, good):
    response = _post(harness, monkeypatch, {
        "task_id": "leg", "priority": good,
        "context": {"risk_tier": 1, "risk_declaration": ROUTINE}})
    assert response.status_code == 201, response.text
    assert harness.row("leg")["priority"] == good


def test_post_tasks_matching_binding_int_accepted(harness, monkeypatch):
    response = _post(harness, monkeypatch, {"task_id": "ok", "priority": 1, "context": _ctx("P0")})
    assert response.status_code == 201, response.text
    assert harness.row("ok")["priority"] == 1


# ── item 9: dependency failure and rollback ─────────────────────────────

def test_case_19_missing_resolver_file(harness, monkeypatch, tmp_path):
    h = harness
    set_mode(monkeypatch, "enforce")
    monkeypatch.setenv(work_priority.RESOLVER_PATH_ENV, str(tmp_path / "absent.py"))
    assert work_priority.resolver_health() == {"mode": "enforce", "resolver": "RESOLVER_ABSENT"}
    h.add("impl", priority=1, issue=1, binding=binding("P0"))
    h.add("rv", task_type="review", priority=1, issue=1, binding=binding("P0"))
    assert h.q.dequeue(role="implementer") is None
    held = h.events("claim_held", "impl")[-1]
    assert held["reason"] == "CLAIM_HELD_AUTHORITY_UNAVAILABLE:RESOLVER_ABSENT"
    assert h.q.dequeue(role="reviewer").task_id == "rv"
    assert work_priority.resolver_mode() == "enforce"         # never auto-downgraded


def test_case_29_import_error(harness, monkeypatch, tmp_path):
    bad = tmp_path / "broken.py"
    bad.write_text("raise ImportError('boom')\n")
    monkeypatch.setenv(work_priority.RESOLVER_PATH_ENV, str(bad))
    set_mode(monkeypatch, "enforce")
    assert work_priority.resolver_health()["resolver"] == "RESOLVER_ERROR"
    harness.add("impl", priority=1, issue=1, binding=binding("P0"))
    assert harness.q.dequeue(role="implementer") is None


def test_case_29_resolver_raises(harness, monkeypatch, tmp_path):
    src = work_priority_src = open(  # noqa: F841
        str(__import__("tests.unit.alfred405_o01_helpers", fromlist=["x"]).RESOLVER_FILE)).read()
    raising = tmp_path / "raising.py"
    raising.write_text(src + "\n\ndef resolve_work(*a, **k):\n    raise RuntimeError('x')\n")
    monkeypatch.setenv(work_priority.RESOLVER_PATH_ENV, str(raising))
    set_mode(monkeypatch, "enforce")
    harness.set("agent_crew#1", "ACTIVE", "P0")
    harness.add("impl", priority=1, issue=1, binding=binding("P0"))
    assert harness.q.dequeue(role="implementer") is None
    assert harness.events("claim_held", "impl")[-1]["reason"].endswith("RESOLVER_ERROR")


def test_case_30_refresh_failure_keeps_enforce_and_holds(harness, monkeypatch):
    h = harness
    set_mode(monkeypatch, "enforce")
    h.set("agent_crew#1", "ACTIVE", "P0")
    h.add("impl-a", priority=1, issue=1, binding=binding("P0"))
    h.add("impl-b", priority=1, issue=1, binding=binding("P0"))
    assert h.q.dequeue(role="implementer").task_id == "impl-a"
    h.fail = True
    h.advance(901)
    assert h.q.dequeue(role="implementer") is None
    assert h.events("claim_held", "impl-b")[-1]["reason"] == "CLAIM_HELD_AUTHORITY_STALE"
    assert work_priority.resolver_mode() == "enforce"


def test_rollback_to_off_restores_today_order(harness, monkeypatch):
    """Case 30 rollback: setting off is the only lever; ordering is stored-int again."""
    h = harness
    set_mode(monkeypatch, "enforce")
    h.fail = True
    h.add("impl", priority=1, issue=1, binding=binding("P0"))
    assert h.q.dequeue(role="implementer") is None
    set_mode(monkeypatch, "off")
    assert h.q.dequeue(role="implementer").task_id == "impl"


def test_health_reports_work_priority(harness, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    set_mode(monkeypatch, "observe")
    app = create_app(harness.q._db_path, project="agent_crew", pane_map={},
                     watchdog_disabled=True, anomaly_disabled=True, identity_required=False)
    with TestClient(app) as client:
        body = client.get("/health").json()
    assert body["work_priority"] == {"mode": "observe", "resolver": "loaded"}
