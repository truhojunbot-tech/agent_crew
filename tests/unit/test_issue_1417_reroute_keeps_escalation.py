"""#1417: Pool-hold reroute keeps family-bound corrective / model_escalation rows parked."""
import pytest
from fastapi.testclient import TestClient

from agent_crew.protocol import TaskRequest
from tests.unit.test_issue_1033_pool_hold import _events, _wait, notices  # noqa: F401
from tests.unit.test_issue_1171_gemini_implement_projects import _post
from tests.unit.test_issue_1216_supersede_rca_gate import corrective, two_rounds_spent
from tests.unit.test_issue_1301_waiting_pool_reroute import (
    PROJECT,
    enqueue,
    pace,
    setup_crew,
)

pytestmark = pytest.mark.gemini_policy

CODEX_ESCALATION = {"codex": "gpt-6.3-astra"}
GEMINI_ESCALATION = {"gemini": "Gemini Neon (High)"}
CODEX_RCA = {
    "category": "IMPLEMENTATION",
    "finding": "7207904048",
    "observed": "Prior fix round missed the guard.",
    "expected": "Corrective round runs on codex with gpt-6.3-astra.",
    "root_cause": "Needed deeper model on codex.",
    "corrective_strategy": "Use gpt-6.3-astra on codex to fix the guard.",
    "evidence_ref": "review2",
    "acceptance": "Unit tests pass and reviewer approves.",
}
GEMINI_RCA = {
    **CODEX_RCA,
    "corrective_strategy": "Use Gemini Neon (High) on gemini to fix the guard.",
}


def _enqueue_corrective(q, task_id="fix-1417-cr1-cx", *, agent="codex",
                        reviewer="claude", escalation=CODEX_ESCALATION):
    two_rounds_spent(q)
    req = corrective(
        task_id,
        parent="review3",
        agent_override=agent,
        implementer_agent=agent,
        reviewer_agent=reviewer,
        model_escalation=escalation,
        rca={"corrective_strategy": "Use gpt-6.3-astra on codex."},
    )
    q.enqueue(req)
    return task_id


def test_corrective_model_escalation_stays_parked_and_resumes_on_own_family(
        tmp_path, monkeypatch, notices):  # noqa: F811
    monkeypatch.setenv("AGENT_CREW_REVIEW_FIX_MAX_ROUNDS", "1")
    monkeypatch.setattr("agent_crew.queue.TaskQueue._resolve_review_head", lambda *a: "")
    pace("hold", "open", .9)
    app, q = setup_crew(tmp_path, monkeypatch)
    task_id = _enqueue_corrective(q)

    with TestClient(app):
        for _ in range(3):
            app.state.apply_pool_signal()
        row = q.get_task(task_id)
        assert row.status == "waiting_pool"
        assert row.context["agent_override"] == "codex"
        assert row.context["implementer_agent"] == "codex"
        assert row.context["model_escalation"] == CODEX_ESCALATION
        assert _events(q, task_id, "provider_rerouted") == []
        refusals = _events(q, task_id, "reroute_refused:model_escalation")
        assert len(refusals) == 1
        assert refusals[0]["pool"] == "codex"
        assert refusals[0]["model_escalation"] == CODEX_ESCALATION

        # Hold lifts: resumes to pending on codex, never claimed by claude.
        pace("open", "open", .9)
        outcome = app.state.apply_pool_signal()
        assert task_id in outcome["resumed"]
        resumed = q.get_task(task_id)
        assert resumed.status == "pending"
        assert resumed.context["agent_override"] == "codex"
        assert resumed.context["implementer_agent"] == "codex"
        assert _events(q, task_id, "provider_rerouted") == []
        assert len(_events(q, task_id, "reroute_refused:model_escalation")) == 1
        assert q.dequeue(role="implementer", agent="claude") is None
        claimed = q.dequeue(role="implementer", agent="codex")
        assert claimed is not None and claimed.task_id == task_id


def test_plain_row_still_reroutes_alongside_parked_corrective(tmp_path, monkeypatch, notices):  # noqa: F811
    monkeypatch.setenv("AGENT_CREW_REVIEW_FIX_MAX_ROUNDS", "1")
    monkeypatch.setattr("agent_crew.queue.TaskQueue._resolve_review_head", lambda *a: "")
    pace("hold", "open", .9)
    app, q = setup_crew(tmp_path, monkeypatch)
    corr_id = _enqueue_corrective(q, "fix-1417-cr-cx")
    enqueue(q, agent="codex", reviewer="claude")

    with TestClient(app):
        outcome = app.state.apply_pool_signal()
        assert corr_id in outcome["parked"]
        assert "fix" in outcome["resumed"]

        corr = q.get_task(corr_id)
        assert corr.status == "waiting_pool"
        assert corr.context["agent_override"] == "codex"
        assert _events(q, corr_id, "provider_rerouted") == []
        assert len(_events(q, corr_id, "reroute_refused:model_escalation")) == 1

        plain = q.get_task("fix")
        assert plain.status == "pending"
        assert plain.context["agent_override"] in ("claude", "gemini")
        assert len(_events(q, "fix", "provider_rerouted")) == 1
        assert _events(q, "fix", "reroute_refused:model_escalation") == []


def test_model_escalation_without_corrective_grant_stays_parked(tmp_path, monkeypatch):
    pace("hold", "open", .9)
    app, q = setup_crew(tmp_path, monkeypatch)
    q.enqueue(TaskRequest(
        "esc-only", "implement", "escalated work", project=PROJECT,
        context={
            "risk_tier": 1,
            "agent_override": "codex",
            "implementer_agent": "codex",
            "reviewer_agent": "claude",
            "failure_rca": CODEX_RCA,
            "model_escalation": CODEX_ESCALATION,
        },
    ))

    with TestClient(app):
        for _ in range(3):
            app.state.apply_pool_signal()
        row = q.get_task("esc-only")
        assert row.status == "waiting_pool"
        assert row.context["agent_override"] == "codex"
        assert _events(q, "esc-only", "provider_rerouted") == []
        assert len(_events(q, "esc-only", "reroute_refused:model_escalation")) == 1


def test_corrective_round_without_model_escalation_stays_parked(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_REVIEW_FIX_MAX_ROUNDS", "1")
    monkeypatch.setattr("agent_crew.queue.TaskQueue._resolve_review_head", lambda *a: "")
    pace("hold", "open", .9)
    app, q = setup_crew(tmp_path, monkeypatch)
    task_id = _enqueue_corrective(q, "corr-no-esc")
    with q._connect() as conn:
        conn.execute(
            "UPDATE tasks SET context=json_remove(context, '$.model_escalation') WHERE task_id=?",
            (task_id,),
        )

    with TestClient(app):
        for _ in range(3):
            app.state.apply_pool_signal()
        row = q.get_task(task_id)
        assert row.status == "waiting_pool"
        assert row.context["agent_override"] == "codex"
        assert "model_escalation" not in row.context
        assert _events(q, task_id, "provider_rerouted") == []
        refusals = _events(q, task_id, "reroute_refused:model_escalation")
        assert len(refusals) == 1
        assert refusals[0]["grant_kind"] == "corrective_round"

        pace("open", "open", .9)
        app.state.apply_pool_signal()
        assert q.get_task_status(task_id) == "pending"
        assert q.dequeue(role="implementer", agent="codex").task_id == task_id


def test_multi_family_escalation_refuses_unescalated_pool(tmp_path, monkeypatch):
    pace("hold", "open", .033)
    app, q = setup_crew(tmp_path, monkeypatch)
    q.enqueue(TaskRequest(
        "multi-esc", "implement", "escalated work", project=PROJECT,
        context={
            "risk_tier": 1,
            "agent_override": "codex",
            "implementer_agent": "codex",
            "reviewer_agent": "gemini",
            "failure_rca": {
                **CODEX_RCA,
                "corrective_strategy": "Use gpt-6.3-astra on codex or Gemini Neon (High) on gemini.",
            },
            "model_escalation": {
                "codex": "gpt-6.3-astra",
                "gemini": "Gemini Neon (High)",
            },
        },
    ))

    with TestClient(app):
        for _ in range(3):
            app.state.apply_pool_signal()
        row = q.get_task("multi-esc")
        assert row.status == "waiting_pool"
        assert row.context["agent_override"] == "codex"
        assert _events(q, "multi-esc", "provider_rerouted") == []
        refusals = _events(q, "multi-esc", "reroute_refused:model_escalation")
        assert len(refusals) == 1
        assert refusals[0]["target"] == "claude"


def test_http_gemini_park_keeps_model_escalation_parked(tmp_path, monkeypatch):
    pace("open", "open", .033)
    app, q = setup_crew(tmp_path, monkeypatch)
    with TestClient(app) as client:
        resp = _post(client, PROJECT, "gm-esc", "implement", {
            "agent_override": "gemini",
            "implementer_agent": "gemini",
            "reviewer_agent": "codex",
            "failure_rca": GEMINI_RCA,
            "model_escalation": GEMINI_ESCALATION,
        })
        assert resp.status_code == 201, resp.text
        row = q.get_task("gm-esc")
        assert row.status == "waiting_pool"
        assert row.context["agent_override"] == "gemini"
        assert _events(q, "gm-esc", "provider_rerouted") == []
        assert len(_events(q, "gm-esc", "reroute_refused:model_escalation")) == 1


def test_dispatcher_dispatches_parked_corrective_to_own_family_when_hold_lifts(
        tmp_path, monkeypatch, notices):  # noqa: F811
    monkeypatch.setenv("AGENT_CREW_REVIEW_FIX_MAX_ROUNDS", "1")
    monkeypatch.setattr("agent_crew.queue.TaskQueue._resolve_review_head", lambda *a: "")
    pace("hold", "open", .9)
    app, q = setup_crew(tmp_path, monkeypatch, loop=True)
    task_id = _enqueue_corrective(q, "fix-1417-loop-cx")
    launched = []

    async def dispatch(task, role, **kw):
        launched.append((task.task_id, task.context["agent_override"], role))

    app.state.dispatch_task = dispatch
    with TestClient(app):
        for _ in range(3):
            app.state.apply_pool_signal()
        assert q.get_task_status(task_id) == "waiting_pool"
        assert launched == []
        assert _events(q, task_id, "provider_rerouted") == []
        assert len(_events(q, task_id, "reroute_refused:model_escalation")) == 1

        pace("open", "open", .9)
        assert _wait(lambda: launched)
    assert launched == [(task_id, "codex", "implementer")]
    assert _events(q, task_id, "provider_rerouted") == []
    assert len(_events(q, task_id, "reroute_refused:model_escalation")) == 1
