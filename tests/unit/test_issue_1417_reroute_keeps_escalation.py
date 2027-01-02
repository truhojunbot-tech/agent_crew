"""#1417: Pool-hold reroute keeps family-bound corrective / model_escalation rows parked."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_crew import pool_signal, server
from agent_crew.protocol import TaskRequest
from agent_crew.queue import PoolRoute, TaskQueue
from tests.conftest import gemini_pace_signal
from tests.unit.test_issue_1033_pool_hold import _events, _wait, notices  # noqa: F401
from tests.unit.test_issue_1081cr_lineage_admission import (
    design,
    signed_queue,
    signer_map,
    two_plain,
)
from tests.unit.test_issue_1171_gemini_implement_projects import _post
from tests.unit.test_issue_1216_supersede_rca_gate import corrective, two_rounds_spent
from tests.unit.test_issue_1301_waiting_pool_reroute import (
    PROJECT,
    enqueue,
    pace,
    setup_crew,
)
from tests.unit.test_issue_1339_design_corrective import (
    complete_design,
    correction,
    dispatch_design,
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


MULTI_ESCALATION = {
    "codex": "gpt-6.3-astra",
    "gemini": "Gemini Neon (High)",
}
MULTI_RCA = {
    **CODEX_RCA,
    "corrective_strategy": "Use gpt-6.3-astra on codex or Gemini Neon (High) on gemini.",
}


def _pace_with_chatgpt(
    *,
    codex="hold",
    claude="open",
    chatgpt="open",
    gemini=.9,
    gemini_state="OK",
    gemini_age=0,
):
    data = gemini_pace_signal(gemini, age=gemini_age, state=gemini_state)
    data["balance"] = {"numbers": {"admissions_effective": {
        "codex": codex,
        "claude": claude,
        "chatgpt": chatgpt,
    }}}
    Path(pool_signal.pool_signal_path()).write_text(json.dumps(data))


def _setup_crew_with_roles(
    tmp_path,
    monkeypatch,
    *,
    role_agents,
    worktree_agents=("claude", "codex", "gemini"),
    loop=False,
):
    signer_map(tmp_path, monkeypatch)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1" if loop else "0")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "0.03")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    base = tmp_path / PROJECT
    base.mkdir(exist_ok=True)
    (base / "limits.json").write_text(json.dumps({"gemini_reserve_fraction": 0.6}))
    worktree = tmp_path / "wt"
    worktree.mkdir(exist_ok=True)
    state = base / "state.json"
    state.write_text(json.dumps({
        "project": PROJECT,
        "role_agents": role_agents,
        "worktrees": {agent: str(worktree) for agent in worktree_agents},
    }))
    app = server.create_app(
        db_path=str(base / "tasks.db"),
        state_path=str(state),
        pane_map={},
        project=PROJECT,
        watchdog_disabled=True,
        anomaly_disabled=True,
    )
    return app, TaskQueue(str(base / "tasks.db"))


def _enqueue_corrective(q, task_id="fix-1417-cr1-cx", *, agent="codex",
                        reviewer="claude", escalation=CODEX_ESCALATION,
                        rca_strategy="Use gpt-6.3-astra on codex."):
    two_rounds_spent(q)
    req = corrective(
        task_id,
        parent="review3",
        agent_override=agent,
        implementer_agent=agent,
        reviewer_agent=reviewer,
        model_escalation=escalation,
        rca={"corrective_strategy": rca_strategy},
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
        assert refusals[0].get("target") is None

        pace("open", "open", .033)
        outcome = app.state.apply_pool_signal()
        assert "multi-esc" in outcome["resumed"]
        assert q.get_task_status("multi-esc") == "pending"
        assert q.dequeue(role="implementer", agent="codex").task_id == "multi-esc"


@pytest.mark.parametrize(
    "ordering,role_agents,worktree_agents",
    [
        (
            "role_map_claude_first",
            {"implementer": "claude", "reviewer": "chatgpt", "tester": "script"},
            ("claude", "codex", "gemini"),
        ),
        (
            "worktree_claude_first",
            {"implementer": "codex", "reviewer": "chatgpt", "tester": "script"},
            ("claude", "codex", "gemini"),
        ),
        (
            "worktree_gemini_first",
            {"implementer": "codex", "reviewer": "chatgpt", "tester": "script"},
            ("gemini", "codex", "claude"),
        ),
    ],
)
def test_multi_family_escalation_reroutes_to_allowed_gemini_both_orderings(
        tmp_path, monkeypatch, ordering, role_agents, worktree_agents):
    _pace_with_chatgpt(codex="hold", claude="open", chatgpt="open", gemini=.9)
    app, q = _setup_crew_with_roles(
        tmp_path,
        monkeypatch,
        role_agents=role_agents,
        worktree_agents=worktree_agents,
    )
    task_id = f"multi-{ordering}"
    q.enqueue(TaskRequest(
        task_id, "implement", "escalated work", project=PROJECT,
        context={
            "risk_tier": 1,
            "agent_override": "codex",
            "implementer_agent": "codex",
            "reviewer_agent": "chatgpt",
            "failure_rca": MULTI_RCA,
            "model_escalation": MULTI_ESCALATION,
        },
    ))

    with TestClient(app):
        outcome = app.state.apply_pool_signal()
        assert task_id in outcome["resumed"]
        assert task_id not in outcome["parked"]
        row = q.get_task(task_id)
        assert row.status == "pending"
        assert row.context["agent_override"] == "gemini"
        assert row.context["implementer_agent"] == "gemini"
        assert row.context["reviewer_agent"] == "chatgpt"
        assert row.context["model_escalation"] == MULTI_ESCALATION
        moves = _events(q, task_id, "provider_rerouted")
        assert len(moves) == 1
        assert (moves[0]["from"], moves[0]["to"]) == ("codex", "gemini")
        assert moves[0]["reviewer_agent"] == "chatgpt"
        assert _events(q, task_id, "reroute_refused:model_escalation") == []
        assert q.dequeue(role="implementer", agent="claude") is None
        assert q.dequeue(role="implementer", agent="codex") is None
        claimed = q.dequeue(role="implementer", agent="gemini")
        assert claimed is not None and claimed.task_id == task_id


@pytest.mark.parametrize(
    "control",
    [
        "gemini_closed",
        "gemini_invalid",
        "gemini_unavailable",
        "all_held",
        "single_family",
        "unvalidated_rca",
    ],
)
def test_multi_family_controls_park_once_and_resume_on_own_family(
        tmp_path, monkeypatch, control):
    worktrees = ("claude", "codex") if control == "gemini_unavailable" else ("claude", "codex", "gemini")
    app, q = _setup_crew_with_roles(
        tmp_path,
        monkeypatch,
        role_agents={"implementer": "claude", "reviewer": "chatgpt", "tester": "script"},
        worktree_agents=worktrees,
    )
    pace_kwargs = {
        "codex": "hold",
        "claude": "hold" if control == "all_held" else "open",
        "chatgpt": "open",
        "gemini": .033 if control in ("gemini_closed", "all_held") else .9,
        "gemini_state": "ERROR" if control == "gemini_invalid" else "OK",
    }
    _pace_with_chatgpt(**pace_kwargs)

    task_id = f"ctrl-{control}"
    escalation = CODEX_ESCALATION if control == "single_family" else MULTI_ESCALATION
    rca = CODEX_RCA if control == "single_family" else MULTI_RCA
    q.enqueue(TaskRequest(
        task_id, "implement", "escalated work", project=PROJECT,
        context={
            "risk_tier": 1,
            "agent_override": "codex",
            "implementer_agent": "codex",
            "reviewer_agent": "chatgpt",
            "failure_rca": rca,
            "model_escalation": escalation,
        },
    ))
    if control == "unvalidated_rca":
        # Tamper stored RCA so Gemini's model is no longer authorized by corrective_strategy.
        with q._connect() as conn:
            conn.execute(
                "UPDATE tasks SET context=json_set(context, '$.failure_rca.corrective_strategy', ?) "
                "WHERE task_id=?",
                ("Use gpt-6.3-astra on codex only.", task_id),
            )

    with TestClient(app):
        for _ in range(3):
            app.state.apply_pool_signal()
        row = q.get_task(task_id)
        assert row.status == "waiting_pool"
        assert row.context["agent_override"] == "codex"
        assert row.context["implementer_agent"] == "codex"
        assert row.context["reviewer_agent"] == "chatgpt"
        assert _events(q, task_id, "provider_rerouted") == []
        refusals = _events(q, task_id, "reroute_refused:model_escalation")
        assert len(refusals) == 1
        assert refusals[0]["pool"] == "codex"

        # Own-family hold lifts: resumes to pending on codex without rerouting.
        _pace_with_chatgpt(**{**pace_kwargs, "codex": "open"})
        outcome = app.state.apply_pool_signal()
        assert task_id in outcome["resumed"]
        resumed = q.get_task(task_id)
        assert resumed.status == "pending"
        assert resumed.context["agent_override"] == "codex"
        assert resumed.context["implementer_agent"] == "codex"
        assert _events(q, task_id, "provider_rerouted") == []
        assert len(_events(q, task_id, "reroute_refused:model_escalation")) == 1
        assert q.dequeue(role="implementer", agent="claude") is None
        assert q.dequeue(role="implementer", agent="gemini") is None
        claimed = q.dequeue(role="implementer", agent="codex")
        assert claimed is not None and claimed.task_id == task_id


def test_multi_family_corrective_reroute_preserves_cap_and_authority_and_honors_stop(
        tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_REVIEW_FIX_MAX_ROUNDS", "1")
    monkeypatch.setattr("agent_crew.queue.TaskQueue._resolve_review_head", lambda *a: "")
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: False)
    _pace_with_chatgpt(codex="hold", claude="open", chatgpt="open", gemini=.9)
    app, q = _setup_crew_with_roles(
        tmp_path,
        monkeypatch,
        role_agents={"implementer": "claude", "reviewer": "chatgpt", "tester": "script"},
        worktree_agents=("claude", "codex", "gemini"),
    )
    task_id = _enqueue_corrective(
        q,
        "fix-1417-multi-cr",
        agent="codex",
        reviewer="chatgpt",
        escalation=MULTI_ESCALATION,
        rca_strategy=MULTI_RCA["corrective_strategy"],
    )

    def evidence():
        with q._connect() as conn:
            return [list(map(tuple, conn.execute(sql))) for sql in (
                f"SELECT receipt_id FROM tasks WHERE task_id='{task_id}'",
                f"SELECT * FROM authorization_receipts WHERE task_id='{task_id}'",
                "SELECT * FROM task_exec_events WHERE event LIKE 'lineage_extra_round_%'",
            )]

    before = evidence()
    assert before[1] and len(before[2]) == 3

    with TestClient(app):
        # STOP active keeps the parked row from rerouting or recording refusals.
        with monkeypatch.context() as stop_patch:
            stop_patch.setattr(TaskQueue, "_stop_active_in_txn", lambda *a, **kw: True)
            app.state.apply_pool_signal()
            assert q.get_task_status(task_id) == "waiting_pool"
            assert q.get_task(task_id).context["agent_override"] == "codex"
            assert _events(q, task_id, "provider_rerouted") == []
            assert _events(q, task_id, "reroute_refused:model_escalation") == []

        # STOP clears: real selector skips Claude and reroutes to allowed Gemini.
        outcome = app.state.apply_pool_signal()
        assert task_id in outcome["resumed"]
        row = q.get_task(task_id)
        assert row.status == "pending"
        assert row.context["agent_override"] == "gemini"
        assert row.context["implementer_agent"] == "gemini"
        assert row.context["reviewer_agent"] == "chatgpt"
        assert row.context["model_escalation"] == MULTI_ESCALATION
        assert row.context["technical_extra_round"]["grant_kind"] == "corrective_round"
        assert len(_events(q, task_id, "provider_rerouted")) == 1
        assert _events(q, task_id, "reroute_refused:model_escalation") == []
        assert evidence() == before
        assert q.dequeue(role="implementer", agent="claude") is None
        claimed = q.dequeue(role="implementer", agent="gemini")
        assert claimed is not None and claimed.task_id == task_id


def test_design_corrective_real_selector_skips_triager_and_picks_allowed_gemini(
        tmp_path, monkeypatch):
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: False)
    _pace_with_chatgpt(codex="open", claude="hold", chatgpt="open", gemini=.9)
    app, q = _setup_crew_with_roles(
        tmp_path,
        monkeypatch,
        role_agents={"implementer": "codex", "reviewer": "chatgpt", "tester": "script"},
        worktree_agents=("codex", "claude", "gemini"),
    )
    two_plain(q)
    signed_queue(q, tmp_path).enqueue(design("third", "review3"))
    nonce = dispatch_design(q, "claude")
    complete_design(q, nonce)

    req = correction()
    req.context["reviewer_agent"] = "chatgpt"
    req.context["model_escalation"]["gemini"] = "Gemini Neon (High)"
    req.context["technical_extra_round"]["failure_rca"]["corrective_strategy"] += (
        " Use Gemini Neon (High) if Claude is unavailable."
    )
    assert q.enqueue(req) == "corr"

    def evidence():
        with q._connect() as conn:
            return [list(map(tuple, conn.execute(sql))) for sql in (
                "SELECT receipt_id FROM tasks WHERE task_id='corr'",
                "SELECT * FROM authorization_receipts WHERE task_id='corr'",
                "SELECT * FROM task_exec_events WHERE event LIKE 'lineage_extra_round_%'",
            )]

    before = evidence()
    assert before[1]

    with TestClient(app):
        outcome = app.state.apply_pool_signal()
        assert "corr" in outcome["resumed"]
        row = q.get_task("corr")
        assert row.status == "pending"
        assert row.context["agent_override"] == "gemini"
        assert row.context["implementer_agent"] == "gemini"
        assert row.context["reviewer_agent"] == "chatgpt"
        assert len(_events(q, "corr", "provider_rerouted")) == 1
        assert _events(q, "corr", "reroute_refused:model_escalation") == []
        assert evidence() == before
        assert q.dequeue(role="implementer", agent="codex") is None
        assert q.dequeue(role="implementer", agent="gemini").task_id == "corr"
        assert q.record_dispatch("corr", channel="api", agent="gemini")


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


@pytest.mark.parametrize(
    "case,expected_code,expected_target,expected_parks",
    [
        ("single_family_gemini_hold", pool_signal.GEMINI_HOLD, None, 1),
        ("multi_family_no_open_route", "POOL_HOLD", None, 1),
        ("disallowed_route_target", "POOL_HOLD", "claude", 1),
        ("repark_after_resume", "POOL_HOLD", None, 2),
    ],
)
def test_refusal_event_after_park_preserves_park_event_lookup(
        tmp_path, monkeypatch, case, expected_code, expected_target, expected_parks):
    """Trailing reroute_refused:model_escalation never masks pool_hold_parked lookups."""
    task_id = f"park-order-{case}"
    if case == "single_family_gemini_hold":
        pace("open", "open", .033)
        app, q = setup_crew(tmp_path, monkeypatch)
        with TestClient(app) as client:
            resp = _post(client, PROJECT, task_id, "implement", {
                "agent_override": "gemini",
                "implementer_agent": "gemini",
                "reviewer_agent": "codex",
                "failure_rca": GEMINI_RCA,
                "model_escalation": GEMINI_ESCALATION,
            })
            assert resp.status_code == 201, resp.text
            app.state.apply_pool_signal()
    elif case == "multi_family_no_open_route":
        _pace_with_chatgpt(codex="hold", claude="open", chatgpt="open", gemini=.033)
        app, q = _setup_crew_with_roles(
            tmp_path,
            monkeypatch,
            role_agents={"implementer": "claude", "reviewer": "chatgpt", "tester": "script"},
        )
        q.enqueue(TaskRequest(
            task_id, "implement", "escalated work", project=PROJECT,
            context={
                "risk_tier": 1,
                "agent_override": "codex",
                "implementer_agent": "codex",
                "reviewer_agent": "chatgpt",
                "failure_rca": MULTI_RCA,
                "model_escalation": MULTI_ESCALATION,
            },
        ))
        with TestClient(app):
            for _ in range(2):
                app.state.apply_pool_signal()
    elif case == "disallowed_route_target":
        q = TaskQueue(str(tmp_path / "tasks.db"))
        q.pool_route = lambda _task, _pool: PoolRoute("claude", "chatgpt", {})
        q.enqueue(TaskRequest(
            task_id, "implement", "escalated work", project=PROJECT,
            context={
                "risk_tier": 1,
                "agent_override": "codex",
                "implementer_agent": "codex",
                "reviewer_agent": "chatgpt",
                "failure_rca": MULTI_RCA,
                "model_escalation": MULTI_ESCALATION,
            },
        ))
        assert q.park_pool_hold(
            task_id, reason="codex hold", rule=pool_signal.HOLD,
            code="POOL_HOLD", pool="codex",
        )
        assert q.reroute_stale_provider_bindings("codex", (), parked_task_id=task_id) == []
    else:
        assert case == "repark_after_resume"
        pace("hold", "open", .9)
        app, q = setup_crew(tmp_path, monkeypatch)
        q.enqueue(TaskRequest(
            task_id, "implement", "escalated work", project=PROJECT,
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
            app.state.apply_pool_signal()
            pace("open", "open", .9)
            assert task_id in app.state.apply_pool_signal()["resumed"]
            pace("hold", "open", .9)
            assert task_id in app.state.apply_pool_signal()["parked"]
            app.state.apply_pool_signal()

    assert q.get_task_status(task_id) == "waiting_pool"
    events = q.get_exec_state(task_id)["events"]
    assert events[-1]["event"] != "pool_hold_parked"
    assert "code" not in events[-1]

    parked_events = [e for e in events if e["event"] == "pool_hold_parked"]
    refusal_events = [e for e in events if e["event"] == "reroute_refused:model_escalation"]
    assert len(parked_events) == expected_parks
    assert len(refusal_events) == expected_parks
    assert parked_events[-1]["code"] == expected_code
    assert refusal_events[-1]["event_id"] > parked_events[-1]["event_id"]
    assert refusal_events[-1]["park_event_id"] == parked_events[-1]["event_id"]
    assert refusal_events[-1].get("target") == expected_target
    assert task_id in {t.task_id for t in q.waiting_pool_rows_by_park_code(expected_code)}
    assert _events(q, task_id, "provider_rerouted") == []
