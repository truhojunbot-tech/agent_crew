"""#1400: design approvals must pass the same result boundary as other reviews."""

# Pytest discovers the imported q, gh and notices fixtures by name.
# ruff: noqa: F401, F811
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from agent_crew import chatgpt_review as chatgpt
from agent_crew import lineage_human_gate, server
from agent_crew.pipeline import ARTIFACT_KINDS, verify_task_artifact
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from tests.unit.test_issue_1000_chatgpt_reviewer import PR, SHA, _reply, gh, notices
from tests.unit.test_issue_1081cr_lineage_admission import REPO, denied, q
from tests.unit.test_issue_1216_rev3 import (
    PR_BINDING,
    accept,
    accepted_events,
    design_review,
    pr_state,
)
from tests.unit.test_issue_1216_supersede_rca_gate import corrective, two_rounds_spent


def test_gate_and_result_boundary_share_design_kind(q, gh, monkeypatch):
    name = design_review(q, gh, monkeypatch)
    accept(q, gh, name)
    kind = accepted_events(q, name)[0]["artifact"]["kind"]
    assert kind == lineage_human_gate.DESIGN_ARTIFACT_KIND == "design"
    assert kind in ARTIFACT_KINDS
    assert pr_state(q, name) == "approve"


SCOPE = {"design_binding": PR_BINDING}
FROZEN = {"kind": "design", "scope": SCOPE, "pr_number": PR}


@pytest.mark.parametrize("context", [
    {"scope": SCOPE},
    {TaskQueue.FROZEN_REQUEST_KEY: FROZEN},
])
@pytest.mark.parametrize("verdict,findings,valid", [
    ("approve", [], True),
    ("request_changes", ["Missing acceptance criteria"], True),
    ("request_changes", [], False),
    (None, [], False),
])
def test_design_requires_review_result(context, verdict, findings, valid):
    task = TaskRequest("r", "review", "design", context={
        "artifact_kind": "design", "pr_number": PR, **context})
    result = TaskResult("r", "completed", "review", verdict=verdict, findings=findings)
    assert verify_task_artifact(task, result, repo_cwd="")[0] is valid


@pytest.mark.parametrize("role,context,reason", [
    ("implement", {"scope": SCOPE}, "design:review_required"),
    ("test", {TaskQueue.FROZEN_REQUEST_KEY: FROZEN}, "design:review_required"),
    ("discuss", {"scope": SCOPE}, "design:review_required"),
    ("review", {}, "design:binding_required"),
    ("review", {"scope": {"design_binding": {"pr_number": True}}}, "design:binding_required"),
    ("review", {"scope": {"design_binding": []}}, "design:binding_required"),
    ("review", {TaskQueue.FROZEN_REQUEST_KEY: {"kind": "design"}}, "design:binding_required"),
    ("review", {TaskQueue.FROZEN_REQUEST_KEY: dict(FROZEN, kind="commit")}, "design:kind_mismatch"),
    ("review", {"scope": {"design_binding": {"pr_number": PR + 1}}}, "design:pr_mismatch"),
    ("review", {"scope": SCOPE, "pr_number": PR + 1}, "design:pr_mismatch"),
    ("review", {TaskQueue.FROZEN_REQUEST_KEY: dict(FROZEN, pr_number=PR + 1)}, "design:pr_mismatch"),
])
def test_design_refuses_unbound_or_wrong_review(role, context, reason):
    task = TaskRequest("r", role, "design", context={"artifact_kind": "design", **context})
    result = TaskResult("r", "completed", "review", verdict="approve", pr_number=PR)
    assert verify_task_artifact(task, result, repo_cwd="") == (False, reason)


def test_design_binding_does_not_supply_the_reviewed_pr():
    task = TaskRequest("r", "review", "design", context={"artifact_kind": "design", "scope": SCOPE})
    result = TaskResult("r", "completed", "review", verdict="approve")
    assert not verify_task_artifact(task, result, repo_cwd="")[0]
    result.pr_number = PR
    assert verify_task_artifact(task, result, repo_cwd="")[0]


def test_reconcile_held_design_approval_admits_corrective_round(q, gh, notices, monkeypatch):
    name = design_review(q, gh, monkeypatch, repo=REPO, issue_number=1081)
    two_rounds_spent(q)
    gh.reply(REPO, PR, _reply(name, SHA, "VERDICT: approve", ""))
    reply_id = gh.threads[REPO, PR][-1]["id"]
    monkeypatch.setattr(chatgpt, "GhClient", lambda: gh)
    monkeypatch.setattr(server._contract_emit, "schedule_emit", lambda *a: None)
    monkeypatch.setattr(server, "review_publication_decision",
                        lambda *a, **kw: SimpleNamespace(publish=True))
    monkeypatch.setattr("agent_crew.github.post_review_comment", lambda **kw: True)
    monkeypatch.setattr(server, "_pipeline_auto_enqueue_test", lambda *a, **kw: None)
    app = server.create_app(q._db_path, project="agent_crew", watchdog_disabled=True)
    with TestClient(app):
        # Reproduce the pre-fix boundary using the real submit handler and capture
        # its callback for explicit single-row reconciliation of the failed review.
        with (
            patch.object(server, "verify_task_artifact",
                         return_value=(False, "unsupported artifact_kind 'design'")),
            patch.object(chatgpt, "reconcile_chatgpt_reviews",
                         wraps=chatgpt.reconcile_chatgpt_reviews) as reconcile,
        ):
            app.state.watchdog_tick(time.time())
            submit = reconcile.call_args.kwargs["submit_review_result_fn"]
        held = q.get_task(name)
        assert held.status == "failed" and held.error_info["reason"] == "no_artifact"
        assert held.verdict == "approve" and not accepted_events(q, name)
        request = corrective(rca={"category": "DESIGN", "design_binding": PR_BINDING,
                                  "design_review_ref": name},
                             model_escalation={"claude": "claude-fable-5-1"})
        denied(q, request, "corrective_round:design_review_unresolved")

        outcome = chatgpt.reconcile_chatgpt_review(
            q, held, gh=gh, submit_review_result_fn=submit, now=time.time() + chatgpt.poll_seconds())
        assert outcome.action == "review_completed", outcome
        assert len(gh.posted) == 1
        assert q.get_task(name).status == "completed"
        assert [event["reply_comment_id"] for event in accepted_events(q, name)] == [reply_id]
        assert q.enqueue(request) == "corr"
