"""Mechanical lineage-gate refusals carry the exact fields to repost."""
import json

import pytest
from fastapi.testclient import TestClient

from agent_crew import next_admissible as na
from agent_crew.server import create_app
from tests.unit.test_issue_1081cr_lineage_admission import (
    denied, exhausted, extra, refuse, review, task,
)
from tests.unit.test_issue_1081cr_lineage_admission import (
    q as q,  # noqa: PLC0414 - expose the shared pytest fixture
)


@pytest.fixture(autouse=True)
def offline_comments(monkeypatch):
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: False)


def test_review_already_used_names_the_unused_refused_review(q):
    exhausted(q)
    q.enqueue(extra('extra1'))
    review(q, 'extra1', 'review2')
    refuse(q, 'review2')
    error = denied(q, extra('dup', 'review', 'c222'), 'review_already_used')
    hint = error.next_admissible
    assert hint['action'] == 'repost'
    assert hint['set'] == {'context.prev_task_id': 'review2'}
    assert hint['drop'] == []
    assert hint['gate_dry_run'] == 'admitted'
    assert hint['authority'] == na.LADDER_AUTHORITY_REF
    # The hint is exactly what the gate then admits.
    assert q.enqueue(extra('dup', 'review2', 'c222')) == 'dup'


def test_durable_refusal_without_refused_row_says_test_first(q):
    q.enqueue(task('root'))
    review(q, 'root')
    error = denied(q, extra('too-early'), 'durable_refusal_required')
    hint = error.next_admissible
    assert hint['action'] == 'test_then_round'
    assert hint['steps'][0] == {'task_type': 'test', 'prev_task_id': 'review',
                                'why': 'the crew records successor_refused on a failing test'}
    assert hint['steps'][1]['set'] == {'context.prev_task_id': '$steps[0].task_id'}
    assert hint['rung'] == 'technical_extra_round'


def test_extra_rounds_exhausted_names_the_design_round(q):
    exhausted(q)
    q.enqueue(extra('extra1'))
    review(q, 'extra1', 'review2')
    refuse(q, 'review2')
    q.enqueue(extra('extra2', 'review2', 'c222'))
    review(q, 'extra2', 'review3')
    refuse(q, 'review3')
    error = denied(q, extra('third', 'review3', 'c333'), 'extra_rounds_exhausted')
    hint = error.next_admissible
    assert hint['rung'] == 'design_round'
    assert hint['set'] == {
        'context.prev_task_id': 'review3',
        'context.capability_id': 'lineage_design_round',
        'context.technical_extra_round.grant_kind': 'technical_extra_round',
        'context.technical_extra_round.design_reconciliation': 1,
        'context.technical_extra_round.authorizer': 'alfred',
    }
    # The decision itself still needs its signed DR; record=False skips only that.
    assert hint['gate_dry_run'] == 'admitted'
    assert any('design_decision_id' in r for r in hint['requires'])


def test_design_capability_refusal_names_the_capability(q):
    exhausted(q)
    q.enqueue(extra('extra1'))
    review(q, 'extra1', 'review2')
    refuse(q, 'review2')
    q.enqueue(extra('extra2', 'review2', 'c222'))
    review(q, 'extra2', 'review3')
    refuse(q, 'review3')
    request = extra('dr1', 'review3', 'c333')
    request.context['technical_extra_round'].update(
        authorizer='alfred', design_reconciliation=8094496603)
    # Quota's #528 ask: a comment id as the round number and no capability.
    error = denied(q, request, 'invalid_technical_extra_round:design_capability_mismatch')
    assert error.next_admissible['set'] == {
        'context.capability_id': 'lineage_design_round',
        'context.technical_extra_round.design_reconciliation': 1,
        'context.technical_extra_round.authorizer': 'alfred',
    }
    assert error.next_admissible['gate_dry_run'] == 'admitted'


@pytest.mark.parametrize('reason', [
    'owner_gate:canary_HELD', 'terminal_rounds_exhausted', 'conflicting_lineage_pr',
    'ADMIT_REFRESH_REQUIRED', 'invalid_failure_rca:category',
])
def test_judgement_codes_get_no_hint(q, reason):
    exhausted(q)
    with q._connect() as conn:
        assert na.next_admissible_for_refusal(
            conn, project='agent_crew', reason=reason, task_id='x',
            context=extra('x').context) is None


def test_next_rung_order():
    base = dict(total=0, inherited_extra=0, designs=0, has_corrective=False, has_terminal=False)
    assert na.next_rung(base) == 'technical_extra_round'
    assert na.next_rung({**base, 'total': 1}) == 'technical_extra_round'
    assert na.next_rung({**base, 'total': 2}) == 'design_round'
    assert na.next_rung({**base, 'total': 3, 'designs': 1}) == 'corrective_round'
    assert na.next_rung({**base, 'total': 3, 'inherited_extra': 3}) is None
    assert na.next_rung({**base, 'total': 4, 'designs': 1, 'has_corrective': True}) is None
    assert na.next_rung({**base, 'has_terminal': True}) is None


def test_cap_refusal_notice_carries_next_rung(q):
    exhausted(q)
    with q._connect() as conn:
        rows = conn.execute(
            "SELECT event, fields FROM task_exec_events WHERE task_id='review' "
            "AND event IN ('next_admissible', 'coordinator_notice') ORDER BY event_id").fetchall()
    hint = json.loads(next(r['fields'] for r in rows if r['event'] == 'next_admissible'))
    assert hint['rung'] == 'technical_extra_round'
    assert hint['set']['context.prev_task_id'] == 'review'
    assert hint['set']['context.technical_extra_round.grant_kind'] == 'technical_extra_round'
    notices = [r['fields'] for r in rows if r['event'] == 'coordinator_notice']
    assert any('next_admissible=technical_extra_round' in n for n in notices), notices


def test_http_409_carries_next_admissible(q):
    exhausted(q)
    q.enqueue(extra('extra1'))
    review(q, 'extra1', 'review2')
    refuse(q, 'review2')
    with TestClient(create_app(str(q.db_path), project='agent_crew')) as client:
        request = extra('http-dup', 'review', 'c222')
        response = client.post('/tasks', json=request.__dict__,
                               headers={'X-Agent-Crew-Project': 'agent_crew'})
    assert response.status_code == 409, response.text
    detail = response.json()['detail']
    assert detail['reason'] == 'review_already_used'
    assert detail['next_admissible']['set'] == {'context.prev_task_id': 'review2'}


def test_hint_failure_never_changes_the_refusal(q, monkeypatch):
    exhausted(q)
    q.enqueue(extra('extra1'))

    def boom(*a, **kw):
        raise RuntimeError('hint bug')
    monkeypatch.setattr(na, 'next_admissible_for_refusal', boom)
    error = denied(q, extra('dup', 'review', 'c222'), 'review_already_used')
    assert error.next_admissible is None


# ── PR 1452 review regressions ───────────────────────────────────────────

def _parsed(*rows):
    return [({"task_id": t, "task_type": "implement", "status": "failed",
              "created_at": 1.0, "pr_number": 5}, ctx) for t, ctx in rows]


@pytest.mark.parametrize("head", ["\ud800abcdef0", "zzzzzzz", "abc"])
def test_replacement_hint_needs_a_hex_head(head):
    parsed = _parsed(("target", {"result_commit": head}))
    assert na.next_admissible_for_refusal(
        None, project="p", reason="invalid_replacement_target:not_failed", task_id="new",
        context={"replaces_task_id": "target"}, parsed=parsed) is None


def test_replacement_hint_names_reviewed_sha():
    parsed = _parsed(("target", {"result_commit": "abcdef0123"}))
    hint = na.next_admissible_for_refusal(
        None, project="p", reason="invalid_replacement_target:not_failed", task_id="new",
        context={"replaces_task_id": "target"}, parsed=parsed)
    assert hint["steps"][0]["reviewed_sha"] == "abcdef0123"
    assert "review_sha" not in hint["steps"][0]


def test_attach_drops_an_unencodable_hint(monkeypatch):
    from agent_crew.lineage_human_gate import LineageHumanGateError
    monkeypatch.setattr(na, "next_admissible_for_refusal", lambda *a, **k: {"x": "\ud800"})
    exc = LineageHumanGateError("b", "review_already_used")
    assert na.attach(exc, None, project="p", task_id="t", context={}).next_admissible is None


def test_corrective_rung_is_named_without_guessed_fields():
    hint = na._named_rung("corrective_round")
    assert "set" not in hint and hint["rung"] == "corrective_round"


def test_repost_without_admitting_dry_run_is_no_hint():
    assert na._repost({"context.prev_task_id": "r"}, context={}, dry_run=None) is None
    assert na._repost({"context.prev_task_id": "r"}, context={},
                      dry_run=lambda c: "extra_rounds_exhausted") is None
