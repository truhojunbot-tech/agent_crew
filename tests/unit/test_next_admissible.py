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


def test_durable_refusal_without_refused_row_gets_no_hint(q):
    # The next step needs a test that has not run yet; the gate cannot judge
    # a future refusal, so nothing is proposed (Codex PR 1452 r2 P1-5).
    q.enqueue(task('root'))
    review(q, 'root')
    error = denied(q, extra('too-early'), 'durable_refusal_required')
    assert error.next_admissible is None


def _two_rounds_used(q):
    exhausted(q)
    q.enqueue(extra('extra1'))
    review(q, 'extra1', 'review2')
    refuse(q, 'review2')
    q.enqueue(extra('extra2', 'review2', 'c222'))
    review(q, 'extra2', 'review3')
    refuse(q, 'review3')


def test_extra_rounds_exhausted_gets_no_design_hint(q):
    # A design round's signed decision is verified only on the recording
    # path, so the read-only gate cannot vouch for it (Codex PR 1452 r3 P1-1).
    _two_rounds_used(q)
    error = denied(q, extra('third', 'review3', 'c333'), 'extra_rounds_exhausted')
    assert error.next_admissible is None


def test_design_capability_refusal_gets_no_hint(q):
    _two_rounds_used(q)
    request = extra('dr1', 'review3', 'c333')
    request.context['technical_extra_round'].update(
        authorizer='alfred', design_reconciliation=8094496603)
    error = denied(q, request, 'invalid_technical_extra_round:design_capability_mismatch')
    assert error.next_admissible is None


def test_drafted_design_or_corrective_grant_gets_no_predecessor_hint(q):
    exhausted(q)
    q.enqueue(extra('extra1'))
    review(q, 'extra1', 'review2')
    refuse(q, 'review2')
    for update in ({'design_reconciliation': 1, 'authorizer': 'alfred'},
                   {'grant_kind': 'corrective_round'}):
        ctx = extra('dup', 'review', 'c222').context
        ctx['technical_extra_round'].update(update)
        with q._connect() as conn:
            assert na.next_admissible_for_refusal(
                conn, project='agent_crew', reason='review_already_used', task_id='dup',
                context=ctx, dry_run=lambda c: None) is None


def test_reused_task_id_gets_no_hint(q):
    # Codex PR 1452 r3 P1-2: the repost would fail on the task id itself.
    exhausted(q)
    q.enqueue(extra('extra1'))
    review(q, 'extra1', 'review2')
    refuse(q, 'review2')
    from agent_crew.lineage_human_gate import LineageHumanGateError
    with pytest.raises(LineageHumanGateError, match='review_already_used') as e:
        q.enqueue(extra('extra1', 'review', 'c222'))
    assert e.value.next_admissible is None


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


def test_cap_refusal_notice_carries_no_unverified_hint(q):
    # The notice path has no gate dry run (owner holds, replacement
    # allowances), so it proposes nothing (Codex PR 1452 r2 P1-7).
    exhausted(q)
    with q._connect() as conn:
        rows = conn.execute(
            "SELECT event, fields FROM task_exec_events WHERE task_id='review' "
            "AND event IN ('next_admissible', 'coordinator_notice') ORDER BY event_id").fetchall()
    assert not [r for r in rows if r['event'] == 'next_admissible']
    assert not any('next_admissible=' in r['fields'] for r in rows)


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

def test_replacement_target_refusal_gets_no_hint(q):
    # review_then_corrective depended on a future review; removed (r2 P1-5).
    exhausted(q)
    with q._connect() as conn:
        assert na.next_admissible_for_refusal(
            conn, project='agent_crew', reason='invalid_replacement_target:not_failed',
            task_id='x', context=extra('x').context, dry_run=lambda c: None) is None


def test_no_dry_run_no_hint(q):
    exhausted(q)
    q.enqueue(extra('extra1'))
    review(q, 'extra1', 'review2')
    refuse(q, 'review2')
    with q._connect() as conn:
        assert na.next_admissible_for_refusal(
            conn, project='agent_crew', reason='review_already_used', task_id='dup',
            context=extra('dup', 'review', 'c222').context) is None


def test_hint_needs_the_superseding_root_gate_too(q, monkeypatch):
    # A candidate the lineage gate admits but the superseding-root gate
    # refuses is no hint (r2 P1-4).
    from agent_crew import lineage_human_gate as lhg
    from agent_crew.lineage_human_gate import LineageHumanGateError
    exhausted(q)
    q.enqueue(extra('extra1'))
    review(q, 'extra1', 'review2')
    refuse(q, 'review2')
    def refuse_supersede(conn, *, task_id, task_context, **kw):
        # Only the dry run's candidate (moved onto review2) is refused.
        if task_id == 'dup' and task_context.get('prev_task_id') == 'review2':
            raise LineageHumanGateError(task_id, 'superseding_root_requires_rca')
        return None
    monkeypatch.setattr(lhg, 'admit_superseding_root', refuse_supersede)
    error = denied(q, extra('dup', 'review', 'c222'), 'review_already_used')
    assert error.next_admissible is None


def test_extra_rounds_exhausted_gets_no_corrective_hint(q):
    # The gate admits no technical or design round here; the corrective
    # model is judgement, so there is no hint.
    with q._connect() as conn:
        assert na.next_admissible_for_refusal(
            conn, project='agent_crew', reason='extra_rounds_exhausted', task_id='x',
            context={'prev_task_id': 'missing'}, dry_run=lambda c: None) is None


def test_attach_drops_an_unencodable_hint(monkeypatch):
    from agent_crew.lineage_human_gate import LineageHumanGateError
    monkeypatch.setattr(na, "next_admissible_for_refusal", lambda *a, **k: {"x": "\ud800"})
    exc = LineageHumanGateError("b", "review_already_used")
    assert na.attach(exc, None, project="p", task_id="t", context={}).next_admissible is None
