"""#1092: cancelled lineage rows with missing repo/capability do not block live lineages."""
import json
import pytest

from agent_crew.lineage_human_gate import _TECHNICAL_AUTHORITY_START, _technical_refusal
from tests.unit.test_issue_1081cr_lineage_admission import (
    denied,
    exhausted,
    extra,
    q,  # noqa: F401
    task,
)
from tests.unit.test_issue_1216_supersede_rca_gate import corrective, two_rounds_spent

ESCALATION = {'claude': 'claude-fable-5-1'}


def _set_child_state(q, child_id, *, base_ctx, status='cancelled',
                     context_patch=None, drop_keys=(), created_at=None):
    ctx = dict(base_ctx)
    for key in drop_keys:
        ctx.pop(key, None)
    if context_patch:
        ctx.update(context_patch)
    with q._connect() as conn:
        if created_at is None:
            conn.execute(
                'UPDATE tasks SET status=?, context=? WHERE task_id=?',
                (status, json.dumps(ctx), child_id),
            )
        else:
            conn.execute(
                'UPDATE tasks SET status=?, context=?, created_at=? WHERE task_id=?',
                (status, json.dumps(ctx), created_at, child_id),
            )


def _add_child(q, child_id, parent_id, *, status='cancelled', kind='test',
               context_patch=None, drop_keys=()):
    """Insert a child row linked to parent_id, optionally mutating status/context."""
    q.enqueue(task(child_id, kind, prev_task_id=parent_id))
    with q._connect() as conn:
        raw = conn.execute(
            'SELECT context, created_at FROM tasks WHERE task_id=?', (child_id,),
        ).fetchone()
    base_ctx = json.loads(raw['context'])
    _set_child_state(
        q, child_id, base_ctx=base_ctx, status=status,
        context_patch=context_patch, drop_keys=drop_keys,
    )
    return base_ctx, raw['created_at']


@pytest.mark.parametrize('repo_case', [
    {'drop_keys': ('repo',)},
    {'context_patch': {'repo': None}},
    {'context_patch': {'repo': ''}},
])
def test_cancelled_child_lacking_repo_admits_corrective_round(q, repo_case):
    """Observed 12-26 incident: a cancelled test child without context.repo must
    not block a corrective round on the live lineage."""
    two_rounds_spent(q)
    _add_child(q, 'test-legacy-cancelled', 'review2', status='cancelled', **repo_case)
    assert q.enqueue(corrective(model_escalation=ESCALATION)) == 'corr'


def test_cancelled_child_lacking_repo_and_capability_admits_corrective_round(q):
    """Cancelled child lacking both repo and risk_declaration admits corrective round."""
    two_rounds_spent(q)
    _add_child(
        q, 'test-legacy-cancelled', 'review2', status='cancelled',
        context_patch={'capability_tags': None},
        drop_keys=('repo', 'risk_tier', 'risk_declaration'),
    )
    assert q.enqueue(corrective(model_escalation=ESCALATION)) == 'corr'


@pytest.mark.parametrize('patch, drop_keys', [
    ({'risk_tier': None}, ('repo', 'risk_declaration')),
    ({}, ('repo', 'risk_tier', 'risk_declaration')),
    ({'capability_tags': None}, ('repo',)),
    ({'capability': None}, ()),
])
def test_cancelled_child_lacking_capability_metadata_admits_extra_round(q, patch, drop_keys):
    """Same-class unknown_capability checks skip missing metadata on cancelled rows."""
    exhausted(q)
    _add_child(
        q, 'test-legacy-cancelled', 'root', status='cancelled',
        context_patch=patch, drop_keys=drop_keys,
    )
    assert q.enqueue(extra('extra1')) == 'extra1'


def test_cancelled_child_different_or_malformed_repo_still_refused(q):
    """A cancelled row with a different non-empty or malformed repo still refuses."""
    two_rounds_spent(q)
    base_ctx, _ = _add_child(q, 'test-other-repo', 'review2', status='cancelled')

    _set_child_state(
        q, 'test-other-repo', base_ctx=base_ctx, status='cancelled',
        context_patch={'repo': 'other/repo'},
    )
    denied(q, corrective(model_escalation=ESCALATION), 'conflicting_lineage_repo')

    for bad_repo in (0, False, []):
        _set_child_state(
            q, 'test-other-repo', base_ctx=base_ctx, status='cancelled',
            context_patch={'repo': bad_repo},
        )
        denied(q, corrective(model_escalation=ESCALATION), 'unknown_capability:repo')


def test_non_cancelled_rows_lacking_repo_or_capability_still_refused(q):
    """Live/terminal non-cancelled rows lacking repo or capability still refuse."""
    two_rounds_spent(q)
    base_ctx, _ = _add_child(q, 'test-live-row', 'review2', status='completed')

    for status in ('pending', 'in_progress', 'completed', 'failed', 'timed_out'):
        for repo_case in (
            {'drop_keys': ('repo',)},
            {'context_patch': {'repo': None}},
            {'context_patch': {'repo': ''}},
        ):
            _set_child_state(q, 'test-live-row', base_ctx=base_ctx, status=status, **repo_case)
            denied(q, corrective(model_escalation=ESCALATION), 'unknown_capability:repo')

    for status in ('pending', 'in_progress', 'completed', 'failed'):
        for patch, drop_keys in (
            ({'risk_tier': None}, ('risk_declaration',)),
            ({'capability_tags': None}, ()),
        ):
            _set_child_state(
                q, 'test-live-row', base_ctx=base_ctx, status=status,
                context_patch=patch, drop_keys=drop_keys,
            )
            denied(q, corrective(model_escalation=ESCALATION), 'unknown_capability')


def test_cancelled_child_explicit_gates_nonretroactive_and_incoming_still_refused(q):
    """Explicit owner/excluded/malformed/conflicting/pre-cutover checks still refuse."""
    two_rounds_spent(q)
    base_ctx, orig_created = _add_child(q, 'test-gated-cancelled', 'review2', status='cancelled')

    for patch, reason in (
        ({'risk_tier': 3}, 'owner_gate'),
        ({'owner_gate': 'HOLD'}, 'owner_gate'),
        ({'human_gate_required': True}, 'owner_gate'),
        ({'irreversible': True}, 'excluded_capability'),
        ({'external_impact': True}, 'excluded_capability'),
        ({'capability_tags': ['payments']}, 'excluded_or_unknown_capability:payments'),
        ({'capability_tags': 123}, 'unknown_capability'),
        ({'issue': 9999}, 'conflicting_lineage_issue'),
    ):
        _set_child_state(
            q, 'test-gated-cancelled', base_ctx=base_ctx, status='cancelled',
            context_patch=patch, drop_keys=('repo',), created_at=orig_created,
        )
        denied(q, corrective(model_escalation=ESCALATION), reason)

    _set_child_state(
        q, 'test-gated-cancelled', base_ctx=base_ctx, status='cancelled',
        drop_keys=('repo',), created_at=_TECHNICAL_AUTHORITY_START - 1,
    )
    denied(q, corrective(model_escalation=ESCALATION), 'nonretroactive_lineage')

    _set_child_state(
        q, 'test-gated-cancelled', base_ctx=base_ctx, status='cancelled',
        drop_keys=('repo',), created_at=orig_created,
    )
    denied(q, corrective(model_escalation=ESCALATION, capability_tags=None), 'unknown_capability')
    assert _technical_refusal({'risk_tier': None}) == 'unknown_capability'
    assert _technical_refusal({'risk_tier': 1, 'capability_tags': None}) == 'unknown_capability'
    assert _technical_refusal({'risk_tier': None}, allow_missing_capability=True) is None
    assert _technical_refusal({'risk_tier': 1, 'capability_tags': None}, allow_missing_capability=True) is None
    assert _technical_refusal({'risk_tier': 1, 'capability_tags': 123}, allow_missing_capability=True) == 'unknown_capability'
