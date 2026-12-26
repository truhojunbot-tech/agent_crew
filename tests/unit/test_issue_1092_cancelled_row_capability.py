"""#1092: cancelled lineage rows with missing repo/capability do not block live lineages."""
import json
import pytest

from agent_crew.cea.cascade_contract import decide
from agent_crew.lineage_human_gate import (
    _TECHNICAL_AUTHORITY_START, _cancelled_row_refusal, _technical_refusal,
)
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
    incoming = {'risk_tier': 1}
    assert _cancelled_row_refusal({'risk_tier': None}, incoming, 'unknown_capability') is None
    assert _cancelled_row_refusal(
        {'risk_tier': 1, 'capability_tags': None}, incoming, 'unknown_capability') is None
    assert _technical_refusal({'risk_tier': 1, 'capability_tags': 123}) == 'unknown_capability'


INCOMING = {'risk_tier': 1}
UNKNOWN_DECL = {'safety_or_live_change': None, 'broad_architecture_change': None,
                'bounded_routine_fix': None, 'human_gate_required': None,
                'declaration_source': 'unknown', 'confidence': None}


def _gate(ctx, incoming=INCOMING):
    """Cancelled-row verdict exactly as admit_lineage_extra_round computes it."""
    reason = _technical_refusal(ctx)
    return _cancelled_row_refusal(ctx, incoming, reason) if reason else None


def _enqueued_ctx(q):
    two_rounds_spent(q)
    base_ctx, created = _add_child(q, 'test-r6', 'review2', status='cancelled')
    assert base_ctx['cea_cascade']['enforced'] is False  # real enqueue stores OFF
    assert base_ctx['risk_declaration']['declaration_source'] == 'explicit'
    return base_ctx, created


@pytest.mark.parametrize('tier', ['3', True, -1, 4, 1.0, 'x', [1]])
def test_r6_present_invalid_tier_is_never_filled(q, tier):
    """r4/r5: a present invalid tier is evidence, not absence. With the declaration
    missing the row refuses (main refuses too); with a stored declaration the
    verdict is main's own (pre-existing fallback, #1450), never more permissive."""
    base_ctx, created = _enqueued_ctx(q)
    no_decl = {k: v for k, v in base_ctx.items() if k not in ('risk_declaration', 'repo')}
    no_decl['risk_tier'] = tier
    main_reason = _technical_refusal(no_decl)
    if main_reason is not None:
        assert _gate(no_decl) == main_reason
        _set_child_state(q, 'test-r6', base_ctx=base_ctx, context_patch={'risk_tier': tier},
                         drop_keys=('repo', 'risk_declaration'), created_at=created)
        denied(q, corrective(model_escalation=ESCALATION), main_reason)
    with_decl = {**base_ctx, 'risk_tier': tier}
    assert _gate(with_decl) == _technical_refusal(with_decl)


@pytest.mark.parametrize('decl', [UNKNOWN_DECL, 'corrupt', ['x'], {'safety_or_live_change': 'no'},
                                  {'declaration_source': 'explicit'}, {}])
def test_r6_present_unknown_or_corrupt_declaration_refuses(q, decl):
    """r5-2: a stored declaration (canonical unknown from the normalizer, or raw
    corrupt) is never replaced; with no tier main refuses and so does the gate."""
    base_ctx, created = _enqueued_ctx(q)
    ctx = {**base_ctx, 'risk_declaration': decl}
    ctx.pop('risk_tier', None)
    reason = _technical_refusal(ctx)
    assert reason == 'unknown_capability'
    assert _gate(ctx) == reason
    _set_child_state(q, 'test-r6', base_ctx=base_ctx, context_patch={'risk_declaration': decl},
                     drop_keys=('repo', 'risk_tier'), created_at=created)
    denied(q, corrective(model_escalation=ESCALATION), 'unknown_capability')


def _off(receipt=None):
    """The real producer (queue.py:3840 calls decide().as_record()), OFF env."""
    return decide('bounded queue fix', {}, receipt).as_record()


@pytest.mark.parametrize('cascade', [
    _off(), _off({'required_reviewer': 'codex', 'required_tester': 'gemini'}),
    {**_off(), 'enforced': 0, 'human_gate_required': 0}, {'enforced': True, 'tier': 3},
    'corrupt', None,
])
def test_r6_cascade_is_not_value_matched(q, cascade):
    """r5-3: the cascade is never compared to a canonical value or filled; a
    missing-risk row admits with ANY non-gating cascade, receipt-bearing or not,
    exactly as main does once risk is present."""
    base_ctx, _ = _enqueued_ctx(q)
    ctx = {k: v for k, v in base_ctx.items() if k not in ('risk_tier', 'risk_declaration', 'repo')}
    ctx['cea_cascade'] = cascade
    filled = {**ctx, **INCOMING}
    assert _gate(ctx) == _technical_refusal(filled)


@pytest.mark.parametrize('cascade', [{'enforced': True, 'tier': 3, 'human_gate_required': True},
                                     {**_off(), 'human_gate_required': True}])
def test_r6_gating_cascade_refuses_on_missing_risk_row(q, cascade):
    base_ctx, created = _enqueued_ctx(q)
    _set_child_state(q, 'test-r6', base_ctx=base_ctx, context_patch={'cea_cascade': cascade},
                     drop_keys=('repo', 'risk_tier', 'risk_declaration'), created_at=created)
    denied(q, corrective(model_escalation=ESCALATION), 'owner_gate')


@pytest.mark.parametrize('patch', [
    {'capability_tags': 'payments'}, {'capability': ['tests', 'orders']}, {'capabilities': 7},
    {'owner_status': 'STOP'}, {'requires_human_gate': True}, {'owner_conflict': True},
])
def test_r6_present_bad_capability_or_owner_signal_refuses_on_missing_risk_row(q, patch):
    base_ctx, created = _enqueued_ctx(q)
    ctx = {k: v for k, v in base_ctx.items() if k not in ('risk_tier', 'risk_declaration', 'repo')}
    ctx.update(patch)
    reason = _technical_refusal({**ctx, **INCOMING})
    assert reason is not None and _gate(ctx) is not None
    _set_child_state(q, 'test-r6', base_ctx=base_ctx, context_patch=patch,
                     drop_keys=('repo', 'risk_tier', 'risk_declaration'), created_at=created)
    denied(q, corrective(model_escalation=ESCALATION), 'LINEAGE_HUMAN_GATE')


def test_r6_exemption_never_beats_main_on_a_filled_row():
    """Property: the gate admits a cancelled row only if main admits the same row
    with ONLY its absent/None tier+declaration (both) and None capability keys
    taken from the incoming round."""
    import itertools
    tiers = ['ABSENT', None, 1, 3, '3', True, 1.0]
    decls = ['ABSENT', None, UNKNOWN_DECL, 'corrupt',
             {'safety_or_live_change': False, 'human_gate_required': False}]
    tags = ['ABSENT', None, ['tests'], ['payments'], 123]
    for t, d, c in itertools.product(tiers, decls, tags):
        ctx = {k: v for k, v in (('risk_tier', t), ('risk_declaration', d),
                                 ('capability_tags', c)) if v != 'ABSENT'}
        verdict = _gate(ctx)
        filled = dict(ctx)
        if ctx.get('risk_tier') is None and ctx.get('risk_declaration') is None:
            filled.pop('risk_declaration', None)
            filled['risk_tier'] = 1
        if 'capability_tags' in ctx and ctx['capability_tags'] is None:
            filled.pop('capability_tags')
        assert (verdict is None) == (_technical_refusal(filled) is None), ctx
        if _technical_refusal(ctx) is None:
            assert verdict is None
