"""#1092: cancelled lineage rows with missing repo/capability do not block live lineages."""
import json
import pytest

from agent_crew.lineage_human_gate import _TECHNICAL_AUTHORITY_START, _technical_refusal
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue, _normalize_risk_declaration
from agent_crew.risk_tier import InvalidRiskTierError, risk_declaration
from tests.unit.test_issue_1081cr_lineage_admission import (
    REPO,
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


def _admitted_round_events(q, root_id='root'):
    return [
        event for event in q.get_exec_state(root_id)['events']
        if event['event'] == 'lineage_extra_round_admitted'
    ]


_MALFORMED_RISK_CASES = (
    (
        {'risk_declaration': {'human_gate_required': False, 'safety_or_live_change': 'true'}},
        ('repo', 'risk_tier'),
    ),
    (
        {'risk_declaration': {'human_gate_required': 'HOLD', 'safety_or_live_change': False}},
        ('repo', 'risk_tier'),
    ),
    (
        {'risk_tier': '3'},
        ('repo', 'risk_declaration'),
    ),
    (
        {'risk_tier': '1'},
        ('repo', 'risk_declaration'),
    ),
    (
        {'risk_tier': True},
        ('repo', 'risk_declaration'),
    ),
    (
        {'risk_tier': 4},
        ('repo', 'risk_declaration'),
    ),
    (
        {'risk_declaration': {'safety_or_live_change': 'true'}},
        ('repo', 'risk_tier'),
    ),
    (
        {'risk_tier': 1, 'risk_declaration': {'safety_or_live_change': 'true'}},
        ('repo',),
    ),
    (
        {'risk_declaration': {'human_gate_required': 'HOLD'}},
        ('repo', 'risk_tier'),
    ),
    (
        {'risk_declaration': {'broad_architecture_change': 'yes'}},
        ('repo', 'risk_tier'),
    ),
    (
        {'risk_declaration': 'low'},
        ('repo', 'risk_tier'),
    ),
    (
        {'risk_declaration': {'declaration_source': 'explicit'}},
        ('repo', 'risk_tier'),
    ),
    (
        {'risk_declaration': {'declaration_source': 'inherited'}},
        ('repo', 'risk_tier'),
    ),
    (
        {'risk_declaration': {'declaration_source': 'heuristic'}},
        ('repo', 'risk_tier'),
    ),
    (
        {'risk_declaration': {'owner_gate': 'HOLD'}},
        ('repo', 'risk_tier'),
    ),
    (
        {'human_gate_required': 'true'},
        ('repo', 'risk_tier', 'risk_declaration'),
    ),
    (
        {'external_impact': 'true'},
        ('repo', 'risk_tier', 'risk_declaration'),
    ),
    (
        {'cea_cascade': {'human_gate_required': 'true'}},
        ('repo', 'risk_tier', 'risk_declaration'),
    ),
)

_UNKNOWN_RISK_DECLARATION = {
    'safety_or_live_change': None,
    'broad_architecture_change': None,
    'bounded_routine_fix': None,
    'human_gate_required': None,
    'declaration_source': 'unknown',
    'confidence': None,
}


def test_cancelled_child_malformed_risk_evidence_refuses_corrective_without_ledger_write(q):
    """Malformed/ambiguous non-null risk evidence refuses corrective rounds identically
    on cancelled and non-cancelled siblings and writes no admission ledger event."""
    two_rounds_spent(q)
    base_ctx, _ = _add_child(q, 'test-malformed-cancelled', 'review2', status='cancelled')
    before_events = len(_admitted_round_events(q))
    assert before_events == 2

    for patch, drop_keys in _MALFORMED_RISK_CASES:
        reasons = {}
        for status in ('completed', 'cancelled'):
            # Keep repo on non-cancelled rows so they reach _technical_refusal
            # rather than failing earlier on unknown_capability:repo.
            effective_drops = (
                tuple(k for k in drop_keys if k != 'repo')
                if status != 'cancelled' else drop_keys
            )
            _set_child_state(
                q, 'test-malformed-cancelled', base_ctx=base_ctx, status=status,
                context_patch=patch, drop_keys=effective_drops,
            )
            err = denied(q, corrective(model_escalation=ESCALATION), 'unknown_capability')
            reasons[status] = err.reason
            assert len(_admitted_round_events(q)) == before_events
        assert reasons['cancelled'] == reasons['completed'] == 'unknown_capability'

    # Positive control: genuinely null/unknown legacy risk_declaration still admits when cancelled,
    # while refusing on a non-cancelled sibling.
    _set_child_state(
        q, 'test-malformed-cancelled', base_ctx=base_ctx, status='completed',
        context_patch={'risk_declaration': _UNKNOWN_RISK_DECLARATION},
        drop_keys=('repo', 'risk_tier'),
    )
    denied(q, corrective(model_escalation=ESCALATION), 'unknown_capability:repo')
    _set_child_state(
        q, 'test-malformed-cancelled', base_ctx=base_ctx, status='completed',
        context_patch={'risk_declaration': _UNKNOWN_RISK_DECLARATION},
        drop_keys=('risk_tier',),
    )
    denied(q, corrective(model_escalation=ESCALATION), 'unknown_capability')
    assert len(_admitted_round_events(q)) == before_events

    _set_child_state(
        q, 'test-malformed-cancelled', base_ctx=base_ctx, status='cancelled',
        context_patch={'risk_declaration': _UNKNOWN_RISK_DECLARATION},
        drop_keys=('repo', 'risk_tier'),
    )
    assert q.enqueue(corrective(model_escalation=ESCALATION)) == 'corr'
    assert len(_admitted_round_events(q)) == before_events + 1


def test_cancelled_child_malformed_risk_evidence_refuses_extra_without_ledger_write(q):
    """Malformed/ambiguous non-null risk evidence refuses extra rounds identically
    on cancelled and non-cancelled siblings and writes no admission ledger event."""
    exhausted(q)
    base_ctx, _ = _add_child(q, 'test-malformed-extra', 'root', status='cancelled')
    assert _admitted_round_events(q) == []

    for patch, drop_keys in _MALFORMED_RISK_CASES:
        reasons = {}
        for status in ('completed', 'cancelled'):
            effective_drops = (
                tuple(k for k in drop_keys if k != 'repo')
                if status != 'cancelled' else drop_keys
            )
            _set_child_state(
                q, 'test-malformed-extra', base_ctx=base_ctx, status=status,
                context_patch=patch, drop_keys=effective_drops,
            )
            err = denied(q, extra('extra1'), 'unknown_capability')
            reasons[status] = err.reason
            assert _admitted_round_events(q) == []
        assert reasons['cancelled'] == reasons['completed'] == 'unknown_capability'

    # Explicit true in risk_declaration still returns owner_gate / excluded_capability.
    for patch, expected in (
        ({'risk_declaration': {'human_gate_required': True, 'safety_or_live_change': False}},
         'owner_gate'),
        ({'risk_declaration': {'human_gate_required': False, 'safety_or_live_change': True}},
         'excluded_capability'),
    ):
        _set_child_state(
            q, 'test-malformed-extra', base_ctx=base_ctx, status='cancelled',
            context_patch=patch, drop_keys=('repo', 'risk_tier'),
        )
        denied(q, extra('extra1'), expected)
        assert _admitted_round_events(q) == []

    # Direct unit assertions on _technical_refusal for every malformed case.
    for patch, _ in _MALFORMED_RISK_CASES:
        assert _technical_refusal(patch) == 'unknown_capability'
        assert _technical_refusal(patch, allow_missing_capability=True) == 'unknown_capability'
    assert _technical_refusal({'risk_declaration': _UNKNOWN_RISK_DECLARATION}) == 'unknown_capability'
    assert _technical_refusal(
        {'risk_declaration': _UNKNOWN_RISK_DECLARATION}, allow_missing_capability=True,
    ) is None

    # Positive control: genuinely absent risk metadata on cancelled sibling admits extra round.
    _set_child_state(
        q, 'test-malformed-extra', base_ctx=base_ctx, status='cancelled',
        context_patch={'risk_tier': None, 'risk_declaration': None},
        drop_keys=('repo',),
    )
    assert q.enqueue(extra('extra1')) == 'extra1'
    assert len(_admitted_round_events(q)) == 1


_REAL_WRITER_MALFORMED_CASES = (
    pytest.param(
        {'risk_tier': 1, 'risk_declaration': {
            'bounded_routine_fix': True,
            'safety_or_live_change': 'true',
            'human_gate_required': False,
        }},
        id='tier1_safety_string_true',
    ),
    pytest.param(
        {'risk_tier': 1, 'risk_declaration': {
            'human_gate_required': 'HOLD',
            'safety_or_live_change': False,
        }},
        id='tier1_human_gate_string_hold',
    ),
    pytest.param(
        {'risk_tier': 1, 'risk_declaration': {'safety_or_live_change': 'true'}},
        id='tier1_only_malformed_safety',
    ),
    pytest.param(
        {'risk_tier': 1, 'risk_declaration': {'human_gate_required': 'HOLD'}},
        id='tier1_only_malformed_gate',
    ),
    pytest.param(
        {'risk_tier': 1, 'risk_declaration': 'low'},
        id='tier1_non_mapping_declaration',
    ),
    pytest.param(
        {'risk_tier': 1, 'risk_declaration': {'owner_gate': 'HOLD'}},
        id='tier1_unknown_declaration_key',
    ),
    pytest.param(
        {'risk_tier': 1, 'risk_declaration': {'declaration_source': 'explicit'}},
        id='tier1_explicit_without_bools',
    ),
    pytest.param(
        {'risk_tier': 1, 'risk_declaration': {
            'declaration_source': 'unknown',
            'safety_or_live_change': False,
        }},
        id='tier1_contradictory_unknown_with_bool',
    ),
    pytest.param(
        {'risk_tier': 1, 'human_gate_required': 'HOLD'},
        id='tier1_top_level_malformed_gate',
    ),
)


def _fresh_queue(tmp_db):
    reloaded = TaskQueue(tmp_db)
    reloaded._resolve_review_head = lambda *a: ''
    return reloaded


@pytest.mark.parametrize('extra_ctx', _REAL_WRITER_MALFORMED_CASES)
def test_real_enqueue_normalize_cancel_reload_refuses_corrective_without_ledger_write(
    q, tmp_db, extra_ctx,
):
    """Real q.enqueue -> post-commit normalization -> q.cancel -> fresh reload must keep
    malformed risk metadata in typed invalid state and refuse corrective rounds with zero
    admission ledger writes."""
    two_rounds_spent(q)
    before_events = len(_admitted_round_events(q))
    assert before_events == 2

    child_id = 'test-real-malformed'
    q.enqueue(task(child_id, 'test', prev_task_id='review2', **extra_ctx))

    # Post-commit normalization must not erase malformed inputs to null/explicit/unknown.
    reloaded = _fresh_queue(tmp_db)
    persisted = reloaded.get_task_context(child_id)['risk_declaration']
    assert persisted['declaration_source'] == 'invalid'
    assert persisted['confidence'] is None

    # Non-cancelled row refuses identically with zero ledger writes.
    denied(reloaded, corrective(model_escalation=ESCALATION), 'unknown_capability')
    assert len(_admitted_round_events(reloaded)) == before_events

    # Real cancellation (no SQL UPDATE), then reload from disk.
    assert reloaded.cancel(child_id) is True
    reloaded = _fresh_queue(tmp_db)
    assert reloaded.get_task_status(child_id) == 'cancelled'

    denied(reloaded, corrective(model_escalation=ESCALATION), 'unknown_capability')
    assert len(_admitted_round_events(reloaded)) == before_events


@pytest.mark.parametrize('extra_ctx', _REAL_WRITER_MALFORMED_CASES[:4])
def test_real_enqueue_normalize_cancel_reload_refuses_extra_without_ledger_write(
    q, tmp_db, extra_ctx,
):
    """Real q.enqueue -> post-commit normalization -> q.cancel -> fresh reload must refuse
    extra rounds identically on cancelled and non-cancelled rows with zero ledger writes."""
    exhausted(q)
    assert _admitted_round_events(q) == []

    child_id = 'test-real-malformed-extra'
    q.enqueue(task(child_id, 'test', prev_task_id='root', **extra_ctx))

    reloaded = _fresh_queue(tmp_db)
    persisted = reloaded.get_task_context(child_id)['risk_declaration']
    assert persisted['declaration_source'] == 'invalid'
    assert persisted['confidence'] is None

    denied(reloaded, extra('extra1'), 'unknown_capability')
    assert _admitted_round_events(reloaded) == []

    assert reloaded.cancel(child_id) is True
    reloaded = _fresh_queue(tmp_db)
    assert reloaded.get_task_status(child_id) == 'cancelled'

    denied(reloaded, extra('extra1'), 'unknown_capability')
    assert _admitted_round_events(reloaded) == []


def test_real_writer_preserves_explicit_gate_alongside_malformed_field(q, tmp_db):
    """Malformed sibling field alongside an explicit true gate still refuses with the
    stricter owner_gate / excluded_capability reason after enqueue->normalize->cancel->reload."""
    exhausted(q)
    q.enqueue(task('test-gate-plus-bad', 'test', prev_task_id='root', risk_declaration={
        'human_gate_required': True,
        'safety_or_live_change': 'true',
    }))
    assert q.cancel('test-gate-plus-bad') is True
    reloaded = _fresh_queue(tmp_db)
    persisted = reloaded.get_task_context('test-gate-plus-bad')['risk_declaration']
    assert persisted['declaration_source'] == 'invalid'
    assert persisted['human_gate_required'] is True
    denied(reloaded, extra('extra1'), 'owner_gate')
    assert _admitted_round_events(reloaded) == []


def test_real_writer_controls_absent_valid_explicit_true_tier3_other_repo(
    tmp_path, monkeypatch,
):
    """Controls through real enqueue -> cancel -> reload remain unchanged."""
    monkeypatch.setenv('AGENT_CREW_REVIEW_FIX_MAX_ROUNDS', '1')
    monkeypatch.setenv('AGENT_CREW_CEA_MODE', 'off')
    monkeypatch.delenv('AGENT_CREW_RISK_TIER_ENFORCEMENT', raising=False)
    monkeypatch.setattr(TaskQueue, '_resolve_review_head', lambda *a: '')

    # 1. Genuinely absent/null legacy cancelled child passes extra round.
    db1 = str(tmp_path / 'absent.db')
    q1 = TaskQueue(db1)
    exhausted(q1)
    q1.enqueue(TaskRequest(
        'test-absent', 'test', 'legacy child', project='agent_crew',
        branch='agent/1081cr-test',
        context={'issue': 1081, 'pr_number': 1090, 'prev_task_id': 'root'},
    ))
    assert q1.get_task_context('test-absent')['risk_declaration']['declaration_source'] == 'unknown'
    denied(q1, extra('extra1'), 'unknown_capability:repo')
    assert q1.cancel('test-absent') is True
    q1_reloaded = _fresh_queue(db1)
    assert q1_reloaded.enqueue(extra('extra1')) == 'extra1'
    assert len(_admitted_round_events(q1_reloaded)) == 1

    # 2. Explicit valid tier1/technical cancelled child passes.
    db2 = str(tmp_path / 'valid.db')
    q2 = TaskQueue(db2)
    exhausted(q2)
    q2.enqueue(task('test-valid', 'test', prev_task_id='root', risk_tier=1, risk_declaration={
        'safety_or_live_change': False,
        'broad_architecture_change': False,
        'bounded_routine_fix': True,
        'human_gate_required': False,
    }))
    assert q2.get_task_context('test-valid')['risk_declaration']['declaration_source'] == 'explicit'
    assert q2.cancel('test-valid') is True
    q2_reloaded = _fresh_queue(db2)
    assert q2_reloaded.enqueue(extra('extra1')) == 'extra1'

    # 3. Explicit safety true cancelled child refuses with excluded_capability.
    db3 = str(tmp_path / 'safety_true.db')
    q3 = TaskQueue(db3)
    exhausted(q3)
    q3.enqueue(task('test-safety-true', 'test', prev_task_id='root', risk_tier=1, risk_declaration={
        'safety_or_live_change': True,
        'human_gate_required': False,
    }))
    assert q3.cancel('test-safety-true') is True
    q3_reloaded = _fresh_queue(db3)
    denied(q3_reloaded, extra('extra1'), 'excluded_capability')
    assert _admitted_round_events(q3_reloaded) == []

    # 4. Enforced tier 3 cancelled child produces tier3/true cea_cascade and refuses owner_gate.
    monkeypatch.setenv('AGENT_CREW_RISK_TIER_ENFORCEMENT', '1')
    db4 = str(tmp_path / 'tier3.db')
    q4 = TaskQueue(db4)
    exhausted(q4)
    q4.enqueue(task('test-tier3', 'test', prev_task_id='root', risk_tier=3))
    cascade = q4.get_task_context('test-tier3')['cea_cascade']
    assert cascade['enforced'] is True
    assert cascade['tier'] == 3
    assert cascade['human_gate_required'] is True
    assert q4.cancel('test-tier3') is True
    q4_reloaded = _fresh_queue(db4)
    denied(q4_reloaded, extra('extra1'), 'owner_gate')
    assert _admitted_round_events(q4_reloaded) == []

    # 5. Other-repo cancelled child refuses conflicting_lineage_repo.
    db5 = str(tmp_path / 'other_repo.db')
    q5 = TaskQueue(db5)
    exhausted(q5)
    q5.enqueue(task('test-other-repo', 'test', prev_task_id='root', repo='other/repo'))
    assert q5.cancel('test-other-repo') is True
    q5_reloaded = _fresh_queue(db5)
    denied(q5_reloaded, extra('extra1'), 'conflicting_lineage_repo')
    assert _admitted_round_events(q5_reloaded) == []


_MALFORMED_CASCADE_CASES = (
    {'enforced': True, 'tier': 3, 'human_gate_required': None},
    {'enforced': True, 'tier': 3, 'human_gate_required': False},
    {'enforced': True, 'tier': '3', 'human_gate_required': False},
    {'enforced': True, 'tier': '3', 'human_gate_required': None},
    {'enforced': True, 'tier': None, 'human_gate_required': False},
    {'enforced': False, 'tier': 3, 'human_gate_required': False},
    {'enforced': True, 'tier': 1, 'human_gate_required': False, 'metadata': {'risk_tier': 3}},
    {'enforced': True, 'tier': 1, 'human_gate_required': False, 'metadata': {'risk_tier': '3'}},
    {'enforced': 'true', 'tier': 1, 'human_gate_required': False},
    {'human_gate_required': 'true'},
)


def test_cancelled_child_contradictory_and_malformed_cea_cascade_refuses_both_paths(q, tmp_db):
    """Contradictory/malformed cea_cascade records are present risk evidence and refuse
    identically on cancelled and non-cancelled rows with zero ledger writes, while a
    valid tier3/true record keeps owner_gate."""
    # Direct unit assertions on _technical_refusal (both live and cancelled).
    for bad_cascade in _MALFORMED_CASCADE_CASES:
        ctx = {'cea_cascade': bad_cascade}
        assert _technical_refusal(ctx) == 'unknown_capability'
        assert _technical_refusal(ctx, allow_missing_capability=True) == 'unknown_capability'
    valid_tier3 = {'cea_cascade': {'enforced': True, 'tier': 3, 'human_gate_required': True}}
    assert _technical_refusal(valid_tier3) == 'owner_gate'
    assert _technical_refusal(valid_tier3, allow_missing_capability=True) == 'owner_gate'
    valid_unenforced = {'cea_cascade': {'enforced': False, 'tier': None, 'human_gate_required': False, 'metadata': {}}}
    assert _technical_refusal(valid_unenforced) == 'unknown_capability'
    assert _technical_refusal(valid_unenforced, allow_missing_capability=True) is None

    # End-to-end corrective path through real queue persistence/reload.
    two_rounds_spent(q)
    before_events = len(_admitted_round_events(q))
    child_id = 'test-cascade-corr'
    q.enqueue(task(child_id, 'test', prev_task_id='review2'))
    for bad_cascade in _MALFORMED_CASCADE_CASES:
        q.patch_context(child_id, {'cea_cascade': bad_cascade})
        reloaded = _fresh_queue(tmp_db)
        denied(reloaded, corrective(model_escalation=ESCALATION), 'unknown_capability')
        assert len(_admitted_round_events(reloaded)) == before_events
    assert q.cancel(child_id) is True
    for bad_cascade in _MALFORMED_CASCADE_CASES:
        q.patch_context(child_id, {'cea_cascade': bad_cascade})
        reloaded = _fresh_queue(tmp_db)
        denied(reloaded, corrective(model_escalation=ESCALATION), 'unknown_capability')
        assert len(_admitted_round_events(reloaded)) == before_events

    # Correctly formed tier3/true cascade on cancelled row (even with absent risk_tier/declaration) keeps owner_gate.
    q.patch_context(child_id, {
        'risk_tier': None,
        'risk_declaration': None,
        'cea_cascade': {'enforced': True, 'tier': 3, 'human_gate_required': True},
    })
    reloaded = _fresh_queue(tmp_db)
    denied(reloaded, corrective(model_escalation=ESCALATION), 'owner_gate')
    assert len(_admitted_round_events(reloaded)) == before_events


def test_cancelled_child_contradictory_cea_cascade_refuses_extra_path(q, tmp_db):
    """Contradictory tier3 cea_cascade on cancelled child refuses extra round with zero ledger writes."""
    exhausted(q)
    child_id = 'test-cascade-extra'
    q.enqueue(task(child_id, 'test', prev_task_id='root'))
    assert q.cancel(child_id) is True
    for bad_cascade in (
        {'enforced': True, 'tier': 3, 'human_gate_required': None},
        {'enforced': True, 'tier': '3', 'human_gate_required': False},
    ):
        q.patch_context(child_id, {'cea_cascade': bad_cascade})
        reloaded = _fresh_queue(tmp_db)
        denied(reloaded, extra('extra1'), 'unknown_capability')
        assert _admitted_round_events(reloaded) == []

    q.patch_context(child_id, {
        'risk_tier': None,
        'risk_declaration': None,
        'cea_cascade': {'enforced': True, 'tier': 3, 'human_gate_required': True},
    })
    reloaded = _fresh_queue(tmp_db)
    denied(reloaded, extra('extra1'), 'owner_gate')
    assert _admitted_round_events(reloaded) == []


def test_http_ingress_and_normalizer_reject_or_mark_malformed_risk_declaration(tmp_db):
    """Production ingress rejects malformed risk_declaration upfront, while direct
    risk_declaration/_normalize_risk_declaration preserve the typed invalid state."""
    q = _fresh_queue(tmp_db)
    for bad_decl in (
        {'bounded_routine_fix': True, 'safety_or_live_change': 'true', 'human_gate_required': False},
        {'human_gate_required': 'HOLD', 'safety_or_live_change': False},
        'low',
    ):
        # Direct contract checks: never erase to explicit or unknown.
        declared = risk_declaration('work', {'risk_tier': 1, 'risk_declaration': bad_decl})
        assert declared['declaration_source'] == 'invalid'
        assert _normalize_risk_declaration(declared)['declaration_source'] == 'invalid'
        assert _normalize_risk_declaration(bad_decl)['declaration_source'] == 'invalid'

        # HTTP ingress rejects before inserting any row.
        with pytest.raises(InvalidRiskTierError, match='risk_declaration'):
            q.enqueue(
                TaskRequest(
                    'http-bad-decl', 'implement', 'work', project='agent_crew',
                    branch='agent/test',
                    context={'repo': REPO, 'issue': 1081, 'risk_tier': 1, 'risk_declaration': bad_decl},
                ),
                ingress='http.tasks',
            )
        assert q.get_task('http-bad-decl') is None

    # Valid explicit declaration still passes HTTP ingress.
    assert q.enqueue(
        TaskRequest(
            'http-good-decl', 'implement', 'work', project='agent_crew',
            branch='agent/test',
            context={
                'repo': REPO, 'issue': 1081, 'risk_tier': 1,
                'risk_declaration': {
                    'safety_or_live_change': False,
                    'broad_architecture_change': False,
                    'bounded_routine_fix': True,
                    'human_gate_required': False,
                },
            },
        ),
        ingress='http.tasks',
    ) == 'http-good-decl'
    assert q.get_task_context('http-good-decl')['risk_declaration']['declaration_source'] == 'explicit'
