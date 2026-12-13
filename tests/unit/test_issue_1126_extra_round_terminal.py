"""#1126: a technical_extra_round may follow any durable lineage terminal.

The proof lives on the predecessor's own row: a cascade successor_refused
(review or script test), or a server-authored provider_limit/infra failure of
an implement (fix) row. Everything after admission is the #1081 c-r gate.
"""
import pytest

from agent_crew.pipeline import auto_enqueue_fix, auto_enqueue_test
from agent_crew.protocol import TaskResult
from tests.unit.test_issue_1081cr_lineage_admission import (  # noqa: F401
    REPO, denied, exhausted, extra, finish, q, refuse, review, task,
)


def failed_test(q, approved='review', *, refused=True):
    """approve -> script test FAILED -> (optionally) the real cascade refuses."""
    test_id = auto_enqueue_test(q, approved, repo=REPO, pr_state_fn=lambda _: 'open')
    assert test_id is not None
    q.submit_result(test_id, TaskResult(
        task_id=test_id, status='failed', summary='1 new failure', pr_number=1090,
        error_info={'final': True, 'kind': 'test_failure', 'script_test': {
            'reason': 'new_failures', 'new_failures': ['tests/unit/test_u.py::test_dd02']}}))
    if refused:
        assert auto_enqueue_fix(q, test_id, repo=REPO, pr_state_fn=lambda _: 'open',
                                comment_fn=lambda *a: None,
                                coordinator_notify_fn=lambda _: True) is None
        assert q.get_task(test_id).context['lineage_terminal_reason'] == (
            'successor_refused: fix_grant_exhausted')
    return test_id


FIX = 'fix-review-r1'


def fixable(q):
    """root -> request_changes review with a round left, so the cascade fixes it."""
    q.enqueue(task('root', fix_round_grant=1))
    review(q, 'root', fix_round_grant=1)


def fix_row(q, parent='review'):
    """A fix row the real cascade producer (auto_enqueue_fix) admitted, now claimed."""
    fix_id = auto_enqueue_fix(q, parent, repo=REPO, pr_state_fn=lambda _: 'open',
                              comment_fn=lambda *a: None,
                              coordinator_notify_fn=lambda _: True)
    assert fix_id == f'fix-{parent}-r1'
    assert q.dequeue(role='implementer').task_id == fix_id
    return fix_id


def labelled_fix_row(q, name='fix1', parent='review'):
    """An ordinary enqueue that merely carries the cascade's fix labels."""
    q.enqueue(task(name, prev_task_id=parent, fix_round=1))
    assert q.dequeue(role='implementer').task_id == name
    return name


def dispatcher_fail(q, name, reason, kind='provider_limit'):
    q.submit_result(name, TaskResult(
        task_id=name, status='failed', summary=reason,
        error_info={'reason': reason, 'final': True, 'kind': kind}),
        expected_status='in_progress', dispatcher_failed=True)
    assert q.get_task_status(name) == 'failed'


def admissions(q, root='root'):
    return [e for e in q.get_exec_state(root)['events']
            if e['event'] == 'lineage_extra_round_admitted']


# ── positive: one per terminal kind ──────────────────────────────────────

def test_refused_test_row_after_approve_admits_extra_round(q):
    q.enqueue(task('root'))
    review(q, 'root', verdict='approve')
    test_id = failed_test(q)
    assert q.enqueue(extra('xr1', test_id)) == 'xr1'
    (event,) = admissions(q)
    assert event['review_task_id'] == test_id
    assert event['root_task_id'] == 'root'
    error = denied(q, extra('again', test_id, 'c222'), 'review_already_used')
    assert error.admitted_task_id == 'xr1'


def test_provider_limit_fix_row_admits_extra_round(q):
    fixable(q)
    dispatcher_fail(q, fix_row(q), 'provider_limit')
    assert q.enqueue(extra('xr1', FIX)) == 'xr1'
    (event,) = admissions(q)
    assert event['review_task_id'] == FIX
    assert event['root_task_id'] == 'root'


@pytest.mark.parametrize('patch', [
    {'prev_task_id': 'review-b'},
    {'fix_round': 2},
    {'prev_task_id': 'review-b', 'fix_round': 2},
])
def test_cascade_fix_cannot_redirect_its_producer(q, patch):
    fixable(q)
    # A distinct, valid request_changes review on the same project and PR.
    review(q, 'root', 'review-b', fix_round_grant=1)
    fix_id = fix_row(q)
    q.patch_context(fix_id, patch)
    dispatcher_fail(q, fix_id, 'provider_limit')
    denied(q, extra('redirected', fix_id), 'durable_refusal_required')
    assert admissions(q) == []
    # Restoring the producer's actual parent/round preserves admission.
    q.patch_context(fix_id, {'prev_task_id': 'review', 'fix_round': 1})
    assert q.enqueue(extra('original', fix_id)) == 'original'
    assert len(admissions(q)) == 1


def test_cascade_receipt_without_recognizable_producer_identity_refuses(q, monkeypatch):
    fixable(q)
    # Retain a real cascade receipt but simulate a producer with an opaque ID:
    # provenance alone cannot establish which parent/round it belongs to.
    with monkeypatch.context() as patch:
        patch.setattr('agent_crew.pipeline.fix_task_id', lambda *args: 'opaque-fix')
        fix_id = auto_enqueue_fix(q, 'review', repo=REPO, pr_state_fn=lambda _: 'open',
                                  comment_fn=lambda *a: None,
                                  coordinator_notify_fn=lambda _: True)
    assert fix_id == 'opaque-fix'
    assert q.dequeue(role='implementer').task_id == fix_id
    dispatcher_fail(q, fix_id, 'provider_limit')
    error = denied(q, extra('ambiguous', fix_id), 'durable_refusal_required')
    assert error.code == 'LINEAGE_HUMAN_GATE'
    assert admissions(q) == []


def test_infra_fix_row_admits_extra_round(q):
    fixable(q)
    fix_row(q)
    assert q.force_fail(FIX, 'worktree prep refused',
                        {'reason': 'worktree_prep_refused', 'kind': 'config_error'})
    assert q.enqueue(extra('xr1', FIX)) == 'xr1'
    assert len(admissions(q)) == 1


# ── negative: rows without their own durable terminal ────────────────────

def test_request_changes_without_successor_refused_still_refuses(q):
    q.enqueue(task('root'))
    review(q, 'root')
    denied(q, extra('early'), 'durable_refusal_required')
    assert admissions(q) == []


def test_test_row_without_durable_refusal_refuses(q):
    q.enqueue(task('root'))
    review(q, 'root', verdict='approve')
    test_id = failed_test(q, refused=False)
    denied(q, extra('early', test_id), 'durable_refusal_required')
    # Its approving review carries no refusal either (the #1126 report).
    denied(q, extra('via-review', 'review'), 'durable_refusal_required')


def test_caller_marker_on_test_row_is_not_proof(q):
    q.enqueue(task('root'))
    review(q, 'root', verdict='approve')
    test_id = failed_test(q, refused=False)
    q.patch_context(test_id, {'lineage_terminal_reason': 'successor_refused: fix_grant_exhausted'})
    denied(q, extra('forged', test_id), 'durable_refusal_required')


@pytest.mark.parametrize('reason,kind', [
    ('agent_failed', 'agent_failed'), ('provider_error', 'agent_failed'),
    ('exit_1', 'agent_failed'), ('no_artifact', 'agent_failed'),
    ('watchdog_timeout', 'timeout'),
])
def test_merit_or_unknown_fix_failure_refuses(q, reason, kind):
    fixable(q)
    dispatcher_fail(q, fix_row(q), reason, kind)
    denied(q, extra('xr1', FIX), 'durable_refusal_required')


@pytest.mark.parametrize('kind', ['timeout', 'transient'])
def test_transient_max_retries_refuses_for_either_kind(q, kind):
    # server.py writes this one reason for TIMEOUT as well as TRANSIENT.
    fixable(q)
    dispatcher_fail(q, fix_row(q), 'transient_max_retries', kind)
    denied(q, extra('xr1', FIX), 'durable_refusal_required')


def test_post_spawn_dispatcher_exception_refuses(q):
    # The catch-all for the spawned-worker path: no proof the attempt ended.
    fixable(q)
    dispatcher_fail(q, fix_row(q), 'dispatcher_exception', 'agent_failed')
    denied(q, extra('xr1', FIX), 'durable_refusal_required')


def test_prelaunch_dispatch_exception_admits(q):
    # Only written when no process was spawned (_recover_dispatch_exception).
    fixable(q)
    dispatcher_fail(q, fix_row(q), 'dispatch_exception', 'agent_failed')
    assert q.enqueue(extra('xr1', FIX)) == 'xr1'


def test_root_implement_provider_limit_refuses(q):
    q.enqueue(task('root'))
    assert q.dequeue(role='implementer').task_id == 'root'
    dispatcher_fail(q, 'root', 'provider_limit')
    denied(q, extra('xr1', 'root'), 'durable_refusal_required')


def test_fix_round_without_review_parent_refuses(q):
    # fix_round alone (caller text) on a row that fixes no review/test.
    q.enqueue(task('root'))
    finish(q, 'root')
    labelled_fix_row(q, parent='root')
    dispatcher_fail(q, 'fix1', 'provider_limit')
    denied(q, extra('xr1', 'fix1'), 'durable_refusal_required')


def test_labelled_row_after_approved_review_refuses(q):
    # c7592372130: fix_round=1 + prev_task_id at an APPROVED review, ended by a
    # real dispatcher provider_limit, is still not a fix the cascade made.
    q.enqueue(task('root'))
    review(q, 'root', verdict='approve')
    dispatcher_fail(q, labelled_fix_row(q), 'provider_limit')
    denied(q, extra('xr1', 'fix1'), 'durable_refusal_required')


def test_labelled_row_after_request_changes_without_cascade_refuses(q):
    # The parent did commission a fix, but this row's own admission receipt
    # is not the cascade's: a manual/legacy label fails closed.
    fixable(q)
    dispatcher_fail(q, labelled_fix_row(q), 'provider_limit')
    denied(q, extra('xr1', 'fix1'), 'durable_refusal_required')


def test_ordinary_manual_fix_chain_does_not_claim_extra_round_authority(q):
    fixable(q)
    labelled_fix_row(q)
    # Ordinary review/test admission does not require cascade producer proof.
    review(q, 'fix1', 'manual-review', verdict='approve')
    test_id = failed_test(q, 'manual-review', refused=False)
    # The same unknown producer still cannot authorize an extra round once
    # the script-test cap has actually refused the successor.
    refuse(q, test_id)
    denied(q, extra('unproven-extra', test_id), 'durable_refusal_required')
    denied(q, task('ungranted-fix', prev_task_id=test_id), 'durable_refusal_required')
    assert admissions(q) == []


def test_unknown_producer_does_not_mask_contradictory_producer(q):
    fixable(q)
    # Sort before the real producer so missing proof cannot hide its error.
    labelled_fix_row(q, name='aaa-legacy')
    finish(q, 'aaa-legacy')
    fix_id = fix_row(q)
    q.patch_context(fix_id, {'fix_round': 2})
    denied(q, task('ordinary-successor', prev_task_id=fix_id),
           'durable_refusal_required:fix_round_mismatch')
    assert admissions(q) == []


@pytest.mark.parametrize('contradiction', [False, True])
def test_cascade_fix_with_missing_historical_root(q, contradiction):
    q.enqueue(task('review', 'review', prev_task_id='missing-root', fix_round_grant=1))
    finish(q, 'review', 'request_changes')
    fix_id = fix_row(q)
    finish(q, fix_id)
    if contradiction:
        q.patch_context(fix_id, {'fix_round': 2})
        denied(q, task('ordinary', prev_task_id=fix_id),
               'durable_refusal_required:fix_round_mismatch')
    else:
        # Missing ancestry is not contradictory producer evidence. Ordinary
        # work can continue, but it cannot establish extra-round authority.
        assert q.enqueue(task('ordinary', prev_task_id=fix_id)) == 'ordinary'
        finish(q, 'ordinary')
        denied(q, extra('unproven-extra', fix_id), 'unresolved_lineage_reference')
    assert admissions(q, 'review') == []
    assert admissions(q, fix_id) == []


@pytest.mark.parametrize('fallback', [False, True], ids=['component', 'fallback-merge'])
def test_unresolved_reference_does_not_mask_contradictory_producer(q, fallback):
    fixable(q)
    fix_id = fix_row(q)
    finish(q, fix_id)
    patch = {'fix_round': 2}
    if not fallback:
        patch['fallback_of'] = 'missing-historical-task'
    q.patch_context(fix_id, patch)
    # The fallback case has an absent direct predecessor, so the gate must
    # retain the hard error found through the shared issue's history instead.
    predecessor = 'missing-historical-task' if fallback else fix_id
    reason = 'fix_round_mismatch' if fallback else 'fix_root_mismatch'
    error = denied(q, task('ordinary-successor', prev_task_id=predecessor),
                   f'durable_refusal_required:{reason}')
    assert error.code == 'LINEAGE_HUMAN_GATE'
    assert admissions(q) == []


def test_patched_fix_labels_are_not_proof(q):
    q.enqueue(task('root'))
    review(q, 'root')
    q.enqueue(task('fix1'))
    assert q.dequeue(role='implementer').task_id == 'fix1'
    q.patch_context('fix1', {'prev_task_id': 'review', 'fix_round': 1})
    dispatcher_fail(q, 'fix1', 'provider_limit')
    denied(q, extra('xr1', 'fix1'), 'durable_refusal_required')


def test_cascade_fix_of_refused_test_row_admits_after_provider_limit(q):
    q.enqueue(task('root', fix_round_grant=1))
    review(q, 'root', verdict='approve', fix_round_grant=1)
    test_id = failed_test(q, refused=False)
    fix_id = fix_row(q, test_id)
    dispatcher_fail(q, fix_id, 'provider_limit')
    assert q.enqueue(extra('xr1', fix_id)) == 'xr1'
    (event,) = admissions(q)
    assert event['review_task_id'] == fix_id


def test_worker_self_reported_provider_limit_is_not_proof(q):
    fixable(q)
    fix_row(q)
    q.submit_result(FIX, TaskResult(
        task_id=FIX, status='failed', summary='quota',
        error_info={'reason': 'provider_limit', 'kind': 'provider_limit'}))
    assert q.get_task_status(FIX) == 'failed'
    denied(q, extra('xr1', FIX), 'durable_refusal_required')


def test_completed_fix_row_refuses(q):
    fixable(q)
    fix_row(q)
    finish(q, FIX)
    denied(q, extra('xr1', FIX), 'durable_refusal_required')


# ── caps and uniqueness are not bypassed through a non-review row ────────

def test_third_round_via_refused_test_row_is_exhausted(q):
    exhausted(q)
    q.enqueue(extra('extra1'))
    review(q, 'extra1', 'review2')
    refuse(q, 'review2')
    q.enqueue(extra('extra2', 'review2', 'c222'))
    review(q, 'extra2', 'review3', verdict='approve')
    test_id = failed_test(q, 'review3')
    denied(q, extra('third', test_id, 'c333'), 'extra_rounds_exhausted')
    assert len(admissions(q)) == 2


def test_finding_reused_across_review_and_test_row(q):
    exhausted(q)
    q.enqueue(extra('extra1'))
    review(q, 'extra1', 'review2', verdict='approve')
    test_id = failed_test(q, 'review2')
    error = denied(q, extra('same', test_id, 'issuecomment-7207904048'), 'finding_reused')
    assert error.admitted_task_id == 'extra1'
    assert q.enqueue(extra('extra2', test_id, 'c222')) == 'extra2'
    assert len(admissions(q)) == 2


def test_provider_limit_round_counts_toward_the_same_cap(q):
    exhausted(q)
    q.enqueue(extra('extra1'))
    assert q.dequeue(role='implementer').task_id == 'extra1'
    dispatcher_fail(q, 'extra1', 'provider_limit')
    q.enqueue(extra('extra2', 'extra1', 'c222'))
    assert q.dequeue(role='implementer').task_id == 'extra2'
    dispatcher_fail(q, 'extra2', 'provider_limit')
    denied(q, extra('third', 'extra2', 'c333'), 'extra_rounds_exhausted')
    assert len(admissions(q)) == 2


@pytest.mark.parametrize('via_review', [False, True])
def test_extra_round_cross_root_patch_refuses_and_preserves_budget(q, via_review):
    # Create independent B on the same PR before A exhausts its budget.
    q.enqueue(task('root-b'))
    review(q, 'root-b', 'review-b')
    exhausted(q)
    q.enqueue(extra('extra1'))
    if via_review:
        review(q, 'extra1', 'review2')
        refuse(q, 'review2')
        predecessor = 'review2'
    else:
        assert q.dequeue(role='implementer').task_id == 'extra1'
        predecessor = 'extra1'
    q.patch_context('extra1', {'prev_task_id': 'review-b'})
    if not via_review:
        dispatcher_fail(q, 'extra1', 'provider_limit')
    denied(q, extra('redirected', predecessor, 'c222'), 'durable_refusal_required')
    assert len(admissions(q)) == 1
    assert admissions(q, 'root-b') == []
    q.patch_context('extra1', {'prev_task_id': 'review'})
    assert q.enqueue(extra('extra2', predecessor, 'c222')) == 'extra2'
    assert len(admissions(q)) == 2


@pytest.mark.parametrize('patch', [{'prev_task_id': 'review-b'}, {'fix_round': 2}])
def test_cascade_mutation_in_ancestor_refuses(q, patch):
    fixable(q)
    review(q, 'root', 'review-b', fix_round_grant=1)
    fix_id = fix_row(q)
    review(q, fix_id, 'review2', fix_round=1, fix_round_grant=1)
    refuse(q, 'review2')
    q.patch_context(fix_id, patch)
    denied(q, extra('redirected', 'review2'), 'durable_refusal_required')
    assert admissions(q) == []


@pytest.mark.parametrize('locked_only', [False, True])
@pytest.mark.parametrize('ancestor', [['invalid-root'], {'invalid': 'root'}])
def test_malformed_cascade_ancestor_is_isolated(q, monkeypatch, locked_only, ancestor):
    from agent_crew.queue import TaskQueue

    if locked_only:
        monkeypatch.setattr(TaskQueue, '_admission_precheck', lambda *a, **kw: None)
    fixable(q)
    fix_id = fix_row(q)
    dispatcher_fail(q, fix_id, 'provider_limit')
    q.patch_context('review', {'prev_task_id': ancestor})

    error = denied(q, extra('affected', fix_id), 'invalid_lineage_reference')
    assert error.reason == 'invalid_lineage_reference'
    assert admissions(q) == []
    assert q.enqueue(task('unrelated', issue=77, pr_number=77)) == 'unrelated'
    assert q.get_task('review').context['prev_task_id'] == ancestor
    assert q.get_task(fix_id).context['prev_task_id'] == 'review'


@pytest.mark.parametrize('fields', [
    {'root_task_id': 'other-root', 'review_task_id': 'review'},
    {'root_task_id': 'root', 'review_task_id': 'other-review'},
    {'root_task_id': 'root', 'review_task_id': 'review'},
])
def test_ambiguous_extra_round_events_refuse(q, fields):
    exhausted(q)
    q.enqueue(extra('extra1'))
    assert q.dequeue(role='implementer').task_id == 'extra1'
    dispatcher_fail(q, 'extra1', 'provider_limit')
    q.record_exec_event('root', 'lineage_extra_round_admitted',
                        admitted_task_id='extra1', **fields)
    denied(q, extra('extra2', 'extra1', 'c222'), 'durable_refusal_required')


@pytest.mark.parametrize('key', [
    'lineage_root_id', 'lineage_root_task_id', 'root_task_id', 'parent_task_id',
    'retry_of', 'fallback_of', 'fallback_from_task_id', 'original_task_id',
])
def test_extra_round_root_marker_patch_refuses(q, key):
    q.enqueue(task('root-b'))
    review(q, 'root-b', 'review-b')
    exhausted(q)
    q.enqueue(extra('extra1'))
    assert q.dequeue(role='implementer').task_id == 'extra1'
    dispatcher_fail(q, 'extra1', 'provider_limit')
    q.patch_context('extra1', {key: 'root-b'})
    denied(q, extra('extra2', 'extra1', 'c222'), 'durable_refusal_required')
    assert len(admissions(q)) == 1
