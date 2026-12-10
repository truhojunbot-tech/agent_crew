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
