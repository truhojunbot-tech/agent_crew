"""#1420 replacement budgets through the queue's admission and refusal writers."""
import pytest

from agent_crew.protocol import TaskResult
from tests.unit.test_issue_1081cr_lineage_admission import (
    denied,
    exhausted,
    extra,
    refuse,
    review,
    task,
)
from tests.unit.test_issue_1081cr_lineage_admission import (
    q as q,  # noqa: PLC0414 - pytest fixture
)
from tests.unit.test_issue_1216_supersede_rca_gate import (
    NEW_PR,
    OLD_PR,
    ROOT_RCA,
    _post,
    corrective,
    finish,
    review_of,
    root,
    two_rounds_spent,
)

ESCALATION = {'claude': 'claude-fable-5-1'}
EXHAUSTED = 'replacement_roots_exhausted:design_round_required'


def replacement(name, pr, evidence, **context):
    return root(name, supersedes=pr, fix_round_grant=0,
                failure_rca={**ROOT_RCA, 'superseded_pr': pr, 'evidence_ref': evidence},
                **context)


def plain(name, parent, finding, pr=NEW_PR):
    request = extra(name, parent, finding, pr_number=pr)
    request.context['technical_extra_round']['failure_rca']['evidence_ref'] = parent
    return request


@pytest.mark.parametrize('failure', ['request_changes', 'test'])
def test_spent_history_preserved_but_replacement_gets_one_x1_and_corrective(q, failure):
    two_rounds_spent(q)
    q.enqueue(corrective(model_escalation=ESCALATION))
    review(q, 'corr', 'review4')
    refuse(q, 'review4')
    request = replacement('r1', OLD_PR, 'review4')
    q.enqueue(request)
    ctx = q.get_task('r1').context
    assert ctx['failure_rca'] == request.context['failure_rca']
    assert ctx['cap_inherited_from']['extra_rounds'] == 3
    assert ctx['cap_inherited_from']['corrective_rounds'] == 1
    if failure == 'test':
        review_of(q, 'r1', 'approved', NEW_PR, verdict='approve')
        q.enqueue(task('failed', 'test', prev_task_id='approved', pr_number=NEW_PR))
        q.submit_result('failed', TaskResult(
            task_id='failed', status='failed', summary='failed', pr_number=NEW_PR,
            findings=['assertion failed'], error_info={
                'kind': 'test_failure', 'script_test': {'new_failures': ['test_x']}}))
    else:
        review_of(q, 'r1', 'failed', NEW_PR)
    refuse(q, 'failed')
    assert q.enqueue(plain('x1', 'failed', 'c555')) == 'x1'
    review_of(q, 'x1', 'after-x1', NEW_PR)
    refuse(q, 'after-x1')
    denied(q, plain('x2', 'after-x1', 'c666'), 'extra_rounds_exhausted')
    assert q.enqueue(corrective('new-corr', 'after-x1', 'c666', pr_number=NEW_PR,
                                rca={'evidence_ref': 'after-x1'},
                                model_escalation=ESCALATION)) == 'new-corr'
    review_of(q, 'new-corr', 'after-corr', NEW_PR)
    refuse(q, 'after-corr')
    denied(q, corrective('again', 'after-corr', 'c777', pr_number=NEW_PR,
                         rca={'evidence_ref': 'after-corr'}, model_escalation=ESCALATION),
           'corrective_rounds_exhausted')


def test_replacement_with_unspent_history_still_has_only_one_x1(q):
    exhausted(q)
    q.enqueue(replacement('r1', OLD_PR, 'review'))
    review_of(q, 'r1', 'rc', NEW_PR)
    refuse(q, 'rc')
    q.enqueue(plain('x1', 'rc', 'c111'))
    review_of(q, 'x1', 'rc2', NEW_PR)
    refuse(q, 'rc2')
    denied(q, plain('x2', 'rc2', 'c222'), 'extra_rounds_exhausted')
    denied(q, plain('x2', 'rc2', 'c222', None), 'extra_rounds_exhausted')


def test_same_pr_discovered_at_result_cannot_reset_spent_rounds(q):
    two_rounds_spent(q)
    denied(q, replacement('same', OLD_PR, 'review3', pr_number=OLD_PR), 'fix_budget_exhausted')
    q.enqueue(replacement('late', OLD_PR, 'review3'))
    review_of(q, 'late', 'rc', OLD_PR)
    refuse(q, 'rc')
    denied(q, plain('x1', 'rc', 'c555', OLD_PR), 'extra_rounds_exhausted')


def test_invalid_or_root_only_rca_does_not_refresh_spent_history(q):
    two_rounds_spent(q)
    request = replacement('invalid', OLD_PR, 'review3')
    request.context['failure_rca']['observed'] = ''
    denied(q, request, 'invalid_failure_rca:observed')
    request = replacement('root-only', OLD_PR, 'review3')
    rca = request.context['failure_rca']
    del rca['superseded_pr']
    rca['lineage_root_task_id'] = 'root'
    q.enqueue(request)
    review_of(q, 'root-only', 'rc', NEW_PR)
    refuse(q, 'rc')
    denied(q, plain('x1', 'rc', 'c555'), 'extra_rounds_exhausted')


@pytest.mark.parametrize('issues', [(1081, 1081, 1081), (2001, 2002, 2003)])
def test_third_replacement_returns_typed_conflict_even_across_issues(q, tmp_db, issues):
    exhausted(q)
    for name, previous, evidence, issue in (
        ('r1', OLD_PR, 'review', issues[0]), ('r2', NEW_PR, 'rc1', issues[1]),
    ):
        q.enqueue(replacement(name, previous, evidence, issue=issue))
        finish(q, name, previous + 1)
        rc = 'rc' + name[-1]
        q.enqueue(task(rc, 'review', prev_task_id=name, pr_number=previous + 1, issue=issue))
        finish(q, rc, previous + 1, 'request_changes')
    request = replacement('r3', NEW_PR + 1, 'rc2', issue=issues[2])
    response = _post(tmp_db, request.__dict__)
    assert response.status_code == 409, response.text
    detail = response.json()['detail']
    assert detail['error'] == 'LINEAGE_HUMAN_GATE'
    assert detail['reason'] == EXHAUSTED
    assert q.get_task('r3') is None
    # Forking from the original PR cannot evade the limit either.
    denied(q, replacement('fork', OLD_PR, 'review'), EXHAUSTED)


def test_distinct_pr_chains_on_the_same_issue_share_the_limit(q):
    for index in range(3):
        q.enqueue(root(f'original{index}'))
    for index in range(3):
        pr = OLD_PR + index
        review_of(q, f'original{index}', f'rc{index}', pr)
        request = replacement(f'r{index}', pr, f'rc{index}')
        if index < 2:
            q.enqueue(request)
        else:
            denied(q, request, EXHAUSTED)


def test_rca_naming_stored_pr_alone_cannot_bypass_replacement_limit(q):
    exhausted(q)
    for name in ('r1', 'r2', 'r3'):
        request = replacement(name, OLD_PR, 'review')
        del request.context['supersedes']
        if name == 'r3':
            denied(q, request, EXHAUSTED)
        else:
            q.enqueue(request)
            assert q.get_task(name).context['cap_inherited_from']['root_task_ids'] == ['root']


def test_return_to_original_pr_after_two_replacements_keeps_spend(q):
    two_rounds_spent(q)
    q.enqueue(replacement('r1', OLD_PR, 'review3'))
    review_of(q, 'r1', 'rc1', NEW_PR)
    q.enqueue(replacement('r2', NEW_PR, 'rc1'))
    review_of(q, 'r2', 'rc2', OLD_PR)
    refuse(q, 'rc2')
    denied(q, plain('x1', 'rc2', 'c555', OLD_PR), 'extra_rounds_exhausted')
