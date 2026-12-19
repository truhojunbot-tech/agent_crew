"""#1339: one Alfred-authorized correction of a signed design's own review."""
import pytest

from tests.unit.test_issue_1081cr_lineage_admission import (
    denied,
    design,
    extra,
    refuse,
    review,
    signed_queue,
    two_plain,
)
from tests.unit.test_issue_1081cr_lineage_admission import (
    q as q,  # noqa: PLC0414 - expose the shared pytest fixture
)
from tests.unit.test_issue_1095_lineage_scope import move
from tests.unit.test_issue_1216_supersede_rca_gate import (
    NEW_PR,
    OLD_PR,
    ROOT_RCA,
    SUPERSEDING,
    corrective,
    review_of,
    root,
)


@pytest.fixture(autouse=True)
def offline_comments(monkeypatch):
    monkeypatch.setattr('agent_crew.github.pr_has_comment_containing', lambda *a, **kw: False)


@pytest.fixture
def design_queue(q, tmp_path):
    two_plain(q)
    signed_queue(q, tmp_path).enqueue(design('third', 'review3'))
    review(q, 'third', 'review4')
    refuse(q, 'review4')
    return q


def correction(name='corr', parent='review4', finding='c444', pr=OLD_PR):
    request = corrective(name, parent, finding, pr_number=pr,
                         rca={'evidence_ref': parent, 'triager_family': 'codex'},
                         model_escalation={'claude': 'claude-fable-5-1'})
    request.context['technical_extra_round'].update(authorizer='alfred', task_id=name)
    return request


def test_one_corrective_counts_locally_and_on_supersession(design_queue):
    q = design_queue
    assert q.enqueue(correction()) == 'corr'
    review(q, 'corr', 'review5')
    refuse(q, 'review5')
    denied(q, correction('again', 'review5', 'c555'), 'corrective_rounds_exhausted')

    q.enqueue(root('super', SUPERSEDING, fix_round_grant=0,
                   failure_rca={**ROOT_RCA, 'evidence_ref': 'review5'}))
    history = q.get_task('super').context['cap_inherited_from']
    assert history['extra_rounds'] == 4
    assert history['corrective_rounds'] == 1
    review_of(q, 'super', 'review-super', NEW_PR)
    refuse(q, 'review-super')
    denied(q, correction('again', 'review-super', 'c555', NEW_PR), 'corrective_rounds_exhausted')


def test_cancel_before_dispatch_restores_corrective(design_queue):
    q = design_queue
    q.enqueue(correction())
    assert q.cancel_with_binding('corr')[0]
    assert q.enqueue(correction('replacement')) == 'replacement'


@pytest.mark.parametrize('field,value,reason', [
    ('authorizer', 'coordinator', 'extra_rounds_exhausted'),
    ('task_id', None, 'invalid_technical_extra_round:task_id'),
    ('task_id', 'other', 'invalid_technical_extra_round:task_id'),
    ('failure_rca', None, 'missing_failure_rca'),
])
def test_named_alfred_grant_required(design_queue, field, value, reason):
    request = correction()
    request.context['technical_extra_round'][field] = value
    denied(design_queue, request, reason)


@pytest.mark.parametrize('field,value,reason', [
    ('category', None, 'invalid_failure_rca:category'),
    ('evidence_ref', 'review3', 'invalid_failure_rca:evidence_ref'),
    ('triager_family', None, 'corrective_round:triager_independence_unknown'),
    ('triager_family', 'claude_cloud', 'corrective_round:triager_not_independent'),
])
def test_cross_family_rca_of_design_review_required(design_queue, field, value, reason):
    request = correction()
    request.context['technical_extra_round']['failure_rca'][field] = value
    denied(design_queue, request, reason)


def test_design_pr_cannot_be_changed_on_same_issue(design_queue):
    denied(design_queue, correction(pr=NEW_PR), 'conflicting_lineage_pr')
    # Even a review matching the request cannot override the design's stored PR.
    move(design_queue, 'review4', NEW_PR, 1081)
    denied(design_queue, correction(pr=NEW_PR), 'conflicting_lineage_pr')


def test_refused_sibling_review_is_not_design_evidence(design_queue):
    denied(design_queue, correction(parent='sibling'), 'invalid_failure_rca:evidence_ref')


def test_design_pr_can_differ_from_original_lineage_pr(q, tmp_path):
    two_plain(q)
    request = design('third', 'review3')
    request.context.pop('pr_number')  # The design implementation opens its own PR.
    signed_queue(q, tmp_path).enqueue(request)
    review_of(q, 'third', 'review4', NEW_PR)
    refuse(q, 'review4')
    denied(q, correction(pr=OLD_PR), 'conflicting_lineage_pr')
    assert q.enqueue(correction(pr=NEW_PR)) == 'corr'


def test_other_grant_kinds_stay_exhausted(design_queue):
    for request in (extra('plain', 'review4', 'c444'),
                    design('another', 'review4', comment=7671297930, finding='c444')):
        request.context['technical_extra_round'].update(authorizer='alfred', task_id=request.task_id)
        denied(design_queue, request, 'extra_rounds_exhausted')
