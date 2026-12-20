"""#1354: an implementation that opened its own PR starts its own cap history."""
import json
import time
from dataclasses import dataclass

import pytest

from agent_crew.lineage_human_gate import (
    LineageHumanGateError,
    admit_lineage_extra_round,
)
from agent_crew.pipeline import hold_mismatched_pr_result
from agent_crew.protocol import TaskResult
from tests.unit.test_issue_1081cr_lineage_admission import (
    denied,
    design,
    extra,
    refuse,
    signed_queue,
    task,
    two_plain,
)
from tests.unit.test_issue_1081cr_lineage_admission import q as q  # noqa: PLC0414
from tests.unit.test_issue_1194_lineage_read_once import PROJECT, canary, insert
from tests.unit.test_issue_1194_lineage_read_once import db as db  # noqa: PLC0414
from tests.unit.test_issue_1339_design_corrective import (
    correction,
    dispatch_design,
    remove_admission,
    restore_admission,
)

REPO = 'truhojunbot-tech/athena'
TERMINAL = 'successor_refused: fix_budget_exhausted'


@dataclass(frozen=True)
class Split:
    issue: int
    root: str
    pr: int
    parent_pr: int
    prev: str
    parent: str
    review: str
    finding: str


CASES = [
    Split(1422, 'root-athena1422-pr1-evidence-resolver-cx', 1434, 1424,
          'review-fix-root-athena1422-c7869603813-x2-cl-r0',
          'root-athena1422-price-only-close-gate-cx',
          'review-athena1422-pr1434-chatgpt-2de244e6', 'c7884479725'),
    Split(1421, 'root-athena1421-pra-shared-absence-predicate-cx', 1435, 1427,
          'review-fix-root-athena1421-c7870564013-x3-cx-r0',
          'root-athena1421-stale-found-no-named-cause-cx',
          'review-athena1421-pr1435-chatgpt-a6ea1196', 'c7884479885'),
]


def event(db, node, kind, **fields):
    db.execute('INSERT INTO task_exec_events (task_id,event,at,fields) VALUES (?,?,?,?)',
               (node, kind, time.time(), json.dumps(fields)))


@pytest.fixture(params=CASES, ids=['1434', '1435'])
def split(db, request):
    s = request.param
    base = {'repo': REPO, 'issue': s.issue, 'risk_tier': 2, 'pr_number': s.parent_pr}
    insert(db, s.parent, time.time(), pr=s.parent_pr, context=base)
    linked = dict(base, lineage_root_task_id=s.parent)
    insert(db, s.prev, time.time(), task_type='review', pr=s.parent_pr,
           context=dict(linked, prev_task_id=s.parent, lineage_terminal_reason=TERMINAL))
    event(db, s.prev, 'successor_refused', terminal_reason=TERMINAL)
    event(db, s.parent, 'lineage_extra_round_admitted', grant_kind='corrective_round',
          admitted_task_id='parent-fix', review_task_id='old-review', finding=s.finding[1:])
    insert(db, s.root, time.time(), pr=s.pr, context=dict(linked, prev_task_id=s.prev))
    insert(db, s.review, time.time(), task_type='review', pr=s.pr,
           context=dict(linked, prev_task_id=s.root, pr_number=s.pr))
    return s


def admit(db, s, *, pr=None, grant=None, repo=REPO, prev=None):
    ctx = {'issue': s.issue, 'risk_tier': 2, 'pr_number': pr or s.pr,
           'prev_task_id': prev or s.review, 'lineage_root_task_id': s.parent}
    if repo is not None:
        ctx['repo'] = repo
    if grant:
        request = (correction(parent=s.review, finding=s.finding, pr=s.pr)
                   if grant == 'corrective_round' else extra('corr', s.review, s.finding))
        ctx = {**request.context, **ctx}
        ctx['technical_extra_round']['issue'] = f'{REPO}#{s.issue}'
        ctx['technical_extra_round']['failure_rca']['evidence_ref'] = s.review
    return admit_lineage_extra_round(db, project=PROJECT, pr_number=ctx['pr_number'],
                                     issue_number=s.issue, task_context=ctx, task_id='corr',
                                     record=False)


def exhaust(db, s):
    db.execute("UPDATE tasks SET context=json_set(context,'$.lineage_terminal_reason',?) "
               "WHERE task_id=?", (TERMINAL, s.review))
    event(db, s.review, 'successor_refused', terminal_reason=TERMINAL)


@pytest.mark.parametrize('kind', ['technical_extra_round', 'corrective_round'])
def test_parent_rounds_and_findings_do_not_transfer(db, split, kind):
    exhaust(db, split)
    root, grant = admit(db, split, grant=kind)
    assert root == grant['root_task_id'] == split.root
    assert grant['review_task_id'] == split.review


def test_plain_successor_cannot_jump_to_parent(db, split):
    # A descendant may have inherited only the old dispatch PR.
    insert(db, 'child', time.time(), context={'repo': REPO, 'issue': split.issue,
                                              'prev_task_id': split.root,
                                              'pr_number': split.parent_pr})
    with pytest.raises(LineageHumanGateError, match='conflicting_lineage_pr'):
        admit(db, split, pr=split.parent_pr)
    assert admit(db, split) is None
    canary(db, split.parent)
    with pytest.raises(LineageHumanGateError, match='owner_gate:canary_HELD'):
        admit(db, split)


@pytest.mark.parametrize('repo', [None, REPO.upper(), 'other/athena'])
def test_plain_parent_return_requires_matching_repo(db, split, repo):
    with pytest.raises(LineageHumanGateError, match='conflicting_lineage_repo'):
        admit(db, split, pr=split.parent_pr, repo=repo)


def test_plain_split_requires_repo_even_without_a_refusal(db, split):
    db.execute("DELETE FROM task_exec_events WHERE task_id=?", (split.prev,))
    db.execute("UPDATE tasks SET context=json_remove(context,'$.lineage_terminal_reason') "
               "WHERE task_id=?", (split.prev,))
    assert admit(db, split) is None
    with pytest.raises(LineageHumanGateError, match='conflicting_lineage_repo'):
        admit(db, split, repo=None)


def test_missing_stored_destination_repo_cannot_hide_exhaustion(db, split):
    insert(db, 'prior-review', time.time(), task_type='review', pr=split.pr,
           context={'issue': split.issue, 'pr_number': split.pr})
    event(db, 'prior-review', 'successor_refused', terminal_reason=TERMINAL)
    with pytest.raises(LineageHumanGateError, match='conflicting_lineage_repo'):
        admit(db, split)


@pytest.mark.parametrize('case', ['failed', 'failed-with-artifact', 'no-artifact',
                                  'no-outbox', 'stale-outbox', 'wrong-commit', 'wrong-pr',
                                  'other-hold', 'completed'])
def test_direct_successor_requires_proven_mismatch_completion(db, split, case):
    db.execute('DELETE FROM tasks WHERE task_id=?', (split.review,))
    result, mismatch = hold_mismatched_pr_result(split.root, TaskResult(
        task_id=split.root, status='failed' if case.startswith('failed') else 'completed',
        summary='result', pr_number=split.pr, commit='' if case == 'failed' else 'a' * 40),
        {'pr_number': split.parent_pr})
    assert mismatch == (split.parent_pr, split.pr)
    assert result.status == 'needs_human'
    posted = time.time()
    db.execute('UPDATE tasks SET status=?, result_posted_at=? WHERE task_id=?',
               (result.status, posted, split.root))
    if case != 'no-outbox':
        payload = dict(vars(result))
        if case == 'wrong-pr':
            payload['pr_number'] = split.parent_pr
        if case == 'other-hold':
            payload['summary'] = 'different reason for hold'
        db.execute('INSERT INTO cascade_outbox (parent_task_id,result_json,created_at) '
                   'VALUES (?,?,?)', (split.root, json.dumps(payload),
                                      posted - 1 if case == 'stale-outbox' else posted))
    if case not in ('failed', 'no-artifact'):
        db.execute("UPDATE tasks SET context=json_set(context,'$.result_commit',?,"
                   "'$.result_artifact',json_object('kind','commit')) WHERE task_id=?",
                   ('b' * 40 if case == 'wrong-commit' else result.commit, split.root))
    if case == 'completed':
        assert admit(db, split, prev=split.root) is None
    else:
        with pytest.raises(LineageHumanGateError, match='fix_budget_exhausted'):
            admit(db, split, prev=split.root)


def test_local_exhaustion_still_counts(db, split):
    exhaust(db, split)
    with pytest.raises(LineageHumanGateError, match='fix_budget_exhausted'):
        admit(db, split)
    event(db, split.root, 'lineage_extra_round_admitted', grant_kind='corrective_round',
          admitted_task_id='local-fix', review_task_id='local-review', finding='111')
    with pytest.raises(LineageHumanGateError, match='corrective_rounds_exhausted'):
        admit(db, split, grant='corrective_round')


def test_exhausted_destination_without_a_predecessor_link(db, split):
    insert(db, 'prior-review', time.time(), task_type='review', pr=split.pr,
           context={'repo': REPO, 'issue': split.issue, 'pr_number': split.pr})
    event(db, 'prior-review', 'successor_refused', terminal_reason=TERMINAL)
    with pytest.raises(LineageHumanGateError, match='fix_budget_exhausted'):
        admit(db, split)


def test_matching_row_and_context_do_not_reset_history(db, split):
    db.execute("UPDATE tasks SET context=json_set(context,'$.pr_number',pr_number) "
               "WHERE task_id=?", (split.root,))
    with pytest.raises(LineageHumanGateError, match='fix_budget_exhausted'):
        admit(db, split)


@pytest.mark.parametrize('reported', ['completed', 'failed', 'wrong-head', 'no-artifact'])
def test_signed_split_design_keeps_producer_and_review_binding(q, tmp_path, reported, monkeypatch):
    head = ('b' if reported == 'wrong-head' else 'a') * 40
    monkeypatch.setattr('agent_crew.github.pr_head_sha', lambda *a, **kw: head)
    monkeypatch.setattr('agent_crew.github.pr_has_comment_containing', lambda *a, **kw: False)
    two_plain(q)
    request = design('third', 'review3')
    request.context['lineage_root_task_id'] = 'root'
    signed_queue(q, tmp_path).enqueue(request)
    nonce = dispatch_design(q, 'claude')
    assert q.start_execution('third', nonce)['nonce_spent']
    result, mismatch = hold_mismatched_pr_result('third', TaskResult(
        task_id='third', status='failed' if reported == 'failed' else 'completed',
        summary='result', pr_number=1434, commit='a' * 40), request.context)
    assert mismatch == (1090, 1434)
    q.submit_result('third', result, nonce=nonce)
    if reported != 'no-artifact':
        q.merge_task_context('third', {'result_commit': result.commit,
                                       'result_artifact': {'kind': 'commit'}})
    q.enqueue(task('review4', 'review', prev_task_id='third', pr_number=1434,
                   lineage_root_task_id='root', reviewed_sha=head))
    q.submit_result('review4', TaskResult(task_id='review4', status='completed', summary='result',
                                         pr_number=1434, verdict='request_changes',
                                         findings=['HIGH queue.py:1 - finding']))
    refuse(q, 'review4')
    if reported != 'completed':
        denied(q, correction(pr=1434), 'corrective_round:design_producer_unknown')
        return
    denied(q, correction(pr=1090), 'conflicting_lineage_pr')
    plain = extra('plain', 'review4', 'c444', pr_number=1434)
    plain.context['technical_extra_round']['failure_rca']['evidence_ref'] = 'review4'
    denied(q, plain, 'extra_rounds_exhausted')
    design_event = remove_admission(q, 'third')
    denied(q, correction(pr=1434), 'UNKNOWN_LINEAGE:cap_history')
    restore_admission(q, design_event)
    assert q.enqueue(correction(pr=1434)) == 'corr'
    events = q.get_exec_state('third')['events']
    assert any(e['event'] == 'lineage_extra_round_admitted' for e in events)
    q.submit_result('corr', TaskResult('corr', 'completed', 'result', pr_number=1434))
    q.enqueue(task('review5', 'review', prev_task_id='corr', pr_number=1434,
                   lineage_root_task_id='root'))
    q.submit_result('review5', TaskResult('review5', 'completed', 'result', pr_number=1434,
                                         verdict='request_changes', findings=['another finding']))
    refuse(q, 'review5')
    denied(q, correction('again', 'review5', 'c555', 1434), 'corrective_rounds_exhausted')
