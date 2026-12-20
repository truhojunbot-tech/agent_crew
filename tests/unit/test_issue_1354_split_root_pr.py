"""#1354: only a task-bound grant can isolate the PR an implementation opened."""
import json
import subprocess
import time
from dataclasses import dataclass

import pytest

from agent_crew.lineage_human_gate import (
    LineageHumanGateError,
    admit_lineage_extra_round,
)
from agent_crew.pipeline import hold_mismatched_pr_result, verify_implement_artifact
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
    grant_comment: str
    finding: str

    @property
    def task_id(self):
        return f'fix-athena{self.issue}-pr{self.pr}-corrective-{self.finding}-cx'


CASES = [
    Split(1422, 'root-athena1422-pr1-evidence-resolver-cx', 1434, 1424,
          'review-fix-root-athena1422-c7869603813-x2-cl-r0',
          'root-athena1422-price-only-close-gate-cx',
          'review-athena1422-pr1434-chatgpt-2de244e6', 'c7884479725',
          'c7877899924'),
    Split(1421, 'root-athena1421-pra-shared-absence-predicate-cx', 1435, 1427,
          'review-fix-root-athena1421-c7870564013-x3-cx-r0',
          'root-athena1421-stale-found-no-named-cause-cx',
          'review-athena1421-pr1435-chatgpt-a6ea1196', 'c7884479885',
          'c7877900125'),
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


def admit(db, s, *, pr=None, grant=None, repo=REPO, prev=None, overrides=None):
    ctx = {'issue': s.issue, 'risk_tier': 2, 'pr_number': pr or s.pr,
           'prev_task_id': prev or s.review, 'lineage_root_task_id': s.parent}
    if repo is not None:
        ctx['repo'] = repo
    if grant:
        request = (correction(s.task_id, s.review, s.finding, s.pr)
                   if grant == 'corrective_round' else extra(s.task_id, s.review, s.finding))
        ctx = {**request.context, **ctx}
        signed = ctx['technical_extra_round']
        signed.update(issue=f'{REPO}#{s.issue}', task_id=s.task_id, authorizer='alfred')
        if grant == 'corrective_round':
            signed['grant_comment'] = f'https://github.com/{REPO}/pull/{s.pr}#issuecomment-{s.grant_comment[1:]}'
        else:
            signed.update(repo=REPO, pr_number=s.pr)
        signed['failure_rca']['evidence_ref'] = s.review
        for key, value in (overrides or {}).items():
            if value is None:
                signed.pop(key, None)
            else:
                signed[key] = value
    return admit_lineage_extra_round(db, project=PROJECT, pr_number=ctx['pr_number'],
                                     issue_number=s.issue, task_context=ctx, task_id=s.task_id,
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


@pytest.mark.parametrize('repo,reason', [
    (REPO, 'fix_budget_exhausted'), (None, 'fix_budget_exhausted'),
    (REPO.upper(), 'conflicting_lineage_repo'), ('other/athena', 'conflicting_lineage_repo'),
])
def test_plain_parent_return_keeps_base_refusal(db, split, repo, reason):
    with pytest.raises(LineageHumanGateError, match=reason):
        admit(db, split, pr=split.parent_pr, repo=repo)


def test_plain_successor_keeps_base_history_even_on_produced_pr(db, split):
    with pytest.raises(LineageHumanGateError, match='fix_budget_exhausted'):
        admit(db, split)
    db.execute("DELETE FROM task_exec_events WHERE task_id=?", (split.prev,))
    db.execute("UPDATE tasks SET context=json_remove(context,'$.lineage_terminal_reason') "
               "WHERE task_id=?", (split.prev,))
    assert admit(db, split, repo=None) is None


@pytest.fixture(params=['null-pr', 'closed'])
def filtered_parent(db, split, request):
    if request.param == 'null-pr':
        db.execute("UPDATE tasks SET pr_number=NULL WHERE task_id=?", (split.prev,))
        insert(db, 'intermediate', time.time(), task_type='review', pr=split.parent_pr,
               context={'repo': REPO, 'issue': split.issue, 'pr_number': split.parent_pr,
                        'prev_task_id': split.prev, 'risk_tier': 2})
        db.execute("UPDATE tasks SET context=json_set(context,'$.prev_task_id','intermediate') "
                   "WHERE task_id=?", (split.root,))
    else:
        insert(db, 'closed', time.time(), task_type='review', pr=split.parent_pr,
               context={'repo': REPO, 'issue': split.issue,
                        'lineage_terminal_reason': 'successor_refused: pr_closed'})
    return split


def test_plain_parent_refusal_survives_pr_filters(db, filtered_parent):
    with pytest.raises(LineageHumanGateError, match='fix_budget_exhausted'):
        admit(db, filtered_parent, pr=filtered_parent.parent_pr)


def test_parent_filters_do_not_change_granted_split(db, filtered_parent):
    exhaust(db, filtered_parent)
    assert admit(db, filtered_parent, grant='corrective_round')[0] == filtered_parent.root


@pytest.mark.parametrize('overrides', [
    {'task_id': None}, {'task_id': 'wrong'}, {'repo': REPO.upper()},
    {'pr_number': None}, {'pr_number': True}, {'pr_number': 9999},
    {'grant_comment': 'https://github.com/other/athena/pull/1434#issuecomment-1'},
])
def test_unsigned_or_conflicting_grant_cannot_isolate(db, split, overrides):
    exhaust(db, split)
    with pytest.raises(LineageHumanGateError):
        admit(db, split, grant='technical_extra_round', overrides=overrides)


def test_grant_and_request_cannot_override_split_row(db, split):
    exhaust(db, split)
    other = split.parent_pr
    with pytest.raises(LineageHumanGateError, match='conflicting_lineage_pr'):
        admit(db, split, grant='corrective_round',
              overrides={'grant_comment': f'https://github.com/{REPO}/pull/{other}#issuecomment-1'})
    db.execute("UPDATE tasks SET pr_number=?, context=json_set(context,'$.pr_number',?) "
               "WHERE task_id=?", (other, other, split.review))
    with pytest.raises(LineageHumanGateError, match='conflicting_lineage_pr'):
        admit(db, split, pr=other, grant='technical_extra_round', overrides={'pr_number': other})


def test_parent_canary_still_guards_split_grants(db, split):
    exhaust(db, split)
    canary(db, split.parent)
    with pytest.raises(LineageHumanGateError, match='owner_gate:canary_HELD'):
        admit(db, split, grant='corrective_round')


@pytest.mark.parametrize('case', ['failed', 'failed-with-artifact', 'no-artifact',
                                  'no-outbox', 'stale-outbox', 'wrong-commit', 'wrong-pr',
                                  'other-hold', 'branch-only'])
def test_plain_direct_successor_never_splits_on_held_result(db, split, case, monkeypatch):
    db.execute('DELETE FROM tasks WHERE task_id=?', (split.review,))
    submitted = TaskResult(
        task_id=split.root, status='failed' if case.startswith('failed') else 'completed',
        summary='result', pr_number=split.pr, commit='' if case == 'failed' else 'a' * 40)
    if case == 'branch-only':
        # #268 runs after artifact verification. The parent's branch contains
        # the commit, but the PR points elsewhere and gh is never consulted.
        request = task(split.root, worktree_base_sha='c' * 40, pr_number=split.parent_pr)
        calls = []

        def run(cmd, **kwargs):
            calls.append(cmd[0])
            response = {'state': 'OPEN', 'headRefOid': 'b' * 40} if cmd[0] == 'gh' else {}
            return subprocess.CompletedProcess(cmd, 0, json.dumps(response))

        monkeypatch.setattr('agent_crew.pipeline.subprocess.run', run)
        assert verify_implement_artifact(request, submitted, repo_cwd='repo') == (
            True, 'origin branch contains reported commit')
        assert 'gh' not in calls
    result, mismatch = hold_mismatched_pr_result(split.root, submitted, {'pr_number': split.parent_pr})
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
    # Even an exact outbox match with kind=commit can mean only that the
    # branch contains the commit. No review binds it to the reported PR.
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


def test_local_technical_rounds_still_count(db, split):
    exhaust(db, split)
    for n in range(2):
        event(db, split.root, 'lineage_extra_round_admitted', grant_kind='technical_extra_round',
              admitted_task_id=f'local-{n}', review_task_id=f'local-review-{n}', finding=str(n + 1))
    with pytest.raises(LineageHumanGateError, match='extra_rounds_exhausted'):
        admit(db, split, grant='technical_extra_round')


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
    exhaust(db, split)
    with pytest.raises(LineageHumanGateError, match='extra_round_finding_reused'):
        admit(db, split, grant='corrective_round')


def split_correction(*args, pr=1434):
    request = correction(*args, pr=pr)
    request.context['technical_extra_round']['pr_number'] = pr
    return request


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
        denied(q, split_correction(), 'corrective_round:design_producer_unknown')
        return
    denied(q, split_correction(pr=1090), 'conflicting_lineage_pr')
    plain = extra('plain', 'review4', 'c444', pr_number=1434)
    plain.context['technical_extra_round'].update(task_id='plain', pr_number=1434)
    plain.context['technical_extra_round']['failure_rca']['evidence_ref'] = 'review4'
    denied(q, plain, 'extra_rounds_exhausted')
    design_event = remove_admission(q, 'third')
    denied(q, split_correction(), 'UNKNOWN_LINEAGE:cap_history')
    restore_admission(q, design_event)
    assert q.enqueue(split_correction()) == 'corr'
    events = q.get_exec_state('third')['events']
    assert any(e['event'] == 'lineage_extra_round_admitted' for e in events)
    q.submit_result('corr', TaskResult('corr', 'completed', 'result', pr_number=1434))
    q.enqueue(task('review5', 'review', prev_task_id='corr', pr_number=1434,
                   lineage_root_task_id='root'))
    q.submit_result('review5', TaskResult('review5', 'completed', 'result', pr_number=1434,
                                         verdict='request_changes', findings=['another finding']))
    refuse(q, 'review5')
    denied(q, split_correction('again', 'review5', 'c555'), 'corrective_rounds_exhausted')
