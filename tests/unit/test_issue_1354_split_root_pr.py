"""#1354: only a signed reconciliation can isolate the PR an implementation opened."""
import json
import subprocess
import time
from dataclasses import asdict, dataclass

import pytest

from agent_crew.lineage_human_gate import (
    LineageHumanGateError,
    admit_lineage_extra_round,
    admit_superseding_root,
    record_lineage_extra_round,
)
from agent_crew.pipeline import hold_mismatched_pr_result, verify_implement_artifact
from agent_crew.protocol import TaskResult
from tests.unit.test_issue_1081cr_lineage_admission import (
    REPO as CREW_REPO,
)
from tests.unit.test_issue_1081cr_lineage_admission import (
    decision_id,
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
from tests.unit.test_issue_1216_supersede_rca_gate import ROOT_RCA, review_of, root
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
    if overrides and 'design_reconciliation' in overrides:
        ctx['capability_id'] = 'lineage_design_round'
    return admit_lineage_extra_round(db, project=PROJECT, pr_number=ctx['pr_number'],
                                     issue_number=s.issue, task_context=ctx, task_id=s.task_id,
                                     record=False)


def exhaust(db, s):
    db.execute("UPDATE tasks SET context=json_set(context,'$.lineage_terminal_reason',?) "
               "WHERE task_id=?", (TERMINAL, s.review))
    event(db, s.review, 'successor_refused', terminal_reason=TERMINAL)


@pytest.mark.parametrize('kind', ['technical_extra_round', 'corrective_round'])
def test_plain_grant_cannot_split_even_with_explicit_target(db, split, kind):
    exhaust(db, split)
    with pytest.raises(LineageHumanGateError):
        admit(db, split, grant=kind, overrides={'pr_number': split.pr, 'grant_comment': None})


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


def prepare_split(db, s):
    return admit(db, s, grant='corrective_round',
                 overrides={'design_reconciliation': 123456, 'pr_number': s.pr})


def test_parent_filters_do_not_change_granted_split(db, filtered_parent):
    exhaust(db, filtered_parent)
    assert prepare_split(db, filtered_parent)[0] == filtered_parent.root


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


@pytest.mark.parametrize('field,value,reason', [
    ('owner_gate', 'HOLD', 'owner_gate'), ('owner_status', 'STOP', 'owner_gate'),
    ('risk_tier', 3, 'owner_gate'), ('external_impact', True, 'excluded_capability'),
])
def test_parent_still_protects_signed_split(db, split, field, value, reason):
    exhaust(db, split)
    db.execute("DELETE FROM task_exec_events WHERE task_id=?", (split.parent,))
    db.execute("UPDATE tasks SET context=json_set(context,?,json(?)) WHERE task_id=?",
               ('$.' + field, json.dumps(value), split.parent))
    with pytest.raises(LineageHumanGateError, match=reason):
        prepare_split(db, split)


def test_parent_canary_still_guards_split_grants(db, split):
    exhaust(db, split)
    canary(db, split.parent)
    with pytest.raises(LineageHumanGateError, match='owner_gate:canary_HELD'):
        prepare_split(db, split)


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
        prepare_split(db, split)


def test_same_pr_on_another_root_still_counts(db, split):
    exhaust(db, split)
    insert(db, 'other-root', time.time(), pr=split.pr,
           context={'repo': REPO, 'issue': split.issue, 'risk_tier': 2})
    event(db, 'other-root', 'lineage_extra_round_admitted', grant_kind='corrective_round',
          admitted_task_id='other-fix', review_task_id='other-review', finding='111')
    with pytest.raises(LineageHumanGateError, match='corrective_rounds_exhausted'):
        prepare_split(db, split)


def test_local_technical_rounds_still_count(db, split):
    exhaust(db, split)
    for n in range(3):
        event(db, split.root, 'lineage_extra_round_admitted', grant_kind='technical_extra_round',
              admitted_task_id=f'local-{n}', review_task_id=f'local-review-{n}', finding=str(n + 1))
    with pytest.raises(LineageHumanGateError, match='extra_rounds_exhausted'):
        admit(db, split, grant='technical_extra_round', overrides={'design_reconciliation': 23456})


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


def split_request(s):
    request = correction(s.task_id, s.review, s.finding, s.pr)
    request.context.update(repo=REPO, issue=s.issue, lineage_root_task_id=s.parent,
                           capability_id='lineage_design_round')
    request.context['technical_extra_round'].update(
        issue=f'{REPO}#{s.issue}', pr_number=s.pr, design_reconciliation=123456)
    return request


def split_binding(s):
    return ('split', str(s.pr), 'corrective_round', REPO, str(s.issue), s.root, s.review,
            s.finding[1:], s.task_id, '123456')


@pytest.mark.parametrize('fault', ['unsigned', 'missing', 'repo', 'pr', 'task'])
def test_split_requires_verified_matching_snapshot(q, db, split, tmp_path, fault):
    from agent_crew.queue import AdmissionRefused
    exhaust(db, split)
    db.commit()
    binding = list(split_binding(split))
    if fault in ('repo', 'pr', 'task'):
        binding[{'repo': 3, 'pr': 1, 'task': 8}[fault]] += '9'
    queue = signed_queue(q, tmp_path, binding=binding, fault=fault)
    if fault == 'unsigned':
        with pytest.raises(AdmissionRefused):
            queue.enqueue(split_request(split))
    else:
        denied(queue, split_request(split), 'design_authority:missing_or_ambiguous')
    with pytest.raises(LineageHumanGateError, match='design_authority:unverified'):
        record_lineage_extra_round(db, prepare_split(db, split))
    assert not db.execute('SELECT 1 FROM task_exec_events WHERE task_id=?', (split.root,)).fetchone()


@pytest.mark.parametrize('parent_spent', [False, True])
def test_split_counts_once_on_reuse_and_supersession(q, db, split, tmp_path, monkeypatch, parent_spent):
    monkeypatch.setattr('agent_crew.github.pr_has_comment_containing', lambda *a, **kw: False)
    exhaust(db, split)
    if not parent_spent:
        db.execute("DELETE FROM task_exec_events WHERE task_id=?", (split.parent,))
    db.commit()
    queue = signed_queue(q, tmp_path, binding=split_binding(split))
    assert queue.enqueue(split_request(split)) == split.task_id
    events = [e for e in q.get_exec_state(split.root)['events']
              if e['event'] == 'lineage_extra_round_admitted']
    assert len(events) == 1
    assert events[0]['design_policy_generation'] == 7
    q.submit_result(split.task_id, TaskResult(split.task_id, 'completed', 'result', pr_number=split.pr))
    retry = split_request(split)
    retry.task_id = 'retry'
    retry.context['technical_extra_round'].update(task_id='retry', design_reconciliation=123457)
    denied(q, retry, 'review_already_used')

    def history_for(repo, pr, review):
        return admit_superseding_root(
            db, project=PROJECT, task_id='probe', description='',
            task_context={'repo': repo, 'supersedes': pr,
                          'failure_rca': {**ROOT_RCA, 'superseded_pr': pr, 'evidence_ref': review}}
        )['cap_inherited_from']

    assert history_for(REPO, split.parent_pr, split.prev)['corrective_rounds'] == int(parent_spent)
    for repo in (None, REPO.upper()):
        with pytest.raises(LineageHumanGateError, match='conflicting_lineage_repo'):
            history_for(repo, split.pr, split.review)
    q.enqueue(root('super', repo=REPO, issue=split.issue, supersedes=split.pr, fix_round_grant=0,
                   failure_rca={**ROOT_RCA, 'superseded_pr': split.pr, 'evidence_ref': split.review}))
    history = q.get_task('super').context['cap_inherited_from']
    assert history['extra_rounds'] == history['corrective_rounds'] == 1
    assert history['exhausted']
    q.submit_result('super', TaskResult('super', 'completed', 'result', pr_number=1500))
    q.enqueue(task('review-super', 'review', repo=REPO, issue=split.issue, prev_task_id='super',
                   pr_number=1500))
    q.submit_result('review-super', TaskResult('review-super', 'completed', 'result', pr_number=1500,
                                              verdict='request_changes', findings=['another finding']))
    refuse(q, 'review-super')
    again = correction('again', 'review-super', 'c555', 1500)
    again.context.update(repo=REPO, issue=split.issue)
    again.context['technical_extra_round']['issue'] = f'{REPO}#{split.issue}'
    denied(q, again, 'corrective_rounds_exhausted')


def split_correction(*args, pr=1434):
    request = correction(*args, pr=pr)
    request.context['capability_id'] = 'lineage_design_round'
    request.context['technical_extra_round'].update(pr_number=pr, design_reconciliation=123456)
    return request


@pytest.mark.parametrize('reported', ['completed', 'failed', 'wrong-head', 'no-artifact'])
def test_signed_split_design_keeps_producer_and_review_binding(q, tmp_path, reported, monkeypatch, capsys):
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
    denied(q, split_correction(), 'design_authority:unverified')
    binding = ('split', '1434', 'corrective_round', CREW_REPO, '1081', 'third',
               'review4', '444', 'corr', '123456')
    from agent_crew.design_decision_id import main
    path = tmp_path / 'split.json'
    path.write_text(json.dumps(asdict(split_correction())))
    main([str(q.db_path), str(path)])
    assert capsys.readouterr().out.strip() == decision_id(*binding)
    assert signed_queue(q, tmp_path, binding=binding).enqueue(split_correction()) == 'corr'
    events = q.get_exec_state('third')['events']
    assert any(e['event'] == 'lineage_extra_round_admitted' for e in events)
    q.submit_result('corr', TaskResult('corr', 'completed', 'result', pr_number=1434))
    q.enqueue(task('review5', 'review', prev_task_id='corr', pr_number=1434,
                   lineage_root_task_id='root'))
    q.submit_result('review5', TaskResult('review5', 'completed', 'result', pr_number=1434,
                                         verdict='request_changes', findings=['another finding']))
    refuse(q, 'review5')
    again = split_correction('again', 'review5', 'c555')
    again.context['technical_extra_round']['design_reconciliation'] += 1
    denied(q, again, 'corrective_rounds_exhausted')
    q.enqueue(root('super', supersedes=1434, fix_round_grant=0,
                   failure_rca={**ROOT_RCA, 'superseded_pr': 1434, 'evidence_ref': 'review5'}))
    history = q.get_task('super').context['cap_inherited_from']
    assert (history['extra_rounds'], history['corrective_rounds']) == (2, 1)
    review_of(q, 'super', 'review-super', 1500)
    refuse(q, 'review-super')
    denied(q, correction('again', 'review-super', 'c555', 1500), 'corrective_rounds_exhausted')


# Design round (ruling c7888829125): one (repo, PR) admission ledger for
# every entry path. Repros of ChatGPT c7888578613 at 950e43ed.

def split_spent(db, s):
    """A recorded signed split corrective on the produced PR."""
    event(db, s.root, 'lineage_extra_round_admitted', grant_kind='corrective_round',
          admitted_task_id=s.task_id, review_task_id=s.review, finding=s.finding[1:],
          root_task_id=s.root, authorizer='alfred', split_pr=[REPO, s.pr],
          design_policy_hash='h', design_reconciliation=123456)


def plain_lineage(db, s, name='other', *, review_pr=None, null_rows=False):
    """A separate plain root on the same repo, issue and PR, with a spent review.

    ``null_rows`` leaves the target PR only in the two rows' contexts.
    """
    ctx = {'repo': REPO, 'issue': s.issue, 'risk_tier': 2, 'pr_number': s.pr}
    insert(db, f'{name}-root', time.time(), pr=None if null_rows else s.pr, context=ctx)
    insert(db, f'{name}-review', time.time(), task_type='review',
           pr=None if null_rows else review_pr or s.pr,
           context=dict(ctx, prev_task_id=f'{name}-root', pr_number=review_pr or s.pr,
                        lineage_terminal_reason=TERMINAL))
    event(db, f'{name}-review', 'successor_refused', terminal_reason=TERMINAL)


def plain_grant(db, s, name='other', *, kind='corrective_round', record=False):
    """A plain grant on ``name``'s lineage through the real gate."""
    task_id, review = f'{name}-grant', f'{name}-review'
    request = (correction(task_id, review, 'c999', s.pr) if kind == 'corrective_round'
               else extra(task_id, review, 'c888'))
    ctx = {**request.context, 'repo': REPO, 'issue': s.issue, 'risk_tier': 2,
           'pr_number': s.pr, 'prev_task_id': review}
    signed = ctx['technical_extra_round']
    signed.update(issue=f'{REPO}#{s.issue}', task_id=task_id, authorizer='alfred',
                  grant_comment=f'https://github.com/{REPO}/pull/{s.pr}#issuecomment-1')
    signed['failure_rca']['evidence_ref'] = review
    return admit_lineage_extra_round(db, project=PROJECT, pr_number=s.pr, issue_number=s.issue,
                                     task_context=ctx, task_id=task_id, record=record)


def plain_corrective(db, s, *, record=False):
    return plain_grant(db, s, record=record)


@pytest.mark.parametrize('order', ['split-then-plain', 'plain-then-split'])
def test_same_pr_ledger_is_order_independent(db, split, order):
    exhaust(db, split)
    plain_lineage(db, split)
    # Each entry alone is admissible: the refusal below is the shared ledger.
    assert plain_corrective(db, split)[0] == 'other-root'
    assert prepare_split(db, split)[0] == split.root
    if order == 'split-then-plain':
        split_spent(db, split)
        with pytest.raises(LineageHumanGateError, match='corrective_rounds_exhausted'):
            plain_corrective(db, split)
    else:
        plain_corrective(db, split, record=True)
        with pytest.raises(LineageHumanGateError, match='corrective_rounds_exhausted'):
            prepare_split(db, split)


def test_another_roots_round_counts_but_is_not_the_previous_round(db, split):
    """c7891216944 #4: another root's x1 on the PR is cap-only, not an ancestor."""
    exhaust(db, split)
    plain_lineage(db, split, 'third')
    plain_grant(db, split, 'third', kind='technical_extra_round', record=True)
    insert(db, 'third-grant', time.time(), pr=split.pr,
           context={'repo': REPO, 'issue': split.issue, 'risk_tier': 2,
                    'pr_number': split.pr, 'prev_task_id': 'third-review'})
    assert prepare_split(db, split)[0] == split.root
    # The x1 still counts: the same PR has no third plain slot left.
    event(db, 'third-root', 'lineage_extra_round_admitted', grant_kind='technical_extra_round',
          admitted_task_id='third-x2', review_task_id='third-r2', finding='777',
          root_task_id='third-root', admission_pr=[REPO, split.pr])
    event(db, 'third-root', 'lineage_extra_round_admitted', grant_kind='technical_extra_round',
          admitted_task_id='third-x3', review_task_id='third-r3', finding='778',
          root_task_id='third-root', admission_pr=[REPO, split.pr])
    with pytest.raises(LineageHumanGateError, match='extra_rounds_exhausted'):
        prepare_split(db, split)


def failed_round(db, s, *, pr, stamp=False, name='other', child='other-fix'):
    insert(db, child, time.time(), pr=pr,
           context={'repo': REPO, 'issue': s.issue, 'risk_tier': 2, 'pr_number': s.pr,
                    'prev_task_id': f'{name}-review'})
    db.execute("UPDATE tasks SET status='failed', dispatch_attempt=1, dispatched_at=? "
               "WHERE task_id=?", (time.time(), child))
    if stamp is not None:
        fields = {'admission_pr': [REPO, s.pr]} if stamp else {}
        event(db, f'{name}-root', 'lineage_extra_round_admitted', grant_kind='corrective_round',
              admitted_task_id=child, review_task_id=f'{name}-review', finding='111',
              root_task_id=f'{name}-root', **fields)


@pytest.mark.parametrize('case', ['same', 'null-stamped', 'null-unstamped', 'null-rows-null',
                                  'gate-recorded'])
def test_failed_round_with_null_result_pr_is_kept_or_held(db, split, case):
    """c7891216944 #1: only a server-recorded key attributes; else UNKNOWN_LINEAGE:admission_pr."""
    exhaust(db, split)
    plain_lineage(db, split, null_rows=case in ('null-rows-null', 'gate-recorded'))
    if case == 'gate-recorded':
        plain_corrective(db, split, record=True)
        recorded = json.loads(db.execute(
            "SELECT fields FROM task_exec_events WHERE event='lineage_extra_round_admitted' "
            "AND task_id='other-root'").fetchone()[0])
        assert recorded['admission_pr'] == [REPO, split.pr]
        failed_round(db, split, pr=None, stamp=None, child='other-grant')
    else:
        failed_round(db, split, pr=split.pr if case == 'same' else None,
                     stamp=case == 'null-stamped')
    expected = ('UNKNOWN_LINEAGE:admission_pr' if case in ('null-unstamped', 'null-rows-null')
                else 'corrective_rounds_exhausted')
    with pytest.raises(LineageHumanGateError, match=expected):
        prepare_split(db, split)
    if case == 'null-rows-null':
        # The plain path from a third root and the supersede path hold it too.
        plain_lineage(db, split, 'third')
        with pytest.raises(LineageHumanGateError, match=expected):
            plain_grant(db, split, 'third')
        split_spent(db, split)
        with pytest.raises(LineageHumanGateError, match=expected):
            supersede(db, split, [split.pr])


def test_failed_null_pr_round_is_held_when_its_rows_disagree(db, split):
    exhaust(db, split)
    plain_lineage(db, split, review_pr=1700)
    failed_round(db, split, pr=None)
    with pytest.raises(LineageHumanGateError, match='UNKNOWN_LINEAGE:admission_pr'):
        prepare_split(db, split)


def test_released_null_pr_round_still_frees_its_slot(db, split):
    exhaust(db, split)
    plain_lineage(db, split)
    failed_round(db, split, pr=None)
    db.execute("UPDATE tasks SET status='cancelled' WHERE task_id='other-fix'")
    admitted = db.execute("SELECT event_id, fields FROM task_exec_events "
                          "WHERE event='lineage_extra_round_admitted' AND task_id='other-root'"
                          ).fetchone()
    event(db, 'other-root', 'lineage_extra_round_released', admission_event_id=admitted[0],
          admission=json.loads(admitted[1]), evidence_version=1)
    assert prepare_split(db, split)[0] == split.root


def other_pr_lineage(db, s):
    """A separate root on PR #1700 with one fix round and one corrective."""
    ctx = {'repo': REPO, 'issue': s.issue, 'risk_tier': 2, 'pr_number': 1700}
    insert(db, 'other', time.time(), pr=1700, context=ctx)
    insert(db, 'other-fix1', time.time(), pr=1700,
           context=dict(ctx, prev_task_id='other', fix_round=1))
    event(db, 'other', 'lineage_extra_round_admitted', grant_kind='corrective_round',
          admitted_task_id='other-corr', review_task_id='other-rv', finding='222',
          root_task_id='other')


def supersede(db, s, targets, *, full=False):
    history = admit_superseding_root(
        db, project=PROJECT, task_id='probe', description='',
        task_context={'repo': REPO, 'supersedes': targets,
                      'failure_rca': {**ROOT_RCA, 'superseded_pr': s.pr,
                                      'evidence_ref': s.review}})['cap_inherited_from']
    if full:
        return history
    return history['fix_rounds'], history['extra_rounds'], history['corrective_rounds']


def test_mixed_supersede_unions_per_target(db, split):
    exhaust(db, split)
    split_spent(db, split)
    other_pr_lineage(db, split)
    # c7891216944 #2: an unused root on #1700 names the same ledger as 1700.
    insert(db, 'also1700', time.time(), pr=1700,
           context={'repo': REPO, 'issue': split.issue, 'risk_tier': 2, 'pr_number': 1700})
    assert supersede(db, split, [split.pr, 1700]) == (1, 2, 2)
    assert supersede(db, split, [split.pr, 'other']) == (1, 2, 2)
    assert supersede(db, split, [split.pr, 'also1700']) == (1, 2, 2)
    assert supersede(db, split, [split.pr]) == (0, 1, 1)


def test_mixed_supersede_refuses_a_root_spanning_prs(db, split):
    exhaust(db, split)
    split_spent(db, split)
    with pytest.raises(LineageHumanGateError, match='conflicting_lineage_pr'):
        supersede(db, split, [split.pr, split.parent])


@pytest.mark.parametrize('stored', ['event-ids', 'legacy'])
def test_supersede_counts_an_inherited_event_once(db, split, stored):
    """c7891216944 #3: direct and inherited paths to one corrective dedupe by event id."""
    exhaust(db, split)
    split_spent(db, split)
    history = supersede(db, split, [split.pr], full=True)
    assert (history['extra_rounds'], history['corrective_rounds']) == (1, 1)
    assert len(history['event_ids']) == 1
    if stored == 'legacy':
        del history['event_ids']
    insert(db, 'super', time.time(), pr=1700,
           context={'repo': REPO, 'issue': split.issue, 'risk_tier': 2, 'pr_number': 1700,
                    'cap_inherited_from': history})
    for targets in ([split.pr, 1700], [split.pr, 'super']):
        if stored == 'legacy':
            with pytest.raises(LineageHumanGateError, match='UNKNOWN_LINEAGE:cap_history'):
                supersede(db, split, targets)
        else:
            assert supersede(db, split, targets) == (0, 1, 1)
