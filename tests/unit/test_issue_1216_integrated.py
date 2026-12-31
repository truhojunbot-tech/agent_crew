"""Integrated R11/R2'/R12, L1/L2 acceptance, through the production queue."""
from concurrent.futures import ThreadPoolExecutor
import json

import pytest

from agent_crew.lineage_human_gate import _parsed_root, _review_state, LineageHumanGateError
from agent_crew.protocol import TaskResult
from tests.unit.test_issue_1081cr_lineage_admission import (
    q, task, review, exhausted, extra, denied, REPO, refuse, design, two_plain, signed_queue, BINDING,
)
from tests.unit.test_issue_1216_supersede_rca_gate import (
    root, spend_fix_rounds, review_of, SUPERSEDING, NEW_PR, corrective, fix_after, ROOT_RCA, OLD_PR,
)


def releases(q):
    return [e for e in q.get_exec_state('root')['events']
            if e['event'] == 'lineage_extra_round_released']


def test_cancel_normal_enqueue_once(q):
    exhausted(q)
    q.enqueue(extra('cancel-me'))
    assert q.cancel_with_binding('cancel-me')[0]
    assert len(releases(q)) == 1
    with pytest.raises(LineageHumanGateError, match='distinct_attempt'):
        q.enqueue(extra('cancel-me'))
    assert q.enqueue(extra('replacement', agent_override='codex')) == 'replacement'
    assert q.get_task('cancel-me').status == 'cancelled'
    assert not q.cancel_with_binding('cancel-me')[0]
    assert q.cancel_with_binding('replacement')[0]
    assert len(releases(q)) == 1
    denied(q, extra('third'), 'review_already_used')


def test_release_duplicate_race(q):
    exhausted(q)
    q.enqueue(extra('cancel-me'))
    q.cancel_with_binding('cancel-me')
    def attempt(name):
        try:
            return q.enqueue(extra(name))
        except Exception:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert len([r for r in pool.map(attempt, ['a', 'b']) if r]) == 1


@pytest.mark.parametrize('field,value', [('claimed_at', 1), ('dispatch_attempt', 1),
                                         ('dispatched_at', 1), ('push_at', 1)])
def test_snapshot_dispatch_evidence_vetoes_release(q, field, value):
    exhausted(q)
    q.enqueue(extra('cancel-me'))
    with q._connect() as conn:
        conn.execute(f'UPDATE tasks SET {field}=? WHERE task_id=?', (value, 'cancel-me'))
    assert q.cancel_with_binding('cancel-me')[0]
    assert not releases(q)
    denied(q, extra('replacement'), 'review_already_used')


def test_real_claim_vetoes_release(q):
    exhausted(q)
    q.enqueue(extra('cancel-me'))
    assert q.dequeue() is not None
    assert q.cancel_with_binding('cancel-me')[0]
    assert not releases(q)


def test_cancel_vs_claim(q):
    exhausted(q)
    q.enqueue(extra('cancel-me'))
    with ThreadPoolExecutor(max_workers=2) as pool:
        cancel = pool.submit(q.cancel_with_binding, 'cancel-me')
        claim = pool.submit(q.dequeue)
        assert cancel.result()[0]
        claimed = claim.result()
    assert bool(releases(q)) == (claimed is None)


def test_stored_unrelated_predecessor_is_not_supersession_proof(q):
    q.enqueue(root('plain'))
    review_of(q, 'plain', 'review-plain', NEW_PR, verdict='approve')
    spend_fix_rounds(q)
    denied(q, root('super', SUPERSEDING, prev_task_id='review-plain', fix_round=1),
           'superseding_root_requires_rca')


@pytest.mark.parametrize('edge', ['prev_task_id', 'lineage_root_task_id'])
@pytest.mark.parametrize('state', ['present', 'absent', 'cycle', 'unreadable'])
def test_resolution_matrix(edge, state):
    rows = {'child': ({}, {edge: 'ancestor', 'repo': REPO})}
    if state != 'absent':
        rows['ancestor'] = ({}, {'repo': REPO} if state == 'present' else
                            ({edge: 'child'} if state == 'cycle' else {}))
    assert _parsed_root(rows, 'child') == ('ancestor' if state == 'present' else None)


DESIGN_BINDING = {'kind': 'pr', 'pr_number': 1218, 'head_sha': 'a' * 40,
                  'artifact_path': 'docs/design/1126-fix-chain-admission-on-a01.md'}


def design_snapshot(**scope):
    return {'task_id': 'design-review', 'sha': 'a' * 40, 'task_type': 'review',
            'branch': 'agent/design', 'pr_number': 1218, 'kind': 'design',
            'scope': {'repo': REPO, 'issue': 1126, 'issue_number': None, 'pr_number': 1218,
                      'design_binding': DESIGN_BINDING, 'scope_anchors': None,
                      'artifact_path': DESIGN_BINDING['artifact_path'], 'scope': None,
                      'artifact_scope': None, **scope}, 'description': 'design review'}


@pytest.mark.parametrize('state', ['design-approved@head', 'impl-review', 'no metadata',
                                   'other head', 'no acceptance event', 'snapshot changed',
                                   'accepted request_changes', 'other issue'])
def test_design_binding_matrix(q, state):
    """A PR design review is a grant only through the acceptance event whose
    artifact equals the dispatch snapshot the row still carries."""
    from agent_crew.lineage_human_gate import REVIEW_REPLY_ACCEPTED_EVENT, _project_rows
    q.enqueue(task('design-root', pr_number=1218, issue=1126))
    review(q, 'design-root', 'design-review', verdict='approve', pr_number=1218, issue=1126)
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET pr_number=1218 WHERE task_id='design-review'")
    snapshot, binding = design_snapshot(), DESIGN_BINDING
    ctx = {'chatgpt_request_artifact': snapshot, 'reviewed_sha': 'a' * 40}
    event = dict(artifact=snapshot, sha='a' * 40, pr_number=1218, verdict='approve',
                 reply_comment_id=7642563235)
    if state == 'impl-review':
        event['artifact'] = snapshot = {**snapshot, 'kind': 'commit'}
        ctx['chatgpt_request_artifact'] = snapshot
    if state == 'no metadata':
        ctx = {}
    if state == 'other head':
        binding = {**binding, 'head_sha': 'b' * 40}
    if state == 'snapshot changed':
        ctx['chatgpt_request_artifact'] = design_snapshot(artifact_path='docs/design/other.md')
    if state == 'accepted request_changes':
        event['verdict'] = 'request_changes'
    if state == 'other issue':
        event['artifact'] = ctx['chatgpt_request_artifact'] = design_snapshot(issue=1125)
    q.patch_context('design-review', ctx)
    if state != 'no acceptance event':
        q.record_exec_event('design-review', REVIEW_REPLY_ACCEPTED_EVENT, **event)
    with q._connect() as conn:
        parsed = _project_rows(conn, 'agent_crew')
        assert _review_state(parsed, 'design-review', issue=1126, repo=REPO, binding=binding,
                             conn=conn) == ('approve' if state == 'design-approved@head' else None)
        if state == 'design-approved@head':
            assert _review_state(parsed, 'design-review', issue=1126, repo=REPO,
                                 binding=binding) is None  # no acceptance record consumed
            assert _review_state(parsed, 'c7642563235', issue=1126, repo=REPO, binding=binding,
                                 conn=conn) is None  # the row never persisted that comment id


@pytest.mark.parametrize('kind', ['technical', 'corrective'])
@pytest.mark.parametrize('state', ['proven', 'missing', 'infra'])
def test_tm8_failed_test_leaf(q, kind, state):
    q.enqueue(task('root'))
    review(q, 'root', verdict='approve')
    q.enqueue(task('test', 'test', prev_task_id='review'))
    q.submit_result('test', TaskResult(task_id='test', status='failed', summary='failed',
        pr_number=1090, findings=['assertion failed'], error_info={
            'kind': 'test_failure' if state != 'infra' else 'infra',
            'script_test': {'new_failures': ['test_x']}}))
    if state != 'missing':
        assert fix_after(q, 'test') is None
    if kind == 'technical':
        request = extra('attempt', parent='test')
        request.context['technical_extra_round']['failure_rca']['evidence_ref'] = 'test'
    else:
        request = corrective('attempt', parent='test', rca={'evidence_ref': 'test'},
                             model_escalation={'claude': 'claude-fable-5-1'})
    if state == 'proven':
        assert q.enqueue(request) == 'attempt'
    else:
        denied(q, request, 'REFUSAL_RECEIPT_MISSING')
    if state == 'infra':
        assert 'lineage_terminal_reason' not in q.get_task('test').context


@pytest.mark.parametrize('state', ['proven', 'missing', 'infra'])
def test_named_refusal_backfill_uses_existing_writer(q, state):
    q.enqueue(task('root', issue=1060))
    review(q, 'root', verdict='approve', issue=1060)
    q.enqueue(task('test', 'test', prev_task_id='review', issue=1060))
    q.submit_result('test', TaskResult(task_id='test', status='failed', summary='failed',
        pr_number=1090, error_info={'kind': 'test_failure' if state != 'infra' else 'infra'}))
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET project='athena' WHERE task_id='test'")
    if state == 'proven':
        q.record_exec_event('test', 'fix_grant_exhausted', grant=0, round=1, max=0)
    expected = {'proven': 'PROVEN_REFUSAL', 'missing': 'REFUSAL_RECEIPT_MISSING', 'infra': 'INFRA_RETRY'}[state]
    assert q.record_successor_refusal('test', backfill=True) == expected
    events = q.get_exec_state('test')['events']
    assert q.record_successor_refusal('test', backfill=True) == expected
    assert q.get_exec_state('test')['events'] == events
    if state == 'missing':
        assert q.get_task('test').context['lineage_terminal_reason'].endswith('REFUSAL_RECEIPT_MISSING')


def test_dispatched_cancel_does_not_release(q):
    exhausted(q)
    q.enqueue(extra('cancel-me'))
    assert q.dequeue() is not None
    q.record_dispatch('cancel-me', channel='codex_exec', agent='codex', target='pid:123')
    q.cancel_with_binding('cancel-me')
    assert not releases(q)


def test_unknown_receipt_history_does_not_release(q):
    exhausted(q)
    q.enqueue(extra('cancel-me'))
    with q._connect() as conn:
        # Simulate a truncated legacy history; production receipts are append-only.
        conn.execute("DROP TRIGGER trg_authorization_receipts_no_delete")
        conn.execute("DELETE FROM authorization_receipts WHERE task_id='cancel-me' AND seq=0")
    q.cancel_with_binding('cancel-me')
    assert not releases(q)


def test_cancel_transaction_rolls_back_release(q, monkeypatch):
    exhausted(q)
    q.enqueue(extra('cancel-me'))
    original = q._append_exec_event_on
    def fail(conn, task_id, event, *args, **kwargs):
        if event == 'lineage_extra_round_released':
            raise RuntimeError('write failure')
        return original(conn, task_id, event, *args, **kwargs)
    monkeypatch.setattr(q, '_append_exec_event_on', fail)
    with pytest.raises(RuntimeError, match='write failure'):
        q.cancel_with_binding('cancel-me')
    assert q.get_task('cancel-me').status == 'pending'
    assert not releases(q)


def test_named_release_backfill_uses_cancel_writer_once(q, monkeypatch):
    exhausted(q)
    name = 'fix-design-1126-xr1-final-cl'
    q.enqueue(extra(name))
    # Reproduce a cancellation recorded before the release writer existed.
    original = q._extra_round_release_evidence_on
    with monkeypatch.context() as patch:
        patch.setattr(q, '_extra_round_release_evidence_on', lambda *a, **k: None)
        assert q.cancel_with_binding(name)[0]
    assert q._extra_round_release_evidence_on == original
    assert not releases(q)
    assert q.cancel_with_binding(name, release_backfill=True)[0]
    assert len(releases(q)) == 1
    assert not q.cancel_with_binding(name, release_backfill=True)[0]
    assert q.enqueue(extra('replacement')) == 'replacement'


def test_late_dispatch_after_release_is_refused(q):
    exhausted(q)
    q.enqueue(extra('cancel-me'))
    q.cancel_with_binding('cancel-me')
    assert q.record_dispatch('cancel-me', channel='codex_exec', agent='codex') is None
    assert len(releases(q)) == 1
    assert q.get_task('cancel-me').status == 'cancelled'
    assert q.get_dispatch_attempt('cancel-me')[0] is None


# #1240: corrective and signed design admissions share one lineage budget.
def test_design_cannot_be_labelled_corrective(q, tmp_path):
    two_plain(q)
    request = design('third', 'review3')
    request.context['technical_extra_round']['grant_kind'] = 'corrective_round'
    denied(signed_queue(q, tmp_path), request, 'invalid_technical_extra_round:grant_kind')


@pytest.mark.parametrize('comment', [7671297929, 7671297930])
def test_released_design_keeps_reconciliation_spent(q, tmp_path, comment):
    two_plain(q)
    signed_queue(q, tmp_path).enqueue(design('third', 'review3'))
    assert q.cancel_with_binding('third')[0]
    assert len(releases(q)) == 1
    binding = (*BINDING[:5], 'replacement', str(comment))
    queue = signed_queue(q, tmp_path, binding=binding)
    request = design('replacement', 'review3', comment=comment)
    if str(comment) == BINDING[-1]:
        denied(queue, request, 'design_reconciliation_reused')
    else:
        assert queue.enqueue(request) == 'replacement'


@pytest.mark.parametrize('supersede', [False, True])
@pytest.mark.parametrize('kind', ['plain', 'design', 'corrective'])
def test_design_closes_original_lineage_but_replacement_gets_local_grants(q, tmp_path, supersede, kind):
    two_plain(q)
    signed_queue(q, tmp_path).enqueue(design('third', 'review3'))
    review(q, 'third', 'review4')
    refuse(q, 'review4')
    parent = 'review4'
    if supersede:
        q.enqueue(root('super', SUPERSEDING, fix_round_grant=0,
                       failure_rca={**ROOT_RCA, 'evidence_ref': parent}))
        assert q.get_task('super').context['cap_inherited_from']['extra_rounds'] == 3
        parent = review_of(q, 'super', 'review-super', NEW_PR)
        refuse(q, parent)
    request = {
        'plain': extra('plain4', parent, 'c444'),
        'design': design('design4', parent, comment=7671297930, finding='c444'),
        'corrective': corrective('corr4', parent, 'c444', model_escalation={'claude': 'claude-fable-5-1'}),
    }[kind]
    if supersede:
        request.context['pr_number'] = NEW_PR
    request.context['technical_extra_round']['failure_rca']['evidence_ref'] = parent
    if supersede and kind != 'design':
        assert q.enqueue(request) == request.task_id
    elif kind == 'corrective':
        # #1339 permits one correction after design only for a named task.
        denied(q, request, 'invalid_technical_extra_round:task_id')
    else:
        denied(q, request, 'extra_rounds_exhausted')


@pytest.mark.parametrize('inherited', [False, True])
def test_plain_then_corrective_excludes_design(q, tmp_path, inherited):
    exhausted(q)
    parent = 'review'
    pr = OLD_PR
    if inherited:
        q.enqueue(extra('old'))
        review(q, 'old', 'review-old')
        refuse(q, 'review-old')
        q.enqueue(root('super', SUPERSEDING, fix_round_grant=0,
                       failure_rca={**ROOT_RCA, 'evidence_ref': 'review-old'}))
        assert q.get_task('super').context['cap_inherited_from']['extra_rounds'] == 1
        pr = NEW_PR
        parent = review_of(q, 'super', 'review-super', pr)
        refuse(q, parent)
    plain = extra('plain', parent, 'c111', pr_number=pr)
    plain.context['technical_extra_round']['failure_rca']['evidence_ref'] = parent
    q.enqueue(plain)
    review_of(q, 'plain', 'review2', pr)
    refuse(q, 'review2')
    assert q.enqueue(corrective(parent='review2', finding='c222', pr_number=pr,
                                rca={'evidence_ref': 'review2'},
                                model_escalation={'claude': 'claude-fable-5-1'})) == 'corr'
    review_of(q, 'corr', 'review3', pr)
    refuse(q, 'review3')
    request = design('third', 'review3')
    request.context['pr_number'] = pr
    request.context['technical_extra_round']['failure_rca']['evidence_ref'] = 'review3'
    binding = (*BINDING[:2], 'super' if inherited else 'root', *BINDING[3:])
    denied(signed_queue(q, tmp_path, binding=binding), request, 'extra_rounds_exhausted')
