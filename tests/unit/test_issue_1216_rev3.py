"""Rev3 (a)-(h): admitted operation identity and exact dispatched artifacts."""
import hashlib
import json
import uuid

import pytest

from agent_crew import chatgpt_review as chatgpt
from agent_crew.lineage_human_gate import _review_state, _intent_lineage
from tests.unit.test_issue_1081cr_lineage_admission import q, exhausted, denied, task, REPO
from tests.unit.test_issue_1000_chatgpt_reviewer import (
    queue, gh, notices, _enqueue, _dispatch, _reply, SHA, PR, REPO as REVIEW_REPO,
)


def intent(q, name, ids):
    record = dict(external_operation_id=name, project='agent_crew', repo=REPO,
                  issue=1081, coordinator_identity='coordinator', coordinator_session='session',
                  priority=1, risk_tier=1, execution_slo_s=300)
    with q._connect() as conn:
        q._insert_work_intent_on(conn, record, None, 1)
        for node in ids:
            q._bind_work_intent_on(conn, name, node, 2, project='agent_crew')


def test_a_omitted_links_existing_intent_new_branch_keeps_cap(q):
    exhausted(q)
    intent(q, 'original', ['root'])
    request = task('correction', external_operation_id='original')
    request.context.pop('pr_number')
    request.branch = 'agent/new-branch'
    denied(q, request, 'fix_budget_exhausted')
    assert q.get_work_intent('original')['task_ids'] == ['root']


def test_b_missing_target_matching_intent_keeps_cap(q):
    exhausted(q)
    intent(q, 'original', ['root'])
    request = task('correction', external_operation_id='original')
    for key in ('pr_number', 'repo', 'issue'):
        request.context.pop(key)
    denied(q, request, 'fix_budget_exhausted')


def test_d_no_resolvable_intent_is_unknown(q):
    exhausted(q)
    request = task('unresolved')
    request.context.pop('pr_number')
    denied(q, request, 'UNKNOWN_LINEAGE')


def test_c_independent_bound_authority_scope_control(q, monkeypatch):
    from dataclasses import replace
    from agent_crew.cea.store import record_receipt

    engine = q.cea_engine('agent_crew')
    engine._key = b'rev3-test-receipt-key'
    original = q.authorize_task

    def authorize(request, **kwargs):
        auth = original(request, **kwargs)
        receipt = json.loads(json.dumps(auth.receipt))
        receipt['receipt_id'] = str(uuid.uuid4())
        capability = 'review.cap' if request.task_id == 'independent' else 'queue.cap'
        receipt.update(decision='ALLOW', source_decision_revs=[{
            'decision_id': capability, 'body_hash': 'a' * 64}],
            matched_capability={'id': capability, 'repo': REPO, 'owner': 'crew'})
        receipt = engine._resign(receipt)
        with q._connect() as conn:
            record_receipt(conn, receipt)
        return replace(auth, receipt=receipt)

    monkeypatch.setattr(q, 'authorize_task', authorize)
    exhausted(q)
    intent(q, 'original', ['root'])
    intent(q, 'separate', [])
    request = task('independent', external_operation_id='separate')
    request.context.pop('pr_number')
    assert q.enqueue(request) == 'independent'
    assert q.get_work_intent('separate')['task_ids'] == ['independent']
    assert not q.get_task('independent').context.get('lineage_root_task_id')


@pytest.mark.parametrize('change', [
    {'artifact_kind': 'design'}, {'artifact_scope': 'changed'}, {'design_binding': {'kind': 'comment', 'scope': 'changed'}},
])
def test_e_changed_dispatch_artifact_is_held(queue, gh, notices, monkeypatch, change):
    monkeypatch.setenv(chatgpt._ENV_CARRIER, 'pr')
    name = _enqueue(queue)
    _dispatch(queue, gh)
    queue.patch_context(name, change)
    gh.reply(REVIEW_REPO, PR, _reply(verdict='VERDICT: approve', text=''))
    outcome = chatgpt.reconcile_chatgpt_review(
        queue, queue.get_task(name), gh=gh,
        submit_review_result_fn=lambda *_: pytest.fail('changed artifact accepted'))
    assert outcome.action == 'still_waiting'
    assert queue.get_task(name).status == 'in_progress'


ARTIFACT = 'Design scope: repair queue admission only. Requesting ChatGPT design-only review.'


def comment_records():
    return [dict(id=100, body=ARTIFACT, created_at='2026-12-13T00:00:00Z',
                 updated_at='2026-12-13T00:00:00Z'),
            dict(id=101, body='[CHATGPT][INDEPENDENT-REVIEW] design-only; request/artifact=c100\nverdict: approve',
                 created_at='2026-12-13T00:01:00Z', updated_at='2026-12-13T00:01:00Z')]


def binding():
    return dict(kind='comment', comment_id=100, scope=ARTIFACT,
                revision=hashlib.sha256(ARTIFACT.encode()).hexdigest())


@pytest.mark.parametrize('scope', ['different correction', 'repair queue admission only'])
def test_f_different_or_partial_comment_scope_is_not_grant(monkeypatch, scope):
    monkeypatch.setattr(chatgpt.GhClient, 'comments', lambda *a: comment_records())
    assert _review_state([], 'c101', repo=REPO, issue=1081,
                         binding={**binding(), 'scope': scope}, comment_records=comment_records()) is None


def test_g_prefix_without_matching_request_is_not_grant(monkeypatch):
    monkeypatch.setattr(chatgpt.GhClient, 'comments', lambda *a: comment_records()[1:])
    assert _review_state([], 'c101', repo=REPO, issue=1081, binding=binding(), comment_records=comment_records()[1:]) is None


def test_h_exact_scope_immutable_comment_control(monkeypatch):
    monkeypatch.setattr(chatgpt.GhClient, 'comments', lambda *a: comment_records())
    assert _review_state([], 'c101', repo=REPO, issue=1081, binding=binding(), comment_records=comment_records()) == 'approve'


@pytest.mark.parametrize('change', ['edited', 'superseded'])
def test_comment_provenance_and_later_disposition(monkeypatch, change):
    rows = comment_records()
    if change == 'edited':
        rows[0]['updated_at'] = '2026-12-13T00:02:00Z'
    else:
        rows.append(dict(id=102, body='This supersedes c100', created_at='2026-12-13T00:02:00Z'))
    monkeypatch.setattr(chatgpt.GhClient, 'comments', lambda *a: rows)
    assert _review_state([], 'c101', repo=REPO, issue=1081, binding=binding(), comment_records=rows) is None


def test_f_partial_approval_text_does_not_grant():
    rows = comment_records()
    rows[1]['body'] += '\nPartial approval: only the logging portion.'
    assert _review_state([], 'c101', repo=REPO, issue=1081,
                         binding=binding(), comment_records=rows) is None


def test_comment_reader_uses_artifacts_own_thread(monkeypatch):
    from agent_crew.lineage_human_gate import read_comment_design_records
    calls = []
    monkeypatch.setattr(chatgpt.GhClient, '_api', lambda *a: json.dumps({
        'id': 100, 'issue_url': f'https://api.github.com/repos/{REPO}/issues/1218'}))
    monkeypatch.setattr(chatgpt.GhClient, 'comments',
                        lambda self, repo, number: calls.append((repo, number)) or comment_records())
    context = {'repo': REPO, 'issue': 1126, 'technical_extra_round': {
        'failure_rca': {'design_binding': binding()}}}
    assert read_comment_design_records(context) == comment_records()
    assert calls == [(REPO, 1218)]
