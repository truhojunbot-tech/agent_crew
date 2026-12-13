"""Rev3 (a)-(h): admitted operation identity and exact dispatched artifacts.

Every comment-design record below is a real GitHub record (see
``tests/unit/issue_1216_records.py`` and ``tests/fixtures/issue_1216/``):
the three ChatGPT design approvals that govern this lineage in their original
threads, and the two real ``request_changes`` on the earlier design revisions.
Negative cases are the real records with one structured field changed, and
say which one. The PR-path records are produced through the real acceptance
boundary (dispatch → reply → ``_complete_with_reply``), never by patching a
row's context into the approved shape.
"""
import json
import re
import uuid

import pytest

from agent_crew import chatgpt_review as chatgpt
from agent_crew.lineage_human_gate import (
    REVIEW_REPLY_ACCEPTED_EVENT, _project_rows, _receipt_scope, _review_state, _stored_receipt,
)
from agent_crew.protocol import TaskResult
from tests.unit import issue_1216_records as rec
from tests.unit.test_issue_1081cr_lineage_admission import q, exhausted, denied, task, REPO
from tests.unit.test_issue_1000_chatgpt_reviewer import (
    queue, gh, notices, _enqueue, _dispatch, _reply, SHA, PR, REPO as REVIEW_REPO,
)


# --- L1''': independence is resolved from admitted intents and their scopes ---

def intent(q, name, ids):
    record = dict(external_operation_id=name, project='agent_crew', repo=REPO,
                  issue=1081, coordinator_identity='coordinator', coordinator_session='session',
                  priority=1, risk_tier=1, execution_slo_s=300)
    with q._connect() as conn:
        q._insert_work_intent_on(conn, record, None, 1)
        for node in ids:
            q._bind_work_intent_on(conn, name, node, 2, project='agent_crew')


def recorded_scope(q, task_id):
    """The scope the engine recorded on the row's admitted receipt."""
    with q._connect() as conn:
        row = conn.execute('SELECT receipt_id FROM tasks WHERE task_id=?', (task_id,)).fetchone()
        return _receipt_scope(_stored_receipt(conn, row['receipt_id']), None)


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


def test_d_no_resolvable_intent_against_an_admitted_one_is_unknown(q):
    exhausted(q)
    intent(q, 'original', ['root'])
    request = task('unresolved')
    request.context.pop('pr_number')
    denied(q, request, 'UNKNOWN_LINEAGE:work_intent_unresolved')


def test_d_without_any_admitted_intent_the_stored_edge_rules_decide(q):
    """No intent on either side: nothing to resolve against, roots are not banned."""
    exhausted(q)
    request = task('plain')
    request.context.pop('pr_number')
    assert q.enqueue(request) == 'plain'
    assert not q.get_task('plain').context.get('lineage_root_task_id')


def test_c_distinct_recorded_scopes_make_an_independent_root(q):
    """Positive control: two intents whose engine-recorded scopes are disjoint."""
    exhausted(q)
    intent(q, 'original', ['root'])
    intent(q, 'separate', [])
    request = task('independent', external_operation_id='separate',
                   changed_paths=['src/agent_crew/dispatch.py'])
    request.context.pop('pr_number')
    assert q.enqueue(request) == 'independent'
    assert q.get_work_intent('separate')['task_ids'] == ['independent']
    assert not q.get_task('independent').context.get('lineage_root_task_id')
    own, other = recorded_scope(q, 'independent'), recorded_scope(q, 'root')
    assert own and other and not own & other, (own, other)


def test_c_same_recorded_scope_under_another_intent_is_unproven(q):
    exhausted(q)
    intent(q, 'original', ['root'])
    intent(q, 'separate', [])
    denied(q, task('same-scope', external_operation_id='separate'),
           'UNKNOWN_LINEAGE:independence_unproven')


def test_c_intent_without_a_recorded_scope_is_unknown(q):
    exhausted(q)
    intent(q, 'original', ['root'])
    intent(q, 'separate', [])
    request = task('unscoped', external_operation_id='separate')
    request.context.pop('pr_number')  # task://<id> is a fallback identity, not a scope
    denied(q, request, 'UNKNOWN_LINEAGE:admitted_authority_scope')


def test_c_capability_labels_are_not_a_correction_scope(q, monkeypatch):
    """c7666587583 #3: two valid capabilities on one PR are two labels, one scope."""
    from dataclasses import replace
    from agent_crew.cea.store import record_receipt
    original = q.authorize_task

    def authorize(request, **kwargs):
        auth = original(request, **kwargs)
        receipt = json.loads(json.dumps(auth.receipt))
        receipt['receipt_id'] = str(uuid.uuid4())
        capability = 'review.cap' if request.task_id == 'labelled' else 'queue.cap'
        receipt.update(decision='ALLOW', source_decision_revs=[{
            'decision_id': capability, 'body_hash': 'a' * 64}],
            matched_capability={'id': capability, 'repo': REPO, 'owner': 'crew'})
        with q._connect() as conn:
            record_receipt(conn, receipt)
        return replace(auth, receipt=receipt)

    monkeypatch.setattr(q, 'authorize_task', authorize)
    exhausted(q)
    intent(q, 'original', ['root'])
    intent(q, 'separate', [])
    denied(q, task('labelled', external_operation_id='separate'),
           'UNKNOWN_LINEAGE:independence_unproven')


# --- L2''': PR design reviews grant only through the acceptance boundary ------

DESIGN_PATH = 'docs/design/1000-chatgpt-reviewer.md'
PR_BINDING = {'kind': 'pr', 'pr_number': PR, 'head_sha': SHA, 'artifact_path': DESIGN_PATH}


def design_review(queue, gh, monkeypatch, **context):
    monkeypatch.setenv(chatgpt._ENV_CARRIER, 'pr')
    name = _enqueue(queue, artifact_kind='design', design_binding=PR_BINDING,
                    artifact_path=DESIGN_PATH, **context)
    assert _dispatch(queue, gh).action == 'dispatched'
    return name


def accept(queue, gh, name, verdict='approve'):
    """The real acceptance path: reply → reconcile → result handler → event."""
    gh.reply(REVIEW_REPO, PR, _reply(name, SHA, f'VERDICT: {verdict}',
                                     '' if verdict == 'approve' else 'src/x.py:1 finding'))
    outcome = chatgpt.reconcile_chatgpt_review(
        queue, queue.get_task(name), gh=gh,
        submit_review_result_fn=lambda tid, res: queue.submit_result(tid, res))
    assert outcome.action == 'review_completed', outcome
    return queue.get_task(name).context['chatgpt_reply_comment_id']


def pr_state(queue, ref, binding=PR_BINDING, *, with_conn=True):
    with queue._connect() as conn:
        return _review_state(_project_rows(conn, 'agent_crew'), ref, issue=1000,
                             repo=REVIEW_REPO, binding=binding, conn=conn if with_conn else None)


def accepted_events(queue, name):
    return [e for e in queue.get_exec_state(name)['events']
            if e['event'] == REVIEW_REPLY_ACCEPTED_EVENT]


def test_pr_design_review_grants_through_its_accepted_dispatch_snapshot(queue, gh, monkeypatch):
    name = design_review(queue, gh, monkeypatch)
    reply_id = accept(queue, gh, name)
    events = accepted_events(queue, name)
    assert len(events) == 1 and events[0]['verdict'] == 'approve'
    assert events[0]['artifact'] == queue.get_task(name).context['chatgpt_request_artifact']
    assert events[0]['artifact']['kind'] == 'design'
    for ref in (name, SHA, f'c{reply_id}'):
        assert pr_state(queue, ref) == 'approve', ref
    # The same stored row without the acceptance record consumed at the
    # result boundary is not a grant.
    assert pr_state(queue, name, with_conn=False) is None


def test_pr_design_review_binding_must_match_the_accepted_artifact(queue, gh, monkeypatch):
    name = design_review(queue, gh, monkeypatch)
    accept(queue, gh, name)
    for change in ({'head_sha': 'b' * 40}, {'pr_number': PR + 1},
                   {'artifact_path': 'docs/design/other.md'}):
        assert pr_state(queue, name, {**PR_BINDING, **change}) is None, change
    assert pr_state(queue, name, {'kind': 'pr', 'pr_number': PR, 'head_sha': SHA}) is None


def test_pr_design_review_request_changes_is_not_approve(queue, gh, monkeypatch):
    name = design_review(queue, gh, monkeypatch)
    accept(queue, gh, name, 'request_changes')
    assert pr_state(queue, name) == 'request_changes'


def test_pr_implementation_review_accepted_at_head_is_not_a_design_grant(queue, gh, monkeypatch):
    monkeypatch.setenv(chatgpt._ENV_CARRIER, 'pr')
    name = _enqueue(queue, design_binding=PR_BINDING, artifact_path=DESIGN_PATH)  # kind: commit
    assert _dispatch(queue, gh).action == 'dispatched'
    accept(queue, gh, name)
    assert accepted_events(queue, name)[0]['artifact']['kind'] == 'commit'
    assert pr_state(queue, name) is None


@pytest.mark.parametrize('upgrade', ['metadata', 'forged_snapshot'], ids=['metadata', 'snapshot'])
def test_pr_review_context_patched_into_the_approved_shape_grants_nothing(queue, gh, upgrade):
    """The old synthetic upgrade: a generic approved review plus patch_context."""
    name = _enqueue(queue)
    queue.submit_result('impl-1000', TaskResult(task_id='impl-1000', status='completed',
                                                summary='impl', pr_number=PR))
    queue.submit_result(name, TaskResult(task_id=name, status='completed', summary='approved',
                                         pr_number=PR, verdict='approve'))
    patch = {'chatgpt_reply_comment_id': 7642563235, 'artifact_kind': 'design',
             'design_binding': PR_BINDING, 'reviewed_sha': SHA, 'artifact_path': DESIGN_PATH}
    queue.patch_context(name, patch)
    if upgrade == 'forged_snapshot':
        queue.patch_context(name, {'chatgpt_request_artifact': chatgpt._artifact_snapshot(
            queue.get_task(name), SHA)})
    assert queue.get_task(name).verdict == 'approve'
    assert not accepted_events(queue, name)
    for ref in (name, SHA, 'c7642563235'):
        assert pr_state(queue, ref) is None, ref


def test_pr_design_review_snapshot_changed_after_acceptance_grants_nothing(queue, gh, monkeypatch):
    name = design_review(queue, gh, monkeypatch)
    accept(queue, gh, name)
    snapshot = queue.get_task(name).context['chatgpt_request_artifact']
    queue.patch_context(name, {'chatgpt_request_artifact': {
        **snapshot, 'scope': {**snapshot['scope'], 'artifact_path': 'docs/design/other.md'}}})
    assert pr_state(queue, name) is None
    queue.patch_context(name, {'chatgpt_request_artifact': None})
    assert pr_state(queue, name) is None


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
    assert not accepted_events(queue, name)


# --- L2''': comment design records, exact request binding --------------------

REV3_ARTIFACT, REV3_REPLY = rec.REV3[3], rec.REV3[4]
LATER = REV3_REPLY + 1000  # a constructed comment after the real reply


def later(rows, body, comment_id=LATER):
    return rows + [dict(id=comment_id, body=body, created_at='2026-12-13T02:00:00Z',
                        updated_at='2026-12-13T02:00:00Z')]


@pytest.mark.parametrize('record', rec.APPROVED,
                         ids=['1216-rev3-c7663413239', '1126-c7653061147', 'alfred405-c7653061477'])
def test_h_real_approvals_in_their_original_scope_are_accepted(record):
    assert rec.design_state(record) == 'approve'


def test_h_rev3_approval_prose_mentions_partial_approval_and_still_grants():
    rows = rec.thread(rec.REV3)
    reply = rec.comment(rows, REV3_REPLY)
    assert 'partial approval cannot grant' in reply['body']
    assert re.search(r'(?im)^verdict:\s*approve\s*$', reply['body'])
    assert rec.design_state(rec.REV3, rows) == 'approve'


def test_h_real_later_reference_to_the_artifact_is_not_a_withdrawal():
    rows = rec.thread(rec.REV3)
    reference = rec.comment(rows, 7665375919)
    assert reference['id'] > REV3_REPLY and f'c{REV3_ARTIFACT}' in reference['body']
    assert rec.design_state(rec.REV3, rows) == 'approve'


@pytest.mark.parametrize('record', [rec.REV1_RC, rec.REV2_RC], ids=['rev1-c7655277930', 'rev2-c7656223814'])
def test_real_request_changes_on_earlier_revisions_grant_nothing(record):
    rows = rec.thread(record)
    assert 'verdict: request_changes' in rec.comment(rows, record[4])['body']
    assert rec.design_state(record, rows) is None


def test_f_approval_of_another_artifact_on_the_same_thread_is_a_different_scope():
    rows = rec.thread(rec.REV3)
    rev2 = (rec.REV3[0], rec.REV3[1], rec.REV3[2], rec.REV2_RC[3], REV3_REPLY)
    assert rec.design_state(rev2, rows) is None  # rev3's approval cited for the rev2 artifact


@pytest.mark.parametrize('other', [rec.AMENDMENT, rec.ORPHAN_DETECTOR], ids=['1126', 'alfred405'])
def test_f_real_approval_from_another_thread_does_not_cover_this_binding(other):
    rows = rec.thread(rec.REV3) + rec.thread(other)
    assert rec.design_state(rec.REV3, rows, ref=f'c{other[4]}') is None
    assert rec.design_state(rec.REV3, rows) == 'approve'  # the merged thread changes nothing


@pytest.mark.parametrize('scope', ['excerpt', 'summary'])
def test_f_binding_scope_must_be_the_whole_artifact(scope):
    rows = rec.thread(rec.REV3)
    bind = rec.binding(rows, REV3_ARTIFACT)
    bind['scope'] = bind['scope'][:200] if scope == 'excerpt' else 'Design rev3: L1 and L2 only.'
    assert rec.design_state(rec.REV3, rows, bind=bind) is None


@pytest.mark.parametrize('edit', [
    pytest.param(lambda b: b.replace(f'request/artifact=c{REV3_ARTIFACT}',
                                     f'request/artifact=c{REV3_ARTIFACT}#L1', 1), id='sub-artifact'),
    pytest.param(lambda b: re.sub(r'(?im)^verdict:\s*approve', 'verdict: approve (partial)', b), id='qualified'),
    pytest.param(lambda b: re.sub(r'(?im)^verdict:\s*approve', 'verdict: approve L1 only', b), id='L1-only'),
    pytest.param(lambda b: re.sub(r'(?im)^verdict:\s*approve', 'verdict: approve\nverdict: request_changes', b),
                 id='two-verdicts'),
    pytest.param(lambda b: b.replace('(2026-12-13T00:50:24Z,', '(2026-12-13T00:00:00Z,', 1), id='other-stamp'),
])
def test_f_genuinely_partial_or_qualified_disposition_does_not_grant(edit):
    rows = rec.with_reply_body(rec.thread(rec.REV3), REV3_REPLY, edit)
    assert rec.comment(rows, REV3_REPLY)['body'] != rec.comment(rec.thread(rec.REV3), REV3_REPLY)['body']
    assert rec.design_state(rec.REV3, rows) is None


def test_g_prefix_without_the_matching_request_is_not_grant():
    full = rec.thread(rec.REV3)
    rows = [row for row in full if row['id'] != REV3_ARTIFACT]
    assert rec.design_state(rec.REV3, rows, bind=rec.binding(full, REV3_ARTIFACT)) is None
    rows = rec.with_reply_body(rec.thread(rec.REV3), REV3_REPLY, lambda b: b.replace(
        f'request/artifact=c{REV3_ARTIFACT}', 'request/artifact=c7663125741', 1))
    assert rec.design_state(rec.REV3, rows) is None


@pytest.mark.parametrize('body', [
    pytest.param(f'[ALFRED] Withdrawn: design rev3 c{REV3_ARTIFACT} pending the owner decision.', id='withdrawn'),
    pytest.param(f'[ALFRED] Design revision 4 of c{REV3_ARTIFACT}. Requesting ChatGPT design-only review.', id='revised'),
    pytest.param(f'[ALFRED] This supersedes c{REV3_ARTIFACT}.', id='superseded'),
    pytest.param(f'[CHATGPT][INDEPENDENT-REVIEW] design-only; request/artifact=c{REV3_ARTIFACT} '
                 '(2026-12-13T00:50:24Z); re-read\nverdict: request_changes', id='later-RC'),
    pytest.param(f'[CHATGPT][INDEPENDENT-REVIEW] design-only; request/artifact=c{REV3_ARTIFACT}#L2 '
                 '(2026-12-13T00:50:24Z)\nverdict: approve', id='later-partial'),
])
def test_later_disposition_of_the_request_withdraws_the_grant(body):
    assert rec.design_state(rec.REV3, later(rec.thread(rec.REV3), body)) is None


@pytest.mark.parametrize('body', [
    pytest.param(f'Discussion: a rev4 might one day supersede c{REV3_ARTIFACT}.', id='supersede-in-prose'),
    pytest.param(f'Note on rev3.\nThis supersedes c{REV3_ARTIFACT} informally; withdrawn is not the word.',
                 id='body-not-header'),
    pytest.param(f'[ALFRED] Withdrawn: the exception c{rec.REV2_RC[3]} only.', id='withdraws-another'),
    pytest.param(f'[COORDINATOR] Finding recorded; in scope of design rev3 c{REV3_ARTIFACT}.', id='reference'),
    pytest.param(f'[CHATGPT][INDEPENDENT-REVIEW] design-only; request/artifact=c{REV3_ARTIFACT} '
                 '(2026-12-13T00:50:24Z, unedited at read)\nverdict: approve', id='re-approval'),
])
def test_mere_reference_or_prose_is_not_a_disposition(body):
    assert rec.design_state(rec.REV3, later(rec.thread(rec.REV3), body)) == 'approve'


@pytest.mark.parametrize('edited', [REV3_ARTIFACT, REV3_REPLY], ids=['artifact', 'reply'])
def test_edited_record_is_not_the_reviewed_record(edited):
    rows = [dict(row) for row in rec.thread(rec.REV3)]
    rec.comment(rows, edited)['updated_at'] = '2026-12-13T03:00:00Z'
    assert rec.design_state(rec.REV3, rows) is None


def test_comment_reader_uses_artifacts_own_thread(monkeypatch):
    from agent_crew.lineage_human_gate import read_comment_design_records
    rows, calls = rec.thread(rec.REV3), []
    monkeypatch.setattr(chatgpt.GhClient, '_api', lambda *a: rec.api_artifact(rec.REV3))
    monkeypatch.setattr(chatgpt.GhClient, 'comments',
                        lambda self, repo, number: calls.append((repo, number)) or rows)
    context = {'repo': REPO, 'issue': 1081, 'technical_extra_round': {
        'failure_rca': {'design_binding': rec.binding(rows, REV3_ARTIFACT)}}}
    assert read_comment_design_records(context) == rows
    assert calls == [(REPO, 1216)]
