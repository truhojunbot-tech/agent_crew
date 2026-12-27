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
import time
import uuid

import pytest

from agent_crew import chatgpt_review as chatgpt
from agent_crew.lineage_human_gate import (
    REVIEW_REPLY_ACCEPTED_EVENT, _project_rows, _receipt_scope, _review_state, _stored_receipt,
)
from agent_crew.protocol import TaskResult
from tests.unit import issue_1216_records as rec
from tests.unit.test_issue_1081cr_lineage_admission import (
    q, exhausted, denied, extra, finish, refuse, task, REPO,
)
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


def test_d_without_any_admitted_intent_nothing_is_a_root(q):
    """rev3.1 D1-a (c7668082644): no intent on either side -> UNKNOWN_LINEAGE,
    no row admitted. Independence that cannot be compared is unproven."""
    exhausted(q)
    request = task('plain')
    request.context.pop('pr_number')
    denied(q, request, 'UNKNOWN_LINEAGE:work_intent_unresolved')
    denied(q, task('plain', pr_number=2222), 'UNKNOWN_LINEAGE:work_intent_unresolved')


def test_d_one_known_member_does_not_erase_an_unrecorded_one(q):
    """The actual missing-member counterexample of c7668038759: the failed
    lineage has one member whose recorded scope is known and disjoint from the
    candidate's, and one whose scope is not recorded at all. The known key
    must not be unioned over the unknown: the lineage's scope is unknown."""
    q.enqueue(task('root'))
    finish(q, 'root')
    # The review member declared no target at admission (a legacy row on an
    # unknown PR): its receipt anchors only its own id and the commit.
    q.enqueue(task('review', 'review', prev_task_id='root', pr_number=None))
    finish(q, 'review', 'request_changes')
    refuse(q, 'review')
    intent(q, 'original', ['root'])
    intent(q, 'separate', [])
    own = {(REPO, 'src/agent_crew/dispatch.py')}
    assert recorded_scope(q, 'root') and not recorded_scope(q, 'root') & own
    assert recorded_scope(q, 'review') is None
    request = task('independent', external_operation_id='separate',
                   changed_paths=['src/agent_crew/dispatch.py'])
    request.context.pop('pr_number')
    denied(q, request, 'UNKNOWN_LINEAGE:correction_scope_unrecorded')
    assert q.get_work_intent('separate')['task_ids'] == []


def test_d_linked_legacy_chain_still_resolves_without_any_intent(q):
    """D1-b: the positive resolved-chain branch is kept. Stored edges that
    resolve into the failed correction decide, with no intent on either side:
    an extra round on it is admitted, and an unlinked request on its own PR is
    bound to it (refused by the cap), never read as a root."""
    exhausted(q)
    denied(q, task('same-pr'), 'fix_budget_exhausted')
    assert q.enqueue(extra('linked')) == 'linked'
    assert q.get_task('linked').context['prev_task_id'] == 'review'


def test_c_subset_scope_is_the_same_lineage(q):
    """rev3.1 D1: a subset overlaps by definition; only disjoint is distinct."""
    exhausted(q, changed_paths=['src/agent_crew/queue.py', 'src/agent_crew/server.py'])
    intent(q, 'original', ['root'])
    intent(q, 'separate', [])
    request = task('subset', external_operation_id='separate',
                   changed_paths=['src/agent_crew/queue.py'])
    request.context.pop('pr_number')
    denied(q, request, 'UNKNOWN_LINEAGE:independence_unproven')


def test_c_failed_correction_without_an_intent_has_no_distinct_id(q):
    """Distinct scope needs distinct resolved intent ids on both sides."""
    exhausted(q)
    intent(q, 'separate', [])
    request = task('independent', external_operation_id='separate',
                   changed_paths=['src/agent_crew/dispatch.py'])
    request.context.pop('pr_number')
    denied(q, request, 'UNKNOWN_LINEAGE:correction_intent_unresolved')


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
        queue, queue.get_task(name), gh=gh, submit_review_result_fn=submit_into(queue))
    assert outcome.action == 'review_completed', outcome
    return queue.get_task(name).context['chatgpt_reply_comment_id']


def submit_into(queue, before=None):
    """The actual submit path, with the acceptance binder forwarded (D2)."""
    def submit(tid, res, **binding):
        if before is not None:
            before(tid)
        return queue.submit_result(tid, res, **binding)
    return submit


def raw_patch(queue, name, extra):
    """Write around the queue: what no context merge may do after dispatch."""
    with queue._connect() as conn:
        stored = conn.execute('SELECT context FROM tasks WHERE task_id=?', (name,)).fetchone()
        conn.execute('UPDATE tasks SET context=? WHERE task_id=?',
                     (json.dumps({**json.loads(stored['context']), **extra}), name))


def frozen_events(queue, name):
    return [e for e in queue.get_exec_state(name)['events']
            if e['event'] == chatgpt.REVIEW_REQUEST_FROZEN_EVENT]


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


def test_pr_design_review_snapshot_is_frozen_once_dispatched(queue, gh, monkeypatch):
    """rev3.1 D2-b: the dispatched snapshot cannot be merged over, and a copy
    written around the queue no longer matches the accepted record."""
    name = design_review(queue, gh, monkeypatch)
    accept(queue, gh, name)
    snapshot = queue.get_task(name).context['chatgpt_request_artifact']
    changed = {**snapshot, 'scope': {**snapshot['scope'], 'artifact_path': 'docs/design/other.md'}}
    for mutation in (changed, None):
        with pytest.raises(ValueError, match='frozen once dispatched'):
            queue.patch_context(name, {'chatgpt_request_artifact': mutation})
    queue.patch_context(name, {'chatgpt_request_artifact': snapshot, 'note': 'same value merges'})
    assert queue.get_task(name).context['chatgpt_request_artifact'] == snapshot
    assert pr_state(queue, name) == 'approve'
    raw_patch(queue, name, {'chatgpt_request_artifact': changed})
    assert pr_state(queue, name) is None


def test_freeze_review_request_is_write_once(queue):
    """The frozen request is one durable write: a retry whose state write was
    lost confirms it; any other artifact for the row is refused, not written."""
    name = _enqueue(queue)
    artifact = chatgpt._artifact_snapshot(queue.get_task(name), SHA)
    marker = {'chatgpt_request_pending_sha': SHA}
    for _ in range(2):  # the retry confirms, appends nothing
        queue.freeze_review_request(name, event=chatgpt.REVIEW_REQUEST_FROZEN_EVENT, sha=SHA,
                                    artifact=artifact, extra=marker)
    assert len(frozen_events(queue, name)) == 1
    with pytest.raises(ValueError, match='already frozen with another artifact'):
        queue.freeze_review_request(name, event=chatgpt.REVIEW_REQUEST_FROZEN_EVENT, sha=SHA,
                                    artifact={**artifact, 'kind': 'design'}, extra=marker)
    assert len(frozen_events(queue, name)) == 1
    assert queue.get_task(name).context['chatgpt_request_artifact'] == artifact
    # Re-dispatched at another head (#1010): that sha freezes its own record
    # and becomes the row's request; the first sha's record is untouched.
    other = 'b' * 40
    queue.freeze_review_request(name, event=chatgpt.REVIEW_REQUEST_FROZEN_EVENT, sha=other,
                                artifact={**artifact, 'sha': other},
                                extra={'chatgpt_request_pending_sha': other})
    assert len(frozen_events(queue, name)) == 2
    assert queue.get_task(name).context['chatgpt_request_artifact'] == {**artifact, 'sha': other}
    assert queue.frozen_review_request(name, event=chatgpt.REVIEW_REQUEST_FROZEN_EVENT,
                                       sha=SHA) == artifact
    with pytest.raises(ValueError, match='frozen once dispatched'):
        queue.patch_context(name, {'chatgpt_request_artifact': artifact})


def test_pr_request_mutated_after_dispatch_is_never_accepted(queue, gh, monkeypatch):
    """rev3.1 D2-a: actual dispatch, then the row's snapshot AND its kind/scope
    are rewritten consistently with each other, then the reply arrives. The
    frozen record, not the row, is what the reply is accepted against."""
    name = design_review(queue, gh, monkeypatch)
    frozen = frozen_events(queue, name)
    assert len(frozen) == 1 and frozen[0]['artifact']['kind'] == 'design'
    snapshot = queue.get_task(name).context['chatgpt_request_artifact']
    assert snapshot == frozen[0]['artifact']
    forged = {**snapshot, 'kind': 'commit', 'scope': {**snapshot['scope'], 'design_binding': None}}
    with pytest.raises(ValueError, match='frozen once dispatched'):
        queue.patch_context(name, {'chatgpt_request_artifact': forged})
    raw_patch(queue, name, {'chatgpt_request_artifact': forged, 'artifact_kind': 'commit',
                            'design_binding': None})
    gh.reply(REVIEW_REPO, PR, _reply(name, SHA, 'VERDICT: approve', ''))
    outcome = chatgpt.reconcile_chatgpt_review(
        queue, queue.get_task(name), gh=gh,
        submit_review_result_fn=lambda *_, **__: pytest.fail('mutated request accepted'))
    assert outcome.action == 'still_waiting', outcome
    assert 'frozen dispatch snapshot' in outcome.detail
    row = queue.get_task(name)
    assert row.status == 'in_progress' and row.verdict is None
    assert not accepted_events(queue, name)
    assert pr_state(queue, name) == 'pending'


def test_pr_reply_is_bound_inside_the_result_transaction(queue, gh, monkeypatch):
    """The row changes between the reconciler's read and the result write:
    the binder inside ``submit_result`` sees it, the transaction rolls back,
    nothing is completed, no evidence is written, the row keeps waiting."""
    name = design_review(queue, gh, monkeypatch)
    gh.reply(REVIEW_REPO, PR, _reply(name, SHA, 'VERDICT: approve', ''))
    outcome = chatgpt.reconcile_chatgpt_review(
        queue, queue.get_task(name), gh=gh, submit_review_result_fn=submit_into(
            queue, before=lambda tid: raw_patch(queue, tid, {'artifact_kind': 'commit'})))
    assert outcome.action == 'still_waiting', outcome
    assert 'acceptance not bound' in outcome.detail
    assert 'kind/scope changed' in outcome.detail
    row = queue.get_task(name)
    assert row.status == 'in_progress' and row.verdict is None
    assert not accepted_events(queue, name)
    assert 'chatgpt_review_verdict' not in row.context


def test_pr_acceptance_evidence_commits_with_the_verdict_or_not_at_all(queue, gh, monkeypatch):
    """rev3.1 D2-a: an evidence write that fails inside the result transaction
    rolls the verdict back with it; the same reply is then accepted on the
    actual submit path once the write succeeds, with its evidence."""
    name = design_review(queue, gh, monkeypatch)
    gh.reply(REVIEW_REPO, PR, _reply(name, SHA, 'VERDICT: approve', ''))
    real = queue._append_exec_event_on
    broken = {'on': True}

    def append(conn, task_id, event, at, **fields):
        if broken['on'] and event == REVIEW_REPLY_ACCEPTED_EVENT:
            raise RuntimeError('evidence disk full')
        return real(conn, task_id, event, at, **fields)
    monkeypatch.setattr(type(queue), '_append_exec_event_on', staticmethod(append))
    submitted = []
    submit = submit_into(queue, before=lambda tid: submitted.append(tid))
    outcome = chatgpt.reconcile_chatgpt_review(queue, queue.get_task(name), gh=gh,
                                               submit_review_result_fn=submit)
    assert submitted == [name]  # the actual submit path ran and rolled back
    assert outcome.action == 'still_waiting' and 'evidence write failed' in outcome.detail
    row = queue.get_task(name)
    assert row.status == 'in_progress' and row.verdict is None
    assert not accepted_events(queue, name)
    assert 'chatgpt_review_verdict' not in row.context
    broken['on'] = False  # the next poll binds the same reply again
    outcome = chatgpt.reconcile_chatgpt_review(queue, queue.get_task(name), gh=gh,
                                               submit_review_result_fn=submit,
                                               now=time.time() + 600)
    assert outcome.action == 'review_completed', outcome
    row = queue.get_task(name)
    assert row.status == 'completed' and row.verdict == 'approve'
    events = accepted_events(queue, name)
    assert len(events) == 1 and events[0]['artifact'] == frozen_events(queue, name)[0]['artifact']
    assert pr_state(queue, name) == 'approve'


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
        submit_review_result_fn=lambda *_, **__: pytest.fail('changed artifact accepted'))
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
