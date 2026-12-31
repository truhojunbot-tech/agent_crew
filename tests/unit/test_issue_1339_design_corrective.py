"""#1339: one Alfred-authorized correction of a signed design's own review."""
import json
from dataclasses import replace

import pytest

from agent_crew import claude_cloud
from agent_crew.cea.store import consumed_by_execute_start
from agent_crew.lineage_human_gate import (
    LineageHumanGateError,
    _design_producer,
    design_route_binding,
)
from agent_crew.pipeline import _carry_lineage_intent, successor_context
from agent_crew.protocol import TaskResult
from agent_crew.queue import (
    _CEA_SYSTEM_SUCCESSOR_PROVENANCE,
    AdmissionRefused,
    PoolRoute,
    TaskQueue,
)
from tests.unit.test_issue_797_cloud_cap_fallback import _state
from tests.unit.test_issue_1081cr_lineage_admission import (
    denied,
    design,
    extra,
    refuse,
    review,
    signed_queue,
    task,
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
    two_rounds_spent,
)


@pytest.fixture(autouse=True)
def offline_comments(monkeypatch):
    monkeypatch.setattr('agent_crew.github.pr_has_comment_containing', lambda *a, **kw: False)


def dispatch_design(q, agent):
    assert q.dequeue(agent=agent, role='implementer').task_id == 'third'
    return q.record_dispatch('third', agent=agent, channel='api', raise_on_error=True)


def complete_design(q, nonce, pr=OLD_PR):
    if nonce:
        assert q.start_execution('third', nonce)['nonce_spent']
    q.submit_result('third', TaskResult(task_id='third', status='completed', summary='result',
                                       pr_number=pr), nonce=nonce)
    q.enqueue(task('review4', 'review', prev_task_id='third', pr_number=pr))
    q.submit_result('review4', TaskResult(task_id='review4', status='completed', summary='result',
                                         pr_number=pr, verdict='request_changes',
                                         findings=['HIGH queue.py:1 - finding']))
    refuse(q, 'review4')


@pytest.fixture
def design_queue(q, tmp_path, request):
    two_plain(q)
    signed_queue(q, tmp_path).enqueue(design('third', 'review3'))
    nonce = None
    for prior in getattr(request, 'param', ('claude',)):
        if q.get_task('third').status == 'in_progress':
            q.requeue('third')
        nonce = dispatch_design(q, prior)
    complete_design(q, nonce)
    return q


def correction(name='corr', parent='review4', finding='c444', pr=OLD_PR):
    request = corrective(name, parent, finding, pr_number=pr,
                         rca={'evidence_ref': parent, 'triager_family': 'codex'},
                         model_escalation={'claude': 'claude-fable-5-1'})
    request.context['technical_extra_round'].update(authorizer='agent_crew', task_id=name)
    return request


def test_one_corrective_per_root_preserves_design_history(design_queue):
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
    assert q.enqueue(correction('again', 'review-super', 'c555', NEW_PR)) == 'again'


def remove_admission(q, task_id):
    with q._connect() as conn:
        event = conn.execute(
            "SELECT event_id, task_id, event, at, fields FROM task_exec_events "
            "WHERE event='lineage_extra_round_admitted' "
            "AND json_extract(fields,'$.admitted_task_id')=?", (task_id,)).fetchone()
        conn.execute("DELETE FROM task_exec_events WHERE event_id=?", (event['event_id'],))
        return tuple(event)


def restore_admission(q, event):
    with q._connect() as conn:
        conn.execute("INSERT INTO task_exec_events (event_id,task_id,event,at,fields) "
                     "VALUES (?,?,?,?,?)", event)


def assert_no_admission(q, task_id):
    assert q.get_task(task_id) is None
    with q._connect() as conn:
        assert not conn.execute(
            "SELECT 1 FROM task_exec_events WHERE event='lineage_extra_round_admitted' "
            "AND json_extract(fields,'$.admitted_task_id')=?", (task_id,)).fetchone()
        assert not conn.execute("SELECT 1 FROM design_corrective_admissions WHERE task_id=?",
                                (task_id,)).fetchone()
        assert not conn.execute(
            "SELECT 1 FROM authorization_receipts r LEFT JOIN dispatch_nonces n USING(receipt_id) "
            "WHERE r.task_id=? AND (r.state='QUEUED' OR n.nonce IS NOT NULL)", (task_id,)).fetchone()


@pytest.mark.parametrize('authorizer,reason', [
    ('agent_crew', 'UNKNOWN_LINEAGE:cap_history'),
    ('alfred', 'invalid_technical_extra_round:authorizer'),
    ('coordinator', 'invalid_technical_extra_round:authorizer'),
])
def test_missing_design_event_cannot_downgrade_to_legacy(design_queue, authorizer, reason):
    q = design_queue
    event = remove_admission(q, 'third')
    request = correction()
    request.context['technical_extra_round']['authorizer'] = authorizer
    denied(q, request, reason)
    assert_no_admission(q, 'corr')
    restore_admission(q, event)
    assert q.enqueue(correction('restored')) == 'restored'
    with q._connect() as conn:
        assert design_route_binding(conn, 'restored')['design_task_id'] == 'third'


@pytest.mark.parametrize('design_queue', [('codex',)], indirect=True)
def test_design_receipt_survives_missing_event_and_context(design_queue):
    q = design_queue
    event = remove_admission(q, 'third')
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET context=json_remove(context,'$.capability_id',"
                     "'$.technical_extra_round') WHERE task_id='third'")
    denied(q, correction(), 'UNKNOWN_LINEAGE:cap_history')
    assert_no_admission(q, 'corr')
    restore_admission(q, event)
    denied(q, correction(), 'corrective_round:triager_not_independent')


def test_contradictory_design_event_holds_before_enqueue(design_queue):
    q = design_queue
    with q._connect() as conn:
        conn.execute("UPDATE task_exec_events SET fields=json_remove(fields,'$.design_reconciliation') "
                     "WHERE event='lineage_extra_round_admitted' "
                     "AND json_extract(fields,'$.admitted_task_id')='third'")
    denied(q, correction(), 'UNKNOWN_LINEAGE:cap_history')
    assert_no_admission(q, 'corr')


def test_spent_receipt_still_names_design_after_child_link_loss(design_queue):
    q = design_queue
    q.enqueue(correction())
    review(q, 'corr', 'review5')
    remove_admission(q, 'corr')
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET context=json_remove(context,'$.prev_task_id',"
                     "'$.lineage_root_task_id','$.technical_extra_round') WHERE task_id='corr'")
    denied(q, correction('again', finding='c555'), 'UNKNOWN_LINEAGE:cap_history')
    assert_no_admission(q, 'again')


def test_lost_spent_corrective_event_holds_local_and_inherited_budget(design_queue):
    q = design_queue
    q.enqueue(correction())
    review(q, 'corr', 'review5')
    refuse(q, 'review5')
    event = remove_admission(q, 'corr')
    denied(q, correction('again', 'review5', 'c555'), 'UNKNOWN_LINEAGE:cap_history')
    assert_no_admission(q, 'again')
    supersede = root('super', SUPERSEDING, fix_round_grant=0,
                     failure_rca={**ROOT_RCA, 'evidence_ref': 'review5'})
    denied(q, supersede, 'UNKNOWN_LINEAGE:cap_history')
    assert_no_admission(q, 'super')
    restore_admission(q, event)
    denied(q, correction('again', 'review5', 'c555'), 'corrective_rounds_exhausted')
    assert q.enqueue(supersede) == 'super'
    assert q.get_task('super').context['cap_inherited_from']['corrective_rounds'] == 1


def test_admission_receipt_carries_independent_grant(design_queue):
    q = design_queue
    request = correction()
    q.enqueue(request)
    with q._connect() as conn:
        binding = design_route_binding(conn, 'corr')
        assert binding == {
            'grant_kind': 'corrective_round', 'grant_task_id': 'corr', 'finding': '444',
            'failure_rca': request.context['technical_extra_round']['failure_rca'],
            'design_task_id': 'third', 'design_producer_family': 'claude',
            'triager_family': 'codex', 'requested_implementer': 'claude',
        }
        assert not conn.execute(
            "SELECT 1 FROM task_exec_events WHERE event='design_corrective_binding'").fetchone()


def test_cancel_before_dispatch_restores_corrective(design_queue):
    q = design_queue
    q.enqueue(correction())
    assert q.cancel_with_binding('corr')[0]
    assert q.enqueue(correction('replacement')) == 'replacement'


def assert_route_held(q, agent, reason):
    before = q.get_task('corr').context
    with pytest.raises(LineageHumanGateError, match=reason):
        q.patch_context('corr', {'agent_override': agent, 'implementer_agent': agent})
    assert q.get_task('corr').context == before
    # A refused patch leaves the original override in place at claim and dispatch.
    if reason == 'corrective_round:triager_not_independent':
        reason = 'corrective_round:implementer_binding'
    with q._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        claimed, gate = q.claim_through_gate(conn, 'corr', agent=agent, role='implementer')
        assert not claimed and gate.reason == reason
    with pytest.raises(AdmissionRefused, match=reason):
        q.record_dispatch('corr', channel='api', agent=agent)
    with q._connect() as conn:
        row = conn.execute("SELECT status, claimed_at, dispatch_attempt, receipt_id "
                           "FROM tasks WHERE task_id='corr'").fetchone()
        assert tuple(row[:3]) == ('pending', None, None)
        assert not conn.execute("SELECT 1 FROM dispatch_nonces WHERE receipt_id=?", (row[3],)).fetchone()


@pytest.mark.parametrize('loss', ['reopen', 'link', 'marker'])
def test_recorder_loss_keeps_receipt_authoritative(design_queue, loss):
    q = design_queue
    q.enqueue(correction())
    with q._connect() as conn:
        if loss == 'link':
            conn.execute("DELETE FROM task_exec_events WHERE event='design_corrective_binding' "
                         "OR (event='lineage_extra_round_admitted' AND "
                         "json_extract(fields,'$.admitted_task_id')='corr')")
        else:
            conn.execute("DROP TABLE task_exec_events")
        if loss == 'marker':
            conn.execute("UPDATE tasks SET context=json_remove(context,'$.technical_extra_round') "
                         "WHERE task_id='corr'")
        assert _design_producer(conn, 'third', consumed_by_execute_start) == 'claude'
    if loss == 'reopen':
        q = TaskQueue(q.db_path)
    assert_route_held(q, 'codex', 'corrective_round:triager_not_independent')
    assert q.dequeue(agent='claude', role='implementer').task_id == 'corr'


@pytest.mark.parametrize('loss', ['missing', 'empty', 'ambiguous'])
def test_corrective_receipt_outage_and_restoration(design_queue, loss):
    q = design_queue
    q.enqueue(correction())
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET context=json_remove(context,'$.technical_extra_round') "
                     "WHERE task_id='corr'")
        conn.execute("ALTER TABLE authorization_receipts RENAME TO saved_receipts")
        if loss != 'missing':
            conn.execute("CREATE TABLE authorization_receipts AS SELECT * FROM saved_receipts WHERE 0")
        if loss == 'ambiguous':
            for _ in range(2):
                conn.execute("INSERT INTO authorization_receipts SELECT * FROM saved_receipts")
    assert_route_held(q, 'claude', 'corrective_round:binding_missing')
    assert_route_held(q, 'codex', 'corrective_round:binding_missing')
    assert q.reroute_stale_provider_bindings('claude', ()) == []
    assert q.get_task('corr').context['agent_override'] == 'claude'
    ctx = successor_context(q.get_task('corr').context)
    ctx.update(retry_of='corr', prev_task_id='corr', original_task_id='corr')
    with pytest.raises(LineageHumanGateError, match='corrective_round:binding_missing'):
        q.enqueue(task('retry-corr-a1', **ctx), ingress='retry.failed_task',
                  _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
    assert q.get_task('retry-corr-a1') is None
    assert q.dequeue(agent='claude', role='implementer') is None
    with q._connect() as conn:
        conn.execute("DROP TABLE IF EXISTS authorization_receipts")
        conn.execute("ALTER TABLE saved_receipts RENAME TO authorization_receipts")
    assert_route_held(q, 'codex', 'corrective_round:triager_not_independent')
    assert q.dequeue(agent='claude', role='implementer').task_id == 'corr'
    assert q.record_dispatch('corr', channel='api', agent='claude')


def test_receipt_table_recreated_empty_keeps_corrective_hold(design_queue):
    q = design_queue
    q.enqueue(correction())
    with q._connect() as conn:
        conn.execute("DROP TABLE authorization_receipts")
    q = TaskQueue(q.db_path)
    assert_route_held(q, 'claude', 'corrective_round:binding_missing')


def test_pre_v1_1216_correction_has_no_design_receipt(q):
    two_rounds_spent(q)
    q.enqueue(corrective(model_escalation={'claude': 'claude-fable-5-1'}))
    with q._connect() as conn:
        # Simulate a database from before the v1 design admission index.
        conn.execute("DROP TABLE design_corrective_admissions")
    q = TaskQueue(q.db_path)
    with q._connect() as conn:
        conn.execute("DROP TABLE authorization_receipts")
        assert design_route_binding(conn, 'corr') is None
    assert q.dequeue(agent='claude', role='implementer').task_id == 'corr'


def test_receipt_write_failure_rolls_back_task_and_grant(design_queue):
    q = design_queue
    with q._connect() as conn:
        conn.execute("""CREATE TRIGGER refuse_binding BEFORE INSERT ON authorization_receipts
                        WHEN NEW.task_id='corr' AND NEW.state='QUEUED'
                        BEGIN SELECT RAISE(ABORT, 'receipt unavailable'); END""")
    with pytest.raises(LineageHumanGateError, match='corrective_round:binding_missing'):
        q.enqueue(correction())
    assert q.get_task('corr') is None
    with q._connect() as conn:
        assert design_route_binding(conn, 'corr') is None
        conn.execute('DROP TRIGGER refuse_binding')
    assert q.enqueue(correction('replacement')) == 'replacement'


def test_missing_history_allows_unmarked_claim(q):
    q.enqueue(task('ordinary'))
    with q._connect() as conn:
        conn.execute("DROP TABLE task_exec_events")
    assert q.dequeue(agent='codex', role='implementer').task_id == 'ordinary'


@pytest.mark.parametrize('field,value,reason', [
    ('authorizer', 'coordinator', 'invalid_technical_extra_round:authorizer'),
    ('task_id', None, 'invalid_technical_extra_round:task_id'),
    ('task_id', 'other', 'invalid_technical_extra_round:task_id'),
    ('failure_rca', None, 'missing_failure_rca'),
])
def test_named_coordinator_grant_required(design_queue, field, value, reason):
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
    complete_design(q, dispatch_design(q, 'claude'), NEW_PR)
    denied(q, correction(pr=OLD_PR), 'conflicting_lineage_pr')
    assert q.enqueue(correction(pr=NEW_PR)) == 'corr'


def test_other_grant_kinds_stay_exhausted(design_queue):
    for request in (extra('plain', 'review4', 'c444'),
                    design('another', 'review4', comment=7671297930, finding='c444')):
        request.context['technical_extra_round'].update(authorizer='agent_crew', task_id=request.task_id)
        denied(design_queue, request, 'extra_rounds_exhausted')


@pytest.mark.parametrize('design_queue', [('codex',)], indirect=True)
def test_producer_cannot_triage_even_with_different_corrective_implementer(design_queue):
    request = correction()
    request.context['technical_extra_round']['failure_rca']['triager_family'] = 'codex_exec'
    denied(design_queue, request, 'corrective_round:triager_not_independent')


@pytest.mark.parametrize('design_queue', [(), ('codex', 'claude')], indirect=True)
def test_missing_or_ambiguous_design_producer(design_queue):
    denied(design_queue, correction(), 'corrective_round:design_producer_unknown')


def test_conflicting_dispatch_snapshot(design_queue):
    with design_queue._connect() as conn:
        conn.execute("UPDATE tasks SET dispatch_agent='gemini' WHERE task_id='third'")
    denied(design_queue, correction(), 'corrective_round:design_producer_unknown')


@pytest.mark.parametrize('override,implementer', [(None, 'claude'), ('claude', 'codex')])
def test_binding_required(design_queue, override, implementer):
    request = correction()
    request.context['implementer_agent'] = implementer
    if override is None:
        del request.context['agent_override']
    denied(design_queue, request, 'corrective_round:implementer_binding')


def test_stale_binding_cannot_enable_default_pickup(design_queue):
    q = design_queue
    q.enqueue(correction())
    assert q.reroute_stale_provider_bindings('claude', ()) == []
    assert q.dequeue(agent='codex', role='implementer') is None
    assert q.dequeue(agent='claude', role='implementer').task_id == 'corr'


def test_cloud_cap_cannot_route_to_triager(design_queue, tmp_path, monkeypatch):
    q = design_queue
    request = correction()
    request.context.update(agent_override='claude_cloud', implementer_agent='claude_cloud')
    q.enqueue(request)
    monkeypatch.setattr('agent_crew.server.coordinator_notice_once', lambda *a, **kw: None)
    claude_cloud._route_capped_implement(q, state_path=_state(tmp_path), metric='daily',
                                         count=1, limit=1, role_to_agent={'implementer': 'claude_cloud'})
    task = q.get_task('corr')
    assert task.status == 'pending'
    assert task.context['agent_override'] == 'claude_cloud'
    assert task.context['cloud_cap_no_local_notified']


@pytest.mark.parametrize('target', ['codex', 'gemini', 'unknown'])
def test_pool_cannot_switch_to_triager_or_unpinned_family(design_queue, target):
    q = design_queue
    q.enqueue(correction())
    q.pool_route = lambda *_: PoolRoute(target, 'chatgpt', {})
    assert q.park_pool_hold('corr', reason='test')
    assert q.get_task('corr').status == 'waiting_pool'
    assert q.get_task('corr').context['agent_override'] == 'claude'


def test_final_claim_uses_stored_grant_even_if_context_changes(design_queue):
    q = design_queue
    q.enqueue(correction())
    # Simulate a stale writer changing both the routing and the mutable RCA.
    ctx = q.get_task('corr').context
    ctx.update(agent_override='codex', implementer_agent='codex', model_escalation={'codex': 'gpt-5'})
    ctx['technical_extra_round']['failure_rca'].update(triager_family='gemini',
                                                      corrective_strategy='Use gpt-5')
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET context=? WHERE task_id='corr'", (json.dumps(ctx),))
    assert q.dequeue(agent='codex', role='implementer') is None
    assert q.get_task('corr').status == 'pending'


def test_dispatch_must_still_match_binding(design_queue):
    q = design_queue
    q.enqueue(correction())
    assert q.dequeue(agent='claude', role='implementer').task_id == 'corr'
    with pytest.raises(AdmissionRefused):
        q.record_dispatch('corr', channel='api', agent='codex')
    assert q.get_dispatch_attempt('corr') == (None, '')
    assert q.record_dispatch('corr', channel='api', agent='claude')


def test_reassigned_producer_bound_by_spent_result_nonce(q, tmp_path):
    two_plain(q)
    signed = signed_queue(q, tmp_path)
    retryable = TaskQueue(q.db_path, cea_config=replace(signed.cea_config(), default_max_attempts=2),
                          cea_providers=signed._cea_providers)
    retryable.enqueue(design('third', 'review3'))
    dispatch_design(q, 'codex')
    retryable.requeue('third')
    nonce = dispatch_design(retryable, 'claude')
    assert nonce
    complete_design(q, nonce)
    assert q.enqueue(correction()) == 'corr'


def test_pool_can_move_to_independent_pinned_family(design_queue):
    q = design_queue
    request = correction()
    request.context['model_escalation']['gemini'] = 'gemini-3-pro'
    request.context['technical_extra_round']['failure_rca']['corrective_strategy'] += (
        ' Use gemini-3-pro if Claude is unavailable.')
    q.enqueue(request)
    q.pool_route = lambda *_: PoolRoute('gemini', 'chatgpt', {})
    assert q.park_pool_hold('corr', reason='test')
    assert q.get_task('corr').status == 'pending'
    assert q.dequeue(agent='gemini', role='implementer').task_id == 'corr'
    assert q.record_dispatch('corr', channel='api', agent='gemini')


def test_retry_cannot_rederive_triager_from_changed_parent(design_queue):
    q = design_queue
    q.enqueue(correction())
    parent = q.get_task('corr')
    parent.context['implementer_agent'] = 'codex'
    ctx = successor_context(parent.context)
    ctx.update(retry_of='corr', prev_task_id='corr', original_task_id='corr')
    _carry_lineage_intent(ctx, parent, 'implementer')
    assert ctx['agent_override'] == 'codex'
    with pytest.raises(LineageHumanGateError, match='triager_not_independent'):
        q.enqueue(task('retry-corr-a1', **ctx), ingress='retry.failed_task',
                  _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
    assert q.get_task('retry-corr-a1') is None


def test_single_legacy_dispatch_requires_matching_completed_result(design_queue):
    q = design_queue
    with q._connect() as conn:
        # Simulate pre-v1 lifecycle rows with no producer annotations.
        conn.execute("ALTER TABLE authorization_receipts RENAME TO saved_receipts")
        conn.execute("CREATE TABLE authorization_receipts AS SELECT * FROM saved_receipts")
        conn.execute("UPDATE authorization_receipts SET receipt_json=json_remove(receipt_json, "
                     "'$.provenance.design_dispatch','$.provenance.design_result') WHERE task_id='third'")
        conn.execute("UPDATE tasks SET result_posted_at=result_posted_at+1 WHERE task_id='third'")
    denied(q, correction(), 'corrective_round:design_producer_unknown')
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET result_posted_at=(SELECT created_at FROM cascade_outbox "
                     "WHERE parent_task_id='third') WHERE task_id='third'")
        assert _design_producer(conn, 'third', consumed_by_execute_start) == 'claude'
        conn.execute("DROP TABLE authorization_receipts")
        conn.execute("ALTER TABLE saved_receipts RENAME TO authorization_receipts")
    assert q.enqueue(correction()) == 'corr'


def test_no_default_role_pickup_after_binding_loss(design_queue):
    q = design_queue
    q.enqueue(correction())
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET context=json_remove(context,'$.agent_override') "
                     "WHERE task_id='corr'")
    assert q.dequeue(agent='codex', role='implementer') is None
    assert q.dequeue(role='implementer') is None
    assert q.get_task('corr').status == 'pending'


def test_route_patch_and_dispatch_recheck_reviewer_and_model(design_queue):
    q = design_queue
    q.enqueue(correction())
    assert q.dequeue(agent='claude', role='implementer').task_id == 'corr'
    for patch in ({'reviewer_agent': 'claude_cloud'}, {'model_escalation': {}},
                  {'model_escalation': {'claude': 'unapproved'}}):
        with pytest.raises(LineageHumanGateError):
            q.patch_context('corr', patch)
        with pytest.raises(AdmissionRefused):
            q.record_dispatch('corr', channel='api', agent='claude', context_patch=patch)
    assert q.get_dispatch_attempt('corr') == (None, '')
    assert q.record_dispatch('corr', channel='api', agent='claude')
