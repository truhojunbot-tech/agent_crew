"""A lost refusal must be decided again before it can authorize a grant."""
import json
import sqlite3
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from agent_crew import pipeline
from agent_crew.lineage_human_gate import LineageHumanGateError, durable_cap_refusal
from agent_crew.protocol import TaskResult
from agent_crew.server import create_app
from tests.unit.test_issue_1081cr_lineage_admission import (
    denied,
    design,
    extra,
    review,
    signed_queue,
    task,
)
from tests.unit.test_issue_1081cr_lineage_admission import (
    q as q,  # noqa: PLC0414 - pytest fixture
)
from tests.unit.test_issue_1095_cascade_gate_refusal import cascade, exhausted


@pytest.fixture
def client(q, monkeypatch):
    monkeypatch.setenv('AGENT_CREW_DISPATCHER', '0')
    monkeypatch.setattr('agent_crew.github.pr_state', lambda *a, **kw: 'open')
    monkeypatch.delenv('AGENT_CREW_MEMORY_BACKEND', raising=False)
    app = create_app(str(q.db_path), project='agent_crew', identity_required=True,
                     watchdog_disabled=True, anomaly_disabled=True,
                     coordinator_notify_fn=lambda _: True)
    with TestClient(app, headers={'X-Agent-Crew-Project': 'agent_crew'}) as http:
        yield http


def post(client, name='review2'):
    response = client.post(f'/lineages/{name}/rerecord-refusal')
    assert response.status_code == 200, response.text
    return response.json()['recorded']


def refusals(q, name):
    return [e['terminal_reason'] for e in q.get_exec_state(name)['events']
            if e['event'] == 'successor_refused']


def lose_refusal(q, monkeypatch, name):
    write = Mock(side_effect=sqlite3.OperationalError('database is locked'))
    with monkeypatch.context() as patch:
        patch.setattr(q, 'record_successor_refusal', write)
        assert cascade(q, name, []) is None
    assert write.call_count == 3
    assert not refusals(q, name)
    assert q.get_task(name).context['cascade_outcome'] == (
        'cascade_enqueue_failed:refusal:OperationalError')


@pytest.mark.parametrize('legacy', [False, True])
def test_recheck_after_lock_exhaustion_unlocks_real_grant(q, client, monkeypatch, legacy):
    exhausted(q)
    q.enqueue(extra('extra1', fix_round_grant=1))
    review(q, 'extra1', 'review2', fix_round_grant=1)
    lose_refusal(q, monkeypatch, 'review2')
    if legacy:  # The live #1328 row predates refusal_reason.
        with q._connect() as conn:
            conn.execute("UPDATE tasks SET error_info=json_remove(error_info, '$.refusal_reason', '$.refusal_transition') "
                         "WHERE task_id='review2'")
    else:
        assert q.get_result('review2').error_info['refusal_reason'] == 'fix_budget_exhausted'
    grant = extra('extra2', 'review2', 'c222', fix_round_grant=1)
    denied(q, grant, 'durable_refusal_required')
    assert post(client)
    assert not post(client)
    terminal = 'successor_refused: fix_budget_exhausted'
    assert q.get_task('review2').context['lineage_terminal_reason'] == terminal
    assert refusals(q, 'review2') == [terminal]
    assert not q.has_successor('review2')
    assert q.enqueue(grant) == 'extra2'


@pytest.mark.parametrize('successor', [False, True])
def test_recheck_does_not_continue_or_overwrite_lineage(q, client, monkeypatch, successor):
    q.enqueue(task('root', fix_round_grant=2))
    review(q, 'root', fix_round=1, fix_round_grant=2)
    lose_refusal(q, monkeypatch, 'review')
    if successor:
        q.enqueue(task('other', prev_task_id='review'))
    else:
        monkeypatch.setenv('AGENT_CREW_REVIEW_FIX_MAX_ROUNDS', '2')
    before = q.get_task('review').context
    assert not post(client, 'review')
    assert q.get_task('review').context == before
    assert not refusals(q, 'review')
    assert q.has_successor('review') is successor


def test_failed_test_rechecks_grant_cap(q, client, monkeypatch):
    q.enqueue(task('root'))
    review(q, 'root', verdict='approve')
    q.enqueue(task('test', 'test', prev_task_id='review'))
    q.submit_result('test', TaskResult(task_id='test', status='failed', summary='failed',
                    pr_number=1090, findings=['assertion failed'], error_info={'kind': 'test_failure'}))
    lose_refusal(q, monkeypatch, 'test')
    assert post(client, 'test')
    assert refusals(q, 'test') == ['successor_refused: fix_grant_exhausted']


def test_non_lock_failure_stays_typed_and_is_not_retried(q, monkeypatch):
    q.enqueue(task('root'))
    review(q, 'root')
    write = Mock(side_effect=RuntimeError('broken'))
    monkeypatch.setattr(q, 'record_successor_refusal', write)
    assert cascade(q, 'review', []) is None
    assert write.call_count == 1
    assert q.get_result('review').error_info['refusal_reason'] == 'fix_grant_exhausted'
    assert q.get_task('review').context['cascade_outcome'] == 'cascade_enqueue_failed:refusal:RuntimeError'
    assert not refusals(q, 'review')


def test_design_after_two_spent_rounds(q, client, monkeypatch, tmp_path):
    exhausted(q)
    q.enqueue(extra('extra1', fix_round_grant=1))
    review(q, 'extra1', 'review2', fix_round_grant=1)
    assert cascade(q, 'review2', []) is None
    q.enqueue(extra('extra2', 'review2', 'c222', fix_round_grant=1))
    review(q, 'extra2', 'review3', fix_round_grant=1)
    lose_refusal(q, monkeypatch, 'review3')

    authority = signed_queue(q, tmp_path)
    request = design('third', 'review3')
    request.context['idempotency_key'] = 'design-1363'  # Reuse the signed receipt on retry.
    with pytest.raises(LineageHumanGateError, match='durable_refusal_required'):
        authority.enqueue(request, ingress='http.tasks')
    assert post(client, 'review3')
    assert refusals(q, 'review3') == ['successor_refused: fix_budget_exhausted']
    assert authority.enqueue(request, ingress='http.tasks') == 'third'


def test_successor_wins_during_recheck(q, client, monkeypatch):
    q.enqueue(task('root'))
    review(q, 'root')
    lose_refusal(q, monkeypatch, 'review')
    check = pipeline.recheck_successor_refusal

    def race(*args, **kwargs):
        reason = check(*args, **kwargs)
        assert reason == 'fix_grant_exhausted'
        q.enqueue(task('other', prev_task_id='review'))
        return reason

    monkeypatch.setattr(pipeline, 'recheck_successor_refusal', race)
    assert not post(client, 'review')
    assert q.has_successor('review')
    assert not refusals(q, 'review')
    assert 'lineage_terminal_reason' not in q.get_task('review').context


def test_short_lock_does_not_need_recovery(q, client, monkeypatch):
    q.enqueue(task('root'))
    review(q, 'root')
    write = q.record_successor_refusal
    attempts = []

    def transient(*args):
        attempts.append(args)
        if len(attempts) < 3:
            raise sqlite3.OperationalError('database is locked')
        return write(*args)

    monkeypatch.setattr(q, 'record_successor_refusal', transient)
    assert cascade(q, 'review', []) is None
    assert len(attempts) == 3
    assert not post(client, 'review')
    assert refusals(q, 'review') == ['successor_refused: fix_grant_exhausted']
    assert not q.get_result('review').error_info


def test_unrelated_failure_cannot_be_used_as_proof(q, client):
    q.enqueue(task('root'))
    review(q, 'root')
    pipeline.record_cascade_enqueue_failure(q, 'review', 'fix', RuntimeError(), lambda _: True)
    assert not post(client, 'review')
    assert not refusals(q, 'review')
    assert client.post('/lineages/review/rerecord-refusal',
                       headers={'X-Agent-Crew-Project': 'other'}).status_code == 409
    assert client.post('/lineages/unknown/rerecord-refusal').status_code == 404


def test_current_reason_wins_over_old_annotation(q, client, monkeypatch):
    q.enqueue(task('root', fix_round_grant=2))
    review(q, 'root', fix_round=1, fix_round_grant=2)
    lose_refusal(q, monkeypatch, 'review')
    assert q.get_result('review').error_info['refusal_reason'] == 'fix_rounds_exhausted'
    q.merge_task_context('review', {'fix_round_grant': 1})
    assert post(client, 'review')
    assert refusals(q, 'review') == ['successor_refused: fix_grant_exhausted']


@pytest.mark.parametrize('stop', ['default_branch', 'pr_merged', 'pr_unknown', 'stale_finding',
                                  'canary_pending_reresolve', 'findings_only', 'integration_wait_expired'])
def test_recheck_respects_guards_before_budget(q, client, monkeypatch, stop):
    q.enqueue(task('root', fix_round_grant=2))
    review(q, 'root', fix_round_grant=2, fix_round=1,
           findings_only=stop == 'findings_only', auto_batch_abandoned=stop == 'integration_wait_expired')
    lose_refusal(q, monkeypatch, 'review')
    if stop == 'default_branch':
        q.merge_task_context('review', {'duplicate_review_lineage_from': 'redirect', 'cascade_branch': 'main'})
    elif stop.startswith('pr_'):
        monkeypatch.setattr('agent_crew.github.pr_state', lambda *a, **kw: stop[3:])
    elif stop == 'stale_finding':
        q.merge_task_context('review', {'reviewed_sha': 'a' * 40})
        monkeypatch.setattr('agent_crew.github.pr_head_sha', lambda *a, **kw: 'b' * 40)
    elif stop == 'canary_pending_reresolve':
        q.record_tokenomics_canary_receipt('root', decision_source='baseline', recommendation={},
            applied=False, reason='switch_on:pending_reresolve', counterfactual=json.dumps({
                'review_task_id': 'review', 'switch_on': True, 'pending_reresolve': True}))
    assert post(client, 'review')
    with q._connect() as conn:
        assert not durable_cap_refusal(conn, 'review')
    assert refusals(q, 'review') == ['successor_refused: ' + stop]


def test_passed_test_never_becomes_fix_proof(q, client):
    q.enqueue(task('root'))
    review(q, 'root', verdict='approve')
    q.enqueue(task('test', 'test', prev_task_id='review'))
    q.submit_result('test', TaskResult(task_id='test', status='completed', summary='passed'))
    pipeline.record_cascade_enqueue_failure(q, 'test', 'refusal', RuntimeError(), lambda _: True,
                                             refusal_reason='fix_grant_exhausted')
    assert not post(client, 'test')
    assert not refusals(q, 'test')


def test_approved_review_rechecks_tier3_test_hold(q, client, monkeypatch):
    q.enqueue(task('root'))
    review(q, 'root', verdict='approve')
    q.merge_task_context('review', {'cea_cascade': {'enforced': True, 'tier': 3, 'human_gate_required': True}})
    with monkeypatch.context() as patch:
        patch.setattr(q, 'record_successor_refusal', Mock(side_effect=sqlite3.OperationalError('database is locked')))
        pipeline.auto_enqueue_test(q, 'review', coordinator_notify_fn=lambda _: True)
    assert q.get_result('review').error_info['refusal_reason'] == 'HUMAN_GATE:tier3'
    assert post(client, 'review')
    assert refusals(q, 'review') == ['successor_refused: HUMAN_GATE:tier3']
    assert not q.has_successor('review')


def test_real_lock_across_both_writes(q, client, monkeypatch):
    q.enqueue(task('root', fix_round_grant=2))
    review(q, 'root', fix_round_grant=2, fix_round=1)
    connect = q._connect
    writer = connect()
    writer.execute('PRAGMA journal_mode=WAL')
    def short_timeout():
        conn = connect()
        conn.execute('PRAGMA busy_timeout=1')
        return conn

    original = q.record_successor_refusal

    def contend(*args, **kwargs):
        if not writer.in_transaction:
            writer.execute('BEGIN IMMEDIATE')
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(q, '_connect', short_timeout)
        patch.setattr(q, 'record_successor_refusal', Mock(side_effect=contend))
        patch.setattr(q, 'annotate_error_info', Mock(wraps=q.annotate_error_info))
        try:
            cascade(q, 'review', [])
            assert q.record_successor_refusal.call_count == q.annotate_error_info.call_count == 3
        finally:
            writer.close()
    assert q.outbox_get('review')['state'] == 'checking_fix'
    assert not q.get_result('review').error_info
    assert not q.get_task('review').context.get('cascade_outcome')
    assert not refusals(q, 'review')
    assert post(client, 'review')
    assert not post(client, 'review')
    assert refusals(q, 'review') == ['successor_refused: fix_rounds_exhausted']
    assert not q.has_successor('review')


def test_unmarked_result_and_conflicting_transition_cannot_be_repaired(q, client, monkeypatch):
    q.enqueue(task('root'))
    review(q, 'root')
    assert not post(client, 'review')
    lose_refusal(q, monkeypatch, 'review')
    q.annotate_error_info('review', {'refusal_transition': 'test'})
    assert not post(client, 'review')
    assert not refusals(q, 'review')


def test_effective_canary_cap_is_a_hold_without_cap_proof(q, client, monkeypatch):
    q.enqueue(task('root', fix_round_grant=2))
    review(q, 'root', fix_round=1, fix_round_grant=2)
    lose_refusal(q, monkeypatch, 'review')
    monkeypatch.setenv('AGENT_CREW_REVIEW_FIX_MAX_ROUNDS', '2')
    monkeypatch.setattr(pipeline._tokenomics_canary, 'rounds_cap_enabled', lambda: True)
    monkeypatch.setattr(pipeline, '_round_cap_pinned', lambda *a: True)
    monkeypatch.setattr(pipeline, '_canary_round_cap', lambda *a: (1, {}, 'cap_not_reached'))
    assert post(client, 'review')
    assert refusals(q, 'review') == ['successor_refused: owner_gate:canary_HELD']
    with q._connect() as conn:
        assert not durable_cap_refusal(conn, 'review')


def test_served_lock_before_refusal_uses_committed_outbox(q, client, monkeypatch):
    from agent_crew.queue import TaskQueue
    from tests.dispatch_provenance import record_dispatch_provenance

    q.enqueue(task('review', 'review', fix_round=1, fix_round_grant=2, pr_number=None))
    q.dequeue(role='reviewer')
    record_dispatch_provenance(q, 'review')
    writer = q._connect()
    writer.execute('PRAGMA journal_mode=WAL')
    connect = TaskQueue._connect
    record = pipeline._record_successor_refused
    seen = []

    def short_timeout(queue):
        conn = connect(queue)
        conn.execute('PRAGMA busy_timeout=1')
        return conn

    def contend(queue, name, *args, **kwargs):
        writer.execute('BEGIN IMMEDIATE')
        try:
            seen.append(queue.outbox_get(name)['state'])
            return record(queue, name, *args, **kwargs)
        finally:
            writer.rollback()

    try:
        with monkeypatch.context() as patch:
            patch.setattr(TaskQueue, '_connect', short_timeout)
            patch.setattr(pipeline, '_record_successor_refused', contend)
            response = client.post('/tasks/review/result', json={
                'task_id': 'review', 'status': 'completed', 'verdict': 'request_changes',
                'summary': 'A fix is needed to prevent a duplicate successor.',
                'findings': ['HIGH src/agent_crew/queue.py:1 - Fix the duplicate successor.']})
    finally:
        writer.close()
    assert response.status_code == 200, response.text
    assert seen == ['checking_fix']
    assert not q.get_result('review').error_info
    assert q.outbox_get('review')['state'] == 'checking_fix'
    assert not q.outbox_pending()
    assert post(client, 'review')
    assert q.outbox_get('review')['state'] == 'applied'
    assert not post(client, 'review')
    assert refusals(q, 'review') == ['successor_refused: fix_rounds_exhausted']
    assert not q.has_successor('review')
