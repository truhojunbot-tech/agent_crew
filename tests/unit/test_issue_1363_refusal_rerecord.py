"""#1363: a lost cap refusal is re-recorded only from enqueue's own admission precheck."""
import sqlite3
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from agent_crew import pipeline
from agent_crew.lineage_human_gate import LineageHumanGateError
from agent_crew.protocol import TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.unit.test_issue_1081cr_lineage_admission import (
    REPO,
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

LOST = 'cascade_enqueue_failed:refusal:OperationalError'
BUDGET = 'successor_refused: fix_budget_exhausted'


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
    assert q.get_task(name).context['cascade_outcome'] == LOST


def still_eligible(q, name='review2'):
    assert not refusals(q, name)
    assert q.get_task(name).context['cascade_outcome'] == LOST
    assert 'lineage_terminal_reason' not in q.get_task(name).context
    assert not q.has_successor(name)


def gate_exhausted(q, monkeypatch, name='review2'):
    """The live #1328 shape: the lineage gate denies an ordinary fix on the
    durable budget, and the refusal write is lost to a lock."""
    exhausted(q)
    q.enqueue(extra('extra1', fix_round_grant=1))
    review(q, 'extra1', name, fix_round_grant=1)
    lose_refusal(q, monkeypatch, name)
    assert q.get_result(name).error_info['refusal_reason'] == 'fix_budget_exhausted'


@pytest.mark.parametrize('legacy', [False, True])
def test_lost_gate_refusal_recovers_once_and_unlocks_grant(q, client, monkeypatch, legacy):
    gate_exhausted(q, monkeypatch)
    if legacy:  # The live #1328 row predates refusal_reason.
        with q._connect() as conn:
            conn.execute("UPDATE tasks SET error_info=json_remove(error_info, '$.refusal_reason') "
                         "WHERE task_id='review2'")
    grant = extra('extra2', 'review2', 'c222', fix_round_grant=1)
    denied(q, grant, 'durable_refusal_required')
    assert post(client)
    assert not post(client)
    assert q.get_task('review2').context['lineage_terminal_reason'] == BUDGET
    assert refusals(q, 'review2') == [BUDGET]
    assert not q.has_successor('review2')
    assert q.enqueue(grant) == 'extra2'


def test_stop_active_writes_no_cap_proof(q, client, monkeypatch):
    gate_exhausted(q, monkeypatch)
    q.transition_runtime_state('STOPPED', who='operator:alfred', reason='1363')
    assert not post(client)
    still_eligible(q)
    # The same lineage without STOP recovers: test_lost_gate_refusal_recovers_once_...


@pytest.mark.parametrize('lookup', ['pr_state', 'pr_head_sha'])
def test_transient_lookup_then_two_healthy_retries(q, client, monkeypatch, lookup):
    gate_exhausted(q, monkeypatch)
    head = 'a' * 40
    q.merge_task_context('review2', {'reviewed_sha': head})
    healthy = {'pr_state': 'open', 'pr_head_sha': head}
    calls = []

    def flaky(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            raise RuntimeError('gh: connection reset')
        return healthy[lookup]

    monkeypatch.setattr('agent_crew.github.pr_head_sha', lambda *a, **kw: head)
    monkeypatch.setattr(f'agent_crew.github.{lookup}', flaky)
    assert not post(client)
    still_eligible(q)
    assert post(client)
    assert not post(client)
    assert refusals(q, 'review2') == [BUDGET]


@pytest.mark.parametrize('state', ['merged', 'closed', 'unreadable_head', 'stale', 'default_branch',
                                   'findings_only', 'non_cap_denial', 'cea_recording'])
def test_non_cap_states_write_nothing(q, client, monkeypatch, state):
    gate_exhausted(q, monkeypatch)
    if state in ('merged', 'closed'):
        monkeypatch.setattr('agent_crew.github.pr_state', lambda *a, **kw: state)
    elif state in ('unreadable_head', 'stale'):
        q.merge_task_context('review2', {'reviewed_sha': 'a' * 40})
        monkeypatch.setattr('agent_crew.github.pr_head_sha',
                            lambda *a, **kw: '' if state == 'unreadable_head' else 'b' * 40)
    elif state == 'default_branch':
        q.merge_task_context('review2', {'duplicate_review_lineage_from': 'redirect',
                                         'cascade_branch': 'main'})
    elif state == 'findings_only':
        q.merge_task_context('review2', {'findings_only': True})
    elif state == 'non_cap_denial':
        def canary_held(self, conn, task, *a, **kw):
            raise LineageHumanGateError(task.task_id, 'owner_gate:canary_HELD')
        monkeypatch.setattr(TaskQueue, '_admission_precheck', canary_held)
    else:
        monkeypatch.setattr(TaskQueue, 'cea_config',
                            lambda self, scope=None: Mock(recording=True))
    assert not post(client)
    still_eligible(q)


@pytest.mark.parametrize('shape', ['local_cap_only', 'admits', 'successor'])
def test_admission_that_would_pass_writes_nothing(q, client, monkeypatch, shape):
    q.enqueue(task('root', fix_round_grant=2))
    review(q, 'root', fix_round=1, fix_round_grant=2)
    lose_refusal(q, monkeypatch, 'review')
    if shape == 'admits':
        monkeypatch.setenv('AGENT_CREW_REVIEW_FIX_MAX_ROUNDS', '2')
    elif shape == 'successor':
        q.enqueue(task('other', prev_task_id='review'))
    before = q.get_task('review').context
    # local_cap_only: the port cap refused, but admission has no durable cap
    # to deny on. Without a cap denial from admission nothing is written.
    assert not post(client, 'review')
    assert q.get_task('review').context == before
    assert not refusals(q, 'review')
    assert q.has_successor('review') is (shape == 'successor')
    assert q.get_task(pipeline.fix_task_id('review', 2)) is None


def test_only_review_request_changes_is_repaired(q, client):
    q.enqueue(task('root'))
    review(q, 'root', verdict='approve')
    pipeline.record_cascade_enqueue_failure(q, 'review', 'refusal',
                                            sqlite3.OperationalError('locked'), lambda _: True,
                                            refusal_reason='fix_budget_exhausted')
    assert not post(client, 'review')
    q.enqueue(task('test', 'test', prev_task_id='review'))
    q.submit_result('test', TaskResult(task_id='test', status='failed', summary='failed',
                    pr_number=1090, findings=['assertion failed'], error_info={'kind': 'test_failure'}))
    pipeline.record_cascade_enqueue_failure(q, 'test', 'refusal',
                                            sqlite3.OperationalError('locked'), lambda _: True,
                                            refusal_reason='fix_budget_exhausted')
    assert not post(client, 'test')
    assert not refusals(q, 'review') and not refusals(q, 'test')


def test_unrelated_failure_cannot_be_used_as_proof(q, client):
    q.enqueue(task('root'))
    review(q, 'root')
    pipeline.record_cascade_enqueue_failure(q, 'review', 'fix', RuntimeError(), lambda _: True)
    assert not post(client, 'review')
    assert not refusals(q, 'review')
    assert client.post('/lineages/review/rerecord-refusal',
                       headers={'X-Agent-Crew-Project': 'other'}).status_code == 409
    assert client.post('/lineages/unknown/rerecord-refusal').status_code == 404


def test_commit_during_recheck_is_decided_again(q, monkeypatch):
    gate_exhausted(q, monkeypatch)
    precheck = TaskQueue._admission_precheck
    calls = []

    def race(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 1:  # Another writer continues the lineage meanwhile.
            q.merge_task_context('review2', {'cascade_outcome': 'continued'})
        return precheck(self, *args, **kwargs)

    monkeypatch.setattr(TaskQueue, '_admission_precheck', race)
    assert pipeline.rerecord_lost_fix_refusal(q, 'review2', repo=REPO,
                                              pr_state_fn=lambda _: 'open') is None
    assert len(calls) == 1
    assert not refusals(q, 'review2')
    assert 'lineage_terminal_reason' not in q.get_task('review2').context


def test_locked_rerecord_write_stays_eligible(q, client, monkeypatch):
    gate_exhausted(q, monkeypatch)
    write = TaskQueue._write_successor_refusal_on
    with monkeypatch.context() as patch:
        patch.setattr(TaskQueue, '_write_successor_refusal_on',
                      Mock(side_effect=sqlite3.OperationalError('database is locked')))
        assert client.post('/lineages/review2/rerecord-refusal').status_code == 503
    still_eligible(q)
    assert TaskQueue._write_successor_refusal_on is write
    assert post(client)
    assert refusals(q, 'review2') == [BUDGET]


def test_lock_across_both_writes_fails_closed(q, client, monkeypatch):
    exhausted(q)
    q.enqueue(extra('extra1', fix_round_grant=1))
    review(q, 'extra1', 'review2', fix_round_grant=1)
    locked = sqlite3.OperationalError('database is locked')
    with monkeypatch.context() as patch:
        patch.setattr(q, 'record_successor_refusal', Mock(side_effect=locked))
        patch.setattr(q, 'annotate_error_info', Mock(side_effect=locked))
        assert cascade(q, 'review2', []) is None
    # No annotation, no proof: the lineage ends typed, never with a false cap.
    assert not q.get_task('review2').context.get('cascade_outcome')
    assert not post(client)
    assert not refusals(q, 'review2')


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
    assert refusals(q, 'review3') == [BUDGET]
    assert authority.enqueue(request, ingress='http.tasks') == 'third'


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
