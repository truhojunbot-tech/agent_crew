"""Durable gate outcomes at the actual queue/pipeline boundary (#1095)."""
import pytest

from agent_crew import pipeline
from agent_crew.lineage_human_gate import LineageHumanGateError
from agent_crew.server import notify_lineage_end
from tests.unit.test_issue_1081cr_lineage_admission import (
    q, extra, review, denied, task, REPO,
)


def exhausted(q):
    q.enqueue(task('root', fix_round_grant=1))
    review(q, 'root', fix_round_grant=1, fix_round=1)
    assert cascade(q, 'review', []) is None


def cascade(q, name, sent):
    return pipeline.auto_enqueue_fix(
        q, name, repo=REPO, pr_state_fn=lambda _: 'open',
        suppress_side_effects=True, coordinator_notify_fn=lambda m: sent.append(m) or True)


def assert_refusal(q, name, reason):
    terminal = 'successor_refused: ' + reason
    assert q.get_task(name).context['lineage_terminal_reason'] == terminal
    assert any(e['event'] == 'successor_refused' and e.get('terminal_reason') == terminal
               for e in q.get_exec_state(name)['events'])


def test_real_cascade_allows_second_but_not_third_extra_round(q):
    exhausted(q)
    q.enqueue(extra('extra1', fix_round_grant=1))
    # Permit the port/grant check, so admission's durable lineage cap fires.
    review(q, 'extra1', 'review2', fix_round_grant=1)
    sent = []
    assert cascade(q, 'review2', sent) is None
    assert_refusal(q, 'review2', 'fix_budget_exhausted')
    denied(q, task('unauthorized', prev_task_id='review2'), 'fix_budget_exhausted')
    q.enqueue(extra('extra2', 'review2', 'c222', fix_round_grant=1))
    review(q, 'extra2', 'review3', fix_round_grant=1)
    assert cascade(q, 'review3', sent) is None
    assert_refusal(q, 'review3', 'fix_budget_exhausted')
    denied(q, extra('extra3', 'review3', 'c333'), 'extra_rounds_exhausted')


@pytest.mark.parametrize('reason', ['fix_budget_exhausted', 'owner_gate:receipt',
                                    'owner_gate:canary_HELD', 'HUMAN_GATE'])
def test_gate_refusal_never_becomes_generic_lineage_end(q, monkeypatch, reason):
    exhausted(q)
    q.enqueue(extra('extra1', fix_round_grant=1))
    review(q, 'extra1', 'review2', fix_round_grant=1)
    def refuse(*args, **kwargs):
        raise LineageHumanGateError('root', reason)
    with monkeypatch.context() as patch:
        patch.setattr(pipeline, '_enqueue_with_inherited_risk', refuse)
        sent = []
        assert cascade(q, 'review2', sent) is None
        assert cascade(q, 'review2', sent) is None
    assert_refusal(q, 'review2', reason)
    notify_lineage_end(q, 'review2', notify_fn=lambda m: sent.append(m) or True)
    assert len(sent) == 1
    assert 'kind=successor_refused' in sent[0]
    assert 'cascade_enqueue_failed' not in str(q.get_result('review2').error_info)
    if reason != 'fix_budget_exhausted':
        denied(q, extra('extra2', 'review2', 'c222', fix_round_grant=1), 'durable_refusal_required')


def test_generic_enqueue_error_remains_failure(q, monkeypatch):
    exhausted(q)
    q.enqueue(extra('extra1', fix_round_grant=1))
    review(q, 'extra1', 'review2', fix_round_grant=1)
    def fail(*args, **kwargs):
        raise RuntimeError('enqueue broken')
    monkeypatch.setattr(pipeline, '_enqueue_with_inherited_risk', fail)
    sent = []
    assert cascade(q, 'review2', sent) is None
    assert q.get_result('review2').error_info['reason'] == 'cascade_enqueue_failed'
    assert not any(e['event'] == 'successor_refused' for e in q.get_exec_state('review2')['events'])


@pytest.mark.parametrize('step', ['review', 'test'])
@pytest.mark.parametrize('error', ['gate', 'generic', 'lookup'])
def test_sibling_successor_errors_are_durable(q, monkeypatch, step, error):
    from tests.unit.test_issue_1081cr_lineage_admission import finish
    q.enqueue(task('root', fix_round_grant=1))
    if step == 'test':
        review(q, 'root', verdict='approve', fix_round_grant=1)
        parent = 'review'
    else:
        finish(q, 'root')
        parent = 'root'
    def fail(*args, **kwargs):
        if error == 'gate':
            raise LineageHumanGateError('root', 'owner_gate:receipt')
        raise RuntimeError('lookup/prep/enqueue failed')
    monkeypatch.setattr(pipeline, '_ancestor_tasks_by_id' if error == 'lookup'
                        else '_enqueue_with_inherited_risk', fail)
    sent = []
    assert getattr(pipeline, 'auto_enqueue_' + step)(
        q, parent, pr_state_fn=lambda _: 'open',
        coordinator_notify_fn=lambda m: sent.append(m) or True) is None
    if error == 'gate':
        assert_refusal(q, parent, 'owner_gate:receipt')
    else:
        assert q.get_result(parent).error_info['reason'] == 'cascade_enqueue_failed'
    assert len(sent) == 1


@pytest.mark.parametrize('step', ['fix', 'review', 'test'])
@pytest.mark.parametrize('state', ['merged', 'closed', 'unknown'])
def test_pr_stop_is_durable_for_each_route(q, step, state):
    from tests.unit.test_issue_1081cr_lineage_admission import finish
    q.enqueue(task('root', fix_round_grant=1))
    if step == 'review':
        finish(q, 'root')
        parent = 'root'
    else:
        review(q, 'root', verdict='approve' if step == 'test' else 'request_changes',
               fix_round_grant=1)
        parent = 'review'
    assert getattr(pipeline, 'auto_enqueue_' + step)(
        q, parent, pr_state_fn=lambda _: state, coordinator_notify_fn=lambda _: True) is None
    assert_refusal(q, parent, 'pr_' + state)


@pytest.mark.parametrize('case,reason', [
    ('default', 'default_branch'), ('unverified', 'default_branch_unverified'),
    ('stale', 'stale_finding'), ('findings_only', 'findings_only'),
])
def test_fix_guard_reasons(q, monkeypatch, case, reason):
    q.enqueue(task('root', fix_round_grant=1))
    review(q, 'root', fix_round_grant=1, findings_only=case == 'findings_only')
    if case in ('default', 'unverified'):
        monkeypatch.setattr(pipeline, '_default_branches',
                            lambda *a, **kw: None if case == 'unverified' else {'agent/1081cr-test'})
    if case == 'stale':
        monkeypatch.setattr(pipeline, 'review_is_current', lambda *a, **kw: (False, 'head_moved'))
    assert cascade(q, 'review', []) is None
    assert_refusal(q, 'review', reason)


@pytest.mark.parametrize('step', ['fix', 'review', 'test'])
def test_receipt_gate_refusal_is_not_an_error(q, monkeypatch, step):
    from types import SimpleNamespace
    from agent_crew.queue import AdmissionRefused
    from tests.unit.test_issue_1081cr_lineage_admission import finish
    q.enqueue(task('root', fix_round_grant=1))
    if step == 'review':
        finish(q, 'root')
        parent = 'root'
    else:
        review(q, 'root', verdict='approve' if step == 'test' else 'request_changes',
               fix_round_grant=1)
        parent = 'review'
    def refuse(*args, **kwargs):
        raise AdmissionRefused(SimpleNamespace(
            point=SimpleNamespace(value='enqueue'), outcome=SimpleNamespace(value='HUMAN_GATE'),
            receipt_id='receipt', reason='DECISION_HUMAN_GATE'))
    monkeypatch.setattr(pipeline, '_enqueue_with_inherited_risk', refuse)
    assert getattr(pipeline, 'auto_enqueue_' + step)(
        q, parent, pr_state_fn=lambda _: 'open', coordinator_notify_fn=lambda _: True) is None
    assert_refusal(q, parent, 'admission:DECISION_HUMAN_GATE')
    assert 'cascade_enqueue_failed' not in str(q.get_result(parent).error_info)


@pytest.mark.parametrize('step', ['fix', 'review'])
def test_cross_project_refusal(q, step):
    from tests.unit.test_issue_1081cr_lineage_admission import finish
    q.enqueue(task('root', fix_round_grant=1))
    parent = 'root'
    if step == 'fix':
        parent = review(q, 'root', fix_round_grant=1)
    else:
        finish(q, parent)
    assert getattr(pipeline, 'auto_enqueue_' + step)(
        q, parent, server_project='another-project',
        coordinator_notify_fn=lambda _: True) is None
    assert_refusal(q, parent, 'cross_project')


def test_integrity_error_without_winner_is_real_failure(q, monkeypatch):
    import sqlite3
    q.enqueue(task('root', fix_round_grant=1))
    review(q, 'root', fix_round_grant=1)
    def fail(*args, **kwargs):
        raise sqlite3.IntegrityError('foreign key failure')
    monkeypatch.setattr(pipeline, '_enqueue_with_inherited_risk', fail)
    assert cascade(q, 'review', []) is None
    assert q.get_result('review').error_info['reason'] == 'cascade_enqueue_failed'


def test_no_pr_retry_exhaustion_records_refusal(q, monkeypatch):
    from agent_crew.protocol import TaskResult
    q.enqueue(task('root', pr_number=None, crew_run_branch=False,
                   retry_attempt=pipeline.MAX_TASK_RETRIES, fix_round_grant=1))
    q.submit_result('root', TaskResult(task_id='root', status='completed', summary='done'))
    monkeypatch.setattr('agent_crew.github.pr_number_for_branch', lambda *a, **kw: None)
    sent = []
    assert pipeline.auto_enqueue_review(q, 'root',
        coordinator_notify_fn=lambda m: sent.append(m) or True) is None
    assert_refusal(q, 'root', 'no_pr_for_review_exhausted')
    assert len(sent) == 1


def test_report_is_a_specific_non_cap_refusal(q):
    from tests.unit.test_issue_1081cr_lineage_admission import finish
    q.enqueue(task('root', artifact_kind='report', fix_round_grant=1))
    finish(q, 'root')
    assert pipeline.auto_enqueue_review(q, 'root', coordinator_notify_fn=lambda _: True) is None
    assert_refusal(q, 'root', 'artifact_report')


@pytest.mark.parametrize('step', ['fix', 'review', 'test'])
def test_stop_preserves_replay_and_records_refusal(q, monkeypatch, step):
    from agent_crew.queue import PausedError
    from tests.unit.test_issue_1081cr_lineage_admission import finish
    q.enqueue(task('root', fix_round_grant=1))
    parent = 'root'
    if step == 'review':
        finish(q, parent)
    else:
        parent = review(q, parent, verdict='approve' if step == 'test' else 'request_changes',
                        fix_round_grant=1)
    reopened = []
    monkeypatch.setattr(q, 'outbox_reopen', reopened.append)
    def stop(*args, **kwargs):
        raise PausedError('runtime STOP')
    monkeypatch.setattr(pipeline, '_enqueue_with_inherited_risk', stop)
    with pytest.raises(PausedError):
        getattr(pipeline, 'auto_enqueue_' + step)(
            q, parent, pr_state_fn=lambda _: 'open', coordinator_notify_fn=lambda _: True)
    assert reopened == [parent]
    assert_refusal(q, parent, 'owner_gate:runtime_STOP')


def test_refusal_persistence_failure_is_not_silent(q, monkeypatch):
    q.enqueue(task('root', fix_round_grant=1))
    review(q, 'root', fix_round_grant=1, findings_only=True)
    def fail(*args, **kwargs):
        raise RuntimeError('refusal persistence failed')
    monkeypatch.setattr(q, 'record_successor_refusal', fail)
    sent = []
    assert cascade(q, 'review', sent) is None
    assert q.get_result('review').error_info['reason'] == 'cascade_enqueue_failed'
    assert len(sent) == 1


def test_canary_hold_creation_failure_is_not_silent(q, monkeypatch):
    q.enqueue(task('root', fix_round_grant=1))
    review(q, 'root', fix_round_grant=1)
    monkeypatch.setattr(pipeline._tokenomics_canary, 'rounds_cap_enabled', lambda: True)
    monkeypatch.setattr(pipeline, '_round_cap_pinned', lambda *a, **kw: True)
    monkeypatch.setattr(pipeline, '_canary_round_cap', lambda *a, **kw: (0, {}, 'cap_not_reached'))
    def fail(*args, **kwargs):
        raise RuntimeError('held successor persistence failed')
    monkeypatch.setattr(q, 'hold_tokenomics_canary_fix', fail)
    sent = []
    assert cascade(q, 'review', sent) is None
    assert q.get_result('review').error_info['reason'] == 'cascade_enqueue_failed'
    assert len(sent) == 1
