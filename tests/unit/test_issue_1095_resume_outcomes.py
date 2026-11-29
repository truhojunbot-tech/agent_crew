"""A historical STOP must not hide a different outcome after authorized resume."""
import pytest

from agent_crew import pipeline
from agent_crew.queue import PausedError
from agent_crew.server import notify_lineage_end
from tests.unit.test_issue_1081cr_lineage_admission import q, task, review, finish
from tests.unit.test_issue_1095_cascade_gate_refusal import assert_refusal


@pytest.mark.parametrize('step,outcome', [('fix', 'error'), ('review', 'error'),
                                           ('test', 'error'), ('fix', 'cap')])
def test_stop_resume_new_outcome_is_not_suppressed(q, monkeypatch, step, outcome):
    q.enqueue(task('root', fix_round_grant=1))
    parent = 'root'
    if step == 'review':
        finish(q, parent)
    else:
        parent = review(q, parent, verdict='approve' if step == 'test' else 'request_changes',
                        fix_round_grant=1)
    sent = []
    def cascade():
        return getattr(pipeline, 'auto_enqueue_' + step)(
            q, parent, pr_state_fn=lambda _: 'open',
            coordinator_notify_fn=lambda message: sent.append(message) or True)
    epoch = q.set_stop_epoch(True)
    for _ in range(2):
        with pytest.raises(PausedError):
            cascade()
    assert q.outbox_get(parent)['state'] == 'pending'
    assert len(sent) == 1
    assert_refusal(q, parent, 'owner_gate:runtime_STOP')
    assert q.resume_stop(epoch + 1, who='owner:test', decision_id='D-51-9')['resumed']
    if outcome == 'cap':
        q.merge_task_context(parent, {'fix_round_grant': 0})
    else:
        def fail(*args, **kwargs):
            raise RuntimeError('enqueue broken after resume')
        monkeypatch.setattr(pipeline, '_enqueue_with_inherited_risk', fail)
    for _ in range(2):
        assert cascade() is None
        notify_lineage_end(q, parent, notify_fn=lambda message: sent.append(message) or True)
    assert not q.has_successor(parent)
    assert len(sent) == 2
    if outcome == 'cap':
        assert_refusal(q, parent, 'fix_grant_exhausted')
        assert 'successor_refused: fix_grant_exhausted' in sent[1]
    else:
        assert q.get_task(parent).error_info['reason'] == 'cascade_enqueue_failed'
        assert 'reason_code=cascade_enqueue_failed' in sent[1]
    assert any(e['event'] == 'successor_refused'
               and e.get('terminal_reason') == 'successor_refused: owner_gate:runtime_STOP'
               for e in q.get_exec_state(parent)['events'])


def test_current_error_and_refusal_preserve_historical_cap(q):
    from agent_crew.lineage_human_gate import durable_cap_refusal
    q.enqueue(task('root'))
    review(q, 'root')
    sent = []
    notify = lambda message: sent.append(message) or True
    pipeline._record_successor_refused(q, 'review', 'fix_budget_exhausted', '', notify)
    pipeline.record_cascade_enqueue_failure(q, 'review', 'fix', RuntimeError('broken'), notify)
    assert len(sent) == 2
    assert 'reason_code=cascade_enqueue_failed' in sent[-1]
    pipeline._record_successor_refused(q, 'review', 'owner_gate:runtime_STOP', '', notify)
    notify_lineage_end(q, 'review', notify_fn=notify)
    assert len(sent) == 3
    stored = q.get_task('review').context
    assert stored['lineage_terminal_reason'] == 'successor_refused: fix_budget_exhausted'
    assert stored['cascade_outcome'] == 'successor_refused: owner_gate:runtime_STOP'
    with q._connect() as conn:
        assert durable_cap_refusal(conn, 'review') == stored['lineage_terminal_reason']
    pipeline._record_successor_refused(q, 'review', 'fix_budget_exhausted', '', notify)
    assert len(sent) == 3  # Identical historical outcome remains deduplicated.
