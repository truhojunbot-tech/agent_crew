"""#1420 replacement budgets through the queue's admission and refusal writers."""
import time

import pytest

from agent_crew import lineage_human_gate as gate
from agent_crew.protocol import TaskResult
from tests.unit.test_issue_1081cr_lineage_admission import (
    denied,
    exhausted,
    extra,
    refuse,
    review,
    task,
)
from tests.unit.test_issue_1081cr_lineage_admission import (
    q as q,  # noqa: PLC0414 - pytest fixture
)
from tests.unit.test_issue_1216_supersede_rca_gate import (
    NEW_PR,
    OLD_PR,
    ROOT_RCA,
    _post,
    corrective,
    finish,
    review_of,
    root,
    two_rounds_spent,
)

ESCALATION = {'claude': 'claude-fable-5-1'}
EXHAUSTED = 'replacement_roots_exhausted:design_round_required'


def replacement(name, pr, evidence, **context):
    return root(name, supersedes=pr, fix_round_grant=0,
                failure_rca={**ROOT_RCA, 'superseded_pr': pr, 'evidence_ref': evidence},
                **context)


def plain(name, parent, finding, pr=NEW_PR):
    request = extra(name, parent, finding, pr_number=pr)
    request.context['technical_extra_round']['failure_rca']['evidence_ref'] = parent
    return request


@pytest.mark.parametrize('failure', ['request_changes', 'test'])
def test_spent_history_preserved_but_replacement_gets_one_x1_and_corrective(q, failure):
    two_rounds_spent(q)
    q.enqueue(corrective(model_escalation=ESCALATION))
    review(q, 'corr', 'review4')
    refuse(q, 'review4')
    request = replacement('r1', OLD_PR, 'review4')
    q.enqueue(request)
    ctx = q.get_task('r1').context
    assert ctx['failure_rca'] == request.context['failure_rca']
    assert ctx['cap_inherited_from']['extra_rounds'] == 3
    assert ctx['cap_inherited_from']['corrective_rounds'] == 1
    if failure == 'test':
        review_of(q, 'r1', 'approved', NEW_PR, verdict='approve')
        q.enqueue(task('failed', 'test', prev_task_id='approved', pr_number=NEW_PR))
        q.submit_result('failed', TaskResult(
            task_id='failed', status='failed', summary='failed', pr_number=NEW_PR,
            findings=['assertion failed'], error_info={
                'kind': 'test_failure', 'script_test': {'new_failures': ['test_x']}}))
    else:
        review_of(q, 'r1', 'failed', NEW_PR)
    refuse(q, 'failed')
    assert q.enqueue(plain('x1', 'failed', 'c555')) == 'x1'
    review_of(q, 'x1', 'after-x1', NEW_PR)
    refuse(q, 'after-x1')
    denied(q, plain('x2', 'after-x1', 'c666'), 'extra_rounds_exhausted')
    assert q.enqueue(corrective('new-corr', 'after-x1', 'c666', pr_number=NEW_PR,
                                rca={'evidence_ref': 'after-x1'},
                                model_escalation=ESCALATION)) == 'new-corr'
    review_of(q, 'new-corr', 'after-corr', NEW_PR)
    refuse(q, 'after-corr')
    denied(q, corrective('again', 'after-corr', 'c777', pr_number=NEW_PR,
                         rca={'evidence_ref': 'after-corr'}, model_escalation=ESCALATION),
           'corrective_rounds_exhausted')


def test_replacement_with_unspent_history_still_has_only_one_x1(q):
    exhausted(q)
    q.enqueue(replacement('r1', OLD_PR, 'review'))
    review_of(q, 'r1', 'rc', NEW_PR)
    refuse(q, 'rc')
    q.enqueue(plain('x1', 'rc', 'c111'))
    review_of(q, 'x1', 'rc2', NEW_PR)
    refuse(q, 'rc2')
    denied(q, plain('x2', 'rc2', 'c222'), 'extra_rounds_exhausted')
    denied(q, plain('x2', 'rc2', 'c222', None), 'extra_rounds_exhausted')


def test_same_pr_discovered_at_result_cannot_reset_spent_rounds(q):
    two_rounds_spent(q)
    denied(q, replacement('same', OLD_PR, 'review3', pr_number=OLD_PR), 'fix_budget_exhausted')
    q.enqueue(replacement('late', OLD_PR, 'review3'))
    review_of(q, 'late', 'rc', OLD_PR)
    refuse(q, 'rc')
    denied(q, plain('x1', 'rc', 'c555', OLD_PR), 'extra_rounds_exhausted')


def test_invalid_or_root_only_rca_does_not_refresh_spent_history(q):
    two_rounds_spent(q)
    request = replacement('invalid', OLD_PR, 'review3')
    request.context['failure_rca']['observed'] = ''
    denied(q, request, 'invalid_failure_rca:observed')
    request = replacement('root-only', OLD_PR, 'review3')
    rca = request.context['failure_rca']
    del rca['superseded_pr']
    rca['lineage_root_task_id'] = 'root'
    q.enqueue(request)
    review_of(q, 'root-only', 'rc', NEW_PR)
    refuse(q, 'rc')
    denied(q, plain('x1', 'rc', 'c555'), 'extra_rounds_exhausted')


@pytest.mark.parametrize('issues, first_parent', [
    ((1081, 1081, 1081), {}),
    ((2001, 2002, 2003), {}),
    ((2001, 2002, 2003), {'parent_task_id': 'unspent'}),
])
def test_third_replacement_returns_typed_conflict_even_across_issues(q, tmp_db, issues, first_parent):
    if first_parent:
        q.enqueue(root('unspent', issue=2000))
    exhausted(q)
    for name, previous, evidence, issue, links in (
        ('r1', OLD_PR, 'review', issues[0], first_parent), ('r2', NEW_PR, 'rc1', issues[1], {}),
    ):
        q.enqueue(replacement(name, previous, evidence, issue=issue, **links))
        finish(q, name, previous + 1)
        rc = 'rc' + name[-1]
        q.enqueue(task(rc, 'review', prev_task_id=name, pr_number=previous + 1, issue=issue))
        finish(q, rc, previous + 1, 'request_changes')
    request = replacement('r3', NEW_PR + 1, 'rc2', issue=issues[2])
    response = _post(tmp_db, request.__dict__)
    assert response.status_code == 409, response.text
    detail = response.json()['detail']
    assert detail['error'] == 'LINEAGE_HUMAN_GATE'
    assert detail['reason'] == EXHAUSTED
    assert q.get_task('r3') is None
    # Forking from the original PR cannot evade the limit either.
    denied(q, replacement('fork', OLD_PR, 'review'), EXHAUSTED)


def test_distinct_pr_chains_on_the_same_issue_share_the_limit(q):
    for index in range(3):
        q.enqueue(root(f'original{index}'))
    for index in range(3):
        pr = OLD_PR + index
        review_of(q, f'original{index}', f'rc{index}', pr)
        request = replacement(f'r{index}', pr, f'rc{index}')
        if index < 2:
            q.enqueue(request)
        else:
            denied(q, request, EXHAUSTED)


def fail_second_replacement(q, *, dispatcher=True, reason='wip_restore_conflict',
                            extra_event=None, during=None):
    exhausted(q)
    q.enqueue(replacement('r1', OLD_PR, 'review'))
    review_of(q, 'r1', 'rc1', NEW_PR)
    q.enqueue(replacement('r2', NEW_PR, 'rc1'))
    assert q.dequeue(agent='codex', role='implementer', claimed_via='dispatcher').task_id == 'r2'
    q.record_dispatch('r2', channel='subprocess', agent='codex', target='pid:1489')
    if extra_event:
        q.record_exec_event('r2', extra_event)
    if during:
        during()
    now = time.time()
    assert q.park_codex_quota('r2', failed_at=now, reset_at=None, account_fingerprint=None)
    assert q.resume_codex_quota('r2', probe=False, now=now)
    assert q.dequeue(agent='codex', role='implementer', claimed_via='dispatcher').task_id == 'r2'
    q.submit_result('r2', TaskResult(
        task_id='r2', status='failed', summary=reason,
        error_info={'kind': 'agent_failed', 'reason': reason, 'final': True}),
        expected_status='in_progress', dispatcher_failed=dispatcher)


@pytest.mark.parametrize('reason', ['wip_restore_conflict', 'another_dispatcher_failure'])
def test_dispatcher_failure_without_work_leaves_one_replacement(q, reason):
    fail_second_replacement(q, reason=reason)
    assert q.enqueue(replacement('retry', NEW_PR, 'rc1')) == 'retry'
    denied(q, replacement('third', NEW_PR, 'rc1'), EXHAUSTED)


def test_worker_failure_spends_replacement_even_with_same_error(q):
    fail_second_replacement(q, dispatcher=False)
    denied(q, replacement('third', NEW_PR, 'rc1'), EXHAUSTED)


@pytest.mark.parametrize('event', [
    'unrecognized_event', 'dispatched', 'worker_orphaned', 'duplicate_end',
    'wrong_attempt', 'missing_resume', 'contradictory_outcome', 'late_heartbeat',
])
def test_ambiguous_lifecycle_with_matching_dispatcher_end_counts(q, event):
    fail_second_replacement(q, extra_event=event if event == 'unrecognized_event' else None)
    posted = q.get_exec_state('r2')['result_posted_at']
    if event == 'dispatched':
        q.record_exec_event('r2', event, at=posted + 1, attempt=2)
    elif event == 'worker_orphaned':
        q.record_worker_orphaned('r2', pid=1489)
    elif event == 'duplicate_end':
        q.record_exec_event('r2', 'dispatcher_failed', at=posted, status='failed')
    elif event == 'wrong_attempt':
        with q._connect() as conn:
            conn.execute("UPDATE task_exec_events SET fields=json_set(fields, '$.attempt', 2) "
                         "WHERE task_id='r2' AND event='dispatched'")
    elif event == 'missing_resume':
        with q._connect() as conn:
            conn.execute("DELETE FROM task_exec_events WHERE task_id='r2' AND event='codex_quota_resumed'")
    elif event == 'contradictory_outcome':
        with q._connect() as conn:
            conn.execute("UPDATE task_exec_events SET fields=json_set(fields, '$.outcome', 'completed') "
                         "WHERE task_id='r2' AND event='dispatcher_failed'")
    elif event == 'late_heartbeat':
        with q._connect() as conn:
            conn.execute("UPDATE tasks SET last_heartbeat_at=? WHERE task_id='r2'", (posted + 1,))
    denied(q, replacement('third', NEW_PR, 'rc1'), EXHAUSTED)


@pytest.mark.parametrize('event_lost', [True, False])
def test_push_spends_replacement_with_or_without_its_event(q, event_lost):
    def push():
        with q._connect() as conn:
            if event_lost:
                conn.execute("CREATE TRIGGER lose_push BEFORE INSERT ON task_exec_events "
                             "WHEN NEW.event='pushed' BEGIN SELECT RAISE(ABORT, 'push event lost'); END")
        q.set_push_at('r2', pane_id='%1')
        with q._connect() as conn:
            conn.execute('DROP TRIGGER IF EXISTS lose_push')

    fail_second_replacement(q, during=push)
    state = q.get_exec_state('r2')
    assert state['push_at'] > 0
    assert ('pushed' in [e['event'] for e in state['events']]) is not event_lost
    assert replacement_count(q) == 2
    denied(q, replacement('third', NEW_PR, 'rc1'), EXHAUSTED)


@pytest.mark.parametrize('snapshot', [
    # After the terminal.
    "push_at=result_posted_at+1", "claimed_at=result_posted_at+1",
    "dispatched_at=result_posted_at+1", "last_activity_at=result_posted_at+1",
    "status_changed_at=result_posted_at+1", "lease_owner='codex:pid:1'",
    "lease_expires_at=result_posted_at+1",
    # Contradicts the recorded history.
    "push_at=dispatched_at", "dispatch_pane_id='%1'", "claimed_at=claimed_at-1",
    "claimed_at=NULL", "claimed_by_agent='claude'", "claimed_by_role='reviewer'",
    "claimed_via='tmux_push'", "dispatched_at=NULL", "dispatch_attempt=2",
    "dispatch_attempt=NULL", "dispatch_channel='tmux_pane'", "dispatch_agent='claude'",
    "dispatch_target='%1'", "dispatch_target='pid:2'", "status_changed_at=claimed_at-1",
    "last_heartbeat_source='output_progress'",
    "last_heartbeat_at=dispatched_at-1, last_heartbeat_source='output_progress'",
    "last_heartbeat_at=result_posted_at, last_heartbeat_source='output_progress'",
    "last_heartbeat_at=dispatched_at, last_heartbeat_source='worker_checkpoint'",
    # Malformed.
    "push_at='bad'", "push_at=-1", "dispatch_pane_id=x'FF'", "claimed_at='bad'",
    "dispatched_at='bad'", "dispatch_attempt='bad'", "status_changed_at='bad'",
    "last_heartbeat_at='bad', last_heartbeat_source='output_progress'",
])
def test_unexplained_execution_snapshot_spends_replacement(q, snapshot):
    fail_second_replacement(q)
    assert replacement_count(q) == 1
    with q._connect() as conn:
        conn.execute(f"UPDATE tasks SET {snapshot} WHERE task_id='r2'")
    assert replacement_count(q) == 2
    denied(q, replacement('third', NEW_PR, 'rc1'), EXHAUSTED)


@pytest.mark.parametrize('dispatched', [True, False])
@pytest.mark.parametrize('parked', [True, False])
def test_explained_subprocess_snapshot_leaves_one_replacement(q, dispatched, parked):
    """Pid binding and heartbeats of a recorded attempt are not worker output."""
    def claim():
        assert q.dequeue(agent='codex', role='implementer', claimed_via='dispatcher').task_id == 'r2'

    exhausted(q)
    q.enqueue(replacement('r1', OLD_PR, 'review'))
    review_of(q, 'r1', 'rc1', NEW_PR)
    q.enqueue(replacement('r2', NEW_PR, 'rc1'))
    claim()
    if parked or dispatched:
        q.record_dispatch('r2', channel='codex_exec', agent='codex', target='codex:pending',
                          lease_owner='codex:pending', lease_seconds=60)
        q.bind_dispatch_target('r2', target='pid:1489', lease_owner='codex:pid:1489')
        q.record_heartbeat('r2', source='output_progress')
    if parked:
        now = time.time()
        assert q.park_codex_quota('r2', failed_at=now, reset_at=None, account_fingerprint=None)
        assert q.resume_codex_quota('r2', probe=False, now=now)
        claim()
        if dispatched:
            q.record_dispatch('r2', channel='codex_exec', agent='codex', target='codex:pending')
            q.bind_dispatch_target('r2', target='pid:1490')
    q.submit_result('r2', TaskResult(
        task_id='r2', status='failed', summary='failed',
        error_info={'kind': 'agent_failed', 'reason': 'failed', 'final': True}),
        expected_status='in_progress', dispatcher_failed=True)
    assert replacement_count(q) == 1
    assert q.enqueue(replacement('retry', NEW_PR, 'rc1')) == 'retry'
    denied(q, replacement('third', NEW_PR, 'rc1'), EXHAUSTED)


def test_notice_delivery_after_dispatcher_end_preserves_no_work(q):
    fail_second_replacement(q)
    for event in ('coordinator_notice', 'notice_wake_key', 'coordinator_notice_delivered'):
        q.record_exec_event('r2', event, kind='lineage_end')
    assert q.enqueue(replacement('retry', NEW_PR, 'rc1')) == 'retry'


@pytest.mark.parametrize('evidence', ['pr', 'commit', 'result', 'in_progress', 'unknown', 'no_work'])
def test_unstamped_successor_shares_replacement_slot(q, evidence):
    fail_second_replacement(q)
    q.enqueue(replacement('successor', NEW_PR, 'rc1', prev_task_id='r2'))
    assert 'cap_inherited_from' not in q.get_task('successor').context
    assert q.dequeue(agent='codex', role='implementer', claimed_via='dispatcher').task_id == 'successor'
    if evidence != 'in_progress':
        q.submit_result('successor', TaskResult(
            task_id='successor', status='failed', summary='failed',
            pr_number=NEW_PR + 1 if evidence == 'pr' else None,
            error_info={'kind': 'agent_failed', 'reason': 'failed', 'final': True}),
            expected_status='in_progress', dispatcher_failed=evidence != 'result')
    if evidence == 'commit':
        q.record_exec_event('successor', 'commit_recorded')
    elif evidence == 'unknown':
        q.record_exec_event('successor', 'unknown')
    elif evidence == 'no_work':
        assert q.enqueue(replacement('retry', NEW_PR, 'rc1')) == 'retry'
        denied(q, replacement('third', NEW_PR, 'rc1'), EXHAUSTED)
        return
    denied(q, replacement('third', NEW_PR, 'rc1'), EXHAUSTED)


def replacement_count(q):
    with q._connect() as conn:
        parsed = gate._project_rows(conn, 'agent_crew')
        by_id = {row['task_id']: (row, ctx) for row, ctx, *_ in parsed}
        return gate._replacement_root_count(conn, parsed, by_id, {'r1'}, by_id['r1'][1])


@pytest.mark.parametrize('link', ['retry_of', 'fallback_of'])
def test_multiple_successors_keep_just_one_slot_even_before_review(q, link):
    fail_second_replacement(q)
    for name in ('first', 'second'):
        q.enqueue(replacement(name, NEW_PR, 'rc1', prev_task_id='r2'))
        # Isolate the persisted retry/fallback edge from the admission shortcut.
        with q._connect() as conn:
            conn.execute("UPDATE tasks SET context=json_set(json_remove(context, '$.prev_task_id'), "
                         "?, 'r2') WHERE task_id=?", ('$.' + link, name))
    assert replacement_count(q) == 2


def test_new_stamp_starts_a_separate_admission_even_with_parent_link(q):
    fail_second_replacement(q)
    q.enqueue(replacement('separate', OLD_PR, 'review', parent_task_id='r2'))
    assert 'cap_inherited_from' in q.get_task('separate').context
    review_of(q, 'separate', 'rc3', NEW_PR + 1)
    assert replacement_count(q) == 2
    # A review can also carry the older lineage root as well as its own predecessor.
    q.patch_context('rc3', {'lineage_root_task_id': 'r2'})
    assert replacement_count(q) == 2


@pytest.mark.parametrize('evidence', [
    'review', 'test', 'indirect_review', 'pr', 'context_pr',
    'commit', 'context_commit', 'error_commit', 'late_result',
])
def test_dispatcher_failure_with_work_spends_replacement(q, evidence):
    fail_second_replacement(q)
    if evidence in ('review', 'test'):
        q.enqueue(task('child', evidence, prev_task_id='r2', pr_number=None))
    elif evidence == 'indirect_review':
        q.enqueue(task('middle', 'discuss', parent_task_id='r2', pr_number=None))
        q.enqueue(task('child', 'review', prev_task_id='middle', pr_number=None))
    elif evidence == 'pr':
        with q._connect() as conn:
            conn.execute("UPDATE tasks SET pr_number=? WHERE task_id='r2'", (NEW_PR + 1,))
    elif evidence == 'context_pr':
        q.patch_context('r2', {'pr_number': NEW_PR + 1})
    elif evidence == 'context_commit':
        q.patch_context('r2', {'commit': 'a' * 40})
    elif evidence == 'error_commit':
        q.annotate_error_info('r2', {'commit': 'a' * 40})
    else:
        q.record_exec_event('r2', evidence)
    denied(q, replacement('third', NEW_PR, 'rc1'), EXHAUSTED)


@pytest.mark.parametrize('corrupt', [
    "UPDATE tasks SET error_info=NULL WHERE task_id='r2'",
    "UPDATE tasks SET error_info='{}' WHERE task_id='r2'",
    "UPDATE tasks SET error_info='{' WHERE task_id='r2'",
    "UPDATE tasks SET error_info=CAST(x'FF' AS TEXT) WHERE task_id='r2'",
    "UPDATE tasks SET summary=x'FF' WHERE task_id='r2'",
    "UPDATE task_exec_events SET fields='[' WHERE task_id='r2' AND event='claimed'",
    ("UPDATE task_exec_events SET fields=json_set(fields, '$.result_origin', 'worker') "
     "WHERE task_id='r2' AND event='dispatcher_failed'"),
    "UPDATE task_exec_events SET event='unknown' WHERE task_id='r2' AND event='dispatcher_failed'",
    "UPDATE task_exec_events SET at=at-1 WHERE task_id='r2' AND event='dispatcher_failed'",
    "DELETE FROM task_exec_events WHERE task_id='r2'",
])
def test_unknown_execution_evidence_spends_replacement(q, corrupt):
    fail_second_replacement(q)
    with q._connect() as conn:
        conn.execute(corrupt)
    denied(q, replacement('third', NEW_PR, 'rc1'), EXHAUSTED)


def test_rca_naming_stored_pr_alone_cannot_bypass_replacement_limit(q):
    exhausted(q)
    for name in ('r1', 'r2', 'r3'):
        request = replacement(name, OLD_PR, 'review')
        del request.context['supersedes']
        if name == 'r3':
            denied(q, request, EXHAUSTED)
        else:
            q.enqueue(request)
            assert q.get_task(name).context['cap_inherited_from']['root_task_ids'] == ['root']


def test_return_to_original_pr_after_two_replacements_keeps_spend(q):
    two_rounds_spent(q)
    q.enqueue(replacement('r1', OLD_PR, 'review3'))
    review_of(q, 'r1', 'rc1', NEW_PR)
    q.enqueue(replacement('r2', NEW_PR, 'rc1'))
    review_of(q, 'r2', 'rc2', OLD_PR)
    refuse(q, 'rc2')
    denied(q, plain('x1', 'rc2', 'c555', OLD_PR), 'extra_rounds_exhausted')


@pytest.mark.parametrize('rca_only', [False, True])
def test_foreign_parent_cannot_bypass_replacement_limit(q, rca_only):
    q.enqueue(root('unspent'))
    exhausted(q)
    q.enqueue(replacement('r1', OLD_PR, 'review'))
    q.enqueue(replacement('r2', OLD_PR, 'review'))
    third = replacement('r3', OLD_PR, 'review', parent_task_id='unspent')
    if rca_only:
        del third.context['supersedes']
    denied(q, third, EXHAUSTED)


def test_stamped_replacement_with_foreign_parent_counts_but_gets_no_fresh_x1(q):
    q.enqueue(root('unspent'))
    two_rounds_spent(q)
    q.enqueue(replacement('linked', OLD_PR, 'review3', parent_task_id='unspent'))
    review_of(q, 'linked', 'rc', NEW_PR)
    refuse(q, 'rc')
    denied(q, plain('x1', 'rc', 'c555'), 'extra_rounds_exhausted')
    q.enqueue(replacement('r2', OLD_PR, 'review3'))
    denied(q, replacement('r3', OLD_PR, 'review3'), EXHAUSTED)


def test_refused_review_on_replaced_pr_cannot_move_its_grant_to_a_new_pr(q):
    two_rounds_spent(q)
    q.enqueue(replacement('late', OLD_PR, 'review3'))
    finish(q, 'late', None)
    q.enqueue(task('rc', 'review', prev_task_id='late', pr_number=OLD_PR))
    finish(q, 'rc', OLD_PR, 'request_changes')
    refuse(q, 'rc')
    denied(q, plain('x1', 'rc', 'c555', NEW_PR), 'extra_rounds_exhausted')


def test_local_terminal_round_closes_replacement_to_further_grants(q, monkeypatch):
    from tests.unit.test_issue_1391_terminal_cause_round import RANKING, terminal

    monkeypatch.setenv(RANKING, '{"codex": ["strong"]}')
    exhausted(q)
    q.enqueue(corrective('corr', 'review', 'c111', rca={'evidence_ref': 'review'},
                         model_escalation=ESCALATION))
    review(q, 'corr', 'review2')
    refuse(q, 'review2')
    q.enqueue(replacement('r1', OLD_PR, 'review2'))
    review_of(q, 'r1', 'rc1', NEW_PR)
    refuse(q, 'rc1')
    for node in ('root', 'corr', 'r1'):
        q.record_attribution(node, agent='claude', task_type='implement', model='old')
    assert q.enqueue(terminal('term1', 'rc1', pr=NEW_PR)) == 'term1'
    review_of(q, 'term1', 'rc2', NEW_PR)
    refuse(q, 'rc2')
    denied(q, corrective('after-term', 'rc2', 'c666', pr_number=NEW_PR,
                         rca={'evidence_ref': 'rc2'}, model_escalation=ESCALATION),
           'terminal_rounds_exhausted')
    denied(q, plain('x1', 'rc2', 'c666'), 'terminal_rounds_exhausted')


@pytest.mark.parametrize('conflict', ['own', 'external'])
def test_conflicting_pr_sources_cannot_refresh_spent_history(q, conflict):
    q.enqueue(root('outside'))
    finish(q, 'outside', NEW_PR + 1)
    two_rounds_spent(q)
    q.enqueue(replacement('r1', OLD_PR, 'review3'))
    review_of(q, 'r1', 'rc', NEW_PR)
    refuse(q, 'rc')
    if conflict == 'own':
        q.patch_context('rc', {'pr_number': NEW_PR + 2})
    else:
        q.patch_context('outside', {'pr_number': NEW_PR})
    denied(q, plain('x1', 'rc', 'c555'), 'extra_rounds_exhausted')


def test_new_pr_conflict_cannot_expand_a_spent_replacement_allowance(q):
    q.enqueue(root('outside'))
    finish(q, 'outside', NEW_PR + 1)
    exhausted(q)
    q.enqueue(replacement('r1', OLD_PR, 'review'))
    review_of(q, 'r1', 'rc1', NEW_PR)
    refuse(q, 'rc1')
    q.enqueue(plain('x1', 'rc1', 'c111'))
    review_of(q, 'x1', 'rc2', NEW_PR)
    refuse(q, 'rc2')
    denied(q, plain('x2', 'rc2', 'c222', NEW_PR + 1), 'extra_rounds_exhausted')


def test_successor_reusing_stamped_declaration_does_not_need_a_third_slot(q):
    exhausted(q)
    q.enqueue(replacement('r1', OLD_PR, 'review'))
    q.enqueue(replacement('r2', OLD_PR, 'review'))
    review_of(q, 'r2', 'rc', NEW_PR)
    refuse(q, 'rc')
    request = plain('x1', 'rc', 'c111')
    request.context['failure_rca'] = q.get_task('r2').context['failure_rca']
    assert q.enqueue(request) == 'x1'
    assert 'cap_inherited_from' not in q.get_task('x1').context
