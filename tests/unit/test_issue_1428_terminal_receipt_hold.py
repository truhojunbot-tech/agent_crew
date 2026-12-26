"""#1428: a receipt holds only while its owner gate is still live.

A terminal row (completed/cancelled/failed/timed_out) whose receipt recorded
``decision='HUMAN_GATE'`` with a cleared gate state (``NOT_REQUIRED``,
``APPROVED``, or the CEA ``{"state": "GRANTED", "decision_id": "<nonempty>"}``
object) and non-held ``runtime_state`` no longer blocks later rows on the same
issue. Bare ``"GRANTED"`` or grant objects with missing/null/empty/wrong-type
``decision_id`` or extra keys fail closed. Open rows with
``decision='HUMAN_GATE'``, ``human_gate_state`` ``PENDING``/``DENIED`` (string
or object form), ``runtime_state`` ``HOLD``/``STOP``/``PARK``, and corrupt JSON
still refuse.
"""
import pytest

from agent_crew.queue import TaskQueue

from tests.unit.test_issue_1081cr_lineage_admission import (  # noqa: F401
    denied, exhausted, extra, finish, independent, q, task,
)
from tests.unit.test_issue_1194_lineage_read_once import _append_receipt_state


def _set_status(q, task_id, status):
    with q._connect() as conn:
        cur = conn.execute("UPDATE tasks SET status=? WHERE task_id=?", (status, task_id))
        assert cur.rowcount == 1


@pytest.mark.parametrize('status', [
    'pending', 'in_progress', 'needs_human', 'waiting_pool', 'waiting', 'blocked', 'orphaned',
])
@pytest.mark.parametrize('fresh_root', [False, True])
def test_open_row_with_human_gate_decision_still_refuses(q, status, fresh_root):
    q.enqueue(task('open-row', pr_number=999))
    _set_status(q, 'open-row', status)
    exhausted(q)
    with q._connect() as conn:
        _append_receipt_state(
            conn, 'open-row',
            decision='HUMAN_GATE', runtime_state='ACTIVE', human_gate_state='"NOT_REQUIRED"',
        )
    request = (independent(q, 'blocked', pr_number=None, lineage_root_task_id='blocked')
               if fresh_root else extra('blocked'))
    denied(q, request, 'owner_gate:receipt')


@pytest.mark.parametrize('status', ['completed', 'cancelled', 'failed', 'timed_out'])
@pytest.mark.parametrize('gate_state', [
    '"NOT_REQUIRED"',
    '{"state": "NOT_REQUIRED"}',
    '"APPROVED"',
    '{"state": "APPROVED"}',
    '{"state": "GRANTED", "decision_id": "D-1428"}',
])
def test_terminal_row_human_gate_with_cleared_gate_state_does_not_refuse(q, status, gate_state):
    q.enqueue(task('hist-row', pr_number=99))
    _set_status(q, 'hist-row', status)
    exhausted(q)
    with q._connect() as conn:
        _append_receipt_state(
            conn, 'hist-row',
            decision='HUMAN_GATE', runtime_state='ACTIVE', human_gate_state=gate_state,
        )
    assert q.enqueue(extra('admitted-x1')) == 'admitted-x1'


@pytest.mark.parametrize('status', ['completed', 'cancelled'])
@pytest.mark.parametrize('gate_state', [
    '"GRANTED"',
    '{"state": "GRANTED"}',
    '{"state": "GRANTED", "decision_id": null}',
    '{"state": "GRANTED", "decision_id": ""}',
    '{"state": "GRANTED", "decision_id": "   "}',
    '{"state": "GRANTED", "decision_id": 123}',
    '{"state": "GRANTED", "decision_id": true}',
    '{"state": "GRANTED", "decision_id": ["D-1428"]}',
    '{"state": "GRANTED", "decision_id": {"id": "D-1428"}}',
    '{"state": "GRANTED", "decision_id": "D-1428", "extra": true}',
])
def test_terminal_row_human_gate_with_invalid_grant_shape_fails_closed(q, status, gate_state):
    q.enqueue(task('bad-grant', pr_number=99))
    _set_status(q, 'bad-grant', status)
    exhausted(q)
    with q._connect() as conn:
        _append_receipt_state(
            conn, 'bad-grant',
            decision='HUMAN_GATE', runtime_state='ACTIVE', human_gate_state=gate_state,
        )
    denied(q, extra('blocked-grant'), 'owner_gate:receipt')


@pytest.mark.parametrize('terminal_status', ['completed', 'cancelled'])
@pytest.mark.parametrize('gate_state', [
    '"NOT_REQUIRED"',
    '{"state": "GRANTED", "decision_id": "D-1428"}',
])
def test_reopening_terminal_row_restores_human_gate_hold(q, terminal_status, gate_state):
    q.enqueue(task('reopen-row', pr_number=99))
    exhausted(q)
    with q._connect() as conn:
        _append_receipt_state(
            conn, 'reopen-row',
            decision='HUMAN_GATE', runtime_state='ACTIVE', human_gate_state=gate_state,
        )
    # Open row still refuses even with a cleared/granted gate state.
    denied(q, extra('blocked-open'), 'owner_gate:receipt')

    if terminal_status == 'completed':
        finish(q, 'reopen-row')
    else:
        q.cancel('reopen-row', reason='superseded')
    assert q.enqueue(extra('admitted-terminal')) == 'admitted-terminal'

    # Reopening invalidates the cached projection and restores the live hold.
    _set_status(q, 'reopen-row', 'pending')
    denied(q, extra('blocked-reopened'), 'owner_gate:receipt')


@pytest.mark.parametrize('status', ['completed', 'cancelled'])
@pytest.mark.parametrize('versions', [
    ('{"state": "GRANTED", "decision_id": "D-1428"}', '"GRANTED"'),
    ('"GRANTED"', '{"state": "GRANTED", "decision_id": "D-1428"}'),
    ('{"state": "GRANTED", "decision_id": "D-1428"}', '{"state": "GRANTED", "decision_id": ""}'),
    ('{"state": "GRANTED", "decision_id": ""}', '{"state": "GRANTED", "decision_id": "D-1428"}'),
    ('"NOT_REQUIRED"', '"PENDING"'),
    ('"PENDING"', '"NOT_REQUIRED"'),
])
def test_mixed_receipt_versions_in_either_order_fail_closed(q, status, versions):
    q.enqueue(task('mixed-versions', pr_number=99))
    _set_status(q, 'mixed-versions', status)
    exhausted(q)
    with q._connect() as conn:
        for gate_state in versions:
            _append_receipt_state(
                conn, 'mixed-versions',
                decision='HUMAN_GATE', runtime_state='ACTIVE', human_gate_state=gate_state,
            )
    denied(q, extra('blocked-mixed'), 'owner_gate:receipt')


def test_alfred_umbrella_completed_and_cancelled_rows_do_not_hold_later_pr(q):
    """Exact 8103 scenario: completed + cancelled historical rows on same issue."""
    q.enqueue(task('impl-88825d29', pr_number=99))
    finish(q, 'impl-88825d29')
    q.enqueue(task('impl-b4960dfc', pr_number=None))
    q.cancel('impl-b4960dfc', reason='superseded')
    exhausted(q)
    with q._connect() as conn:
        for tid in ('impl-88825d29', 'impl-b4960dfc'):
            _append_receipt_state(
                conn, tid,
                decision='HUMAN_GATE', runtime_state='ACTIVE', human_gate_state='"NOT_REQUIRED"',
            )
    assert q.enqueue(extra('fix-pr754-ssot-activate-x1')) == 'fix-pr754-ssot-activate-x1'


@pytest.mark.parametrize('status', ['completed', 'cancelled'])
@pytest.mark.parametrize('decision', ['HUMAN_GATE', 'ALLOW'])
@pytest.mark.parametrize('gate_state', [
    '"PENDING"',
    '"DENIED"',
    '{"state": "PENDING"}',
    '{"state": "DENIED"}',
])
def test_terminal_row_with_pending_or_denied_gate_state_still_refuses(
    q, status, decision, gate_state,
):
    q.enqueue(task('term-held', pr_number=999))
    _set_status(q, 'term-held', status)
    exhausted(q)
    with q._connect() as conn:
        _append_receipt_state(
            conn, 'term-held',
            decision=decision, runtime_state='ACTIVE', human_gate_state=gate_state,
        )
    denied(q, extra('blocked-x1'), 'owner_gate:receipt')


@pytest.mark.parametrize('status', ['pending', 'completed', 'cancelled'])
@pytest.mark.parametrize('runtime_state', ['HOLD', 'STOP', 'PARK'])
def test_runtime_state_hold_stop_park_still_refuses(q, status, runtime_state):
    q.enqueue(task('rt-held', pr_number=999))
    _set_status(q, 'rt-held', status)
    exhausted(q)
    with q._connect() as conn:
        _append_receipt_state(
            conn, 'rt-held',
            decision='ALLOW', runtime_state=runtime_state, human_gate_state='"NOT_REQUIRED"',
        )
    denied(q, extra('blocked-rt'), 'owner_gate:receipt')


@pytest.mark.parametrize('decision', ['ALLOW', 'HUMAN_GATE'])
def test_terminal_row_invalid_gate_state_json_returns_receipt_corrupt(q, decision):
    q.enqueue(task('corrupt-row', pr_number=999))
    finish(q, 'corrupt-row')
    exhausted(q)
    with q._connect() as conn:
        _append_receipt_state(
            conn, 'corrupt-row',
            decision=decision, runtime_state='ACTIVE', human_gate_state='bad-json',
        )
    assert denied(q, extra('blocked-corrupt')).reason == 'owner_gate:receipt_corrupt'


@pytest.mark.parametrize('gate_state', ['{}', 'null', '"REVOKED"', '{"state": "UNKNOWN"}'])
def test_terminal_row_human_gate_unrecognized_gate_state_fails_closed(q, gate_state):
    q.enqueue(task('unknown-gate', pr_number=999))
    finish(q, 'unknown-gate')
    exhausted(q)
    with q._connect() as conn:
        _append_receipt_state(
            conn, 'unknown-gate',
            decision='HUMAN_GATE', runtime_state='ACTIVE', human_gate_state=gate_state,
        )
    denied(q, extra('blocked-unknown'), 'owner_gate:receipt')


def test_cleared_terminal_row_does_not_mask_later_corrupt_or_held_row_and_keeps_single_probe(
    q, monkeypatch,
):
    q.enqueue(task('later-corrupt', pr_number=998))
    finish(q, 'later-corrupt')
    q.enqueue(task('first-cleared', pr_number=999))
    finish(q, 'first-cleared')
    exhausted(q)
    with q._connect() as conn:
        _append_receipt_state(
            conn, 'first-cleared',
            decision='HUMAN_GATE', runtime_state='ACTIVE', human_gate_state='"NOT_REQUIRED"',
        )
        _append_receipt_state(
            conn, 'later-corrupt',
            decision='ALLOW', runtime_state='ACTIVE', human_gate_state='bad-json',
        )
    statements = []
    connect = TaskQueue._connect

    def traced(self):
        conn = connect(self)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(TaskQueue, '_connect', traced)
    assert denied(q, extra('blocked')).reason == 'owner_gate:receipt_corrupt'
    selects = [s for s in statements if s.lstrip().upper().startswith('SELECT')]
    owner_probes = [s for s in selects
                    if 'FROM authorization_receipts' in s and 'json_each' in s]
    assert len(owner_probes) == 1
    assert not any('FROM authorization_receipts WHERE receipt_id=?' in s for s in selects)


@pytest.mark.parametrize('first_status', ['completed', 'cancelled'])
@pytest.mark.parametrize('later_status,later_fields', [
    ('pending', {'decision': 'HUMAN_GATE', 'runtime_state': 'ACTIVE',
                 'human_gate_state': '"NOT_REQUIRED"'}),
    ('completed', {'decision': 'HUMAN_GATE', 'runtime_state': 'ACTIVE',
                   'human_gate_state': '{"state": "PENDING"}'}),
    ('cancelled', {'decision': 'ALLOW', 'runtime_state': 'HOLD',
                   'human_gate_state': '"NOT_REQUIRED"'}),
])
def test_cleared_terminal_grant_does_not_mask_later_live_hold_with_single_probe(
    q, monkeypatch, first_status, later_status, later_fields,
):
    q.enqueue(task('later-live-hold', pr_number=998))
    _set_status(q, 'later-live-hold', later_status)
    q.enqueue(task('first-granted', pr_number=999))
    _set_status(q, 'first-granted', first_status)
    exhausted(q)
    with q._connect() as conn:
        _append_receipt_state(
            conn, 'first-granted',
            decision='HUMAN_GATE', runtime_state='ACTIVE',
            human_gate_state='{"state": "GRANTED", "decision_id": "D-1428"}',
        )
        _append_receipt_state(conn, 'later-live-hold', **later_fields)
    statements = []
    connect = TaskQueue._connect

    def traced(self):
        conn = connect(self)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(TaskQueue, '_connect', traced)
    denied(q, extra('blocked-live-hold'), 'owner_gate:receipt')
    selects = [s for s in statements if s.lstrip().upper().startswith('SELECT')]
    owner_probes = [s for s in selects
                    if 'FROM authorization_receipts' in s and 'json_each' in s]
    assert len(owner_probes) == 1
    assert not any('FROM authorization_receipts WHERE receipt_id=?' in s for s in selects)
