"""#1194: the lineage gate reads project rows once, narrowly, inside the lock.

The admission decision and reason must not change; only how the same rows
are read. Counts statements, never wall time.
"""
import json
import time

import pytest

from agent_crew import lineage_human_gate as gate
from agent_crew.lineage_human_gate import LineageHumanGateError, admit_lineage_extra_round
from agent_crew.queue import TaskQueue

from tests.unit.test_issue_1081cr_lineage_admission import (  # noqa: F401
    GRANT, REPO, denied, exhausted, extra, q, review, task,
)

PROJECT = 'agent_crew'


@pytest.fixture
def db(tmp_db, monkeypatch):
    monkeypatch.setenv('AGENT_CREW_CEA_MODE', 'off')
    TaskQueue(tmp_db)
    import sqlite3
    conn = sqlite3.connect(tmp_db)
    conn.row_factory = sqlite3.Row
    yield conn
    conn.close()


def insert(conn, task_id, created_at, *, task_type='implement', pr=None, context=None,
           raw_context=None, project=PROJECT):
    conn.execute(
        "INSERT INTO tasks (task_id, task_type, description, context, status, "
        "created_at, project, pr_number, receipt_id) VALUES (?, ?, 'd', ?, 'completed', ?, ?, ?, ?)",
        (task_id, task_type,
         raw_context if raw_context is not None else json.dumps(context or {}),
         created_at, project, pr, f'receipt-{task_id}'))


def canary(conn, task_id):
    now = time.time()
    conn.execute(
        "INSERT INTO tokenomics_shadow_receipts (task_id, decision_source, "
        "actual_execution_json, created_at, updated_at, canary_applied, "
        "canary_cea_receipt_id) VALUES (?, 'test', '{}', ?, ?, 1, 'r')",
        (task_id, now, now))


def admit(conn, *, issue=None, pr=None, **context):
    conn.commit()
    conn.execute('BEGIN IMMEDIATE')
    try:
        return admit_lineage_extra_round(
            conn, project=PROJECT, pr_number=pr, issue_number=issue,
            task_context={'repo': REPO, 'technical_extra_round': dict(GRANT), **context},
            task_id='incoming')
    finally:
        conn.rollback()


def reason(conn, **kwargs):
    with pytest.raises(LineageHumanGateError) as e:
        admit(conn, **kwargs)
    return e.value.reason


def multi_pass_chain(conn):
    # Candidates are walked newest first, so each link points at a row the
    # current pass has already passed: the closure grows over four passes.
    insert(conn, 't1', 100.0, context={'issue': 901})              # pass 1: prev link
    insert(conn, 't2', 200.0, pr=77, context={'issue': 901})       # pass 2: issue 901
    insert(conn, 't3', 300.0, pr=77)                               # pass 3: pr 77
    insert(conn, 't4', 400.0, context={'prev_task_id': 't3'})      # pass 4: link to t3
    insert(conn, 'other', 500.0, context={'issue': 999})           # another issue


def test_multi_pass_closure_reaches_the_fourth_pass(db):
    multi_pass_chain(db)
    canary(db, 't4')
    assert reason(db, prev_task_id='t1') == 'owner_gate:canary_HELD'


def test_rows_from_another_issue_stay_out_of_the_closure(db):
    multi_pass_chain(db)
    canary(db, 'other')
    assert reason(db, prev_task_id='t1') == 'invalid_technical_extra_round:issue'


@pytest.mark.parametrize('raw', ['not json', '[1, 2]', 'null', '"text"'])
def test_malformed_context_in_unrelated_row_is_ignored(db, raw):
    multi_pass_chain(db)
    insert(db, 'broken', 600.0, raw_context=raw)
    canary(db, 'broken')
    assert reason(db, prev_task_id='t1') == 'invalid_technical_extra_round:issue'
    canary(db, 't4')
    assert reason(db, prev_task_id='t1') == 'owner_gate:canary_HELD'


def test_malformed_context_in_the_chain_keeps_its_metadata_error(db):
    insert(db, 'broken', 100.0, raw_context='not json')
    assert reason(db, prev_task_id='broken') == 'invalid_lineage_metadata'


def test_extra_round_admitted(q):
    exhausted(q)
    assert q.enqueue(extra('extra1')) == 'extra1'


def test_refused_without_durable_refusal(q):
    q.enqueue(task('root'))
    review(q, 'root')
    denied(q, extra('too-early'), 'durable_refusal_required')


def test_refused_with_test_row_predecessor(q):
    exhausted(q)
    q.enqueue(task('tester', 'test', prev_task_id='review'))
    denied(q, extra('from-test', 'tester'), 'durable_refusal_required')


def _trace(conn):
    statements = []
    conn.set_trace_callback(statements.append)
    return statements


def test_large_project_reads_tasks_once_without_select_star(db):
    pad = 'x' * 20_000
    db.executemany(
        "INSERT INTO tasks (task_id, task_type, description, context, status, "
        "created_at, project, pr_number, receipt_id) "
        "VALUES (?, 'implement', 'd', ?, 'completed', ?, ?, ?, ?)",
        [(f'row{i}', json.dumps({'issue': 878 if i % 8 == 0 else 1000 + i, 'pad': pad,
                                 **({'prev_task_id': f'row{i - 1}'} if i % 8 else {})}),
          1000.0 + i, PROJECT, None, f'receipt-{i}') for i in range(5000)])
    db.commit()
    statements = _trace(db)
    with pytest.raises(LineageHumanGateError) as e:
        admit(db, issue=878, prev_task_id='row4999')
    db.set_trace_callback(None)
    assert e.value.reason == 'invalid_technical_extra_round:issue'
    selects = [s for s in statements if s.lstrip().upper().startswith('SELECT')]
    assert not any('SELECT *' in s.upper() for s in selects)
    task_reads = [s for s in selects if 'FROM tasks WHERE project' in s]
    assert len(task_reads) == 1
    assert 'context' in task_reads[0] and 'error_info' not in task_reads[0]
    # Receipt probes are batched: one statement per table, not one per row.
    assert sum('FROM authorization_receipts' in s for s in selects) == 1
    assert sum('FROM tokenomics_shadow_receipts' in s for s in selects) == 1


def test_read_is_fenced_by_data_version_before_the_write_lock(q, monkeypatch):
    """Round 2 (#1194) moved the read out of BEGIN IMMEDIATE. Review
    c7615047344 then took it out of any transaction: a read transaction held
    through the lineage work blocks other writers' COMMIT in rollback-journal
    mode. Consistency is a data_version fence around the reads instead, and
    the locked path reuses them only when data_version is still the same."""
    exhausted(q)
    statements = []
    connect = TaskQueue._connect

    def traced(self):
        conn = connect(self)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(TaskQueue, '_connect', traced)
    assert q.enqueue(extra('extra1')) == 'extra1'
    read = next(i for i, s in enumerate(statements) if 'FROM tasks WHERE project' in s)
    lock = statements.index('BEGIN IMMEDIATE', read)
    assert 'PRAGMA data_version' in statements[:read]
    assert 'PRAGMA data_version' in statements[read:lock]
    assert statements[lock + 1:].count('PRAGMA data_version') >= 1
    assert not any('FROM tasks WHERE project' in s for s in statements[lock:])
    fence = max(i for i in range(read) if statements[i] == 'PRAGMA data_version')
    assert not any(s.strip().upper().startswith('BEGIN') for s in statements[fence:lock])


def test_sqlite_desc_key_matches_order_by(db):
    rows = [('b', 2.0), ('a', 2.0), ('c', 1), ('é', 1), ('z', 3.5)]
    for task_id, created in rows:
        insert(db, task_id, created)
    expected = [r['task_id'] for r in db.execute(
        "SELECT task_id FROM tasks WHERE project=? ORDER BY created_at DESC, task_id DESC",
        (PROJECT,))]
    got = [r['task_id'] for r in sorted(
        db.execute("SELECT task_id, created_at FROM tasks WHERE project=?", (PROJECT,)),
        key=gate._sqlite_desc_key, reverse=True)]
    assert got == expected


def _append_receipt_state(conn, task_id, **fields):
    """Append a receipt row for ``task_id`` with ``fields`` overridden (append-only)."""
    columns = [r['name'] for r in conn.execute(
        "PRAGMA table_info(authorization_receipts)") if r['name'] != 'row_id']
    expressions = ['seq + 1' if c == 'seq' else '?' if c in fields else c for c in columns]
    params = [fields[c] for c in columns if c in fields and c != 'seq']
    cur = conn.execute(
        f"INSERT INTO authorization_receipts ({', '.join(columns)}) "
        f"SELECT {', '.join(expressions)} FROM authorization_receipts "
        "WHERE receipt_id=(SELECT receipt_id FROM tasks WHERE task_id=?) "
        "ORDER BY seq DESC LIMIT 1", (*params, task_id))
    assert cur.rowcount == 1


def _two_authority_rows(q):
    """Two issue-wide authority rows with their own receipts.

    The gate walks rows newest first, so 'first' is reached before 'later'.
    """
    q.enqueue(task('later', pr_number=998))
    q.enqueue(task('first', pr_number=999))
    exhausted(q)


@pytest.mark.parametrize('first_state', [
    {'decision': 'HUMAN_GATE'}, {'runtime_state': 'HOLD'},
    {'human_gate_state': '{"state": "PENDING"}'},
])
def test_earlier_held_receipt_wins_over_later_malformed_gate_state(q, first_state):
    # Review of PR #1195: an eager batch evaluated json_extract on a later
    # row's malformed human_gate_state and raised before the first, valid
    # HOLD was returned. The ordered first refusal must survive.
    _two_authority_rows(q)
    with q._connect() as conn:
        _append_receipt_state(conn, 'first', **first_state)
        _append_receipt_state(conn, 'later', decision='ALLOW',
                              runtime_state='ACTIVE', human_gate_state='bad-json')
    assert denied(q, extra('blocked')).reason == 'owner_gate:receipt'


def test_malformed_gate_state_reached_first_fails_closed_typed(q):
    _two_authority_rows(q)
    with q._connect() as conn:
        _append_receipt_state(conn, 'first', decision='ALLOW',
                              runtime_state='ACTIVE', human_gate_state='bad-json')
        _append_receipt_state(conn, 'later', decision='HUMAN_GATE')
    assert denied(q, extra('blocked')).reason == 'owner_gate:receipt_corrupt'
