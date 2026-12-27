"""#1194 round 2: admission decides before the write lock, writes under it.

Live, an admitted implement held the enqueue write lock for 1.9-4.4 s and a
refused one for up to 2.9 s, almost all of it two full reads of the project's
rows (lineage gate + sibling check). A /result held it for 30.7 s, in the fix
cascade's enqueue. These tests pin the shape of the fix by counting
statements, never wall time:

* the read-only decision runs in a read transaction before BEGIN IMMEDIATE;
* a refusal that writes nothing never opens BEGIN IMMEDIATE;
* under the lock nothing is re-read unless another connection committed in
  between (``PRAGMA data_version``), and then a fresh snapshot decides;
* outcomes, rows, events and receipts match the old all-under-the-lock path.
"""
import json
import re
import sqlite3
import subprocess
import threading
import urllib.request
from types import SimpleNamespace

import pytest

from agent_crew.lineage_human_gate import LineageHumanGateError, LineageSiblingActiveError
from agent_crew.pipeline import auto_enqueue_fix
from agent_crew.protocol import TaskRequest
from agent_crew.queue import (
    DuplicateReviewError, MalformedStoredRow, PausedError, TaskAlreadyExistsError, TaskQueue,
)

from tests.unit.test_issue_1081cr_lineage_admission import (  # noqa: F401
    REPO, exhausted, extra, finish, q, review, task,
)

PROJECT_READ = 'FROM tasks WHERE project'
SHA = 'a' * 40


@pytest.fixture
def trace(monkeypatch):
    """Every statement on every sqlite connection, and which ones are writing."""
    log = SimpleNamespace(statements=[], writers=set())
    real_connect = sqlite3.connect

    def connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)

        def cb(statement):
            text = statement.strip()
            upper = text.upper()
            log.statements.append(text)
            if upper.startswith('BEGIN IMMEDIATE') or upper.startswith(
                    ('INSERT', 'UPDATE', 'DELETE', 'REPLACE')):
                log.writers.add(conn)
            elif upper in ('COMMIT', 'ROLLBACK'):
                log.writers.discard(conn)

        conn.set_trace_callback(cb)
        return conn

    def write_open():
        for conn in list(log.writers):
            try:
                if conn.in_transaction:
                    return True
            except sqlite3.ProgrammingError:  # closed: its transaction ended
                log.writers.discard(conn)
        return False

    log.write_open = write_open
    monkeypatch.setattr(sqlite3, 'connect', connect)
    return log


def begins(log):
    return [s for s in log.statements if s.upper().startswith('BEGIN IMMEDIATE')]


def locked_statements(log):
    """Statements between each BEGIN IMMEDIATE and its COMMIT/ROLLBACK."""
    out, inside = [], False
    for s in log.statements:
        upper = s.upper()
        if upper.startswith('BEGIN IMMEDIATE'):
            inside = True
        elif inside and upper in ('COMMIT', 'ROLLBACK'):
            inside = False
        elif inside:
            out.append(s)
    return out


def events(q, task_id):
    conn = sqlite3.connect(q.db_path)
    try:
        return [r[0] for r in conn.execute(
            "SELECT event FROM task_exec_events WHERE task_id=? ORDER BY event_id", (task_id,))]
    finally:
        conn.close()


def raw(q, sql, *args):
    conn = sqlite3.connect(q.db_path)
    try:
        conn.execute(sql, args)
        conn.commit()
    finally:
        conn.close()


# ── admitted: decided before the lock, not re-read under it ──────────


def test_admitted_extra_round_reads_project_rows_outside_the_lock(q, trace):
    exhausted(q)
    trace.statements.clear()
    assert q.enqueue(extra('extra1')) == 'extra1'
    assert len(begins(trace)) >= 1
    first_lock = next(i for i, s in enumerate(trace.statements)
                      if s.upper().startswith('BEGIN IMMEDIATE'))
    read = next(i for i, s in enumerate(trace.statements) if PROJECT_READ in s)
    assert read < first_lock
    assert not any(PROJECT_READ in s for s in locked_statements(trace))
    # The decision's one write still lands, in the same transaction as the row.
    events = [e for e in q.get_exec_state('root')['events']
              if e['event'] == 'lineage_extra_round_admitted']
    assert [e.get('admitted_task_id') for e in events] == ['extra1']


def test_commit_between_check_and_lock_is_re_decided_outside_the_lock(q, trace, monkeypatch):
    """A sibling admitted after the read-only check is still seen."""
    q.enqueue(task('root'))
    finish(q, 'root')
    precheck = TaskQueue._admission_precheck

    def racing(self, conn, request, *args, **kwargs):
        snapshot = precheck(self, conn, request, *args, **kwargs)
        if request.task_id == 'late':
            raw(q, "UPDATE tasks SET status='pending' WHERE task_id='root'")
        return snapshot

    monkeypatch.setattr(TaskQueue, '_admission_precheck', racing)
    trace.statements.clear()
    with pytest.raises(LineageSiblingActiveError) as e:
        q.enqueue(task('late'))
    assert e.value.blocking_task_id == 'root'
    assert not any(PROJECT_READ in s for s in locked_statements(trace))
    assert q.get_task('late') is None


# ── refusals that write nothing never take the write lock ─────────────


def test_duplicate_task_id_refused_without_the_write_lock(q, trace):
    q.enqueue(task('root'))
    trace.statements.clear()
    with pytest.raises(TaskAlreadyExistsError) as e:
        q.enqueue(TaskRequest(task_id='root', task_type='discuss', description='again',
                              project='agent_crew', context={'risk_tier': 1}))
    assert e.value.status == 'pending'
    assert begins(trace) == []


def test_duplicate_implement_task_id_refused_without_the_write_lock(q, trace):
    exhausted(q)
    trace.statements.clear()
    with pytest.raises(TaskAlreadyExistsError) as e:
        q.enqueue(extra('root'))
    assert e.value.status == 'completed'
    assert begins(trace) == []


def test_lineage_refusal_without_the_write_lock(q, trace):
    q.enqueue(task('root'))
    review(q, 'root')
    trace.statements.clear()
    with pytest.raises(LineageHumanGateError, match='durable_refusal_required'):
        q.enqueue(extra('too-early'))
    assert begins(trace) == []
    assert q.get_task('too-early') is None


def test_stop_refusal_without_the_write_lock(q, trace):
    q.set_stop_epoch(True, incident='1194')
    trace.statements.clear()
    with pytest.raises(PausedError):
        q.enqueue(task('blocked'))
    assert begins(trace) == []


def test_refusals_with_evidence_still_write_it_in_one_transaction(q, trace):
    q.enqueue(task('root'))
    trace.statements.clear()
    with pytest.raises(LineageSiblingActiveError):
        q.enqueue(task('sibling'))
    assert len(begins(trace)) == 1
    assert not any(PROJECT_READ in s for s in locked_statements(trace))
    assert events(q, 'sibling') == ['lineage_sibling_refused']


def test_duplicate_review_refusal_records_its_event(q, trace):
    def rev(name):
        return TaskRequest(task_id=name, task_type='review', description='check',
                           project='agent_crew', branch='feature', pr_number=23,
                           context={'risk_tier': 1, 'pr_number': 23, 'reviewed_sha': SHA})

    q.enqueue(rev('first'))
    trace.statements.clear()
    with pytest.raises(DuplicateReviewError):
        q.enqueue(rev('second'))
    # The candidate rows were read before the lock and are not read again.
    assert not any('task_type=' in s and PROJECT_READ in s
                   for s in locked_statements(trace))
    assert events(q, 'second') == ['duplicate_review_refused']


# ── race: the task_id is re-checked under the lock ────────────────────


def test_concurrent_same_task_id_yields_one_admission(q, monkeypatch):
    precheck = TaskQueue._admission_precheck
    barrier = threading.Barrier(2, timeout=30)

    def both_pass(self, *args, **kwargs):
        snapshot = precheck(self, *args, **kwargs)
        # Only the first reads rendezvous. A receipt commit can invalidate
        # just one snapshot, leaving no peer for a second barrier.
        if kwargs.get('previous') is None:
            barrier.wait()
        return snapshot

    monkeypatch.setattr(TaskQueue, '_admission_precheck', both_pass)
    outcomes = []

    def submit():
        try:
            outcomes.append(q.enqueue(TaskRequest(
                task_id='same', task_type='discuss', description='race',
                project='agent_crew', context={'risk_tier': 1})))
        except TaskAlreadyExistsError as exc:
            outcomes.append(exc)

    threads = [threading.Thread(target=submit) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert sorted(type(o).__name__ for o in outcomes) == ['TaskAlreadyExistsError', 'str']
    assert [t.task_id for t in q.list_tasks()] == ['same']


# ── same outcomes, rows, events and receipts as the old path ──────────


def _scenario(q):
    out = []

    def attempt(request):
        try:
            out.append(q.enqueue(request))
        except Exception as exc:  # noqa: BLE001 - the outcome is what is compared
            out.append(f'{type(exc).__name__}: {exc}')

    attempt(task('root'))
    attempt(task('sibling'))
    review(q, 'root')
    attempt(extra('too-early'))
    from tests.unit.test_issue_1081cr_lineage_admission import refuse
    refuse(q, 'review')
    attempt(extra('extra1'))
    attempt(extra('duplicate', finding='c222'))
    attempt(extra('extra1'))
    attempt(TaskRequest(task_id='root', task_type='discuss', description='again',
                        project='agent_crew', context={'risk_tier': 1}))
    return out


def _no_ids(value):
    return json.loads(re.sub(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}',
                             '<uuid>', json.dumps(value)))


def _state(q):
    conn = sqlite3.connect(q.db_path)
    conn.row_factory = sqlite3.Row
    try:
        tasks = [(r['task_id'], r['task_type'], r['status'], r['pr_number'],
                  {k: v for k, v in json.loads(r['context']).items()
                   if k not in ('cea_enqueue',)})
                 for r in conn.execute('SELECT * FROM tasks ORDER BY task_id')]
        tasks = _no_ids(tasks)
        events = [(r['task_id'], r['event'],
                   {k: v for k, v in json.loads(r['fields'] or '{}').items()
                    if k not in ('at', 'ts')})
                  for r in conn.execute('SELECT * FROM task_exec_events ORDER BY event_id')]
        receipts = sorted(
            (t, s) for t, s in conn.execute(
                "SELECT t.task_id, l.state FROM tasks t JOIN authorization_receipts a "
                "ON a.receipt_id = t.receipt_id JOIN intent_lineages l "
                "ON l.intent_hash = a.intent_hash GROUP BY t.task_id"))
    finally:
        conn.close()
    return tasks, events, receipts


def test_outcomes_rows_and_receipts_match_the_cold_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv('AGENT_CREW_REVIEW_FIX_MAX_ROUNDS', '1')
    monkeypatch.setenv('AGENT_CREW_CEA_MODE', 'off')
    monkeypatch.setattr(TaskQueue, '_resolve_review_head', lambda *a: '')
    new = TaskQueue(str(tmp_path / 'new.db'))
    new_out = _scenario(new)
    # No precheck: the cold fallback must reach the same decision.
    monkeypatch.setattr(TaskQueue, '_admission_precheck', lambda *a, **kw: None)
    old = TaskQueue(str(tmp_path / 'old.db'))
    old_out = _scenario(old)
    assert new_out == old_out
    assert 'extra1' in new_out
    assert any(str(o).startswith('TaskAlreadyExistsError') for o in new_out)
    assert any(str(o).startswith('LineageSiblingActiveError') for o in new_out)
    assert _state(new) == _state(old)


# ── large fixture: statements under the lock, not wall time ───────────


def test_large_project_is_not_read_under_the_lock(q, trace):
    exhausted(q)
    blob = 'x' * 20_000
    conn = sqlite3.connect(q.db_path)
    conn.executemany(
        "INSERT INTO tasks (task_id, task_type, description, context, status, created_at, "
        "project, receipt_id) VALUES (?, 'implement', 'd', ?, 'completed', ?, 'agent_crew', ?)",
        [(f'bulk-{i}', json.dumps({'issue': 5000 + i, 'pad': blob}), float(i), f'r-{i}')
         for i in range(250)])
    conn.commit()
    conn.close()
    trace.statements.clear()
    assert q.enqueue(extra('extra1')) == 'extra1'
    locked = locked_statements(trace)
    assert not any(PROJECT_READ in s for s in locked)
    assert not any('json_extract(context' in s for s in locked)


# ── malformed contexts behave as before ───────────────────────────────


@pytest.mark.parametrize('locked_only', [False, True])
def test_malformed_unrelated_context_behaves_as_before(q, monkeypatch, locked_only):
    """Same outcome with and without the precheck, whatever that outcome is."""
    if locked_only:
        monkeypatch.setattr(TaskQueue, '_admission_precheck', lambda *a, **kw: None)
    exhausted(q)
    raw(q, "INSERT INTO tasks (task_id, task_type, description, context, status, "
           "created_at, project, receipt_id) VALUES ('broken', 'implement', 'd', 'not json', "
           "'completed', 1.0, 'agent_crew', 'r-broken')")
    # The gate's own parse ignores the row; only the grant path's SQL
    # json_extract trips over it, and did so before #1194 as well.
    with pytest.raises(sqlite3.OperationalError, match='malformed JSON'):
        q.enqueue(extra('extra1'))
    assert q.get_task('extra1') is None
    with pytest.raises(LineageHumanGateError, match='fix_budget_exhausted'):
        q.enqueue(task('root'))
    assert q.enqueue(TaskRequest(task_id='other', task_type='implement',
                                 description='unrelated', project='agent_crew',
                                 context={'repo': REPO, 'issue': 77, 'risk_tier': 1})) == 'other'


def test_malformed_review_context_raises_as_before(q, trace):
    raw(q, "INSERT INTO tasks (task_id, task_type, description, context, status, "
           "created_at, project, pr_number, receipt_id) VALUES ('bad-review', 'review', "
           "'d', 'not json', 'pending', 1.0, 'agent_crew', 23, 'r-bad')")
    with pytest.raises(MalformedStoredRow):
        q.enqueue(TaskRequest(task_id='r2', task_type='review', description='check',
                              project='agent_crew', branch='feature', pr_number=23,
                              context={'risk_tier': 1, 'pr_number': 23,
                                       'reviewed_sha': SHA}))
    # The precheck deferred to the fallback, which checked STOP before retrying.
    assert begins(trace)


# ── submit_result + fix cascade: no network while a write is open ─────


def test_review_result_cascade_runs_no_network_inside_a_write(tmp_db, trace, monkeypatch):
    monkeypatch.setenv('AGENT_CREW_CEA_MODE', 'off')
    monkeypatch.setattr(TaskQueue, '_resolve_review_head', lambda *a: '')
    q = TaskQueue(tmp_db)
    calls = []

    def guarded(name, result=None):
        def call(*args, **kwargs):
            calls.append((name, trace.write_open()))
            if callable(result):
                return result(*args, **kwargs)
            return result
        return call

    def no_process(*args, **kwargs):
        calls.append(('subprocess', trace.write_open()))
        raise OSError('no subprocess in this test')

    monkeypatch.setattr(subprocess, 'run', no_process)
    monkeypatch.setattr(subprocess, 'Popen', no_process)
    monkeypatch.setattr(subprocess, 'check_output', no_process)
    monkeypatch.setattr(urllib.request, 'urlopen', no_process)
    def plain(name, kind, **context):
        return TaskRequest(task_id=name, task_type=kind, description='bounded fix',
                           project='agent_crew', branch='agent/1194-x', pr_number=241,
                           context={'repo': REPO, 'issue': 1194, 'pr_number': 241,
                                    'risk_tier': 1, **context})

    q.enqueue(plain('root', 'implement'))
    finish(q, 'root')
    q.enqueue(plain('review', 'review', prev_task_id='root', reviewed_sha=SHA))
    finish(q, 'review', 'request_changes')
    fix = auto_enqueue_fix(q, 'review', repo=REPO,
                           pr_state_fn=guarded('pr_state', 'open'),
                           comment_fn=guarded('comment'),
                           already_announced_fn=guarded('announced', False),
                           head_sha_fn=guarded('head', SHA),
                           coordinator_notify_fn=guarded('notify', True))
    assert fix is not None
    assert q.get_task(fix).context['prev_task_id'] == 'review'
    assert ('pr_state', False) in calls
    assert all(open_ is False for _, open_ in calls), calls


# ── review c7615047344: no SHARED lock across the precheck's Python work ──


def _bulk(q, n, pad):
    blob = 'x' * pad
    conn = sqlite3.connect(q.db_path)
    conn.executemany(
        "INSERT INTO tasks (task_id, task_type, description, context, status, created_at, "
        "project, receipt_id) VALUES (?, 'implement', 'd', ?, 'completed', ?, 'agent_crew', ?)",
        [(f'bulk-{i}', json.dumps({'issue': 5000 + i, 'pad': blob}), float(i), f'r-{i}')
         for i in range(n)])
    conn.commit()
    conn.close()


def _other_writer_commit(q):
    """A writer that already holds RESERVED commits with no busy wait at all."""
    other = sqlite3.connect(q.db_path, timeout=0)
    try:
        other.execute('BEGIN IMMEDIATE')
        other.execute("INSERT INTO task_exec_events (task_id, event, at, fields) "
                      "VALUES ('elsewhere', 'probe', 0, '{}')")
        other.execute('COMMIT')
        return 'committed'
    except sqlite3.OperationalError as exc:
        return str(exc)
    finally:
        other.close()


def test_other_writer_commits_while_the_precheck_computes(q, trace, monkeypatch):
    """DELETE journal: a reader's SHARED lock blocks another writer's COMMIT.

    Pause the precheck inside its lineage computation (pure Python, between
    SQL statements) and let an unrelated writer commit with timeout=0. With
    a read transaction spanning the precheck, that COMMIT gets
    ``database is locked``.
    """
    from agent_crew import lineage_human_gate as gate
    exhausted(q)
    conn = sqlite3.connect(q.db_path)
    # #1410: the queue opens WAL, where readers never block writers. Force the
    # rollback journal back so this still pins the worst case it was written for.
    assert conn.execute('PRAGMA journal_mode=DELETE').fetchone()[0] == 'delete'
    conn.close()
    real = gate.admit_lineage_extra_round
    outcome = []

    def paused(*args, **kwargs):
        result = real(*args, **kwargs)
        if not outcome:
            outcome.append(_other_writer_commit(q))
        return result

    monkeypatch.setattr(gate, 'admit_lineage_extra_round', paused)
    trace.statements.clear()
    assert q.enqueue(extra('extra1')) == 'extra1'
    assert outcome == ['committed']
    # The intervening commit made the first snapshot stale. It is decided
    # again outside the lock, not by re-scanning the project under it.
    assert not any(PROJECT_READ in s for s in locked_statements(trace))


def test_large_fixture_intervening_write_is_not_rescanned_under_the_lock(q, trace, monkeypatch):
    """5,000 rows x 20 KB with a commit landing after the first snapshot."""
    exhausted(q)
    _bulk(q, 5000, 20_000)
    precheck = TaskQueue._admission_precheck
    calls = []

    def intervening(self, *args, **kwargs):
        snapshot = precheck(self, *args, **kwargs)
        calls.append(1)
        if len(calls) == 1:
            assert _other_writer_commit(q) == 'committed'
        return snapshot

    monkeypatch.setattr(TaskQueue, '_admission_precheck', intervening)
    trace.statements.clear()
    assert q.enqueue(extra('extra1')) == 'extra1'
    assert len(calls) == 2
    locked = locked_statements(trace)
    assert not any(PROJECT_READ in s for s in locked)
    assert not any('json_extract(context' in s for s in locked)


def test_data_version_sees_another_connections_commit_without_a_transaction(tmp_path):
    path = str(tmp_path / 'v.db')
    a = sqlite3.connect(path)
    a.execute('CREATE TABLE t (x)')
    a.commit()
    before = a.execute('PRAGMA data_version').fetchone()[0]
    assert a.execute('PRAGMA data_version').fetchone()[0] == before
    b = sqlite3.connect(path)
    b.execute('INSERT INTO t VALUES (1)')
    b.commit()
    b.close()
    assert a.execute('PRAGMA data_version').fetchone()[0] != before
    a.close()


def test_refusal_read_across_a_commit_is_decided_again(q, monkeypatch):
    """A refusal is raised only from reads no other commit landed between."""
    q.enqueue(TaskRequest(task_id='taken', task_type='discuss', description='first',
                          project='agent_crew', context={'risk_tier': 1}))
    real = TaskQueue._stop_state_readonly
    seen = []

    def committing(self, conn):
        state = real(self, conn)
        seen.append(1)
        if len(seen) == 1:
            assert _other_writer_commit(q) == 'committed'
        return state

    monkeypatch.setattr(TaskQueue, '_stop_state_readonly', committing)
    with pytest.raises(TaskAlreadyExistsError) as e:
        q.enqueue(TaskRequest(task_id='taken', task_type='discuss', description='again',
                              project='agent_crew', context={'risk_tier': 1}))
    assert e.value.status == 'pending'
    assert len(seen) == 2
