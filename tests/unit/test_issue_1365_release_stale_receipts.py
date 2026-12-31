"""#1365: refused enqueues' orphan ISSUED receipts do not block an extra-round release.

The lineage gate issues a receipt before it refuses, so every refused attempt
under a task_id leaves one ISSUED receipt (seq 0, attempt 1, no nonces). Release
keys on the live row's receipt; only that exact stale shape is ignored.
"""
import json
import runpy
import sys
from pathlib import Path

import pytest

from tests.unit.test_issue_1081cr_lineage_admission import (
    q, task, review, refuse, extra, denied,
)

ROOT = Path(__file__).resolve().parents[2]
NAME = 'fix-1250-xr2-gm'


def releases(q):
    return [e for e in q.get_exec_state('root')['events']
            if e['event'] == 'lineage_extra_round_released']


def receipts(q, name=NAME):
    with q._connect() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM authorization_receipts WHERE task_id=? ORDER BY row_id", (name,))]


def live_receipt(q, name=NAME):
    with q._connect() as conn:
        return conn.execute("SELECT receipt_id FROM tasks WHERE task_id=?", (name,)).fetchone()[0]


def admitted_after_refusals(q, refusals=7):
    """The live shape: ``refusals`` refused enqueues, then one admitted row."""
    q.enqueue(task('root'))
    review(q, 'root')
    for _ in range(refusals):
        denied(q, extra(NAME), 'durable_refusal_required')
    refuse(q, 'review')
    assert q.enqueue(extra(NAME)) == NAME
    rows = receipts(q)
    live = live_receipt(q)
    stale = [r for r in rows if r['receipt_id'] != live]
    assert len(stale) == refusals
    assert all(r['state'] == 'ISSUED' and r['seq'] == 0 and r['attempt'] == 1
               and json.loads(r['dispatch_nonces']) == [] for r in stale)
    assert q.park_pool_hold(NAME, reason='held')
    assert q.get_task(NAME).status == 'waiting_pool'
    return stale


def append_receipt(q, source, **changes):
    """Append one receipt row derived from ``source`` (receipts are append-only)."""
    with q._connect() as conn:
        cols = [c[1] for c in conn.execute('PRAGMA table_info(authorization_receipts)')
                if c[1] != 'row_id']
        values = {**{c: source[c] for c in cols}, **changes}
        conn.execute(f"INSERT INTO authorization_receipts ({','.join(cols)}) "
                     f"VALUES ({','.join('?' * len(cols))})", [values[c] for c in cols])


def test_live_shape_cancel_from_waiting_pool_releases(q):
    admitted_after_refusals(q)
    assert q.cancel_with_binding(NAME)[0]
    assert len(releases(q)) == 1
    assert [r['state'] for r in receipts(q) if r['receipt_id'] == live_receipt(q)] == [
        'ISSUED', 'QUEUED', 'REVOKED']
    assert q.enqueue(extra('fix-1250-xr2-cl')) == 'fix-1250-xr2-cl'


def test_already_cancelled_row_releases_through_backfill_script(q, monkeypatch, tmp_db, capsys):
    admitted_after_refusals(q)
    # Reproduce the live cancel recorded before this fix: no release written.
    with monkeypatch.context() as patch:
        patch.setattr(q, '_extra_round_release_evidence_on', lambda *a, **k: None)
        assert q.cancel_with_binding(NAME)[0]
    assert not releases(q)
    denied(q, extra('fix-1250-xr2-cl'), 'review_already_used')
    def run():
        monkeypatch.setattr(sys, 'argv', ['backfill_1216.py', tmp_db, NAME, '--release'])
        runpy.run_path(str(ROOT / 'scripts/lineage/backfill_1216.py'), run_name='__main__')
        return json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert run() == {'task_id': NAME, 'released': True, 'status': 'cancelled'}
    assert len(releases(q)) == 1
    assert run()['released'] is False
    assert len(releases(q)) == 1
    assert q.enqueue(extra('fix-1250-xr2-cl')) == 'fix-1250-xr2-cl'


def test_backfill_refuses_a_cancelled_but_dispatched_row(q):
    admitted_after_refusals(q)
    q.record_exec_event(NAME, 'dispatched', channel='codex_exec')
    assert q.cancel_with_binding(NAME)[0]
    assert not releases(q)
    assert not q.cancel_with_binding(NAME, release_backfill=True)[0]
    assert not releases(q)


def test_backfill_refuses_an_active_row(q):
    admitted_after_refusals(q)
    assert not q.cancel_with_binding(NAME, release_backfill=True)[0]
    assert q.get_task(NAME).status == 'waiting_pool'
    assert not releases(q)


@pytest.mark.parametrize('mutation', ['stale_queued', 'stale_nonces', 'stale_nonce_row',
                                      'stale_attempt_2'])
def test_used_stale_receipt_vetoes_release(q, mutation):
    stale = admitted_after_refusals(q, refusals=2)[0]
    if mutation == 'stale_queued':
        append_receipt(q, stale, seq=1, state='QUEUED')
    elif mutation == 'stale_nonces':
        append_receipt(q, stale, seq=1, state='ISSUED', dispatch_nonces=json.dumps(['n1']))
    elif mutation == 'stale_attempt_2':
        append_receipt(q, stale, seq=1, state='ISSUED', attempt=2)
    else:
        with q._connect() as conn:
            conn.execute("INSERT INTO dispatch_nonces (nonce, receipt_id, attempt, issued_at) "
                         "VALUES ('n1', ?, 1, '2026-12-20T00:00:00Z')", (stale['receipt_id'],))
    assert q.cancel_with_binding(NAME)[0]
    assert not releases(q)
    assert not q.cancel_with_binding(NAME, release_backfill=True)[0]
    assert not releases(q)


def test_live_receipt_nonce_still_vetoes_release(q):
    admitted_after_refusals(q, refusals=2)
    with q._connect() as conn:
        conn.execute("INSERT INTO dispatch_nonces (nonce, receipt_id, attempt, issued_at) "
                     "VALUES ('n1', ?, 1, '2026-12-20T00:00:00Z')", (live_receipt(q),))
    assert q.cancel_with_binding(NAME)[0]
    assert not releases(q)


def test_replacement_admission_never_releases_with_stale_receipts(q):
    stale = admitted_after_refusals(q, refusals=2)[0]
    assert q.cancel_with_binding(NAME)[0]
    assert len(releases(q)) == 1
    assert q.enqueue(extra('replacement', agent_override='codex')) == 'replacement'
    # A refused attempt's orphan receipt under the replacement's task_id.
    append_receipt(q, stale, task_id='replacement', receipt_id='orphan-replacement')
    with q._connect() as conn:
        admission = json.loads(conn.execute(
            "SELECT fields FROM task_exec_events WHERE event='lineage_extra_round_admitted' "
            "AND json_extract(fields, '$.admitted_task_id')='replacement'").fetchone()[0])
    assert admission.get('replaces_admission_event_id') is not None
    assert q.cancel_with_binding('replacement')[0]
    assert not q.cancel_with_binding('replacement', release_backfill=True)[0]
    assert len(releases(q)) == 1


# Review r0 of PR #1366: event 16565 is a signed named_post_spawn replacement of a
# dispatched-and-failed attempt. Its release must let one freshly authorized
# replacement of the same target in, and only one.
def named_replacement(name):
    from tests.unit.test_issue_1296_successor_identity import GRANT
    grant = dict(GRANT, authorizer='agent_crew', replaces_task_id='xr1')
    return task(name, prev_task_id='review', technical_extra_round=grant,
                capability_id='lineage_design_round', replaces_task_id='xr1')


def signed_for(q, tmp_path, name):
    from tests.unit.test_issue_1081cr_lineage_admission import REPO, signed_queue
    binding = ('replace', REPO, '1081', 'root', 'review', '7207904048', 'xr1', name)
    (tmp_path / name).mkdir(exist_ok=True)
    return signed_queue(q, tmp_path / name, binding=binding, principals=['agent_crew'])


def test_released_named_replacement_admits_one_fresh_signed_retry(q, monkeypatch, tmp_path):
    from agent_crew.lineage_human_gate import LineageHumanGateError
    from agent_crew.queue import AdmissionRefused
    from tests.unit.test_issue_1296_successor_identity import failed_child
    monkeypatch.setattr('agent_crew.github.pr_has_comment_containing', lambda *a, **kw: False)
    failed_child(q, monkeypatch)
    gm = 'fix-1250-xr2-gm'
    # Refused attempts first: each leaves an orphan ISSUED receipt (the live shape).
    for _ in range(3):
        with pytest.raises(LineageHumanGateError):
            q.enqueue(named_replacement(gm))
    assert signed_for(q, tmp_path, gm).enqueue(named_replacement(gm)) == gm
    assert len({r['receipt_id'] for r in receipts(q, gm)}) == 4
    assert q.park_pool_hold(gm, reason='held')
    assert q.cancel_with_binding(gm)[0]
    assert len(releases(q)) == 1

    cl = 'fix-1250-xr2-cl'
    assert signed_for(q, tmp_path, cl).enqueue(named_replacement(cl)) == cl
    # The released decision stays spent ...
    with pytest.raises((LineageHumanGateError, AdmissionRefused)):
        signed_for(q, tmp_path, gm).enqueue(named_replacement(gm))
    # ... and the live replacement closes the target to any further retry.
    third = 'fix-1250-xr2-third'
    with pytest.raises(AdmissionRefused):
        signed_for(q, tmp_path, third).enqueue(named_replacement(third))
    # The lineage gate's own reason, ahead of signature verification:
    with pytest.raises(LineageHumanGateError, match='replaces_task_id_already_used'):
        q.enqueue(named_replacement(third))
    with pytest.raises(LineageHumanGateError, match='review_already_used'):
        q.enqueue(extra('plain-retry'))
