"""#1290: retire an abandoned failed correction whose PRs are all closed unmerged.

Covers:
- github.pr_closure_metadata single-snapshot validation and fail-closed behavior
- athena #878 shape: pre-intent request_changes on closed-unmerged PR #919 blocks a
  new admitted intent with UNKNOWN_LINEAGE:correction_intent_unresolved before
  retirement, and admits after retirement (idempotent per-root lineage_retired row)
- athena #1362 shape: pre-intent failed test with no receipt scope on closed PR #1351
  blocks a new admitted op with UNKNOWN_LINEAGE:admitted_authority_scope before
  retirement, and admits after retirement
- Failure cases:
  1. Open-PR (single or multi-PR) or merged-PR or active lineage cannot be retired
     and continues blocking.
  2. Retired lineage cap history (fix rounds, extra-round grants, durable refusals)
     never leaks into a new intent.
  3. Retired root reappearing through superseded_by (either existing edge or new
     superseding root declaration) fails closed.
  4. Same-PR request (and prev_task_id / lineage_root_task_id / own work_intent)
     still binds to the failed lineage unchanged; owner/canary HOLD still blocks.
  5. GitHub closed-state lookup failure / unknown / incomplete metadata fails closed
     without writing any retirement row.
- Corrupt lineage_retired rows fail closed.
- Lock discipline (#1194): pr_closure_metadata never runs inside BEGIN IMMEDIATE,
  and admission after retirement performs zero GitHub lookups.
- HTTP endpoint POST /lineages/{task_id}/retire.
"""
import json
import subprocess
import time

import pytest
from fastapi.testclient import TestClient

from agent_crew import github, lineage_human_gate as gate
from agent_crew.lineage_human_gate import LINEAGE_RETIRED_EVENT, LineageHumanGateError
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue

from tests.unit.test_issue_1081cr_lineage_admission import (  # noqa: F401
    RCA, REPO, denied, extra, finish, q, refuse, review, task,
)
from tests.unit.test_issue_1194_lock_hold_r2 import begins, trace  # noqa: F401


ATHENA_REPO = 'truhojunbot-tech/athena'
CLOSED_AT = '2026-12-03T12:00:00Z'
CLOSED_AT_2 = '2026-12-17T10:15:00Z'
HEAD_A = 'a' * 40


def _closed_unmerged(closed_at=CLOSED_AT):
    return {'state': 'closed', 'merged': False, 'closed_at': closed_at}


def _open_pr():
    return {'state': 'open', 'merged': False, 'closed_at': None}


def _merged_pr(closed_at=CLOSED_AT):
    return {'state': 'merged', 'merged': True, 'closed_at': closed_at}


def _unknown_closure():
    return {'state': 'unknown', 'merged': None, 'closed_at': None}


def _mock_closure(monkeypatch, records):
    calls = []

    def fake_pr_closure_metadata(pr_number, repo=None, timeout=20.0, cwd=None):
        calls.append((repo, int(pr_number)))
        value = records.get((repo, int(pr_number)), _unknown_closure())
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(github, 'pr_closure_metadata', fake_pr_closure_metadata)
    return calls


def _make_task(name, kind='implement', *, repo=ATHENA_REPO, issue=878,
               pr_number=919, project='agent_crew', **context):
    ctx = {'repo': repo, 'issue': issue, 'risk_tier': 1, 'crew_run_branch': True,
           'fix_round_grant': 0, **context}
    if pr_number is not None and 'pr_number' not in context:
        ctx['pr_number'] = pr_number
    return TaskRequest(
        task_id=name, task_type=kind, description='bounded fix',
        project=project, branch=f'agent/{name}',
        pr_number=pr_number, context=ctx,
    )


def _complete(q, name, *, pr_number=919, verdict=None, status='completed'):
    findings = ['HIGH src/x.py:1 - finding'] if verdict == 'request_changes' else []
    q.submit_result(name, TaskResult(
        task_id=name, status=status, summary='result',
        pr_number=pr_number, verdict=verdict, findings=findings,
    ))


def _extra_for(name, *, parent, pr_number, finding, issue=1081, repo=REPO, **context):
    from agent_crew.lineage_human_gate import _finding_id
    rca = {**RCA, 'finding': _finding_id(finding) or finding, 'evidence_ref': parent}
    grant = {
        'grant_kind': 'technical_extra_round',
        'authority_version': '405-v1.1',
        'issue': f'{repo}#{issue}',
        'finding': finding,
        'authorizer': 'coordinator',
        'source': 'owner:17253',
        'failure_rca': rca,
    }
    return task(name, prev_task_id=parent, pr_number=pr_number,
                technical_extra_round=grant, **context)


def _admit_intent(q, op_id, *, repo=ATHENA_REPO, issue=878, ids=(), project='agent_crew'):
    record = dict(
        external_operation_id=op_id, project=project, repo=repo,
        issue=issue, coordinator_identity='coordinator', coordinator_session='session',
        priority=1, risk_tier=1, execution_slo_s=300,
    )
    with q._connect() as conn:
        q._insert_work_intent_on(conn, record, None, 1)
        for node in ids:
            q._bind_work_intent_on(conn, op_id, node, 2, project=project)


def _retirement_events(q, task_id=None):
    with q._connect() as conn:
        if task_id is None:
            rows = conn.execute(
                "SELECT event_id, task_id, at, fields FROM task_exec_events "
                "WHERE event=? ORDER BY event_id", (LINEAGE_RETIRED_EVENT,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT event_id, task_id, at, fields FROM task_exec_events "
                "WHERE task_id=? AND event=? ORDER BY event_id",
                (task_id, LINEAGE_RETIRED_EVENT),
            ).fetchall()
    return [(r['task_id'], json.loads(r['fields'])) for r in rows]


# ── github.pr_closure_metadata unit tests ────────────────────────────────────


def test_pr_closure_metadata_verified_closed_unmerged(monkeypatch):
    payload = {
        'number': 919,
        'state': 'closed',
        'merged': False,
        'merged_at': None,
        'closed_at': CLOSED_AT,
        'head': {'sha': HEAD_A},
    }
    monkeypatch.setattr(github, 'check_gh_installed', lambda: True)
    monkeypatch.setattr(
        subprocess, 'run',
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, json.dumps(payload), ''),
    )
    assert github.pr_closure_metadata(919, repo=ATHENA_REPO) == _closed_unmerged(CLOSED_AT)


def test_pr_closure_metadata_open_and_merged(monkeypatch):
    monkeypatch.setattr(github, 'check_gh_installed', lambda: True)
    open_payload = {'number': 919, 'state': 'open', 'merged': False, 'merged_at': None, 'closed_at': None}
    monkeypatch.setattr(
        subprocess, 'run',
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, json.dumps(open_payload), ''),
    )
    assert github.pr_closure_metadata(919, repo=ATHENA_REPO) == _open_pr()

    merged_payload = {
        'number': 919, 'state': 'closed', 'merged': True,
        'merged_at': CLOSED_AT, 'closed_at': CLOSED_AT,
    }
    monkeypatch.setattr(
        subprocess, 'run',
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, json.dumps(merged_payload), ''),
    )
    assert github.pr_closure_metadata(919, repo=ATHENA_REPO) == _merged_pr(CLOSED_AT)


@pytest.mark.parametrize('payload', [
    {'number': 919, 'state': 'closed', 'merged': None, 'merged_at': None, 'closed_at': CLOSED_AT},
    {'number': 919, 'state': 'closed', 'merged': False, 'merged_at': None, 'closed_at': None},
    {'number': 919, 'state': 'closed', 'merged': False, 'merged_at': None, 'closed_at': '2026-12-03T12:00:00'},
    {'number': 919, 'state': 'closed', 'merged': False, 'merged_at': CLOSED_AT, 'closed_at': CLOSED_AT},
    {'number': 919, 'state': 'open', 'merged': False, 'merged_at': None, 'closed_at': CLOSED_AT},
    {'number': 999, 'state': 'closed', 'merged': False, 'merged_at': None, 'closed_at': CLOSED_AT},
])
def test_pr_closure_metadata_fails_closed_on_incomplete_or_contradictory_payload(monkeypatch, payload):
    monkeypatch.setattr(github, 'check_gh_installed', lambda: True)
    monkeypatch.setattr(
        subprocess, 'run',
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, json.dumps(payload), ''),
    )
    assert github.pr_closure_metadata(919, repo=ATHENA_REPO) == _unknown_closure()


def test_pr_closure_metadata_fails_closed_on_gh_error(monkeypatch):
    monkeypatch.setattr(github, 'check_gh_installed', lambda: True)
    monkeypatch.setattr(
        subprocess, 'run',
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 1, '', 'API rate limit'),
    )
    assert github.pr_closure_metadata(919, repo=ATHENA_REPO) == _unknown_closure()

    def boom(*a, **kw):
        raise subprocess.TimeoutExpired(cmd='gh', timeout=5)

    monkeypatch.setattr(subprocess, 'run', boom)
    assert github.pr_closure_metadata(919, repo=ATHENA_REPO) == _unknown_closure()


# ── Live hit shapes: athena #878 and athena #1362 ────────────────────────────


def test_athena_878_shape_refused_before_retirement_admitted_after(q, monkeypatch):
    """Pre-intent request_changes on closed-unmerged PR #919 blocks new admitted
    intent with correction_intent_unresolved before retirement, and admits after."""
    root_id = 'impl-athena878-r15-book-journal-detector-gm'
    rev_id = 'review-impl-athena878-r15-book-journal-detector-gm-r0'
    q.enqueue(_make_task(root_id, repo=ATHENA_REPO, issue=878, pr_number=919))
    _complete(q, root_id, pr_number=919)
    q.enqueue(_make_task(rev_id, 'review', repo=ATHENA_REPO, issue=878,
                         pr_number=919, prev_task_id=root_id))
    _complete(q, rev_id, pr_number=919, verdict='request_changes')

    _admit_intent(q, 'athena1:7812030706', repo=ATHENA_REPO, issue=878)
    new_req = _make_task(
        'fix-athena878-1345-adapt-1338-guard-gemini',
        repo=ATHENA_REPO, issue=878, pr_number=None,
        external_operation_id='athena1:7812030706',
        changed_paths=['tests/fixtures/guard.json'],
    )
    # Before retirement: refused with correction_intent_unresolved.
    denied(q, new_req, 'UNKNOWN_LINEAGE:correction_intent_unresolved')

    # Retire by naming the blocking review task (resolves to the per-root event).
    calls = _mock_closure(monkeypatch, {(ATHENA_REPO, 919): _closed_unmerged(CLOSED_AT)})
    res = q.retire_closed_lineage(rev_id, authority='alfred', reason='PR #919 closed unmerged')
    assert res['root_task_id'] == root_id
    assert res['retired'] is True
    assert res['already_retired'] is False
    assert res['pr_number'] == 919
    assert res['closed_at'] == CLOSED_AT
    assert res['merged'] is False
    assert calls == [(ATHENA_REPO, 919)]

    events = _retirement_events(q, root_id)
    assert len(events) == 1
    assert events[0][0] == root_id
    assert events[0][1]['pr_number'] == 919
    assert events[0][1]['closed_at'] == CLOSED_AT
    assert events[0][1]['merged'] is False

    # Idempotent: second retirement writes no second row and makes no GitHub call.
    res2 = q.retire_closed_lineage(root_id, authority='alfred')
    assert res2['root_task_id'] == root_id
    assert res2['retired'] is False
    assert res2['already_retired'] is True
    assert len(_retirement_events(q, root_id)) == 1
    assert calls == [(ATHENA_REPO, 919)]

    # After retirement: admitted with zero GitHub lookups at enqueue.
    assert q.enqueue(new_req) == 'fix-athena878-1345-adapt-1338-guard-gemini'
    assert calls == [(ATHENA_REPO, 919)]


def test_athena_1362_shape_admitted_authority_scope_before_retirement_admitted_after(q, monkeypatch):
    """Pre-intent failed test with no receipt scope on closed PR #1351 blocks a new
    admitted op with admitted_authority_scope before retirement, and admits after."""
    root_id = 'fix-athena1238-g3-1351-adapt-main-gemini'
    test_id = 'test-review-fix-athena1238-g3-1351-adapt-main-gemini-cl-6cd07eec'
    q.enqueue(_make_task(root_id, repo=ATHENA_REPO, issue=1362, pr_number=1351))
    _complete(q, root_id, pr_number=1351)
    q.enqueue(_make_task(test_id, 'test', repo=ATHENA_REPO, issue=1362,
                         pr_number=None, prev_task_id=root_id))
    _complete(q, test_id, pr_number=None, status='failed')

    _admit_intent(q, 'athena1:7826000001', repo=ATHENA_REPO, issue=1362)
    # New admitted op with no changed_paths / no pr_number -> receipt records only
    # task://<id>, so _receipt_scope() is None -> admitted_authority_scope before retire.
    new_req = _make_task(
        'impl-athena1362-fresh-root-gm',
        repo=ATHENA_REPO, issue=1362, pr_number=None,
        external_operation_id='athena1:7826000001',
    )
    denied(q, new_req, 'UNKNOWN_LINEAGE:admitted_authority_scope')

    calls = _mock_closure(monkeypatch, {(ATHENA_REPO, 1351): _closed_unmerged(CLOSED_AT_2)})
    res = q.retire_closed_lineage(test_id)
    assert res['root_task_id'] == root_id
    assert res['retired'] is True
    assert res['pr_number'] == 1351
    assert res['closed_at'] == CLOSED_AT_2
    assert res['merged'] is False
    assert calls == [(ATHENA_REPO, 1351)]

    # Admitted after retirement.
    assert q.enqueue(new_req) == 'impl-athena1362-fresh-root-gm'


def test_unbound_fresh_root_work_intent_unresolved_before_retirement_admitted_after(q, monkeypatch):
    """Retired lineage is also skipped before UNKNOWN_LINEAGE:work_intent_unresolved."""
    q.enqueue(_make_task('root-u', repo=ATHENA_REPO, issue=879, pr_number=921))
    _complete(q, 'root-u', pr_number=921)
    q.enqueue(_make_task('rev-u', 'review', repo=ATHENA_REPO, issue=879,
                         pr_number=921, prev_task_id='root-u'))
    _complete(q, 'rev-u', pr_number=921, verdict='request_changes')

    fresh = _make_task('fresh-u', repo=ATHENA_REPO, issue=879, pr_number=None)
    denied(q, fresh, 'UNKNOWN_LINEAGE:work_intent_unresolved')

    _mock_closure(monkeypatch, {(ATHENA_REPO, 921): _closed_unmerged(CLOSED_AT)})
    assert q.retire_closed_lineage('root-u')['retired'] is True
    assert q.enqueue(fresh) == 'fresh-u'


# ── Failure Case 1: Open PR / Merged PR / Active lineage MUST NOT be retired ─


def test_open_pr_failed_correction_cannot_be_retired_and_stays_refused(q, monkeypatch):
    q.enqueue(_make_task('root-open', repo=ATHENA_REPO, issue=880, pr_number=930))
    _complete(q, 'root-open', pr_number=930)
    q.enqueue(_make_task('rev-open', 'review', repo=ATHENA_REPO, issue=880,
                         pr_number=930, prev_task_id='root-open'))
    _complete(q, 'rev-open', pr_number=930, verdict='request_changes')

    _mock_closure(monkeypatch, {(ATHENA_REPO, 930): _open_pr()})
    with pytest.raises(LineageHumanGateError) as exc:
        q.retire_closed_lineage('root-open')
    assert exc.value.reason == 'retirement_pr_open:930'
    assert _retirement_events(q) == []

    _admit_intent(q, 'op-open-test', repo=ATHENA_REPO, issue=880)
    new_req = _make_task(
        'new-after-open', repo=ATHENA_REPO, issue=880, pr_number=None,
        external_operation_id='op-open-test', changed_paths=['src/a.py'],
    )
    denied(q, new_req, 'UNKNOWN_LINEAGE:correction_intent_unresolved')


def test_multi_pr_lineage_requires_all_prs_closed_unmerged(q, monkeypatch):
    q.enqueue(_make_task('root-multi', repo=ATHENA_REPO, issue=881, pr_number=931))
    _complete(q, 'root-multi', pr_number=931)
    q.enqueue(_make_task('rev-multi', 'review', repo=ATHENA_REPO, issue=881,
                         pr_number=931, prev_task_id='root-multi'))
    _complete(q, 'rev-multi', pr_number=931, verdict='request_changes')
    q.enqueue(_make_task('fix-multi', 'implement', repo=ATHENA_REPO, issue=881,
                         pr_number=932, prev_task_id='rev-multi', fix_round=1))
    _complete(q, 'fix-multi', pr_number=932)

    # PR #931 closed unmerged, PR #932 STILL OPEN -> must NOT retire.
    _mock_closure(monkeypatch, {
        (ATHENA_REPO, 931): _closed_unmerged(CLOSED_AT),
        (ATHENA_REPO, 932): _open_pr(),
    })
    with pytest.raises(LineageHumanGateError) as exc:
        q.retire_closed_lineage('root-multi')
    assert exc.value.reason == 'retirement_pr_open:932'
    assert _retirement_events(q) == []

    # Once BOTH #931 and #932 are verified closed unmerged -> retires and admits new root.
    _mock_closure(monkeypatch, {
        (ATHENA_REPO, 931): _closed_unmerged(CLOSED_AT),
        (ATHENA_REPO, 932): _closed_unmerged(CLOSED_AT_2),
    })
    res = q.retire_closed_lineage('root-multi')
    assert res['retired'] is True
    assert [p['pr_number'] for p in res['prs']] == [931, 932]
    assert q.enqueue(_make_task('new-after-multi', repo=ATHENA_REPO, issue=881, pr_number=None)) == 'new-after-multi'


def test_merged_pr_and_active_task_cannot_be_retired(q, monkeypatch):
    q.enqueue(_make_task('root-m', repo=ATHENA_REPO, issue=882, pr_number=933))
    _complete(q, 'root-m', pr_number=933)
    _mock_closure(monkeypatch, {(ATHENA_REPO, 933): _merged_pr(CLOSED_AT)})
    with pytest.raises(LineageHumanGateError) as exc:
        q.retire_closed_lineage('root-m')
    assert exc.value.reason == 'retirement_pr_merged:933'
    assert _retirement_events(q) == []

    # Active (pending/in_progress) task in lineage cannot be retired even if PR is closed.
    q.enqueue(_make_task('root-act', repo=ATHENA_REPO, issue=883, pr_number=934))
    _mock_closure(monkeypatch, {(ATHENA_REPO, 934): _closed_unmerged(CLOSED_AT)})
    with pytest.raises(LineageHumanGateError) as exc:
        q.retire_closed_lineage('root-act')
    assert exc.value.reason == 'retirement_lineage_active'
    assert _retirement_events(q) == []


def test_uncovered_new_pr_added_after_retirement_fails_closed(q, monkeypatch):
    """If a lineage only retired PR #935 and later gains PR #936, the gate fails closed."""
    q.enqueue(_make_task('root-cov', repo=ATHENA_REPO, issue=884, pr_number=935))
    _complete(q, 'root-cov', pr_number=935)
    q.enqueue(_make_task('rev-cov', 'review', repo=ATHENA_REPO, issue=884,
                         pr_number=935, prev_task_id='root-cov'))
    _complete(q, 'rev-cov', pr_number=935, verdict='request_changes')
    _mock_closure(monkeypatch, {(ATHENA_REPO, 935): _closed_unmerged(CLOSED_AT)})
    assert q.retire_closed_lineage('root-cov')['retired'] is True

    # Another task linked to root-cov introduces unretired PR #936.
    q.enqueue(_make_task('fix-cov', 'implement', repo=ATHENA_REPO, issue=884,
                         pr_number=936, prev_task_id='rev-cov', fix_round=1))
    _complete(q, 'fix-cov', pr_number=936)

    denied(
        q,
        _make_task('new-after-partial', repo=ATHENA_REPO, issue=884, pr_number=None),
        'UNKNOWN_LINEAGE:work_intent_unresolved',
    )


# ── Failure Case 2: Retired lineage's cap history MUST NOT leak ──────────────


def test_retired_lineage_cap_history_does_not_leak_into_new_intent(q, monkeypatch):
    """Exhausted + 2 extra rounds on retired R1 must not leak into new intent R2."""
    q.enqueue(task('root-old'))
    _complete(q, 'root-old', pr_number=1090)
    q.enqueue(task('rev-old-0', 'review', prev_task_id='root-old'))
    _complete(q, 'rev-old-0', pr_number=1090, verdict='request_changes')
    refuse(q, 'rev-old-0')
    assert q.enqueue(_extra_for('old-extra1', parent='rev-old-0', pr_number=1090, finding='c7207904048')) == 'old-extra1'
    _complete(q, 'old-extra1', pr_number=1090)
    q.enqueue(task('rev-old-1', 'review', prev_task_id='old-extra1'))
    _complete(q, 'rev-old-1', pr_number=1090, verdict='request_changes')
    refuse(q, 'rev-old-1')
    assert q.enqueue(_extra_for('old-extra2', parent='rev-old-1', pr_number=1090, finding='c7207904049')) == 'old-extra2'
    _complete(q, 'old-extra2', pr_number=1090)
    q.enqueue(task('rev-old-2', 'review', prev_task_id='old-extra2'))
    _complete(q, 'rev-old-2', pr_number=1090, verdict='request_changes')
    refuse(q, 'rev-old-2')
    # Old lineage is completely exhausted (2 extra rounds used).
    denied(q, _extra_for('old-extra3', parent='rev-old-2', pr_number=1090, finding='c7207904050'), 'extra_rounds_exhausted')

    _mock_closure(monkeypatch, {(REPO, 1090): _closed_unmerged(CLOSED_AT)})
    assert q.retire_closed_lineage('root-old')['retired'] is True

    # New intent starts fresh root R2 on same (REPO, 1081).
    _admit_intent(q, 'op-fresh-cap', repo=REPO, issue=1081)
    r2 = task('root-new', pr_number=None, external_operation_id='op-fresh-cap',
              changed_paths=['src/agent_crew/new_feature.py'])
    r2.context.pop('pr_number', None)
    assert q.enqueue(r2) == 'root-new'
    stored_r2 = q.get_task('root-new')
    assert not stored_r2.context.get('lineage_root_task_id')
    assert 'cap_inherited_from' not in stored_r2.context
    _complete(q, 'root-new', pr_number=2090)

    # R2 reaches its own cap on PR 2090 and STILL gets its full 2 fresh extra rounds!
    q.enqueue(task('rev-new-0', 'review', prev_task_id='root-new', pr_number=2090))
    _complete(q, 'rev-new-0', pr_number=2090, verdict='request_changes')
    refuse(q, 'rev-new-0')
    assert q.enqueue(_extra_for('new-extra1', parent='rev-new-0', pr_number=2090, finding='c8207904001')) == 'new-extra1'
    _complete(q, 'new-extra1', pr_number=2090)
    q.enqueue(task('rev-new-1', 'review', prev_task_id='new-extra1', pr_number=2090))
    _complete(q, 'rev-new-1', pr_number=2090, verdict='request_changes')
    refuse(q, 'rev-new-1')
    assert q.enqueue(_extra_for('new-extra2', parent='rev-new-1', pr_number=2090, finding='c8207904002')) == 'new-extra2'


# ── Failure Case 3: Retired root reappearing through superseded_by ───────────


def test_retired_root_cannot_be_superseded_by_new_root(q, monkeypatch):
    """Declaring supersedes on a retired root must fail closed."""
    q.enqueue(task('root-sup'))
    finish(q, 'root-sup')
    review(q, 'root-sup', 'rev-sup', verdict='request_changes')
    refuse(q, 'rev-sup')

    _mock_closure(monkeypatch, {(REPO, 1090): _closed_unmerged(CLOSED_AT)})
    assert q.retire_closed_lineage('root-sup')['retired'] is True

    superseder = task(
        'superseder-of-retired', pr_number=None,
        supersedes=[{'pr_number': 1090, 'lineage_root_task_id': 'root-sup'}],
        failure_rca={
            **RCA, 'superseded_pr': 1090, 'lineage_root_task_id': 'root-sup',
            'evidence_ref': 'rev-sup',
        },
    )
    superseder.context.pop('pr_number', None)
    denied(q, superseder, 'UNKNOWN_LINEAGE:retired_lineage_superseded')


def test_retired_root_reappearing_in_superseded_by_graph_fails_closed(q, monkeypatch):
    """If a retired root appears in superseded_by (via cap_inherited_from), admission
    must fail closed even with a disjoint-scope intent or landed successor."""
    q.enqueue(task('root-r1'))
    finish(q, 'root-r1')
    review(q, 'root-r1', 'rev-r1', verdict='request_changes')
    refuse(q, 'rev-r1')
    _admit_intent(q, 'intent-r1', repo=REPO, issue=1081, ids=['root-r1'])

    _mock_closure(monkeypatch, {(REPO, 1090): _closed_unmerged(CLOSED_AT)})
    assert q.retire_closed_lineage('root-r1')['retired'] is True

    # Introduce a superseding root R2 whose cap_inherited_from names retired root-r1.
    q.enqueue(task('root-r2', pr_number=1091, changed_paths=['src/agent_crew/other.py']))
    _complete(q, 'root-r2', pr_number=1091)
    ctx_r2 = q.get_task('root-r2').context
    ctx_r2['cap_inherited_from'] = {
        'root_task_ids': ['root-r1'],
        'pr_numbers': [1090],
        'fix_rounds': 1,
        'extra_rounds': 0,
        'corrective_rounds': 0,
        'exhausted': True,
    }
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET context=? WHERE task_id='root-r2'", (json.dumps(ctx_r2),))

    # Even a new disjoint-scope intent must fail closed when retired root-r1 reappears in superseded_by.
    _admit_intent(q, 'intent-r3', repo=REPO, issue=1081)
    req = task('new-r3', pr_number=None, external_operation_id='intent-r3',
               changed_paths=['src/agent_crew/completely_disjoint.py'])
    req.context.pop('pr_number', None)
    denied(q, req, 'UNKNOWN_LINEAGE:retired_lineage_superseded')


def test_already_superseded_root_cannot_be_retired(q, monkeypatch):
    """A root that already has a superseding successor in superseded_by cannot be retired."""
    q.enqueue(task('root-s1'))
    finish(q, 'root-s1')
    review(q, 'root-s1', 'rev-s1', verdict='request_changes')
    refuse(q, 'rev-s1')

    superseder = task(
        'root-s2', pr_number=None,
        supersedes=[{'pr_number': 1090, 'lineage_root_task_id': 'root-s1'}],
        failure_rca={
            **RCA, 'superseded_pr': 1090, 'lineage_root_task_id': 'root-s1',
            'evidence_ref': 'rev-s1',
        },
    )
    superseder.context.pop('pr_number', None)
    assert q.enqueue(superseder) == 'root-s2'
    _complete(q, 'root-s2', pr_number=1091)

    _mock_closure(monkeypatch, {(REPO, 1090): _closed_unmerged(CLOSED_AT)})
    with pytest.raises(LineageHumanGateError) as exc:
        q.retire_closed_lineage('root-s1')
    assert exc.value.reason == 'UNKNOWN_LINEAGE:retired_lineage_superseded'
    assert _retirement_events(q) == []


# ── Failure Case 4: Same-PR and bound requests still bind unchanged ──────────


def test_same_pr_and_bound_requests_still_bind_to_retired_lineage(q, monkeypatch):
    """A request on the same PR (or linked via prev/root/own intent) still binds to
    its failed lineage and inherits its cap history after retirement."""
    q.enqueue(task('root-b'))
    finish(q, 'root-b')
    review(q, 'root-b', 'rev-b', verdict='request_changes')
    refuse(q, 'rev-b')
    _admit_intent(q, 'own-intent-b', repo=REPO, issue=1081, ids=['root-b'])

    _mock_closure(monkeypatch, {(REPO, 1090): _closed_unmerged(CLOSED_AT)})
    assert q.retire_closed_lineage('root-b')['retired'] is True

    # 1. Same-PR unlinked request still binds to root-b and hits fix_budget_exhausted.
    denied(q, task('same-pr-unlinked', pr_number=1090), 'fix_budget_exhausted')

    # 2. Same-PR request with a NEW admitted intent still does NOT skip root-b:
    #    - with disjoint changed_paths on PR 1090, still binds via PR -> fix_budget_exhausted
    #    - without changed_paths on PR 1090, overlaps PR scope -> UNKNOWN_LINEAGE:independence_unproven
    _admit_intent(q, 'other-intent-b', repo=REPO, issue=1081)
    denied(
        q,
        task('same-pr-new-intent', pr_number=1090, external_operation_id='other-intent-b',
             changed_paths=['src/agent_crew/unrelated.py']),
        'fix_budget_exhausted',
    )
    denied(
        q,
        _make_task('same-pr-new-intent-field', repo=REPO, issue=1081, pr_number=1090,
                   external_operation_id='other-intent-b'),
        'UNKNOWN_LINEAGE:independence_unproven',
    )

    # 3. Linked via prev_task_id (omitting pr_number) still binds to root-b.
    bound_prev = task('bound-prev-b', prev_task_id='rev-b')
    bound_prev.context.pop('pr_number')
    denied(q, bound_prev, 'fix_budget_exhausted')

    # 4. Linked via lineage_root_task_id (omitting pr_number) still binds to root-b.
    bound_root = task('bound-root-b', lineage_root_task_id='root-b')
    bound_root.context.pop('pr_number')
    denied(q, bound_root, 'fix_budget_exhausted')

    # 5. Bound via root-b's own work_intent still binds to root-b.
    bound_intent = task('bound-intent-b', external_operation_id='own-intent-b')
    bound_intent.context.pop('pr_number')
    denied(q, bound_intent, 'fix_budget_exhausted')

    # 6. Meanwhile, a genuinely unbound new root on the new intent IS admitted.
    fresh = task('fresh-after-retire-b', pr_number=None, external_operation_id='other-intent-b',
                 changed_paths=['src/agent_crew/unrelated.py'])
    fresh.context.pop('pr_number', None)
    assert q.enqueue(fresh) == 'fresh-after-retire-b'


def test_owner_canary_hold_on_retired_lineage_still_refuses_new_root(q, monkeypatch):
    """Issue-wide owner/canary HOLD remains enforced even after lineage retirement."""
    q.enqueue(task('root-hold'))
    finish(q, 'root-hold')
    review(q, 'root-hold', 'rev-hold', verdict='request_changes')
    refuse(q, 'rev-hold')
    now = time.time()
    with q._connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO tokenomics_shadow_receipts (task_id, decision_source, "
            "actual_execution_json, created_at, updated_at, canary_applied, "
            "canary_cea_receipt_id) VALUES (?, 'test', '{}', ?, ?, 1, 'r-hold')",
            ('root-hold', now, now),
        )
    _mock_closure(monkeypatch, {(REPO, 1090): _closed_unmerged(CLOSED_AT)})
    assert q.retire_closed_lineage('root-hold')['retired'] is True

    fresh = task('fresh-under-hold', pr_number=None)
    fresh.context.pop('pr_number', None)
    denied(q, fresh, 'owner_gate:canary_HELD')


# ── Failure Case 5: GitHub lookup fails -> DO NOT retire (fail closed) ───────


@pytest.mark.parametrize('outcome', [
    _unknown_closure(),
    {'state': 'closed', 'merged': False, 'closed_at': None},
    {'state': 'closed', 'merged': None, 'closed_at': CLOSED_AT},
    {'state': 'closed', 'merged': 'false', 'closed_at': CLOSED_AT},
    TimeoutError('gh timeout'),
    OSError('gh missing'),
])
def test_github_lookup_failure_does_not_retire_and_fails_closed(q, monkeypatch, outcome):
    q.enqueue(_make_task('root-err', repo=ATHENA_REPO, issue=890, pr_number=940))
    _complete(q, 'root-err', pr_number=940)
    q.enqueue(_make_task('rev-err', 'review', repo=ATHENA_REPO, issue=890,
                         pr_number=940, prev_task_id='root-err'))
    _complete(q, 'rev-err', pr_number=940, verdict='request_changes')

    _mock_closure(monkeypatch, {(ATHENA_REPO, 940): outcome})
    with pytest.raises(LineageHumanGateError) as exc:
        q.retire_closed_lineage('root-err')
    assert exc.value.reason == 'retirement_pr_state_unverified:940'
    assert _retirement_events(q) == []

    denied(
        q,
        _make_task('new-after-err', repo=ATHENA_REPO, issue=890, pr_number=None),
        'UNKNOWN_LINEAGE:work_intent_unresolved',
    )


# ── Corrupt retirement rows fail closed ──────────────────────────────────────


@pytest.mark.parametrize('raw_fields', [
    'not-json',
    json.dumps({'pr_number': 941, 'closed_at': CLOSED_AT, 'merged': True}),
    json.dumps({'pr_number': 941, 'merged': False}),
    json.dumps({'pr_number': 941, 'closed_at': 'not-a-date', 'merged': False}),
    json.dumps({'root_task_id': 'wrong-root', 'pr_number': 941, 'closed_at': CLOSED_AT, 'merged': False}),
    json.dumps({'repo': 'other/repo', 'pr_number': 941, 'closed_at': CLOSED_AT, 'merged': False}),
])
def test_corrupt_lineage_retired_event_fails_closed(q, raw_fields):
    q.enqueue(_make_task('root-bad', repo=ATHENA_REPO, issue=891, pr_number=941))
    _complete(q, 'root-bad', pr_number=941)
    q.enqueue(_make_task('rev-bad', 'review', repo=ATHENA_REPO, issue=891,
                         pr_number=941, prev_task_id='root-bad'))
    _complete(q, 'rev-bad', pr_number=941, verdict='request_changes')

    with q._connect() as conn:
        conn.execute(
            "INSERT INTO task_exec_events (task_id, event, at, fields) VALUES (?, ?, ?, ?)",
            ('root-bad', LINEAGE_RETIRED_EVENT, time.time(), raw_fields),
        )
    denied(
        q,
        _make_task('new-after-bad', repo=ATHENA_REPO, issue=891, pr_number=None),
        'UNKNOWN_LINEAGE:work_intent_unresolved',
    )


# ── Lock safety (#1194) & HTTP endpoint ──────────────────────────────────────


def test_retirement_never_calls_github_inside_write_lock(q, monkeypatch, trace):
    """github.pr_closure_metadata must NEVER run while a SQLite write lock is held."""
    q.enqueue(_make_task('root-lock', repo=ATHENA_REPO, issue=892, pr_number=942))
    _complete(q, 'root-lock', pr_number=942)
    q.enqueue(_make_task('rev-lock', 'review', repo=ATHENA_REPO, issue=892,
                         pr_number=942, prev_task_id='root-lock'))
    _complete(q, 'rev-lock', pr_number=942, verdict='request_changes')

    observed = []

    def guarded_closure(pr_number, repo=None, timeout=20.0, cwd=None):
        observed.append((repo, int(pr_number), trace.write_open()))
        return _closed_unmerged(CLOSED_AT)

    monkeypatch.setattr(github, 'pr_closure_metadata', guarded_closure)
    trace.statements.clear()
    res = q.retire_closed_lineage('root-lock')
    assert res['retired'] is True
    assert observed == [(ATHENA_REPO, 942, False)]
    assert len(begins(trace)) >= 1


def test_http_retire_lineage_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv('AGENT_CREW_CEA_MODE', 'off')
    from agent_crew import server as server_mod
    db_path = str(tmp_path / 'crew.db')
    app = server_mod.create_app(db_path=db_path, project='agent_crew',
                                watchdog_disabled=True, anomaly_disabled=True)
    queue = TaskQueue(db_path)
    queue.enqueue(_make_task('root-http', repo=ATHENA_REPO, issue=893, pr_number=943))
    _complete(queue, 'root-http', pr_number=943)
    queue.enqueue(_make_task('rev-http', 'review', repo=ATHENA_REPO, issue=893,
                             pr_number=943, prev_task_id='root-http'))
    _complete(queue, 'rev-http', pr_number=943, verdict='request_changes')

    headers = {'X-Agent-Crew-Project': 'agent_crew'}
    with TestClient(app) as client:
        # Open PR -> 409 LINEAGE_HUMAN_GATE
        _mock_closure(monkeypatch, {(ATHENA_REPO, 943): _open_pr()})
        r_open = client.post('/lineages/rev-http/retire', json={'authority': 'alfred'}, headers=headers)
        assert r_open.status_code == 409
        assert r_open.json()['detail']['reason'] == 'retirement_pr_open:943'

        # Closed unmerged -> 200 retired=True
        _mock_closure(monkeypatch, {(ATHENA_REPO, 943): _closed_unmerged(CLOSED_AT)})
        r_ok = client.post('/lineages/rev-http/retire', json={'authority': 'alfred'}, headers=headers)
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body['root_task_id'] == 'root-http'
        assert body['retired'] is True
        assert body['pr_number'] == 943
        assert body['closed_at'] == CLOSED_AT
        assert body['merged'] is False

        # Second call -> 200 already_retired=True (idempotent)
        r_idem = client.post('/lineages/root-http/retire', json={}, headers=headers)
        assert r_idem.status_code == 200
        assert r_idem.json()['already_retired'] is True
        assert r_idem.json()['retired'] is False


# ── Reopened PR / renewed activity invalidates stale retirement (#1290 review) ─


def test_reopened_pr_renewed_activity_invalidates_stale_retirement(q, monkeypatch, trace):
    """Retiring PR #919 then reopening it and completing a linked fix + new
    request_changes review MUST invalidate the stale retirement evidence:
    - retry retirement performs fresh closure verification OUTSIDE the write lock
      and refuses while PR #919 is open (never returning already_retired=True);
    - unbound same-issue tasks remain refused until fresh closed-unmerged
      re-retirement succeeds;
    - once PR #919 is closed unmerged again, fresh re-retirement succeeds outside
      the write lock and unblocks unbound same-issue admission.
    """
    q.enqueue(_make_task('root-919', repo=ATHENA_REPO, issue=878, pr_number=919))
    _complete(q, 'root-919', pr_number=919)
    q.enqueue(_make_task('rev-919-1', 'review', repo=ATHENA_REPO, issue=878,
                         pr_number=919, prev_task_id='root-919'))
    _complete(q, 'rev-919-1', pr_number=919, verdict='request_changes')

    pr_state = {'meta': _closed_unmerged(CLOSED_AT)}
    observed = []

    def guarded_closure(pr_number, repo=None, timeout=20.0, cwd=None):
        observed.append((repo, int(pr_number), pr_state['meta']['state'], trace.write_open()))
        return pr_state['meta']

    monkeypatch.setattr(github, 'pr_closure_metadata', guarded_closure)

    # 1. Initial retirement succeeds outside write lock.
    res1 = q.retire_closed_lineage('rev-919-1', authority='alfred')
    assert res1['root_task_id'] == 'root-919'
    assert res1['retired'] is True
    assert res1['already_retired'] is False
    assert res1['closed_at'] == CLOSED_AT
    assert observed == [(ATHENA_REPO, 919, 'closed', False)]
    assert len(_retirement_events(q, 'root-919')) == 1

    # 2. Reopen PR #919 and complete a linked fix + second request_changes review.
    pr_state['meta'] = _open_pr()
    q.enqueue(_make_task('fix-919-1', 'implement', repo=ATHENA_REPO, issue=878,
                         pr_number=919, prev_task_id='rev-919-1', fix_round=1))
    _complete(q, 'fix-919-1', pr_number=919)
    q.enqueue(_make_task('rev-919-2', 'review', repo=ATHENA_REPO, issue=878,
                         pr_number=919, prev_task_id='fix-919-1'))
    _complete(q, 'rev-919-2', pr_number=919, verdict='request_changes')

    # 3. Retrying retirement MUST NOT return already_retired=True; it must query
    #    GitHub outside the write lock and refuse because PR #919 is open.
    observed.clear()
    trace.statements.clear()
    with pytest.raises(LineageHumanGateError) as exc:
        q.retire_closed_lineage('rev-919-2', authority='alfred')
    assert exc.value.reason == 'retirement_pr_open:919'
    assert observed == [(ATHENA_REPO, 919, 'open', False)]
    assert len(_retirement_events(q, 'root-919')) == 1

    # Same if called via the root task_id.
    observed.clear()
    with pytest.raises(LineageHumanGateError) as exc:
        q.retire_closed_lineage('root-919', authority='alfred')
    assert exc.value.reason == 'retirement_pr_open:919'
    assert observed == [(ATHENA_REPO, 919, 'open', False)]

    # 4. Unbound same-issue tasks MUST be refused (no closure lookups during enqueue).
    observed.clear()
    unbound_no_intent = _make_task('unbound-919-a', repo=ATHENA_REPO, issue=878, pr_number=None)
    denied(q, unbound_no_intent, 'UNKNOWN_LINEAGE:work_intent_unresolved')
    _admit_intent(q, 'op-after-reopen-919', repo=ATHENA_REPO, issue=878)
    unbound_with_intent = _make_task(
        'unbound-919-b', repo=ATHENA_REPO, issue=878, pr_number=None,
        external_operation_id='op-after-reopen-919',
        changed_paths=['tests/fixtures/reopen.json'],
    )
    denied(q, unbound_with_intent, 'UNKNOWN_LINEAGE:correction_intent_unresolved')
    assert observed == []

    # 5. Once PR #919 is closed unmerged again, fresh verification outside the
    #    write lock re-retires the lineage and unblocks unbound admission.
    pr_state['meta'] = _closed_unmerged(CLOSED_AT_2)
    trace.statements.clear()
    res2 = q.retire_closed_lineage('rev-919-2', authority='alfred', reason='PR #919 closed again')
    assert res2['root_task_id'] == 'root-919'
    assert res2['retired'] is True
    assert res2['already_retired'] is False
    assert res2['closed_at'] == CLOSED_AT_2
    assert observed == [(ATHENA_REPO, 919, 'closed', False)]
    assert len(begins(trace)) >= 1
    assert len(_retirement_events(q, 'root-919')) == 2

    # Idempotent again after fresh re-retirement (zero GitHub calls).
    observed.clear()
    res3 = q.retire_closed_lineage('root-919', authority='alfred')
    assert res3['retired'] is False
    assert res3['already_retired'] is True
    assert res3['closed_at'] == CLOSED_AT_2
    assert observed == []

    # Unbound task is now admitted with zero closure lookups.
    assert q.enqueue(unbound_with_intent) == 'unbound-919-b'
    assert observed == []


def test_unlinked_same_pr_activity_after_retirement_invalidates_stale_evidence(q, monkeypatch):
    """Even an unlinked task completed on the same (repo, PR) after retirement
    invalidates stale retirement evidence until fresh closed-unmerged verification."""
    q.enqueue(_make_task('root-ext', repo=ATHENA_REPO, issue=895, pr_number=945))
    _complete(q, 'root-ext', pr_number=945)
    q.enqueue(_make_task('rev-ext', 'review', repo=ATHENA_REPO, issue=895,
                         pr_number=945, prev_task_id='root-ext'))
    _complete(q, 'rev-ext', pr_number=945, verdict='request_changes')

    _mock_closure(monkeypatch, {(ATHENA_REPO, 945): _closed_unmerged(CLOSED_AT)})
    assert q.retire_closed_lineage('root-ext')['retired'] is True

    # Unlinked same-PR implement task runs on reopened PR #945 (no prev/root link).
    q.enqueue(_make_task('ext-fix-945', 'implement', repo=ATHENA_REPO, issue=895, pr_number=945))
    _complete(q, 'ext-fix-945', pr_number=945)

    # Stale retirement must no longer skip root-ext.
    denied(
        q,
        _make_task('unbound-after-ext', repo=ATHENA_REPO, issue=895, pr_number=None),
        'UNKNOWN_LINEAGE:work_intent_unresolved',
    )

    # Retrying retirement while PR #945 is open must fail closed.
    calls = _mock_closure(monkeypatch, {(ATHENA_REPO, 945): _open_pr()})
    with pytest.raises(LineageHumanGateError) as exc:
        q.retire_closed_lineage('root-ext')
    assert exc.value.reason == 'retirement_pr_open:945'
    assert calls == [(ATHENA_REPO, 945)]


def test_minimal_retirement_event_invalidated_by_renewed_activity(q, monkeypatch):
    """A minimal lineage_retired row (without state_digest/covered_task_ids) is
    also invalidated when renewed activity occurs on the lineage."""
    q.enqueue(_make_task('root-min', repo=ATHENA_REPO, issue=896, pr_number=946))
    _complete(q, 'root-min', pr_number=946)
    q.enqueue(_make_task('rev-min-1', 'review', repo=ATHENA_REPO, issue=896,
                         pr_number=946, prev_task_id='root-min'))
    _complete(q, 'rev-min-1', pr_number=946, verdict='request_changes')

    with q._connect() as conn:
        conn.execute(
            "INSERT INTO task_exec_events (task_id, event, at, fields) VALUES (?, ?, ?, ?)",
            ('root-min', LINEAGE_RETIRED_EVENT, time.time(),
             json.dumps({'pr_number': 946, 'closed_at': CLOSED_AT, 'merged': False})),
        )

    # Renewed linked fix + request_changes review after the minimal retirement row.
    q.enqueue(_make_task('fix-min-1', 'implement', repo=ATHENA_REPO, issue=896,
                         pr_number=946, prev_task_id='rev-min-1', fix_round=1))
    _complete(q, 'fix-min-1', pr_number=946)
    q.enqueue(_make_task('rev-min-2', 'review', repo=ATHENA_REPO, issue=896,
                         pr_number=946, prev_task_id='fix-min-1'))
    _complete(q, 'rev-min-2', pr_number=946, verdict='request_changes')

    denied(
        q,
        _make_task('unbound-after-min', repo=ATHENA_REPO, issue=896, pr_number=None),
        'UNKNOWN_LINEAGE:work_intent_unresolved',
    )
    calls = _mock_closure(monkeypatch, {(ATHENA_REPO, 946): _open_pr()})
    with pytest.raises(LineageHumanGateError) as exc:
        q.retire_closed_lineage('rev-min-2')
    assert exc.value.reason == 'retirement_pr_open:946'
    assert calls == [(ATHENA_REPO, 946)]


def test_concurrent_activity_during_github_lookup_refuses_stale_commit(q, monkeypatch):
    """If renewed activity arrives while prepare_lineage_retirement is verifying
    GitHub outside the lock, record_lineage_retirement must fail closed instead
    of committing a stale retirement event."""
    q.enqueue(_make_task('root-race', repo=ATHENA_REPO, issue=897, pr_number=947))
    _complete(q, 'root-race', pr_number=947)
    q.enqueue(_make_task('rev-race-1', 'review', repo=ATHENA_REPO, issue=897,
                         pr_number=947, prev_task_id='root-race'))
    _complete(q, 'rev-race-1', pr_number=947, verdict='request_changes')

    def racing_closure(pr_number, repo=None, timeout=20.0, cwd=None):
        # Concurrent linked fix completes while GitHub lookup is in flight.
        q.enqueue(_make_task('fix-race-1', 'implement', repo=ATHENA_REPO, issue=897,
                             pr_number=947, prev_task_id='rev-race-1', fix_round=1))
        _complete(q, 'fix-race-1', pr_number=947)
        return _closed_unmerged(CLOSED_AT)

    monkeypatch.setattr(github, 'pr_closure_metadata', racing_closure)
    with pytest.raises(LineageHumanGateError) as exc:
        q.retire_closed_lineage('rev-race-1')
    assert exc.value.reason == 'retirement_lineage_changed'
    assert _retirement_events(q, 'root-race') == []


def test_backwards_closed_at_on_reretirement_fails_closed(q, monkeypatch):
    """Re-retiring with an earlier closed_at than prior retirement evidence fails closed."""
    q.enqueue(_make_task('root-back', repo=ATHENA_REPO, issue=898, pr_number=948))
    _complete(q, 'root-back', pr_number=948)
    q.enqueue(_make_task('rev-back-1', 'review', repo=ATHENA_REPO, issue=898,
                         pr_number=948, prev_task_id='root-back'))
    _complete(q, 'rev-back-1', pr_number=948, verdict='request_changes')

    _mock_closure(monkeypatch, {(ATHENA_REPO, 948): _closed_unmerged(CLOSED_AT_2)})
    assert q.retire_closed_lineage('rev-back-1')['retired'] is True

    q.enqueue(_make_task('fix-back-1', 'implement', repo=ATHENA_REPO, issue=898,
                         pr_number=948, prev_task_id='rev-back-1', fix_round=1))
    _complete(q, 'fix-back-1', pr_number=948)

    # GitHub returning an older closed_at than previously recorded fails closed.
    _mock_closure(monkeypatch, {(ATHENA_REPO, 948): _closed_unmerged(CLOSED_AT)})
    with pytest.raises(LineageHumanGateError) as exc:
        q.retire_closed_lineage('root-back')
    assert exc.value.reason == 'retirement_pr_state_unverified:948'
    assert len(_retirement_events(q, 'root-back')) == 1
