"""#1495 — landed roots hidden by a later supersession or an intermediate branch."""
# ruff: noqa: F811  # Imported pytest fixtures
import hashlib
import json
import subprocess

import pytest

from agent_crew import github
from agent_crew import lineage_human_gate as gate
from tests.unit.test_issue_1081cr_lineage_admission import RCA, denied, q  # noqa: F401
from tests.unit.test_issue_1092_landed_lineage import _new_root
from tests.unit.test_issue_1194_lock_hold_r2 import trace  # noqa: F401
from tests.unit.test_issue_1484_landed_lineage import (
    ALPHA, BATCH_HEAD, LEAF, MERGE, REFUSAL, REPO, TIP, _api, _pull, _row, _stamp,
)

ROOT = 'impl-athena1468'
BLOCKER = 'review-cont-athena1468-verify-cx-r0'
BLOCKED = '44d9340990fa93b43f04295821daf19e9cec8ce1'
LATER = {1714: '1' * 40, 1716: '2' * 40}
DEV_HEAD = '94ca25219b44cc08b43a3cab921855a1b907fd73'
DEV_MERGE = 'efabed69b5b87dc96d69560c64ba6cb965c90c8b'
DEV_BLOCKED = '3' * 40


def _athena1465(q, *, failed_after=False):
    """PR 1468 approved at LEAF, then named by two later superseding roots."""
    _row(q, ROOT, 'implement', 1468, 1797833008, issue=1465)
    _row(q, BLOCKER, 'review', 1468, 1797844738, issue=1465, prev_task_id=ROOT,
         reviewed_sha=BLOCKED, verdict='request_changes')
    _row(q, 'fix', 'implement', 1468, 1797895284, issue=1465, prev_task_id=BLOCKER)
    _row(q, 'approved', 'review', 1468, 1797905923, issue=1465, prev_task_id='fix',
         reviewed_sha=LEAF, verdict='approve')
    if failed_after:
        _row(q, 'late', 'review', 1468, 1798100000, issue=1465, prev_task_id='fix',
             reviewed_sha=LEAF, verdict='request_changes')
    for at, (number, head) in enumerate(LATER.items(), 1798400000):
        name = f'design-{number}'
        _row(q, name, 'implement', number, at, issue=1465, supersedes=1468,
             cap_inherited_from=_stamp(ROOT, 1468),
             failure_rca=dict(RCA, superseded_pr=1468, evidence_ref=BLOCKER))
        _row(q, f'approve-{number}', 'review', number, at + 10, issue=1465,
             prev_task_id=name, reviewed_sha=head, verdict='approve')


@pytest.mark.parametrize('later_merged', [False, True])
@pytest.mark.parametrize('case', ['landed', 'unlanded', 'not_in_main', 'failed_after'])
def test_superseded_root_keeps_its_own_landing(q, monkeypatch, trace, case, later_merged):
    _athena1465(q, failed_after=case == 'failed_after')
    leaf = _pull(1468, LEAF)
    batch = _pull(1525, BATCH_HEAD, '2026-12-22T15:16:41Z', merge_commit_sha=MERGE,
                  body=f'Integration-of: #1468@{LEAF}')
    later = [_pull(n, head, '2026-12-28T10:00:00Z' if later_merged else None,
                   merge_commit_sha=head) for n, head in LATER.items()]
    # Squashed: BLOCKED is in LEAF's history but in neither later head.
    _api(monkeypatch, trace, [leaf, batch, *later],
         associated=[] if case == 'unlanded' else [batch],
         ancestors={(BLOCKED, LEAF), (LEAF, BATCH_HEAD)} | {(h, TIP) for h in LATER.values()},
         tip='4' * 40 if case == 'not_in_main' else TIP)
    request = _new_root('impl-athena1465a-read-first-cl', issue=1465)
    if case == 'landed':
        assert q.enqueue(request) == request.task_id
        assert 'cap_inherited_from' not in q.get_task(request.task_id).context
    else:
        denied(q, request, REFUSAL)


def _landed_graph(q, successors, *, last_failed):
    """ROOT and a chain of successors, each approved and landed on its own after any failure."""
    pulls, ancestors = [], set()
    prior = None
    for i in range(successors + 1):
        name, number, head = f'chain-{i}' if i else ROOT, 2000 + i, f'{i + 1:040x}'
        at = 1797000000 + i * 10
        link = {} if prior is None else _supersedes(*prior)
        _row(q, name, 'implement', number, at, issue=1465, **link)
        if i < successors or last_failed:
            _row(q, f'failed-{i}', 'review', number, at + 1, issue=1465, prev_task_id=name,
                 reviewed_sha=BLOCKED, verdict='request_changes')
        _row(q, f'approve-{i}', 'review', number, at + 2, issue=1465, prev_task_id=name,
             reviewed_sha=head, verdict='approve')
        pulls.append(_pull(number, head, '2026-12-22T15:16:41Z', merge_commit_sha=head))
        ancestors |= {(BLOCKED, head), (head, TIP)}
        prior = name, number, f'failed-{i}'
    return pulls, ancestors


def _supersedes(root, number, evidence):
    return dict(supersedes=number, cap_inherited_from=_stamp(root, number),
                failure_rca=dict(RCA, superseded_pr=number, evidence_ref=evidence))


@pytest.mark.parametrize('case', ['well_formed', 'cycle', 'tainted', 'deep'])
def test_own_landing_cannot_excuse_an_invalid_supersession_graph(q, monkeypatch, trace, case):
    pulls, ancestors = _landed_graph(q, 257 if case == 'deep' else 2,
                                     last_failed=case == 'cycle')
    _row(q, 'unrelated', 'implement', 999, 1797000000, issue=999)
    with q._connect() as conn:
        if case == 'cycle':
            conn.execute('UPDATE tasks SET context=? WHERE task_id=?', (json.dumps(dict(
                repo=REPO, issue=1465, pr_number=2000,
                **_supersedes('chain-2', 2002, 'failed-2'))), ROOT))
        if case == 'tainted':
            conn.execute("""
                INSERT INTO work_intents (external_operation_id, project, repo, issue, received_at,
                    admitted_at, task_ids, coordinator_identity, coordinator_session, priority,
                    risk_tier, state, last_progress_at, execution_slo_s)
                VALUES ('op', 'agent_crew', ?, 999, 1, 1, ?, 'c', 's', 1, 2, 'admitted', 1, 1)
            """, (REPO, json.dumps(['chain-2', 'unrelated'])))
    with q._connect() as conn:
        parsed = gate._project_rows(conn, 'agent_crew')
        ids = {r['task_id']: (r, x) for r, x, *_ in parsed}
        _, candidates, graph, tainted, *_ = gate._build_landed_index(
            ids, parsed, intents=gate._read_work_intents(conn, 'agent_crew'), landing_conn=conn)
    # ROOT itself is sound with its own evidence; only the graph past it is not.
    assert ROOT in candidates and ROOT not in tainted and graph[ROOT] == {'chain-1'}
    assert ('chain-2' in tainted) == (case == 'tainted')
    assert (ROOT in graph.get('chain-2', ())) == (case == 'cycle')
    _api(monkeypatch, trace, pulls, ancestors=ancestors)
    request = _new_root('impl-athena1465a-read-first-cl', issue=1465)
    if case == 'well_formed':
        assert q.enqueue(request) == request.task_id
    else:
        denied(q, request, REFUSAL)


@pytest.mark.parametrize('case', ['in_main', 'dev_only', 'failed_after', 'binding_base'])
def test_merge_through_dev_lands_when_main_contains_it(q, monkeypatch, trace, case):
    target = {'repo': ALPHA, 'issue': 4810}
    _row(q, 'impl-98f475e2', 'implement', 6013, 1792540000, **target)
    _row(q, 'review-impl-98f475e2-r0', 'review', 6013, 1792541000,
         prev_task_id='impl-98f475e2', reviewed_sha=DEV_BLOCKED, verdict='request_changes', **target)
    _row(q, 'fix', 'implement', 6013, 1792542000, prev_task_id='review-impl-98f475e2-r0', **target)
    at = 1792900000 if case == 'failed_after' else 1792543000
    _row(q, 'approve', 'review', 6013, at, prev_task_id='fix', reviewed_sha=DEV_HEAD,
         verdict='approve', **target)
    pull = _pull(6013, DEV_HEAD, '2026-10-21T03:55:47Z', merge_commit_sha=DEV_MERGE, repo=ALPHA)
    pull['base']['ref'] = 'dev'
    reverse = [dict(pull, base=dict(pull['base'], ref='main'))] if case == 'binding_base' else None
    ancestors = {(DEV_BLOCKED, DEV_HEAD)}
    if case != 'dev_only':
        ancestors.add((DEV_MERGE, TIP))
    calls = _api(monkeypatch, trace, [pull], ancestors=ancestors, repo=ALPHA, reverse=reverse)
    request = _new_root('impl-4810-okx-crypto-names-r0', **target)
    if case == 'in_main':
        assert q.enqueue(request) == request.task_id
    else:
        denied(q, request, REFUSAL)
    if case in ('in_main', 'dev_only'):
        assert f'compare/{DEV_MERGE}...{TIP}' in calls


ALFRED = 'truhojunbot-tech/alfred'
HEAD_834 = 'c600396200000000000000000000000000000000'
MERGE_834 = '3d744cbc00000000000000000000000000000000'
JUDGED = [f'{n}' * 40 for n in '5678']
MERGED_834 = '2026-12-28T14:34:57Z'  # 1798468497


def _alfred834(q):
    """alfred#561 PR 834: each review is its own root and only the last one approved."""
    target = {'repo': ALFRED, 'issue': 561}
    name = 'review-design-561-one-work-path-cx'
    _row(q, name, 'review', 834, 1798465830, reviewed_sha=JUDGED[0],
         verdict='request_changes', **target)
    _row(q, f'fix-{name}-r1', 'implement', 834, 1798465900, prev_task_id=name,
         status='cancelled', posted=False, **target)
    _row(q, f'{name}-v2', 'review', 834, 1798466181, reviewed_sha=JUDGED[1],
         verdict='request_changes', **target)
    _row(q, f'fix-{name}-v2-r1', 'implement', 834, 1798466512, prev_task_id=f'{name}-v2',
         result_commit=JUDGED[2], **target)
    _row(q, f'review-fix-{name}-v2-r1-r1', 'review', 834, 1798466774, reviewed_sha=JUDGED[2],
         prev_task_id=f'fix-{name}-v2-r1', verdict='request_changes', **target)
    _row(q, f'{name}-v6', 'review', 834, 1798468440, reviewed_sha=HEAD_834,
         verdict='approve', **target)
    return target


@pytest.mark.parametrize('base', ['master', None])
@pytest.mark.parametrize('case', [
    'landed', 'closed', 'open', 'not_in_base', 'other_head', 'later_approval_not_in_head',
    'merged_before_failure', 'active_fix', 'pull_unreadable', 'tip_unreadable',
    'binding_unreadable', 'timeout', 'default_unreadable',
])
def test_merged_pr_lands_without_a_crew_approval_on_the_lineage(q, monkeypatch, trace, case, base):
    target = _alfred834(q)
    if case == 'active_fix':
        _row(q, 'working', 'implement', 834, 1798466800, status='in_progress',
             prev_task_id='review-design-561-one-work-path-cx-v2', **target)
    if case == 'later_approval_not_in_head':
        _row(q, 'rebased', 'review', 834, 1798468450, reviewed_sha='e' * 40,
             verdict='approve', **target)
    merged_at = {'closed': None, 'open': None,
                 'merged_before_failure': '2026-12-28T14:00:00Z'}.get(case, MERGED_834)
    pull = _pull(834, HEAD_834, merged_at, merge_commit_sha=MERGE_834, repo=ALFRED)
    pull['base']['ref'] = 'dev' if case == 'not_in_base' else 'master'
    if case == 'open':
        pull['state'] = 'open'
    ancestors = {(sha, HEAD_834) for sha in JUDGED[:2 if case == 'other_head' else 3]}
    if case != 'not_in_base':
        ancestors.add((MERGE_834, TIP))
    _api(monkeypatch, trace, [] if case == 'pull_unreadable' else [pull], ancestors=ancestors,
         repo=ALFRED, branch='master', tip=None if case == 'tip_unreadable' else TIP,
         reverse=[] if case == 'binding_unreadable' else None,
         default=None if case == 'default_unreadable' else 'master')
    if case == 'timeout':
        answer = subprocess.run

        def run(args, *a, **kw):
            if args[:2] == ['gh', 'api'] and '/compare/' in args[2]:
                raise subprocess.TimeoutExpired(args, 5)
            return answer(args, *a, **kw)
        monkeypatch.setattr(subprocess, 'run', run)
    request = _new_root('impl-alfred561-search-latency-cl', **target,
                        **({'base_branch': base} if base else {}))
    if case == 'landed' or (case == 'default_unreadable' and base):
        assert q.enqueue(request) == request.task_id
    else:
        denied(q, request, REFUSAL)


@pytest.mark.parametrize('case', ['landed', 'review_timed_out', 'late_verdict', 'unpinned',
                                  'sibling_unmerged'])
def test_outside_merge_lands_each_failed_row_by_its_own_pr(q, monkeypatch, trace, case):
    """alpha_engine#4810: PRs merged to main outside the crew, several under one root."""
    target = {'repo': ALPHA, 'issue': 4810}
    _row(q, 'impl-root', 'implement', None, 1792540000, **target)
    pulls, ancestors = [], set()
    for i, number in enumerate((6273, 6279)):
        judged, head, merge = (f'{c}{i}' * 20 for c in 'abc')
        _row(q, f'impl-{number}', 'implement', number, 1792541000, prev_task_id='impl-root', **target)
        pin = {} if case == 'unpinned' and i else {'reviewed_sha': judged}
        _row(q, f'review-{number}', 'review', number, 1792542000, prev_task_id=f'impl-{number}',
             verdict='request_changes', **pin, **target)
        merged = None if case == 'sibling_unmerged' and i else '2026-10-21T03:55:47Z'
        pulls.append(_pull(number, head, merged, merge_commit_sha=merge, repo=ALPHA))
        ancestors |= {(judged, head), (merge, TIP)}
    if case in ('review_timed_out', 'late_verdict'):
        late = {'status': 'timed_out', 'posted': False} if case == 'review_timed_out' else {
            'verdict': 'request_changes'}
        _row(q, 'late', 'review', 6279, 1792999999, prev_task_id='impl-6279',
             reviewed_sha='b1' * 20, **late, **target)
    _api(monkeypatch, trace, pulls, ancestors=ancestors, repo=ALPHA)
    request = _new_root('impl-4810-okx-crypto-names-r0', **target)
    if case in ('landed', 'review_timed_out'):
        assert q.enqueue(request) == request.task_id
    else:
        denied(q, request, REFUSAL)


@pytest.mark.parametrize('data,expected', [
    ({'full_name': ALFRED, 'default_branch': 'master'}, 'master'),
    ({'full_name': 'other/repo', 'default_branch': 'master'}, None),
    ({'full_name': ALFRED, 'default_branch': ''}, None), ({'full_name': ALFRED}, None),
    ([], None), (None, None),
])
def test_repo_default_branch_is_never_assumed(monkeypatch, data, expected):
    monkeypatch.setattr(github, '_landing_api', lambda path, timeout: data)
    assert github.repo_default_branch(ALFRED) == expected


def _settled_athena(q, monkeypatch, trace, *, contained=()):
    """PR 1468: a failed review at t=1000 judged BLOCKED; GitHub merged LEAF at t=2000."""
    _row(q, ROOT, 'implement', 1468, 900, issue=1465)
    _row(q, BLOCKER, 'review', 1468, 1000, issue=1465, prev_task_id=ROOT,
         reviewed_sha=BLOCKED, verdict='request_changes')
    pull = _pull(1468, LEAF, '1970-01-01T00:33:20Z', merge_commit_sha=MERGE)
    _api(monkeypatch, trace, [pull],
         ancestors={(BLOCKED, LEAF), (MERGE, TIP), *((sha, LEAF) for sha in contained)})
    return _new_root('impl-fresh', repo=REPO, issue=1465)


def _admits(q, request, admitted):
    if admitted:
        assert q.enqueue(request) == request.task_id
    else:
        denied(q, request, REFUSAL)


def _insert_after_prefetch(monkeypatch, insert):
    """Record a row after the GitHub reads and before the write transaction."""
    read = gate.read_landed_pr_states

    def late(*args, **kwargs):
        states = read(*args, **kwargs)
        insert()
        return states
    monkeypatch.setattr(gate, 'read_landed_pr_states', late)


@pytest.mark.parametrize('phase', ['prefetch', 'write'])
@pytest.mark.parametrize('status,verdict,at,admitted', [
    ('cancelled', 'request_changes', 1500, True),   # early: the merge followed it
    ('cancelled', 'request_changes', 2000, False),  # equal
    ('cancelled', 'request_changes', 3000, False),  # late
    ('cancelled', 'request_changes', None, False),  # its time is unknown
    ('cancelled', None, None, True),  # it never posted a result
    ('timed_out', None, None, True),
    ('cancelled', None, 1500, False),  # its posted result has no record
    ('timed_out', None, 1500, False),
    ('cancelled', None, 950, True),    # the failed review came after it
    ('timed_out', 'request_changes', 3000, False),
    ('completed', 'request_changes', 1500, True),
    ('completed', 'request_changes', 3000, False),
])
def test_merge_must_follow_every_recorded_verdict_on_the_pr(
        q, monkeypatch, trace, phase, status, verdict, at, admitted):
    """A recorded verdict on the same PR counts from any issue and any row status."""
    request = _settled_athena(q, monkeypatch, trace)

    def insert():
        _row(q, 'other-issue-review', 'review', 1468, at or 3000, issue=999,
             reviewed_sha=BLOCKED, status=status, verdict=verdict)
        if at is None:
            with q._connect() as conn:
                conn.execute("UPDATE tasks SET result_posted_at=NULL "
                             "WHERE task_id='other-issue-review'")
    if phase == 'prefetch':
        insert()
    else:
        _insert_after_prefetch(monkeypatch, insert)
    _admits(q, request, admitted)


@pytest.mark.parametrize('linked', [True, False])
@pytest.mark.parametrize('fix,at,admitted', [
    ({'result_commit': LATER[1714]}, 1500, True),
    ({'result_artifact': {'kind': 'commit', 'commit': LATER[1714]}}, 1500, True),
    ({'result_commit': LATER[1716]}, 1500, False),  # not in the merged head
    ({'result_commit': LATER[1714], 'commit': LATER[1716]}, 1500, False),
    ({}, 1500, False),
    ({}, 1000, False),  # tied with the failure
    ({}, 950, True),    # the failed review came after it
    ({'result_commit': LATER[1714]}, 2000, False),
    ({'artifact_kind': 'commit'}, 1500, False),
    ({'artifact_kind': 'report'}, 1500, False),  # declared, never proven
])
def test_merge_must_contain_every_later_completed_fix(
        q, monkeypatch, trace, fix, at, admitted, linked):
    request = _settled_athena(q, monkeypatch, trace, contained=[LATER[1714]])
    _row(q, 'later-fix', 'implement', 1468, at, issue=1465 if linked else 999,
         **({'prev_task_id': BLOCKER} if linked else {}), **fix)
    # A linked completed fix is still landed by its own merge without a commit (#1194).
    by_latest_fix = linked and at == 1500 and fix in (
        {}, {'artifact_kind': 'commit'}, {'artifact_kind': 'report'})
    _admits(q, request, admitted or by_latest_fix)


@pytest.mark.parametrize('kind,at,fields,admitted', [
    ('review', 3000, {'verdict': 'request_changes', 'reviewed_sha': BLOCKED}, False),
    ('implement', 1500, {}, False),
    ('implement', 950, {}, True),
])
def test_lineage_result_without_a_pr_may_be_on_the_merged_pr(
        q, monkeypatch, trace, kind, at, fields, admitted):
    request = _settled_athena(q, monkeypatch, trace)
    _row(q, 'unbound', kind, None, at, issue=999, prev_task_id=BLOCKER, **fields)
    _admits(q, request, admitted)


BODY = 'No fix was needed: the finding does not reproduce.'
BODY_SHA = hashlib.sha256(BODY.encode()).hexdigest()
REPORT = {'kind': 'report',
          'detail': f'report {len(BODY)} chars sha256={BODY_SHA} (inline body)'}
INLINE = {'body': BODY, 'sha256': BODY_SHA}
NO_FIX = {'artifact_kind': 'report', 'result_artifact': REPORT}


def _accept(q, name, kind, at, *, raw=None, **fields):
    """The queue's own record of an accepted result, committed with it at ``at``."""
    result = dict(task_id=name, status='completed', verdict=None, findings=[],
                  pr_number=1468, commit='', artifact=None)
    result.update(fields)
    with q._connect() as conn:
        conn.execute("""
            INSERT INTO cascade_outbox (parent_task_id, task_type, result_json, created_at)
            VALUES (?, ?, ?, ?)
        """, (name, kind, json.dumps(result) if raw is None else raw, at))


def _in_phase(monkeypatch, phase, insert):
    if phase == 'prefetch':
        insert()
    else:
        _insert_after_prefetch(monkeypatch, insert)


@pytest.mark.parametrize('phase', ['prefetch', 'write'])
@pytest.mark.parametrize('context,accepted,at,admitted', [
    (NO_FIX, {'artifact': INLINE}, 1500, True),
    (NO_FIX, {'artifact': INLINE}, 2000, False),  # tied with the merge
    # No accepted record, as on rows older than the outbox.
    (NO_FIX, None, 1500, False),
    # Declared and verified kinds disagree.
    ({'artifact_kind': 'report', 'result_artifact': {'kind': 'commit', 'detail': ''}},
     {'artifact': INLINE}, 1500, False),
    # The context was edited after a commit result.
    ({'artifact_kind': 'report'}, {}, 1500, False),
    (NO_FIX, {}, 1500, False),
    ({'result_artifact': REPORT}, {'artifact': INLINE}, 1500, False),
    # The result names a commit: only a merge that contains it will do.
    (NO_FIX, {'artifact': INLINE, 'commit': LATER[1714]}, 1500, True),
    (NO_FIX, {'artifact': INLINE, 'commit': LATER[1716]}, 1500, False),
    ({'result_commit': LATER[1714]}, {'commit': LATER[1716]}, 1500, False),
    # Malformed artifacts.
    (NO_FIX, {'artifact': dict(INLINE, sha256='0' * 64)}, 1500, False),
    (NO_FIX, {'artifact': dict(INLINE, body='')}, 1500, False),
    (NO_FIX, {'artifact': dict(INLINE, commit=LATER[1716])}, 1500, False),
    (NO_FIX, {'artifact': 'report'}, 1500, False),
    (dict(NO_FIX, result_artifact='report'), {'artifact': INLINE}, 1500, False),
    (dict(NO_FIX, result_artifact=dict(REPORT, detail='report')),
     {'artifact': INLINE}, 1500, False),
    (NO_FIX, {'raw': '{'}, 1500, False),
    (NO_FIX, {'artifact': INLINE, 'task_id': 'other'}, 1500, False),
    (NO_FIX, {'artifact': INLINE, 'pr_number': 999}, 1500, False),
    (NO_FIX, {'artifact': INLINE, 'status': 'failed'}, 1500, False),
    # A review deliverable is proven by its verdict on this PR.
    ({'artifact_kind': 'review', 'result_artifact': {'kind': 'review', 'detail': ''}},
     {'verdict': 'request_changes'}, 1500, True),
    ({'artifact_kind': 'review', 'result_artifact': {'kind': 'review', 'detail': ''}},
     {}, 1500, False),
    # An approving one also needs the head it approved.
    ({'artifact_kind': 'review', 'result_artifact': {'kind': 'review', 'detail': ''}},
     {'verdict': 'approve'}, 1500, False),
])
def test_only_an_accepted_result_proves_a_later_implement_delivered_no_fix(
        q, monkeypatch, trace, phase, context, accepted, at, admitted):
    request = _settled_athena(q, monkeypatch, trace, contained=[LATER[1714]])

    def insert():
        _row(q, 'later', 'implement', 1468, at, issue=999, **context)
        if accepted is not None:
            _accept(q, 'later', 'implement', at, **accepted)
    _in_phase(monkeypatch, phase, insert)
    _admits(q, request, admitted)


@pytest.mark.parametrize('phase', ['prefetch', 'write'])
def test_a_resent_result_does_not_prove_no_fix_from_the_first_one(q, monkeypatch, trace, phase):
    request = _settled_athena(q, monkeypatch, trace)

    def insert():
        _row(q, 'later', 'implement', 1468, 1500, issue=999, **NO_FIX)
        _accept(q, 'later', 'implement', 1400, artifact=INLINE)
    _in_phase(monkeypatch, phase, insert)
    denied(q, request, REFUSAL)


PINNED = {'reviewed_sha': LATER[1714]}
FIX, LOST_FIX = ({'kind': 'commit', 'commit': sha} for sha in LATER.values())


@pytest.mark.parametrize('phase', ['prefetch', 'write'])
@pytest.mark.parametrize('status', ['cancelled', 'timed_out'])
@pytest.mark.parametrize('kind,verdict,context,accepted,at,admitted', [
    # The approval is on the row, in the accepted result, or in both.
    ('review', 'approve', PINNED, None, 1500, True),
    ('review', 'approve', PINNED, {'verdict': 'approve'}, 1500, True),
    ('review', None, PINNED, {'verdict': 'approve'}, 1500, True),
    ('review', 'approve', PINNED, None, 2000, False),
    ('review', 'approve', PINNED, None, 3000, False),
    ('review', None, PINNED, {'verdict': 'approve'}, 3000, False),
    ('review', 'approve', PINNED, None, None, False),  # its time is unknown
    ('review', 'approve', PINNED, {'verdict': 'approve', 'at': 1400}, 1500, False),
    ('review', 'approve', {'reviewed_sha': LATER[1716]}, None, 1500, False),  # not merged
    ('review', 'approve', {}, None, 1500, False),
    ('review', 'approve', {'reviewed_sha': 'abc'}, None, 1500, False),
    ('review', 'approve', PINNED, {'verdict': 'approve', 'commit': LATER[1716]}, 1500, False),
    ('review', 'approve', PINNED, {'verdict': 'request_changes'}, 1500, False),
    ('review', 'approve', PINNED, {'raw': '[]'}, 1500, False),
    # A completed fix survives its row's cancellation too.
    ('implement', None, {}, {'commit': LATER[1714]}, 1500, True),
    ('implement', None, {}, {'commit': LATER[1716]}, 1500, False),
    ('implement', None, {}, {}, 1500, False),
    # Posted before the outbox existed: only its context can still name the commit.
    ('implement', None, {'result_artifact': FIX}, None, 1500, True),
    ('implement', None, {'result_artifact': LOST_FIX}, None, 1500, False),
    ('implement', None, {'result_commit': LATER[1716]}, None, 1500, False),
    ('implement', 'request_changes', {'result_artifact': LOST_FIX}, None, 1500, False),
    ('implement', None, {'result_artifact': FIX, 'commit': LATER[1716]}, None, 1500, False),
    ('implement', None, {'result_artifact': FIX}, None, 2000, False),
    ('implement', None, {'result_artifact': FIX}, None, None, False),  # its time is unknown
    ('implement', None, NO_FIX, None, None, False),
    ('implement', None, {}, None, 1500, False),
    ('implement', None, {}, None, 950, True),  # the failed review came after it
    ('review', None, PINNED, None, 1500, False),
    # An older record of another result does not describe the posted one.
    ('implement', None, {}, {'status': 'failed', 'at': 1400}, 1500, False),
    # A malformed record is not an absent one.
    ('implement', None, {'result_artifact': LOST_FIX}, {'status': 'unknown'}, 1500, False),
    ('implement', None, {'result_artifact': FIX}, {'status': 'unknown'}, 1500, False),
    ('implement', None, {}, {'status': None}, 1500, False),
    ('implement', None, {}, {'status': []}, 1500, False),
    ('implement', None, {}, {'status': 'needs_human', 'verdict': []}, 1500, False),
    ('implement', None, {}, {'status': 'needs_human', 'task_id': 'other'}, 1500, False),
    ('review', None, PINNED, {'status': 'unknown'}, 1500, False),
    # An accepted result that did not complete delivers nothing, unless it names a commit.
    ('review', None, {}, {'status': 'needs_human'}, 3000, True),
    ('implement', None, {}, {'status': 'needs_human'}, 1500, True),
    ('implement', None, {}, {'status': 'needs_human', 'commit': LATER[1716]}, 1500, False),
    ('implement', None, {'result_artifact': LOST_FIX}, {'status': 'needs_human'}, 1500, False),
    # Nothing was posted.
    ('review', None, {}, None, None, True),
])
def test_ending_a_row_keeps_the_result_it_recorded(
        q, monkeypatch, trace, phase, status, kind, verdict, context, accepted, at, admitted):
    request = _settled_athena(q, monkeypatch, trace, contained=[LATER[1714]])

    def insert():
        _row(q, 'ended', kind, 1468, at or 1500, issue=999, status=status,
             verdict=verdict, **context)
        if accepted is not None:
            _accept(q, 'ended', kind, **{'at': at, **accepted})
        if at is None:
            with q._connect() as conn:
                conn.execute("UPDATE tasks SET result_posted_at=NULL WHERE task_id='ended'")
    _in_phase(monkeypatch, phase, insert)
    _admits(q, request, admitted)


@pytest.mark.parametrize('phase', ['prefetch', 'write'])
def test_a_cancelled_implement_without_a_result_is_ignored(q, monkeypatch, trace, phase):
    request = _settled_athena(q, monkeypatch, trace)
    _in_phase(monkeypatch, phase, lambda: _row(
        q, 'ended', 'implement', 1468, 3000, issue=999, status='cancelled', posted=False))
    _admits(q, request, True)
