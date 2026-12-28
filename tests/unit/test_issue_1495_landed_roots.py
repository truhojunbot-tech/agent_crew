"""#1495 — landed roots hidden by a later supersession or an intermediate branch."""
# ruff: noqa: F811  # Imported pytest fixtures
import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path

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
    pending = [insert]

    def late(*args, **kwargs):
        states = read(*args, **kwargs)
        while pending:  # A changed row makes admission read again.
            pending.pop()()
        return states
    monkeypatch.setattr(gate, 'read_landed_pr_states', late)


IN, OUT = LATER.values()  # In the merged head, and not.
IN_FIX, OUT_FIX = ({'result_artifact': {'kind': 'commit', 'commit': sha}} for sha in (IN, OUT))
PINNED, BLOCKING = {'reviewed_sha': IN}, {'reviewed_sha': BLOCKED}
BODY = 'No fix was needed: the finding does not reproduce.'
BODY_SHA = hashlib.sha256(BODY.encode()).hexdigest()
REPORT = {'kind': 'report',
          'detail': f'report {len(BODY)} chars sha256={BODY_SHA} (inline body)'}
INLINE = {'body': BODY, 'sha256': BODY_SHA}
NO_FIX = {'artifact_kind': 'report', 'result_artifact': REPORT}
UNBOUND = {'pr': None, 'prev_task_id': BLOCKER}  # In the lineage, naming no PR.
REVIEWED = {'artifact_kind': 'review', 'result_artifact': {'kind': 'review', 'detail': ''}}


def _accept(q, name, kind, at, *, raw=None, **fields):
    """The queue's own record of a task's first accepted result, committed with it at ``at``."""
    result = dict(task_id=name, status='completed', verdict=None, findings=[],
                  pr_number=1468, commit='', artifact=None)
    result.update(fields)
    with q._connect() as conn:
        conn.execute("""
            INSERT INTO cascade_outbox (parent_task_id, task_type, result_json, created_at)
            VALUES (?, ?, ?, ?)
        """, (name, kind, json.dumps(result) if raw is None else raw, at))


# (kind, row status, posted time, row and context fields, first accepted result, admitted).
# The failure is at 1000 and the merge at 2000. ``posted`` None: no posted time.
# An accepted result has the posted time unless it names its own ``at``.
RECORDED = [
    # Round 1 (c8164053280): cancelled verdicts and fixes without a commit.
    ('review', 'cancelled', 1500, dict(BLOCKING, verdict='request_changes'), None, True),
    ('review', 'cancelled', 2000, dict(BLOCKING, verdict='request_changes'), None, False),
    ('review', 'cancelled', 3000, dict(BLOCKING, verdict='request_changes'), None, False),
    ('review', 'cancelled', None, dict(BLOCKING, verdict='request_changes'), None, False),
    ('review', 'timed_out', 3000, dict(BLOCKING, verdict='request_changes'), None, False),
    ('review', 'completed', 1500, dict(BLOCKING, verdict='request_changes'), None, True),
    ('review', 'completed', 3000, dict(BLOCKING, verdict='request_changes'), None, False),
    ('implement', 'completed', 1500, {'result_commit': IN}, None, True),
    ('implement', 'completed', 1500, IN_FIX, None, True),
    ('implement', 'completed', 1500, {'result_commit': OUT}, None, False),
    ('implement', 'completed', 1500, {'result_commit': IN, 'commit': OUT}, None, False),
    ('implement', 'completed', 2000, {'result_commit': IN}, None, False),
    ('implement', 'completed', 1500, {}, None, False),
    ('implement', 'completed', 1000, {}, None, False),  # tied with the failure
    ('implement', 'completed', 1000, {'result_commit': OUT}, None, False),
    ('implement', 'completed', 950, {}, None, True),  # the failed review came after it
    ('implement', 'completed', 950, {'result_commit': OUT}, None, True),
    ('implement', 'completed', 1500, {'artifact_kind': 'commit'}, None, False),
    ('implement', 'completed', 1500, {'artifact_kind': 'report'}, None, False),
    # A result that names no PR may be on this one; one on another PR is judged there.
    ('review', 'completed', 3000, dict(BLOCKING, verdict='request_changes', **UNBOUND), None, False),
    ('implement', 'completed', 1500, UNBOUND, None, False),
    ('implement', 'completed', 950, UNBOUND, None, True),
    ('implement', 'completed', 1500, {'pr': 999}, None, True),
    # Round 2 (c8164721863): only accepted records of one kind prove no fix.
    ('implement', 'completed', 1500, NO_FIX, {'artifact': INLINE}, True),
    ('implement', 'completed', 2000, NO_FIX, {'artifact': INLINE}, False),
    ('implement', 'completed', 1500, NO_FIX, None, False),
    ('implement', 'completed', 1500, NO_FIX, {}, False),
    ('implement', 'completed', 1500, {'artifact_kind': 'report'}, {}, False),
    ('implement', 'completed', 1500, {'result_artifact': REPORT}, {'artifact': INLINE}, False),
    ('implement', 'completed', 1500, dict(IN_FIX, artifact_kind='report'),
     {'artifact': INLINE, 'commit': IN}, True),  # it names a commit, in the merge
    ('implement', 'completed', 1500, {'artifact_kind': 'report', 'result_artifact': {
        'kind': 'commit', 'detail': ''}}, {'artifact': INLINE}, False),
    ('implement', 'completed', 1500, NO_FIX, {'artifact': INLINE, 'commit': IN}, True),
    ('implement', 'completed', 1500, NO_FIX, {'artifact': INLINE, 'commit': OUT}, False),
    ('implement', 'completed', 1500, NO_FIX, {'artifact': dict(INLINE, commit=OUT)}, False),
    ('implement', 'completed', 1500, {'result_commit': IN}, {'commit': OUT}, False),
    ('implement', 'completed', 1500, NO_FIX, {'artifact': dict(INLINE, sha256='0' * 64)}, False),
    ('implement', 'completed', 1500, NO_FIX, {'artifact': dict(INLINE, body='')}, False),
    ('implement', 'completed', 1500, NO_FIX, {'artifact': 'report'}, False),
    ('implement', 'completed', 1500, dict(NO_FIX, result_artifact='report'),
     {'artifact': INLINE}, False),
    ('implement', 'completed', 1500, dict(NO_FIX, result_artifact=dict(REPORT, detail='report')),
     {'artifact': INLINE}, False),
    ('implement', 'completed', 1500, NO_FIX, {'raw': '{'}, False),
    ('implement', 'completed', 1500, NO_FIX, {'artifact': INLINE, 'task_id': 'other'}, False),
    ('implement', 'completed', 1500, NO_FIX, {'artifact': INLINE, 'pr_number': 999}, False),
    ('implement', 'completed', 1500, NO_FIX, {'artifact': INLINE, 'status': 'failed'}, False),
    ('implement', 'completed', 1500, NO_FIX, {'artifact': INLINE, 'at': 1400}, False),
    ('implement', 'completed', 1500, REVIEWED, {'verdict': 'request_changes'}, True),
    ('implement', 'completed', 1500, REVIEWED, {}, False),
    ('implement', 'completed', 1500, REVIEWED, {'verdict': 'approve'}, False),  # of which head?
    # Round 3 (c8165635980): ending a row keeps the approval or fix it recorded.
    *((kind, status, *case) for status in ('cancelled', 'timed_out') for kind, *case in [
        ('review', 1500, dict(PINNED, verdict='approve'), None, True),
        ('review', 1500, dict(PINNED, verdict='approve'), {'verdict': 'approve'}, True),
        ('review', 1500, PINNED, {'verdict': 'approve'}, True),
        ('review', 1500, dict(PINNED, verdict='approve'), {'verdict': 'approve', 'at': 1400}, True),
        ('review', 2000, dict(PINNED, verdict='approve'), None, False),
        ('review', 3000, PINNED, {'verdict': 'approve'}, False),
        ('review', None, dict(PINNED, verdict='approve'), None, False),
        ('review', 1500, {'reviewed_sha': OUT, 'verdict': 'approve'}, None, False),
        ('review', 1500, {'verdict': 'approve'}, None, False),
        ('review', 1500, {'reviewed_sha': 'abc', 'verdict': 'approve'}, None, False),
        ('review', 1500, dict(PINNED, verdict='approve'),
         {'verdict': 'approve', 'commit': OUT}, False),
        ('review', 1500, dict(PINNED, verdict='approve'), {'verdict': 'request_changes'}, False),
        ('review', 1500, dict(PINNED, verdict='approve'), {'raw': '[]'}, False),
        ('review', 1500, PINNED, None, False),  # posted, but nothing says what
        ('implement', 1500, {}, {'commit': IN}, True),
        ('implement', 1500, {}, {'commit': OUT}, False),
        ('implement', 1500, {}, {}, False),
        ('implement', 1500, {}, {'status': 'needs_human'}, True),
        ('implement', 1500, {}, {'status': 'needs_human', 'commit': OUT}, False),
        ('review', 1500, {}, {'status': 'needs_human'}, True),
        ('review', 3000, {}, {'status': 'needs_human'}, False),  # every time counts
        # Round 4 (c8166127033): the first record may be missing, older or malformed.
        ('implement', 1500, IN_FIX, None, True),
        ('implement', 1500, OUT_FIX, None, False),
        ('implement', 1500, {'result_commit': OUT}, None, False),
        ('implement', 1500, dict(OUT_FIX, verdict='request_changes'), None, False),
        ('implement', 1500, dict(IN_FIX, commit=OUT), None, False),
        ('implement', 2000, IN_FIX, None, False),
        ('implement', None, IN_FIX, None, False),
        ('implement', None, NO_FIX, None, False),
        ('implement', None, {'result_branch': 'b'}, None, False),
        ('implement', 1500, {}, None, False),
        ('implement', 950, {}, None, True),
        ('implement', 1500, {}, {'status': 'failed', 'at': 1400}, False),
        ('implement', 1500, OUT_FIX, {'status': 'needs_human'}, False),
        ('implement', 1500, IN_FIX, {'status': 'unknown'}, False),
        ('implement', 1500, {}, {'status': None}, False),
        ('implement', 1500, {}, {'status': []}, False),
        ('implement', 1500, {}, {'status': 'needs_human', 'verdict': []}, False),
        ('implement', 1500, {}, {'status': 'needs_human', 'task_id': 'other'}, False),
        ('review', 1500, PINNED, {'status': 'unknown'}, False),
        ('implement', None, {}, None, True),  # it never posted a result
        ('review', None, {}, None, True),
    ]),
    # This round: an older record counts beside the later one; neither is chosen.
    *(('implement', status, 1500, IN_FIX, {'status': first, 'commit': commit, 'at': at}, ok)
      for status in ('completed', 'cancelled') for first in ('needs_human', 'failed', 'completed')
      for commit, at, ok in [(IN, 1400, True), (OUT, 1400, False), (OUT, 1000, False),
                             (OUT, 950, True), (IN, 1600, False), (IN, 0, False)]),
    ('implement', 'needs_human', 1500, IN_FIX, {'status': 'completed', 'commit': OUT, 'at': 1400},
     False),
    ('implement', 'completed', 2000, IN_FIX, {'commit': IN, 'at': 1400}, False),
    ('implement', 'completed', None, IN_FIX, {'commit': IN, 'at': 1400}, False),
    ('implement', 'completed', None, {}, None, False),  # completed is itself a record
    ('implement', 'failed', None, {}, None, True),
    ('implement', 'failed', 1500, {'result_commit': OUT}, None, False),
    ('implement', 'cancelled', 1500, IN_FIX, {'verdict': 'unrecognized', 'commit': IN}, False),
    ('review', 'completed', 1500, dict(PINNED, verdict='unrecognized'), None, False),
    ('implement', 'orphaned', 1500, IN_FIX, None, False),
    # A resent result dropped or changed the PR its first record names.
    ('implement', 'completed', 1500, {'pr': None, **OUT_FIX}, {'commit': OUT, 'at': 1400}, False),
    ('implement', 'completed', 1500, {'pr': 999, **IN_FIX}, {'commit': IN, 'at': 1400}, False),
    # Corrective round (c8167203936): a test or review head binding is a recorded
    # commit with or without a verdict (pipeline.py hands the review's head to the test).
    *((kind, status, *case) for status in ('failed', 'completed', 'cancelled') for kind, *case in [
        ('test', 1500, {'expected_head_sha': OUT}, None, False),
        ('test', 1500, {'expected_head_sha': IN}, None, True),
        ('test', 1500, {'reviewed_sha': OUT}, None, False),
        ('test', 1500, {'head_sha': OUT}, None, False),
        ('test', 1500, {'reviewed_sha': IN, 'expected_head_sha': OUT}, None, False),
        ('test', 1500, {'reviewed_sha': IN, 'expected_head_sha': IN}, None, True),
        ('test', 1500, {'expected_head_sha': 'abc'}, None, False),
        ('test', 1500, {'expected_head_sha': OUT}, {'status': 'failed'}, False),
        ('test', 950, {'expected_head_sha': OUT}, None, True),  # before the failure
        ('test', 2000, {'expected_head_sha': IN}, None, False),  # not before the merge
        ('review', 1500, {'expected_head_sha': OUT, 'verdict': 'request_changes'}, None, False),
        ('review', 1500, {'expected_head_sha': IN, 'verdict': 'request_changes'}, None, True),
        ('review', 1500, {'expected_head_sha': OUT}, None, False),
        ('review', 1500, {'head_sha': OUT}, None, False),
        ('review', 1500, {'reviewed_sha': IN, 'expected_head_sha': OUT,
                          'verdict': 'request_changes'}, None, False),
        ('review', 1500, {'reviewed_sha': IN, 'head_sha': OUT}, None, False),
        ('review', 1500, {'reviewed_sha': IN, 'expected_head_sha': IN,
                          'verdict': 'request_changes'}, None, True),
        ('review', 1500, dict(PINNED, chatgpt_request_artifact={'sha': OUT}), None, False),
        ('review', 1500, dict(PINNED, verdict='request_changes',
                              chatgpt_request_artifact={'sha': OUT}), None, False),
        ('review', 1500, dict(PINNED, verdict='request_changes',
                              chatgpt_request_artifact={'sha': IN}), None, True),
        ('review', 1500, dict(PINNED, verdict='request_changes', approved_sha=OUT), None,
         True),  # the head a delta re-review had approved before
    ]),
    ('review', 'failed', 1500, dict(PINNED, chatgpt_request_artifact={'sha': IN}), None, True),
    ('review', 'completed', 1500, PINNED, None, False),  # completed, yet no verdict
    # Dispatch binds the head before any result; a row that never posted one is still skipped.
    ('test', 'failed', None, {'expected_head_sha': OUT}, None, True),
    ('test', 'cancelled', None, {'reviewed_sha': OUT}, None, True),
    ('review', 'cancelled', None, {'expected_head_sha': OUT}, None, True),
    ('review', 'failed', None, {'reviewed_sha': OUT}, None, True),
]


@pytest.mark.parametrize('phase', ['prefetch', 'write'])
@pytest.mark.parametrize('kind,status,posted,fields,accepted,admitted', RECORDED)
def test_merge_covers_every_recorded_result(
        q, monkeypatch, trace, phase, kind, status, posted, fields, accepted, admitted):
    """Every record of every other row on the PR counts, from any issue and any row status."""
    request = _settled_athena(q, monkeypatch, trace, contained=[IN])
    fields = dict(fields)
    pr = fields.pop('pr', 1468)

    def insert():
        _row(q, 'recorded', kind, pr, posted or 1500, issue=999, status=status,
             posted=posted is not None, **fields)
        if accepted is not None:
            _accept(q, 'recorded', kind, **{'at': posted, **accepted})
    if phase == 'prefetch':
        insert()
    else:
        _insert_after_prefetch(monkeypatch, insert)
    _admits(q, request, admitted)


#: Commit-valued names the runtime writes that are not a result's commit: the base a
#: row was dispatched on, the head an earlier round judged, a receipt, a stage label.
NOT_A_RESULT_COMMIT = {
    'admission_head_sha', 'approved_sha', 'base_sha', 'chatgpt_request_pending_sha',
    'chatgpt_review_missing_pinned_pr_or_sha', 'checkout_commit', 'claim_build_commit',
    'commit_short', 'contract_sha', 'pr_head_sha', 'rebase_onto_floor_sha', 'rebase_onto_sha',
    'rebase_source_sha', 'reviewed_head_sha', 'shadow_contract_sha', 'sync_base_sha',
    'worktree_base_sha',
}
RUNTIME_WRITERS = ('queue', 'pipeline', 'server')


def _commit_valued_names(module):
    """Every string literal naming a sha or commit in a runtime module."""
    source = Path(gate.__file__).with_name(f'{module}.py').read_text()
    return {node.value for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
            and re.fullmatch(r'(?:[a-z]+_)*(?:sha|commit)(?:_[a-z]+)*', node.value)}


def test_the_collector_knows_every_commit_field_the_runtime_records():
    """A new commit-valued field in submit_result or the pipeline must be sorted here first."""
    collected = {*gate._COMMIT_KEYS, *gate._RESULT_HEAD_KEYS, 'sha'}  # artifact / request sha
    written = set().union(*(_commit_valued_names(module) for module in RUNTIME_WRITERS))
    assert written - collected - NOT_A_RESULT_COMMIT == set()
    assert collected & NOT_A_RESULT_COMMIT == set()
    assert NOT_A_RESULT_COMMIT <= written  # no name on the list has gone stale
    assert gate._recorded_heads('review', dict(PINNED, head_sha=IN), {'sha': IN}) == [IN, None, IN, IN]
    assert gate._recorded_heads('test', {'expected_head_sha': IN}, {'sha': OUT}) == [None, IN, None]
    assert gate._recorded_heads('implement', PINNED, {'sha': IN}) == ()


@pytest.mark.parametrize('fields,at,admitted', [
    ({'result_commit': IN}, 1500, True),
    ({'result_commit': OUT}, 1500, False),
    ({'result_commit': IN}, 2000, False),
    # A linked completed fix is still landed by its own merge without a commit (#1194).
    ({}, 1500, True),
    ({'artifact_kind': 'report'}, 1500, True),
    ({}, 1000, False),
    ({}, 950, True),
])
def test_a_linked_later_fix_keeps_its_own_landing_route(
        q, monkeypatch, trace, fields, at, admitted):
    request = _settled_athena(q, monkeypatch, trace, contained=[IN])
    _row(q, 'later-fix', 'implement', 1468, at, issue=1465, prev_task_id=BLOCKER, **fields)
    _admits(q, request, admitted)
