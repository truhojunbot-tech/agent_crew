"""#1484 — admission replays with GitHub REST snapshots and recorded task edges."""
# ruff: noqa: F811  # Imported pytest fixtures
import json
import subprocess

import pytest

from agent_crew import github
from tests.unit.test_issue_1081cr_lineage_admission import denied, q  # noqa: F401
from tests.unit.test_issue_1092_landed_lineage import ATHENA_REPO as REPO
from tests.unit.test_issue_1092_landed_lineage import _new_root
from tests.unit.test_issue_1194_lock_hold_r2 import trace  # noqa: F401

LEAF = 'c8acc4a6fe96e10e171b83dfe9b8b2af8eb77dc6'
BATCH_HEAD = 'c265e9a67b877550581a2f8720383541bee1c906'
MERGE = '3e7c68f5e3d501f3a058ac0d319efa1aea35eacf'
R0 = 'ca5bc25fcd73b7423bc4584fe4042b570208b6c9'
FINAL = '5cb3f3698c1ec32fb0097d1c09ded400210282e0'
BLOCKER = 'review-impl-athena1382-okx-ta-gate-r0'
NEW = 'design-1651-1382-integrity-cx'
REFUSAL = 'UNKNOWN_LINEAGE:work_intent_unresolved'


def _row(q, name, kind, pr, at, *, issue=1382, status='completed', verdict=None, **context):
    ctx = dict(repo=REPO, issue=issue, pr_number=pr, **context)
    with q._connect() as conn:
        conn.execute("""
            INSERT INTO tasks (task_id, task_type, description, branch, priority, context,
                status, verdict, created_at, result_posted_at, status_changed_at,
                project, pr_number, receipt_id)
            VALUES (?, ?, 'd', 'b', 1, ?, ?, ?, ?, ?, ?, 'agent_crew', ?, ?)
        """, (name, kind, json.dumps(ctx), status, verdict, at - 1, at, at,
              pr if kind != 'review' else None, 'r-' + name))


def _pull(number, head, merged_at=None, **extra):
    return dict(number=number, state='closed', head={'sha': head}, merged=bool(merged_at),
                base={'repo': {'full_name': REPO}}, merged_at=merged_at, **extra)


def _api(monkeypatch, trace, pulls, *, associated=(), ancestors=()):
    calls = []
    real = subprocess.run

    def run(args, *a, **kw):
        if args[:2] != ['gh', 'api']:
            return real(args, *a, **kw)
        assert not trace.write_open()
        path = args[2].split('?')[0].removeprefix(f'repos/{REPO}/')
        calls.append(path)
        if path == f'commits/{LEAF}/pulls':
            data = associated
        elif path.startswith('compare/'):
            base, head = path[8:].split('...')
            ahead = (base, head) in ancestors
            data = {'status': 'ahead' if ahead else 'diverged', 'base_commit': {'sha': base},
                    'merge_base_commit': {'sha': base if ahead else 'f' * 40}}
        else:
            data = {f'pulls/{p["number"]}': p for p in pulls}.get(path)
        return subprocess.CompletedProcess(args, int(data is None), json.dumps(data), '')

    monkeypatch.setattr(github, 'check_gh_installed', lambda: True)
    monkeypatch.setattr(subprocess, 'run', run)
    return calls


def _direct(q, approved=FINAL):
    _row(q, 'root', 'implement', 1396, 10)
    _row(q, BLOCKER, 'review', 1396, 20, prev_task_id='root', reviewed_sha=R0,
         verdict='request_changes')
    _row(q, 'fix', 'implement', 1396, 30, prev_task_id=BLOCKER, fix_round=1)
    _row(q, 'approve', 'review', 1396, 40, prev_task_id='fix', reviewed_sha=approved,
         verdict='approve')


def test_later_round_direct_merge(q, monkeypatch, trace):
    _direct(q, approved=R0)
    calls = _api(monkeypatch, trace, [_pull(1396, FINAL, '2026-12-19T05:29:39Z')],
                 ancestors={(R0, FINAL)})
    assert q.enqueue(_new_root(NEW, issue=1382)) == NEW
    assert f'compare/{R0}...{FINAL}' in calls


def test_direct_merge_unrelated_head_refused(q, monkeypatch, trace):
    _direct(q, approved=R0)
    _api(monkeypatch, trace, [_pull(1396, FINAL, '2026-12-19T05:29:39Z')])
    denied(q, _new_root(NEW, issue=1382), REFUSAL)


@pytest.mark.parametrize('missing', [None, R0, LEAF])
def test_changed_head_requires_both_recorded_commits(q, monkeypatch, trace, missing):
    _direct(q, approved=LEAF)
    _api(monkeypatch, trace, [_pull(1396, FINAL, '2026-12-19T05:29:39Z')],
         ancestors={(sha, FINAL) for sha in (R0, LEAF) if sha != missing})
    if missing:
        denied(q, _new_root(NEW, issue=1382), REFUSAL)
    else:
        assert q.enqueue(_new_root(NEW, issue=1382)) == NEW


def test_direct_merge_same_head(q, monkeypatch, trace):
    _direct(q)
    calls = _api(monkeypatch, trace, [_pull(1396, FINAL, '2026-12-19T05:29:39Z')])
    assert q.enqueue(_new_root(NEW, issue=1382)) == NEW
    assert calls == ['pulls/1396']


@pytest.mark.parametrize('case', ['landed', 'unrelated', 'second_owner', 'prior_artifact', 'overlap'])
def test_1382_recorded_successor_and_read_only_rca(q, monkeypatch, trace, case):
    # At #1396 merge time the old PR was also referenced by an RCA discussion.
    # The first replacement failed without a PR before the successful retry.
    old = 'impl-athena1382-okx-ta-gate'
    rca = 'rca-athena1384-codex-c7839764889'
    retry = 'root-athena1384-codex-c7839764889-v2'
    stamp = {'pr_numbers': [1384], 'root_task_ids': [old, rca], 'fix_rounds': 1,
             'extra_rounds': 0, 'corrective_rounds': 0, 'exhausted': True}
    _row(q, old, 'implement', 1384, 1797594076)
    _row(q, BLOCKER, 'review', 1384, 1797594191, prev_task_id=old, reviewed_sha=R0, status='failed')
    _row(q, rca, 'implement' if case == 'second_owner' else 'discuss', 1384, 1797595561)
    _row(q, retry[:-3], 'implement', None, 1797606065 if case == 'overlap' else 1797604638,
         status='failed', cap_inherited_from=stamp, commit=R0 if case == 'prior_artifact' else None)
    _row(q, retry, 'implement', 1396, 1797606065, cap_inherited_from=stamp)
    _row(q, 'review-athena1382-pr1396-claude-5cb3f369', 'review', 1396, 1797658117,
         prev_task_id=retry, reviewed_sha=FINAL, verdict='approve')
    _api(monkeypatch, trace, [_pull(1396, FINAL, '2026-12-19T05:29:39Z')],
         ancestors=set() if case == 'unrelated' else {(R0, FINAL)})
    if case != 'landed':
        assert denied(q, _new_root(NEW, issue=1382), REFUSAL).blocking_task_id == BLOCKER
        return
    assert q.enqueue(_new_root(NEW, issue=1382)) == NEW
    assert 'cap_inherited_from' not in q.get_task(NEW).context


@pytest.mark.parametrize('case', [
    'landed', 'wrong_sha', 'short_sha', 'unmerged', 'no_line', 'no_batch',
    'other_repo', 'diverged', 'early', 'open_leaf', 'unrecorded', 'wrong_leaf',
])
def test_batch_landing(q, monkeypatch, trace, case):
    old = 'review-cont-athena1468-verify-cx-r0'
    _row(q, 'impl', 'implement', 1468, 1797833008, issue=1465)
    _row(q, old, 'review', 1468, 1797844738, issue=1465, prev_task_id='impl',
         reviewed_sha='44d9340990fa93b43f04295821daf19e9cec8ce1', verdict='request_changes')
    _row(q, 'fix', 'implement', 1468, 1797895284, issue=1465, prev_task_id=old)
    if case != 'unrecorded':
        _row(q, 'approved', 'review', 1468, 1797905923, issue=1465, prev_task_id='fix',
             reviewed_sha=LEAF, verdict='approve')
    leaf = _pull(1468, R0 if case == 'wrong_leaf' else LEAF)
    if case == 'open_leaf':
        leaf['state'] = 'open'
    sha = {'wrong_sha': R0, 'short_sha': LEAF[:8]}.get(case, LEAF)
    body = f'Batch\n\nIntegration-of: #1496@{R0} #1468@{sha} #1518@{FINAL}\n'
    at = {'unmerged': None, 'early': '2026-12-18T05:29:39Z'}.get(case, '2026-12-22T15:16:41Z')
    batch = _pull(1525, BATCH_HEAD, at, merge_commit_sha=MERGE,
                  body=f'Refs #1468@{LEAF}' if case == 'no_line' else body)
    if case == 'other_repo':
        batch['base']['repo']['full_name'] = 'other/repo'
    # The positive control models an ancestor-preserving merge. A squash whose
    # source contains LEAF but whose merge commit diverged is insufficient.
    ancestors = {(LEAF, BATCH_HEAD)} if case == 'diverged' else {(LEAF, MERGE)}
    calls = _api(monkeypatch, trace, [leaf, batch], ancestors=ancestors,
                 associated=[] if case == 'no_batch' else [batch])
    if case != 'landed':
        denied(q, _new_root(issue=1465), REFUSAL)
        return
    for name in ('design-1465a-read-first-cx', 'design-1465b-exit-state-cx',
                 'design-1465c-lesson-match-cx', 'design-1465d-kr-inputs-cx'):
        assert q.enqueue(_new_root(name, issue=1465)) == name
        assert 'cap_inherited_from' not in q.get_task(name).context
    assert f'compare/{LEAF}...{MERGE}' in calls
