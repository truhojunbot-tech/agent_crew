"""#1484 — admission replays with GitHub REST snapshots and recorded task edges."""
# ruff: noqa: F811  # Imported pytest fixtures
import json
import re
import subprocess

import pytest

from agent_crew import github
from agent_crew import lineage_human_gate as gate
from tests.unit.test_issue_1081cr_lineage_admission import RCA, denied, q  # noqa: F401
from tests.unit.test_issue_1092_landed_lineage import ATHENA_REPO as REPO
from tests.unit.test_issue_1092_landed_lineage import _athena_task, _complete, _new_root
from tests.unit.test_issue_1194_lock_hold_r2 import trace  # noqa: F401

LEAF = 'c8acc4a6fe96e10e171b83dfe9b8b2af8eb77dc6'
BATCH_HEAD = 'c265e9a67b877550581a2f8720383541bee1c906'
MERGE = '3e7c68f5e3d501f3a058ac0d319efa1aea35eacf'
R0 = 'ca5bc25fcd73b7423bc4584fe4042b570208b6c9'
FINAL = '5cb3f3698c1ec32fb0097d1c09ded400210282e0'
TIP = '13a3d46675975d48de38a3e5a0a8dde95228fce8'
DIRECT = '2addee936ae75f6b7867fca9d4c18c1cc727ab3b'
ALPHA = 'truhojun/alpha_engine'
SUCCESSOR = '35bb1ca1acdf9dc6482fb92f1d41557ed50e5160'
LANDED = 'e433dc05cf09e166d379b19abaec6d9925b6b6a5'
BLOCKER = 'review-impl-athena1382-okx-ta-gate-r0'
NEW = 'design-1651-1382-integrity-cx'
REFUSAL = 'UNKNOWN_LINEAGE:work_intent_unresolved'


def _row(q, name, kind, pr, at, *, issue=1382, status='completed', verdict=None,
         posted=True, **context):
    ctx = dict(repo=context.pop('repo', REPO), issue=issue, pr_number=pr, **context)
    with q._connect() as conn:
        conn.execute("""
            INSERT INTO tasks (task_id, task_type, description, branch, priority, context,
                status, verdict, created_at, result_posted_at, status_changed_at,
                project, pr_number, receipt_id)
            VALUES (?, ?, 'd', 'b', 1, ?, ?, ?, ?, ?, ?, 'agent_crew', ?, ?)
        """, (name, kind, json.dumps(ctx), status, verdict, at - 1,
              at if posted else None, at,
              pr if kind == 'implement' else None, 'r-' + name))


def _pull(number, head, merged_at=None, **extra):
    extra.setdefault('merge_commit_sha', DIRECT if merged_at else None)
    return dict(number=number, state='closed', head={'sha': head}, merged=bool(merged_at),
                base={'repo': {'full_name': extra.pop('repo', REPO)}, 'ref': 'main'}, merged_at=merged_at, **extra)


def _api(monkeypatch, trace, pulls, *, associated=(), ancestors=(), repo=REPO,
         tip=TIP, reverse=None, branch='main', default='main', trees=(), unknown=()):
    calls = []
    real = subprocess.run

    def run(args, *a, **kw):
        if args[:2] != ['gh', 'api']:
            return real(args, *a, **kw)
        assert not trace.write_open()
        path = args[2].split('?')[0].removeprefix(f'repos/{repo}/')
        calls.append(path)
        if path == 'graphql':
            sha = re.search('oid:"([0-9a-f]{40})"', args[4])[1]
            found = None if sha in unknown else {
                '__typename': 'Tree' if sha in trees else 'Commit', 'oid': sha}
            data = {'data': {'repository': {'object': found}}}
        elif path == f'repos/{repo}':
            data = {'full_name': repo, 'default_branch': default} if default else None
        elif path == f'commits/{LEAF}/pulls':
            data = associated
        elif path == f'branches/{branch}':
            data = {'name': branch, 'commit': {'sha': tip}} if tip else None
        elif path.startswith('commits/') and path.endswith('/pulls'):
            data = [p for p in pulls if p.get('merge_commit_sha') == path.split('/')[1]]
            if reverse is not None:
                data = reverse
        elif path.startswith('compare/'):
            base, head = path[8:].split('...')
            ahead = (base, head) in ancestors or (base in (DIRECT, MERGE, LANDED) and head == TIP)
            data = {'status': 'ahead' if ahead else 'diverged', 'base_commit': {'sha': base},
                    'merge_base_commit': {'sha': base if ahead else 'f' * 40}}
        else:
            data = {f'pulls/{p["number"]}': p for p in pulls}.get(path)
        return subprocess.CompletedProcess(args, int(data is None), json.dumps(data), '')

    monkeypatch.setattr(github, 'check_gh_installed', lambda: True)
    monkeypatch.setattr(subprocess, 'run', run)
    return calls


def _direct(q, approved=FINAL, blocker=R0):
    _row(q, 'root', 'implement', 1396, 10)
    _row(q, BLOCKER, 'review', 1396, 20, prev_task_id='root', reviewed_sha=blocker,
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
         ancestors={(R0, LEAF)} | {(sha, FINAL) for sha in (R0, LEAF) if sha != missing})
    if missing:
        denied(q, _new_root(NEW, issue=1382), REFUSAL)
    else:
        assert q.enqueue(_new_root(NEW, issue=1382)) == NEW


@pytest.mark.parametrize('related', [False, True])
def test_exact_approval_still_needs_blocking_head(q, monkeypatch, trace, related):
    _direct(q)
    calls = _api(monkeypatch, trace, [_pull(1396, FINAL, '2026-12-19T05:29:39Z')],
                 ancestors={(R0, FINAL)} if related else set())
    if related:
        assert q.enqueue(_new_root(NEW, issue=1382)) == NEW
    else:
        denied(q, _new_root(NEW, issue=1382), REFUSAL)
    assert f'compare/{R0}...{FINAL}' in calls


@pytest.mark.parametrize('blocker', [None, R0[:8]])
def test_unreadable_review_head_refused(q, monkeypatch, trace, blocker):
    _direct(q, blocker=blocker)
    _api(monkeypatch, trace, [_pull(1396, FINAL, '2026-12-19T05:29:39Z')])
    denied(q, _new_root(NEW, issue=1382), REFUSAL)


def test_direct_merge_same_head(q, monkeypatch, trace):
    _direct(q, blocker=FINAL)
    calls = _api(monkeypatch, trace, [_pull(1396, FINAL, '2026-12-19T05:29:39Z')])
    assert q.enqueue(_new_root(NEW, issue=1382)) == NEW
    assert f'compare/{DIRECT}...{TIP}' in calls


@pytest.mark.parametrize('case', ['wrong_base', 'reset', 'unreadable', 'missing_binding',
                                  'wrong_head', 'wrong_commit', 'wrong_repo', 'wrong_time',
                                  'missing_commit', 'custom_base'])
def test_direct_landing_proof(q, monkeypatch, trace, case):
    _direct(q, blocker=FINAL)
    pull = _pull(1396, FINAL, '2026-12-19T05:29:39Z')
    if case in ('wrong_base', 'custom_base'):
        pull['base']['ref'] = 'release'
    if case == 'missing_commit':
        pull['merge_commit_sha'] = None
    binding = json.loads(json.dumps(pull))
    if case == 'wrong_head':
        binding['head']['sha'] = R0
    if case == 'wrong_commit':
        binding['merge_commit_sha'] = MERGE
    if case == 'wrong_repo':
        binding['base']['repo']['full_name'] = 'other/repo'
    if case == 'wrong_time':
        binding['merged_at'] = '2026-12-20T05:29:39Z'
    branch = 'release' if case == 'custom_base' else 'main'
    _api(monkeypatch, trace, [pull], branch=branch,
         # wrong_base: merged into release, and main does not contain that merge.
         tip={'reset': R0, 'wrong_base': R0, 'unreadable': None}.get(case, TIP),
         reverse=[] if case == 'missing_binding' else [binding])
    request = _new_root(NEW, issue=1382, base_branch=branch)
    if case == 'custom_base':
        assert q.enqueue(request) == NEW
    else:
        denied(q, request, REFUSAL)


@pytest.mark.parametrize('case', [
    'landed', 'unverified_work', 'unrecovered', 'unrelated', 'second_owner', 'prior_artifact', 'overlap',
])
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
    declaration = {'supersedes': 1384, 'failure_rca': {**RCA, 'lineage_root_task_id': old,
                       'superseded_pr': 1384, 'evidence_ref': BLOCKER}}
    failed = retry[:-3]
    _row(q, failed, 'implement', None, 1797606065 if case == 'overlap' else 1797604638,
         status='failed', cap_inherited_from=stamp, **declaration,
         commit=R0 if case == 'prior_artifact' else None)
    stash = '71fada61a224b8950f4d11e998f536608d4be7de'
    if case != 'unverified_work':
        with q._connect() as conn:
            conn.execute('UPDATE tasks SET error_info=? WHERE task_id=?', (json.dumps({
                'reason': 'wip_restore_conflict', 'final': True, 'wip_stash': stash}), failed))

    def recovered(db, repo, head, task, oid):
        assert not trace.write_open()
        assert (repo, head, task, oid) == (REPO, FINAL, failed, stash)
        return case != 'unrecovered'

    monkeypatch.setattr(gate, '_recovered_stash', recovered)
    _row(q, retry, 'implement', 1396, 1797606065, cap_inherited_from=stamp, **declaration)
    _row(q, 'review-athena1382-pr1396-claude-5cb3f369', 'review', 1396, 1797658117,
         prev_task_id=retry, reviewed_sha=FINAL, verdict='approve')
    _api(monkeypatch, trace, [_pull(1396, FINAL, '2026-12-19T05:29:39Z')],
         ancestors=set() if case == 'unrelated' else {(R0, FINAL)})
    if case != 'landed':
        assert denied(q, _new_root(NEW, issue=1382), REFUSAL).blocking_task_id == BLOCKER
        return
    with q._connect() as conn:
        parsed = gate._project_rows(conn, 'agent_crew')
        ids = {r['task_id']: (r, x) for r, x, *_ in parsed}
        graph = gate._build_landed_index(ids, parsed, landing_conn=conn)[2]
    assert graph[old] == {failed, retry}
    assert failed not in graph
    assert q.enqueue(_new_root(NEW, issue=1382)) == NEW
    assert 'cap_inherited_from' not in q.get_task(NEW).context


@pytest.mark.parametrize('case', [
    'landed', 'unrelated_blocker', 'wrong_sha', 'short_sha', 'unmerged', 'no_line', 'no_batch',
    'other_repo', 'diverged', 'squash', 'mismatch', 'reset', 'non_target', 'early', 'open_leaf', 'unrecorded', 'wrong_leaf',
])
def test_batch_landing(q, monkeypatch, trace, case):
    old = 'review-cont-athena1468-verify-cx-r0'
    blocker = '44d9340990fa93b43f04295821daf19e9cec8ce1'
    _row(q, 'impl', 'implement', 1468, 1797833008, issue=1465)
    _row(q, old, 'review', 1468, 1797844738, issue=1465, prev_task_id='impl',
         reviewed_sha=blocker, verdict='request_changes')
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
    if case == 'non_target':
        batch['base']['ref'] = 'staging'
    # The actual squash diverges from LEAF. Only its reviewed source contains LEAF.
    ancestors = set() if case == 'diverged' else {(LEAF, BATCH_HEAD)}
    if case != 'unrelated_blocker':
        ancestors.add((blocker, LEAF))
    if case == 'landed':
        ancestors.add((LEAF, MERGE))
    calls = _api(monkeypatch, trace, [leaf, batch], ancestors=ancestors,
                 tip=R0 if case == 'reset' else TIP,
                 reverse=[dict(batch, head={'sha': R0})] if case == 'mismatch' else None,
                 associated=[] if case == 'no_batch' else [batch])
    if case not in ('landed', 'squash'):
        denied(q, _new_root(issue=1465), REFUSAL)
        return
    for name in ('design-1465a-read-first-cx', 'design-1465b-exit-state-cx',
                 'design-1465c-lesson-match-cx', 'design-1465d-kr-inputs-cx'):
        assert q.enqueue(_new_root(name, issue=1465)) == name
        assert 'cap_inherited_from' not in q.get_task(name).context
    assert f'compare/{LEAF}...{BATCH_HEAD}' in calls
    assert f'commits/{MERGE}/pulls' in calls
    assert f'compare/{MERGE}...{TIP}' in calls


@pytest.mark.parametrize('reference,source', [
    (BLOCKER, 'typed'), (R0.upper(), 'typed'), ('c7207904048', 'typed'),
    (f'https://github.com/{REPO}/pull/1384#issuecomment-7207904048', 'typed'),
    (BLOCKER, 'rca'), (BLOCKER, 'description'), (BLOCKER, 'root'),
])
def test_admitted_declaration_survives_landing(q, monkeypatch, trace, reference, source):
    _row(q, 'old', 'implement', 1384, 10)
    _row(q, BLOCKER, 'review', 1384, 20, prev_task_id='old', reviewed_sha=R0,
         verdict='request_changes', chatgpt_reply_comment_id=7207904048)
    rca = dict(RCA, evidence_ref=reference, lineage_root_task_id='old')
    if source not in ('description', 'root'):
        rca['superseded_pr'] = 1384
    successor = _athena_task('replacement', issue=1382, pr_number=1396, failure_rca=rca)
    if source == 'typed':
        successor.context['supersedes'] = {'pr_number': 1384, 'lineage_root_task_id': 'old'}
    elif source == 'description':
        successor.description = 'Supersedes #1384'
    elif source == 'root':
        successor.context['supersedes'] = BLOCKER
    assert q.enqueue(successor) == 'replacement'
    stamp = q.get_task('replacement').context['cap_inherited_from']
    assert stamp['root_task_ids'] == ['old']
    assert stamp['pr_numbers'] == ([] if source == 'root' else [1384])
    _complete(q, 'replacement', pr_number=1396)
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET created_at=29, result_posted_at=30, status_changed_at=30 "
                     "WHERE task_id='replacement'")
    _row(q, 'approve', 'review', 1396, 40, prev_task_id='replacement',
         reviewed_sha=FINAL, verdict='approve')
    _api(monkeypatch, trace, [_pull(1396, FINAL, '2027-01-14T05:29:39Z')],
         ancestors={(R0, FINAL)})
    assert q.enqueue(_new_root(NEW, issue=1382)) == NEW


@pytest.mark.parametrize('reference', ['other-review', 'c777', LEAF, 'c999', 'old'])
def test_stamped_declaration_needs_owners_failed_evidence(q, monkeypatch, trace, reference):
    _row(q, 'old', 'implement', 1384, 10)
    _row(q, BLOCKER, 'review', 1384, 20, prev_task_id='old', reviewed_sha=R0,
         verdict='request_changes')
    _row(q, 'other-review', 'review', 1384, 21, issue=999, reviewed_sha=LEAF,
         verdict='request_changes', chatgpt_reply_comment_id=777)
    stamp = _stamp('old', 1384)
    stamp['root_task_ids'].append('other-review')
    _row(q, 'replacement', 'implement', 1396, 30, cap_inherited_from=stamp,
         supersedes={'pr_number': 1384, 'lineage_root_task_id': 'old'},
         failure_rca=dict(RCA, evidence_ref=reference, lineage_root_task_id='old', superseded_pr=1384))
    _row(q, 'approve', 'review', 1396, 40, prev_task_id='replacement',
         reviewed_sha=FINAL, verdict='approve')
    _api(monkeypatch, trace, [_pull(1396, FINAL, '2026-12-19T05:29:39Z')],
         ancestors={(R0, FINAL)})
    denied(q, _new_root(NEW, issue=1382), REFUSAL)


def _stamp(root, pr):
    return {'root_task_ids': [root], 'pr_numbers': [pr], 'fix_rounds': 1, 'extra_rounds': 0,
                'corrective_rounds': 0, 'exhausted': True}


@pytest.mark.parametrize('case', [
    'ordinary', 'historical', 'unrelated', 'unmerged', 'missing_approval', 'changed_head', 'no_declaration',
    'ambiguous', 'other_repo', 'missing_prior', 'stamp_only', 'missing_rca', 'unstamped', 'wrong_prior', 'early', 'cycle', 'deep', 'recursive',
])
def test_replacement(q, monkeypatch, trace, case):
    root = 'impl-7181a07b'
    successor = 'impl-4810-horizon-unknown-r0'
    request = 'impl-4810-okx-crypto-names-r0'
    rc = '90568f3c3ecfbbb1f8eae7370466aa42f08c4b1e'
    target = {'repo': ALPHA, 'issue': 4810}
    _row(q, root, 'implement', 6121, 1793202766, **target)
    _row(q, 'review-impl-7181a07b-r0', 'review', 6121, 1793203350, prev_task_id=root,
         reviewed_sha=rc, verdict='request_changes', **target)
    _row(q, 'fix', 'implement', 6121, 1793206496, prev_task_id='review-impl-7181a07b-r0',
         result_commit='b8bae2eb6a88fc43ab518b1236d7571b28cb0357', **target)
    _row(q, 'last-review', 'review', 6121, 1793206546, status='cancelled',
         prev_task_id='fix', **target)
    prior, number, evidence = root, 6121, 'review-impl-7181a07b-r0'
    for i in range({'recursive': 2, 'deep': 256}.get(case, 0)):
        name = f'intermediate-{i}'
        _row(q, name, 'implement', 7000+i, 1793300000+i*10, supersedes=number,
             cap_inherited_from=_stamp(prior, number),
             failure_rca=dict(RCA, evidence_ref=evidence, superseded_pr=number), **target)
        prior, number, evidence = name, 7000+i, f'review-{i}'
        _row(q, evidence, 'review', number, 1793300002+i*10, prev_task_id=name,
             reviewed_sha=rc, verdict='request_changes', **target)
    stamp = _stamp(prior, number)
    declaration = {'cap_inherited_from': stamp, 'supersedes': number,
                   'failure_rca': dict(RCA, superseded_pr=number, evidence_ref=evidence)}
    if case in ('historical', 'ambiguous'):
        _row(q, 'impl-62a4d5f3', 'implement', 6121, 1793216505, **target)
        stamp['root_task_ids'].append('impl-62a4d5f3')
        if case == 'historical':
            declaration['failure_rca']['lineage_root_task_id'] = root
            declaration['supersedes'] = {'pr_number': 6121, 'lineage_root_task_id': root}
            _row(q, 'impl-be0ac9b3', 'implement', 6121, 1793247058, status='failed',
                 repo=None, issue=4810)
            stamp['root_task_ids'].append('impl-be0ac9b3')
    if case == 'no_declaration':
        declaration.clear()
    if case == 'stamp_only':
        del declaration['supersedes'], declaration['failure_rca']
    if case == 'missing_rca':
        del declaration['failure_rca']
    if case == 'unstamped':
        del declaration['cap_inherited_from']
    if case == 'wrong_prior':
        declaration['supersedes'] = 9999
    if case == 'missing_prior':
        stamp['root_task_ids'].append('missing')
    if case == 'cycle':
        _row(q, 'cycle-review', 'review', 6340, 1798089750, prev_task_id=successor,
             reviewed_sha=rc, verdict='request_changes', **target)
        with q._connect() as conn:
            conn.execute("UPDATE tasks SET context=? WHERE task_id=?", (json.dumps(dict(
                target, supersedes=6340, cap_inherited_from=_stamp(successor, 6340),
                failure_rca=dict(RCA, superseded_pr=6340, evidence_ref='cycle-review'))), root))
    dest = dict(target, repo='other/repo') if case == 'other_repo' else target
    _row(q, successor, 'implement', 6340, 1798089740, **dest, **declaration)
    if case != 'missing_approval':
        _row(q, 'approve', 'review', 6340, 1798090004, prev_task_id=successor,
             reviewed_sha=R0 if case == 'changed_head' else SUCCESSOR, verdict='approve', **dest)
    at = {'early': '2026-10-30T08:51:57Z', 'unmerged': None}.get(case, '2026-12-24T08:51:57Z')
    pull = _pull(6340, SUCCESSOR, at, merge_commit_sha=LANDED, repo=ALPHA)
    calls = _api(monkeypatch, trace, [pull], repo=ALPHA,
                 ancestors=set() if case == 'unrelated' else {(R0, SUCCESSOR), (rc, SUCCESSOR)})
    if case in ('ordinary', 'historical', 'recursive'):
        assert q.enqueue(_new_root(request, **target)) == request
        assert 'cap_inherited_from' not in q.get_task(request).context
        assert 'pulls/6121' not in calls
    else:
        denied(q, _new_root(request, **target), REFUSAL)


def test_recovered_stash_requires_exact_tracked_and_untracked_objects(tmp_path):
    db = tmp_path / 'tasks.db'
    db.touch()
    work = tmp_path / 'repo'
    work.mkdir()
    (tmp_path / 'state.json').write_text(json.dumps({'db': str(db), 'repo_path': str(work)}))

    def git(*args):
        return subprocess.check_output(['git', '-C', str(work), *args], text=True).strip()

    git('init', '-q')
    git('config', 'user.name', 'Crew')
    git('config', 'user.email', 'crew@example.com')
    git('remote', 'add', 'origin', f'https://github.com/{REPO}.git')
    tracked = work / 'tracked'
    tracked.write_text('old')
    git('add', 'tracked')
    git('commit', '-qm', 'base')
    tracked.write_text('saved')
    (work / 'extra').write_text('new')
    git('stash', 'push', '-u', '-m', 'agent_crew wip failed')
    stash = git('rev-parse', 'refs/stash')
    git('stash', 'apply', stash)
    git('commit', '-qam', 'only tracked')
    assert not gate._recovered_stash(str(db), REPO, git('rev-parse', 'HEAD'), 'failed', stash)
    git('add', 'extra')
    git('commit', '--amend', '-qm', 'recover both')
    git('commit', '--allow-empty', '-qm', 'reviewed')
    head = git('rev-parse', 'HEAD')
    assert gate._recovered_stash(str(db), REPO, head, 'failed', stash)
    assert not gate._recovered_stash(str(db), REPO, head, 'other', stash)
    assert not gate._recovered_stash(str(db), 'other/repo', head, 'failed', stash)
