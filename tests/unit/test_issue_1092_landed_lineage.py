"""#1092: a landed lineage is not a failed correction for a new root.

Covers:
- 3a. live shape (3 request_changes -> pinned approve -> PR merged at exact head -> new root admitted)
- 3b. approved but PR open / closed -> still refused UNKNOWN_LINEAGE:work_intent_unresolved
- 3c. merged state unknown / lookup exception / incomplete metadata -> fail closed, still refused
- 3d. unresolved request_changes (even if PR merged) -> still refused
- A merged fix with a cancelled or absent re-review can resolve earlier failures
- 3e. requests bound to landed L1 (prev_task_id, lineage_root_task_id, same PR, work_intent)
      still keep L1's durable AND legacy cap receipts; owner_gate / canary HOLD still refuse
- Finding 1 (pinned artifact & result/merge chronology):
  - github.pr_landing_metadata uses source head.sha (not squash merge_commit_sha) and fails closed
  - exact HEAD A vs HEAD B mismatch refuses; missing/conflicting PR or reviewed_sha refuses
  - reversed creation vs result order: RC created=10 result=40 vs approve created=20 result=30 refuses;
    older-created approve (created=10 result=40) resolving later-created RC (created=20 result=30) admits;
    exact tie or missing result timestamp or merge before RC refuses
  - post-approval failed test exception admits ONLY when the approved merged artifact matches
- Finding 2 (authoritative latest disposition & supersession integrity):
  - older PR 1298 merged + newer PR 1299 open & RC + later approve of 1298 still refuses
    (both same-root and superseding-root, plus cyclic PR link and parallel PR fork)
  - reversed creation/completion order across superseding roots refuses
  - missing/malformed lineage member or missing/contradictory supersession binding fails closed
  - valid superseding latest-merged control admits; mixed landed + unlanded lineages on same issue refuses
- Lock safety:
  - no network / gh call ever runs inside the SQLite write lock (including on locked re-read)
"""
import json
import sqlite3
import subprocess
import time
from dataclasses import asdict
from datetime import datetime, timezone

import pytest

from agent_crew import github, lineage_human_gate as gate
from agent_crew.lineage_human_gate import LEGACY_LINEAGE_END_CUTOFF
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue

from tests.unit.test_issue_1081cr_lineage_admission import (  # noqa: F401
    RCA, REPO, bind_intent, denied, design, exhausted, extra, finish, q as q, refuse, review,
    signed_queue, task,
)
from tests.unit.test_issue_1194_lock_hold_r2 import begins, trace as trace
from tests.unit.test_issue_1216_rev3 import intent
from tests.unit.test_issue_1216_supersede_rca_gate import corrective
from tests.unit.test_issue_1515_design_rebuild_round import (
    MERGE, chain, gh as gh, pull, rebuild,
)


ATHENA_REPO = 'truhojunbot-tech/athena'
UMBRELLA_ISSUE = 1293
PR_LANDED = 1298
HEAD_A = 'a' * 40
HEAD_B = 'b' * 40
SQUASH_SHA = '9' * 40


def _merged(head_sha=HEAD_A, merged_at=None):
    return {
        'state': 'merged',
        'head_sha': head_sha,
        'merged_at': time.time() + 60.0 if merged_at is None else merged_at,
    }


def _open(head_sha=HEAD_A):
    return {'state': 'open', 'head_sha': head_sha, 'merged_at': None}


def _closed(head_sha=HEAD_A):
    return {'state': 'closed', 'head_sha': head_sha, 'merged_at': None}


def _unknown():
    return {'state': 'unknown', 'head_sha': '', 'merged_at': None}


def _athena_task(name, kind='implement', *, repo=ATHENA_REPO, issue=UMBRELLA_ISSUE,
                 pr_number=PR_LANDED, **context):
    ctx = {'repo': repo, 'issue': issue, 'risk_tier': 1, 'crew_run_branch': True,
           'fix_round_grant': 0, **context}
    if pr_number is not None and 'pr_number' not in context:
        ctx['pr_number'] = pr_number
    return TaskRequest(
        task_id=name, task_type=kind, description='bounded fix',
        project='agent_crew', branch=f'agent/{name}',
        pr_number=pr_number, context=ctx,
    )


def _complete(q, name, *, pr_number=PR_LANDED, verdict=None, status='completed'):
    findings = ['HIGH src/x.py:1 - finding'] if verdict == 'request_changes' else []
    q.submit_result(name, TaskResult(
        task_id=name, status=status, summary='result',
        pr_number=pr_number, verdict=verdict, findings=findings,
    ))


def _live_lineage(q, *, approve=True, rounds=3, repo=ATHENA_REPO,
                  issue=UMBRELLA_ISSUE, pr_number=PR_LANDED, prefix='l1',
                  approved_sha=HEAD_A, rc_sha_prefix='0'):
    """Build a lineage with ``rounds`` request_changes reviews and an optional pinned approve."""
    root_id = f'{prefix}-root'
    q.enqueue(_athena_task(root_id, repo=repo, issue=issue, pr_number=pr_number))
    _complete(q, root_id, pr_number=pr_number)
    parent = root_id
    for idx in range(rounds):
        rev_id = f'{prefix}-rev{idx}'
        q.enqueue(_athena_task(rev_id, 'review', repo=repo, issue=issue,
                               pr_number=pr_number, prev_task_id=parent,
                               reviewed_sha=f'{rc_sha_prefix}{idx:039x}'))
        _complete(q, rev_id, pr_number=pr_number, verdict='request_changes')
        fix_id = f'{prefix}-fix{idx + 1}'
        q.enqueue(_athena_task(fix_id, 'implement', repo=repo, issue=issue,
                               pr_number=pr_number, prev_task_id=rev_id,
                               fix_round=idx + 1))
        _complete(q, fix_id, pr_number=pr_number)
        parent = fix_id
    if approve:
        approve_id = f'{prefix}-rev-approve'
        extra_ctx = {'reviewed_sha': approved_sha} if approved_sha is not None else {}
        q.enqueue(_athena_task(approve_id, 'review', repo=repo, issue=issue,
                               pr_number=pr_number, prev_task_id=parent, **extra_ctx))
        _complete(q, approve_id, pr_number=pr_number, verdict='approve')
        return root_id, approve_id
    return root_id, parent


def _new_root(name='impl-new-root', *, repo=ATHENA_REPO, issue=UMBRELLA_ISSUE, **context):
    return _athena_task(name, repo=repo, issue=issue, pr_number=None, **context)


def _mock_target_landing(monkeypatch, ancestors=()):
    # The synthetic review rounds in _live_lineage precede HEAD_A.
    graph = {(f'{prefix}{i:039x}', HEAD_A) for prefix in ('0', '1') for i in range(3)}
    graph.update(ancestors)
    monkeypatch.setattr(github, 'commit_contains', lambda repo, head, base: (base, head) in graph)
    monkeypatch.setattr(github, 'landing_base_tip', lambda *_: SQUASH_SHA)
    monkeypatch.setattr(github, 'verified_landing_at', lambda repo, pr, meta, *_: meta['merged_at'])


def _mock_pr_metadata(monkeypatch, records, *, ancestors=()):
    calls = []

    def fake_pr_landing_metadata(pr_number, repo=None, timeout=20.0, cwd=None):
        calls.append((repo, int(pr_number)))
        value = records.get((repo, int(pr_number)), _unknown())
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(github, 'pr_landing_metadata', fake_pr_landing_metadata)
    _mock_target_landing(monkeypatch, ancestors)
    return calls


@pytest.fixture
def rollback_journal(monkeypatch):
    # Shared queues where WAL sidecars cannot carry the DB's ACL (#1410).
    monkeypatch.setattr('agent_crew.queue._wal_sidecars_shareable', lambda path: False)


@pytest.mark.parametrize('case, refusal', [
    ('athena-618-x1', None),
    ('open', 'nonretroactive_lineage'),
    ('closed', 'nonretroactive_lineage'),
    ('unknown', 'nonretroactive_lineage'),
    ('unverified', 'nonretroactive_lineage'),
    ('other-base', 'nonretroactive_lineage'),
    ('cold-fallback', 'nonretroactive_lineage'),
    ('conflicting-pr', 'nonretroactive_lineage'),
    ('same-pr', 'nonretroactive_lineage'),
    ('old-after-landing', 'nonretroactive_lineage'),
    ('repo', 'conflicting_lineage_repo'),
    ('issue', 'conflicting_lineage_issue'),
    ('held', 'owner_gate'),
    ('capability', 'excluded_or_unknown_capability'),
    ('inherited', 'extra_rounds_exhausted'),
    ('spent', 'extra_rounds_exhausted'),
    ('corrective', None),
    ('design', None),
    ('design-torn-refusal', None),
    ('design-rebuild', None),
])
def test_authority_age_stops_only_at_verified_other_pr(
        rollback_journal, q, monkeypatch, tmp_path, case, refusal, gh, trace):
    """Athena #618: the Nov 21 review is the required parent of the Dec 29 build."""
    landed = datetime(2026, 11, 21, 12, tzinfo=timezone.utc).timestamp()
    current = datetime(2026, 12, 29, tzinfo=timezone.utc).timestamp()
    if case == 'design-rebuild':
        # This grant starts a new branch without a PR. Its design landing is
        # already verified by the rebuild gate.
        chain(q)
        with q._connect() as conn:
            conn.execute("UPDATE tasks SET created_at=? WHERE task_id='design-1'", (landed,))
        assert q.enqueue(rebuild()) == 'rebuild'
        return

    old_pr = 1754 if case == 'same-pr' else 619
    root, approval = _live_lineage(q, issue=618, pr_number=old_pr, rounds=0)
    target = dict(repo=ATHENA_REPO, issue=618, pr_number=1754)
    q.enqueue(_athena_task('build', prev_task_id=approval, **target))

    def refused_review(parent, name):
        _complete(q, parent, pr_number=1754)
        q.enqueue(_athena_task(name, 'review', prev_task_id=parent, **target))
        _complete(q, name, pr_number=1754, verdict='request_changes')
        refuse(q, name)

    def grant(request):
        request.context.update(target)
        request.context['technical_extra_round']['issue'] = f'{ATHENA_REPO}#618'
        return request

    refused_review('build', 'review')
    request = grant(extra('x1'))
    is_design = case in ('design', 'design-torn-refusal')
    if is_design or case in ('corrective', 'spent'):
        q.enqueue(request)
        refused_review('x1', 'review2')
        q.enqueue(grant(extra('x2', 'review2', 'c222')))
        refused_review('x2', 'review3')
        request = grant(extra('x3', 'review3', 'c333'))
        if case == 'corrective':
            request = grant(corrective(model_escalation={'claude': 'claude-fable-5-1'}))
        if is_design:
            request = grant(design('third', 'review3'))
            binding = (ATHENA_REPO, '618', root, 'review3', '333', 'third', '7671297929')
            q = signed_queue(q, tmp_path, binding=binding)

    with q._connect() as conn:
        conn.execute("UPDATE tasks SET created_at=?", (current,))
        conn.executemany("UPDATE tasks SET created_at=?, result_posted_at=?, status_changed_at=? "
                         "WHERE task_id=?", [(landed - 60, landed - 50, landed - 50, root),
                                             (landed - 40, landed - 30, landed - 30, approval)])
        if case == 'old-after-landing':
            conn.execute("UPDATE tasks SET created_at=? WHERE task_id='build'", (landed + 60,))
    changes = {
        'repo': {'repo': REPO}, 'issue': {'issue': 617}, 'held': {'owner_gate': 'HOLD'},
        'capability': {'capability_tags': ['orders']},
        'inherited': {'cap_inherited_from': dict(fix_rounds=1, extra_rounds=2, corrective_rounds=0)},
    }
    if case in changes:
        q.patch_context(root, changes[case])
    q.patch_context(approval, {'pr_state': 'merged', 'landed_at': landed})
    if case == 'conflicting-pr':
        q.patch_context(approval, {'pr_number': 620})
    if case == 'other-base':
        request.context['base_branch'] = 'release'
    if case == 'cold-fallback':
        monkeypatch.setattr(TaskQueue, '_admission_precheck', lambda *a, **kw: None)
    if case == 'design-torn-refusal':
        q.patch_context(root, {'owner_gate': 'HOLD'})

    # Exercise verified_landing_at, including the merge association and pinned base.
    old = pull(old_pr, HEAD_A, 'agent/618', merged=case not in ('open', 'closed'))
    if old['merged']:
        old['merged_at'] = '2026-11-21T12:00:00Z'
    if case == 'closed':
        old['state'] = 'closed'
    if case != 'unknown':
        gh[f'repos/{ATHENA_REPO}/pulls/{old_pr}'] = old
    if case != 'unverified':
        gh[f'repos/{ATHENA_REPO}/commits/{MERGE}/pulls'] = [old]
    calls = []
    metadata = github.pr_landing_metadata

    def read(pr, repo, **kwargs):
        calls.append((repo, pr, trace.write_open()))
        if is_design and len(calls) == 1:
            # A writer can commit during the CLI lookup. The refreshed
            # decision must reuse this verified landing.
            with sqlite3.connect(q.db_path, timeout=0) as other:
                if case == 'design-torn-refusal':
                    # The unlocked pass still sees HOLD in its parsed rows.
                    other.execute("UPDATE tasks SET context=json_remove(context, '$.owner_gate') "
                                  "WHERE task_id=?", (root,))
                else:
                    other.execute("INSERT INTO task_exec_events (task_id, event, at, fields) "
                                  "VALUES ('elsewhere', 'probe', 0, '{}')")
        return metadata(pr, repo=repo, **kwargs)

    monkeypatch.setattr(github, 'pr_landing_metadata', read)
    if is_design:
        from agent_crew.design_decision_id import main
        path = tmp_path / 'request.json'
        path.write_text(json.dumps(asdict(request)))
        trace.statements.clear()
        main([str(q.db_path), str(path)])
        assert calls == [(ATHENA_REPO, 619, False)]
        assert 'BEGIN' in trace.statements
    if refusal:
        denied(q, request, refusal)
    else:
        assert q.enqueue(request) == request.task_id
    if case == 'athena-618-x1':
        assert calls == [(ATHENA_REPO, 619, False)]
    if case in ('same-pr', 'cold-fallback', 'old-after-landing', 'conflicting-pr'):
        assert calls == []


@pytest.mark.parametrize('history, parents, destination, allowed', [
    pytest.param([('root', 100, 20, None), ('build', 100, 40, 'root'),
                  ('sibling', 200, 41, 'root')], ['build'], 100, False, id='merged-sibling'),
    pytest.param([('prior', 619, 21, None), ('build', 1754, 22, 'prior'),
                  ('sibling', 1800, 40, 'prior')], ['build'], 1754, False, id='sibling-after-landing'),
    pytest.param([('root', 1754, 20, None), ('child', 619, 21, 'root')],
                 ['root'], 1754, False, id='merged-child'),
    pytest.param([('root', 1754, 20, None), ('mid', 620, 40, 'root')],
                 ['mid'], 1754, False, id='return-to-old-pr'),
    pytest.param([('z-approval', 619, 21, None), ('a-build', 1754, 21, 'z-approval')],
                 ['a-build'], 1754, False, id='tied-child'),
    pytest.param([('prior', 619, 21, None), ('post619', 619, 22, 'prior')],
                 ['post619'], 1754, False, id='after-merge'),
    pytest.param([('root', 100, 20, None), ('child', 619, 21, 'root')],
                 ['root'], 1754, False, id='child-of-unmerged-ancestor'),
    pytest.param([('root', 100, 20, None), ('left', 619, 21, 'root'),
                  ('right', 101, 20, 'root')], ['left', 'right'], 1754, False, id='uncovered-parent'),
    pytest.param([('root', 100, 20, None), ('left', 619, 21, 'root'),
                  ('right', 620, 40, 'root')], ['left', 'right'], 1754, True, id='both-landed'),
    pytest.param([('root', 100, 20, None), ('at-merge', 619, 21, 'root')],
                 ['at-merge'], 1754, True, id='exact-merge-time'),
])
def test_age_requires_a_landing_on_each_parent_path(
        q, monkeypatch, history, parents, destination, allowed):
    """Days count from Nov 1. Only 619 (Nov 21) and the December side PRs landed."""
    def day(n):
        return datetime(2026, 11, 1, tzinfo=timezone.utc).timestamp() + (n - 1) * 86400

    for name, pr, _, parent in history:
        links = {'prev_task_id': parent} if parent else {}
        q.enqueue(task(name, pr_number=pr, **links))
        _complete(q, name, pr_number=pr)
    links = dict(zip(('prev_task_id', 'parent_task_id'), parents))
    q.enqueue(task('review', 'review', pr_number=destination, **links))
    _complete(q, 'review', pr_number=destination, verdict='request_changes')
    refuse(q, 'review')
    with q._connect() as conn:
        conn.executemany('UPDATE tasks SET created_at=? WHERE task_id=?',
                         [(day(created), name) for name, _, created, _ in history])
    calls = _mock_pr_metadata(monkeypatch, {
        (REPO, pr): _merged(merged_at=day(21 if pr == 619 else 42))
        for pr in (619, 620, 200, 1800)
    })
    request = extra('x1', pr_number=destination)
    if allowed:
        assert q.enqueue(request) == 'x1'
        assert {number for _, number in calls} == {pr for _, pr, _, _ in history if pr != 100}
    else:
        denied(q, request, 'nonretroactive_lineage')
    assert all(number not in (200, 1800, destination) for _, number in calls)


# ── PR metadata helper unit tests (squash merge source head, fail-closed) ─────


def test_pr_landing_metadata_reads_source_head_not_squash_merge_commit(monkeypatch):
    """Squash-merged PR returns source head.sha, not merge_commit_sha."""
    payload = {
        'number': 1298,
        'state': 'closed',
        'merged': True,
        'merged_at': '2026-12-16T10:30:00Z',
        'merge_commit_sha': SQUASH_SHA,
        'head': {'sha': HEAD_A.upper()},
    }
    monkeypatch.setattr(github, 'check_gh_installed', lambda: True)
    monkeypatch.setattr(
        subprocess, 'run',
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, json.dumps(payload), ''),
    )
    meta = github.pr_landing_metadata(1298, repo=ATHENA_REPO)
    assert meta['state'] == 'merged'
    assert meta['head_sha'] == HEAD_A
    assert meta['head_sha'] != SQUASH_SHA
    assert isinstance(meta['merged_at'], float) and meta['merged_at'] > 0


@pytest.mark.parametrize('payload', [
    {'number': 1298, 'state': 'open', 'merged': True, 'merged_at': '2026-12-16T10:30:00Z',
     'head': {'sha': HEAD_A}},
    {'number': 1298, 'state': 'closed', 'merged': True, 'merged_at': None,
     'head': {'sha': HEAD_A}},
    {'number': 1298, 'state': 'closed', 'merged': False, 'merged_at': '2026-12-16T10:30:00Z',
     'head': {'sha': HEAD_A}},
    {'number': 1298, 'state': 'closed', 'merged': True, 'merged_at': '2026-12-16T10:30:00Z',
     'head': {'sha': 'not-a-sha'}},
    {'number': 9999, 'state': 'closed', 'merged': True, 'merged_at': '2026-12-16T10:30:00Z',
     'head': {'sha': HEAD_A}},
])
def test_pr_landing_metadata_fails_closed_on_contradictory_or_incomplete_payload(monkeypatch, payload):
    monkeypatch.setattr(github, 'check_gh_installed', lambda: True)
    monkeypatch.setattr(
        subprocess, 'run',
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, json.dumps(payload), ''),
    )
    assert github.pr_landing_metadata(1298, repo=ATHENA_REPO) == _unknown()


# ── Acceptance 3a-3e ──────────────────────────────────────────────────────────


def test_3a_live_shape_landed_lineage_admits_new_root(q, monkeypatch):
    """3 request_changes reviews then pinned approve + PR merged at exact head -> admitted."""
    _live_lineage(q, approve=True, rounds=3, approved_sha=HEAD_A)
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged(HEAD_A)})
    assert q.enqueue(_new_root('impl-athena1293-falsifier-lint-gemini')) == (
        'impl-athena1293-falsifier-lint-gemini'
    )
    assert calls == [(ATHENA_REPO, PR_LANDED)]


@pytest.mark.parametrize('meta', [_open(HEAD_A), _closed(HEAD_A)])
def test_3b_approved_but_unmerged_pr_still_refused(q, monkeypatch, meta):
    """Approved lineage whose PR is still open or closed-unmerged still refuses."""
    _live_lineage(q, approve=True, rounds=3, approved_sha=HEAD_A)
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): meta})
    denied(q, _new_root(), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == [(ATHENA_REPO, PR_LANDED)]


@pytest.mark.parametrize('outcome', [
    _unknown(),
    {'state': 'merged', 'head_sha': '', 'merged_at': time.time() + 60.0},
    {'state': 'merged', 'head_sha': HEAD_A, 'merged_at': None},
    TimeoutError('gh timeout'),
    OSError('gh missing'),
])
def test_3c_unknown_or_failing_pr_metadata_lookup_fails_closed(q, monkeypatch, outcome):
    """Unknown state, incomplete merge metadata, or lookup exception must fail closed."""
    _live_lineage(q, approve=True, rounds=3, approved_sha=HEAD_A)
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): outcome})
    denied(q, _new_root(), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == [(ATHENA_REPO, PR_LANDED)]


def test_3d_request_changes_without_approve_still_refused(q, monkeypatch):
    """A request for changes after the last completed fix still blocks a merged PR."""
    _, last = _live_lineage(q, approve=False, rounds=2)
    q.enqueue(_athena_task('last-review', 'review', prev_task_id=last, reviewed_sha=HEAD_A))
    _complete(q, 'last-review', verdict='request_changes')
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged(HEAD_A)})
    denied(q, _new_root(), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == []


def _cancelled_rereview(q):
    _, fix = _live_lineage(q, approve=False, rounds=1)
    q.enqueue(_athena_task('rereview', 'review', prev_task_id=fix))
    assert q.cancel('rereview')
    return fix


@pytest.mark.parametrize('commit', [None, HEAD_A.upper()])
def test_cancelled_rereview_merged_after_fix_admits_fresh_root(q, monkeypatch, commit):
    fix = _cancelled_rereview(q)
    if commit is not None:
        q.merge_task_context(fix, {'result_commit': commit})
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged()})
    assert q.enqueue(_new_root()) == 'impl-new-root'
    assert calls == [(ATHENA_REPO, PR_LANDED)]


def test_cancelled_rereview_resolves_unbound_correction_for_new_intent(q, monkeypatch):
    """Legacy reviews on alpha #4810 have a PR in context only and no admitted intent."""
    repo = 'truhojun/alpha_engine'
    target = dict(repo=repo, issue=4810, pr_number=6121)
    _, fix = _live_lineage(q, approve=False, rounds=1, **target)
    q.enqueue(_athena_task('rereview', 'review', prev_task_id=fix, **target))
    assert q.cancel('rereview')
    q.merge_task_context(fix, {'result_commit': HEAD_A})
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET pr_number=NULL WHERE task_type='review'")
        record = dict(external_operation_id='fresh', project='agent_crew', repo=repo, issue=4810,
                      coordinator_identity='coordinator', coordinator_session='session',
                      priority=1, risk_tier=1, execution_slo_s=300)
        q._insert_work_intent_on(conn, record, None, 1)
    request = _new_root(repo=repo, issue=4810, external_operation_id='fresh',
                        changed_paths=['src/new.py'])
    _mock_pr_metadata(monkeypatch, {(repo, 6121): _merged(HEAD_B)})
    denied(q, request, 'UNKNOWN_LINEAGE:correction_intent_unresolved')
    _mock_pr_metadata(monkeypatch, {(repo, 6121): _merged(HEAD_A)})
    assert q.enqueue(request) == 'impl-new-root'


def test_merged_fix_without_rereview_admits_fresh_root(q, monkeypatch):
    _live_lineage(q, approve=False, rounds=2)
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged()})
    assert q.enqueue(_new_root()) == 'impl-new-root'
    assert calls == [(ATHENA_REPO, PR_LANDED)]


def test_admission_without_same_target_failure_skips_landed_prefetch(q, monkeypatch):
    """#1236: a completed implement alone must not trigger the landed pre-fetch."""
    _live_lineage(q, approve=False, rounds=0)
    q.enqueue(_athena_task('other-rev', 'review', issue=UMBRELLA_ISSUE + 1, pr_number=PR_LANDED + 1))
    _complete(q, 'other-rev', pr_number=PR_LANDED + 1, verdict='request_changes')
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged()})
    builds = []
    original = gate._build_landed_index
    monkeypatch.setattr(gate, '_build_landed_index',
                        lambda *a, **k: builds.append(1) or original(*a, **k))
    assert q.enqueue(_new_root()) == 'impl-new-root'
    assert calls == []
    assert builds == []


def test_unrelated_intent_skips_landed_prefetch_during_gate_recheck(q, monkeypatch):
    """#1236: unrelated history must not reparse the root or probe its own cap receipts."""
    exhausted(q, script_test={'head': {'sha': 'abc'}})
    q.enqueue(task('other-root', issue=99999, pr_number=222))
    _complete(q, 'other-root', pr_number=222)
    q.enqueue(task('other-review', 'review', issue=99999, pr_number=222,
                   prev_task_id='other-root'))
    _complete(q, 'other-review', pr_number=222, verdict='request_changes')
    bind_intent(q, 'other-op', ['other-root', 'other-review'], issue=99999)

    seen, builds, probes = [], [], []
    links = gate._lineage_links
    build = gate._build_landed_index
    refusals = gate.durable_cap_refusals

    def race(ctx):
        if 'script_test' in ctx:
            seen.append(ctx.get('owner_gate'))
            if len(seen) == 1:
                with sqlite3.connect(q.db_path, timeout=0) as writer:
                    writer.execute("UPDATE tasks SET context=json_set(context, '$.owner_gate', "
                                   "'HOLD') WHERE task_id='root'")
        return links(ctx)

    def record_probe(conn, task_ids):
        ids = list(task_ids)
        probes.extend(node for node in ids if node.startswith('other-'))
        return refusals(conn, ids)

    monkeypatch.setattr(gate, '_lineage_links', race)
    monkeypatch.setattr(gate, '_build_landed_index',
                        lambda *a, **k: builds.append(1) or build(*a, **k))
    monkeypatch.setattr(gate, 'durable_cap_refusals', record_probe)
    denied(q, extra('incoming'), 'owner_gate')
    assert builds == []
    assert probes == []
    assert seen == [None, 'HOLD']


def test_uninserted_work_intent_supplies_landed_prefetch_target(q, monkeypatch):
    _cancelled_rereview(q)
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged()})
    record = dict(external_operation_id='new-op', project='agent_crew', repo=REPO, issue=1081,
                  target_repo=ATHENA_REPO, target_issue=UMBRELLA_ISSUE,
                  coordinator_identity='coordinator', coordinator_session='session',
                  priority=1, risk_tier=1, execution_slo_s=300)
    request = _new_root(external_operation_id='new-op', changed_paths=['src/new.py'])
    del request.context['repo'], request.context['issue']
    assert q.enqueue(request, _work_intent=record) == 'impl-new-root'
    assert calls == [(ATHENA_REPO, PR_LANDED)]


@pytest.mark.parametrize('meta', [_closed(), _open(), _unknown(), TimeoutError('gh timeout')])
def test_cancelled_rereview_requires_known_merge(q, monkeypatch, meta):
    _cancelled_rereview(q)
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): meta})
    denied(q, _new_root(), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == [(ATHENA_REPO, PR_LANDED)]


@pytest.mark.parametrize('metadata', [
    {'result_commit': HEAD_B}, {'result_commit': HEAD_A[:8]}, {'result_commit': 123},
    {'result_commit': HEAD_A, 'commit_sha': HEAD_B}, {'result_artifact': {'commit': HEAD_B}},
])
def test_cancelled_rereview_requires_matching_recorded_fix_sha(q, monkeypatch, metadata):
    fix = _cancelled_rereview(q)
    q.merge_task_context(fix, metadata)
    _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged()})
    denied(q, _new_root(), 'UNKNOWN_LINEAGE:work_intent_unresolved')


def test_cancelled_rereview_requires_strictly_later_merge(q, monkeypatch):
    fix = _cancelled_rereview(q)
    with q._connect() as conn:
        at = conn.execute('SELECT result_posted_at FROM tasks WHERE task_id=?', (fix,)).fetchone()[0]
    _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged(merged_at=at)})
    denied(q, _new_root(), 'UNKNOWN_LINEAGE:work_intent_unresolved')


@pytest.mark.parametrize('timestamp', ['missing', 'tied'])
def test_cancelled_rereview_requires_unambiguous_fix_time(q, monkeypatch, timestamp):
    fix = _cancelled_rereview(q)
    with q._connect() as conn:
        at = conn.execute("SELECT result_posted_at FROM tasks WHERE task_id='l1-root'").fetchone()[0]
        conn.execute("UPDATE tasks SET result_posted_at=? WHERE task_id=?",
                     (None if timestamp == 'missing' else at, fix))
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged()})
    denied(q, _new_root(), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == []


def test_cancellation_does_not_erase_recorded_adverse_verdict(q, monkeypatch):
    _cancelled_rereview(q)
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET verdict='request_changes' WHERE task_id='rereview'")
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged()})
    denied(q, _new_root(), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == []


@pytest.mark.parametrize('kind', ['review', 'test'])
def test_external_adverse_result_on_same_pr_blocks_unreviewed_fix(q, monkeypatch, kind):
    _cancelled_rereview(q)
    q.enqueue(_athena_task('external', kind, issue=999, reviewed_sha=HEAD_A))
    if kind == 'review':
        _complete(q, 'external', verdict='request_changes')
    else:
        _complete(q, 'external', status='failed')
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged()})
    denied(q, _new_root(), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == []


@pytest.mark.parametrize('kind,status', [('test', 'failed'), ('implement', 'failed'),
                                         ('implement', 'cancelled'), ('review', 'pending')])
def test_cancelled_rereview_cannot_hide_later_work(q, monkeypatch, kind, status):
    fix = _cancelled_rereview(q)
    q.enqueue(_athena_task('later', kind, prev_task_id=fix, reviewed_sha=HEAD_A))
    if status == 'cancelled':
        assert q.cancel('later')
    elif status != 'pending':
        _complete(q, 'later', status=status)
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged()})
    denied(q, _new_root(), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == []


@pytest.mark.parametrize('cancelled', [False, True])
def test_3e_bound_requests_to_landed_lineage_keep_durable_cap_history(q, monkeypatch, cancelled):
    """Requests bound via prev/root/same-PR/work_intent still hit L1's durable cap receipts."""
    q.enqueue(task('root'))
    review(q, 'root', 'review', verdict='request_changes')
    refuse(q, 'review')
    q.patch_context('review', {'reviewed_sha': '0' * 40})
    # Extra round admitted on L1, then merged.
    assert q.enqueue(extra('extra1', parent='review', finding='c7207904048')) == 'extra1'
    if cancelled:
        finish(q, 'extra1')
        q.enqueue(task('rev2', 'review', prev_task_id='extra1'))
        assert q.cancel('rev2')
    else:
        review(q, 'extra1', 'rev2', verdict='approve', reviewed_sha=HEAD_A)
    intent(q, 'l1-intent', ['root'])
    calls = _mock_pr_metadata(monkeypatch, {(REPO, 1090): _merged(HEAD_A)})

    # 1. Bound via prev_task_id (omitting pr_number) still hits L1's durable refusal,
    # unless that parent is the PR's later approval (sibling-build rule, below).
    bound_prev = task('bound-prev', prev_task_id='rev2')
    bound_prev.context.pop('pr_number')
    if cancelled:
        denied(q, bound_prev, 'fix_budget_exhausted')

    # 2. Bound via lineage_root_task_id (omitting prev_task_id & pr_number) still hits L1's cap.
    bound_root = task('bound-root', lineage_root_task_id='root')
    bound_root.context.pop('pr_number')
    denied(q, bound_root, 'fix_budget_exhausted')

    # 3. Bound via prev_task_id with grant reusing review still sees L1's admission ledger.
    denied(q, extra('bound-reuse', parent='review', finding='c7207904048'), 'review_already_used')

    # 4. Bound via same PR (no prev_task_id) still inherits L1's cap history.
    denied(q, task('bound-same-pr'), 'fix_budget_exhausted')

    # 5. Bound via L1's work_intent (no prev_task_id, no pr_number) still inherits L1's cap.
    bound_intent = task('bound-intent', external_operation_id='l1-intent')
    bound_intent.context.pop('pr_number')
    denied(q, bound_intent, 'fix_budget_exhausted')

    # None of the bound requests even needed a GitHub lookup for their own lineage.
    assert calls == []

    # 6. Meanwhile, a genuinely UNBOUND new root on the same issue IS admitted.
    fresh = task('fresh-root-after-land')
    fresh.context.pop('pr_number')
    assert q.enqueue(fresh) == 'fresh-root-after-land'
    assert calls == [(REPO, 1090)]
    if not cancelled:
        assert q.enqueue(bound_prev) == 'bound-prev'


def test_3e_bound_requests_to_landed_lineage_keep_legacy_cap_receipts(q, monkeypatch):
    """Legacy lineage_end cap receipts still refuse bound requests even after landing."""
    q.enqueue(task('root'))
    review(q, 'root', 'review', verdict='request_changes', reviewed_sha='0' * 40)
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET created_at=? WHERE task_id='review'",
                     (LEGACY_LINEAGE_END_CUTOFF - 10,))
    q.record_exec_event(
        'review', 'coordinator_notice', at=LEGACY_LINEAGE_END_CUTOFF - 5,
        kind='lineage_end', terminal_reason='successor_refused: fix_rounds_exhausted',
        fix_round_cap=1, fix_round=1,
    )
    assert q.enqueue(extra('extra1', parent='review', finding='c7207904048')) == 'extra1'
    review(q, 'extra1', 'rev2', verdict='approve', reviewed_sha=HEAD_A)
    intent(q, 'legacy-intent', ['root'])
    _mock_pr_metadata(monkeypatch, {(REPO, 1090): _merged(HEAD_A)})

    # Bound via lineage_root_task_id, same PR, and work_intent all stay refused.
    bound_root = task('legacy-bound-root', lineage_root_task_id='root')
    bound_root.context.pop('pr_number')
    denied(q, bound_root, 'fix_budget_exhausted')

    denied(q, task('legacy-bound-pr'), 'fix_budget_exhausted')

    bound_intent = task('legacy-bound-intent', external_operation_id='legacy-intent')
    bound_intent.context.pop('pr_number')
    denied(q, bound_intent, 'fix_budget_exhausted')

    # Unbound new root on the same issue is admitted.
    fresh = task('legacy-fresh-root')
    fresh.context.pop('pr_number')
    assert q.enqueue(fresh) == 'legacy-fresh-root'

    # A row whose parent is the PR's later approval no longer owes the old refusal.
    bound_prev = task('legacy-bound-prev', prev_task_id='rev2')
    bound_prev.context.pop('pr_number')
    assert q.enqueue(bound_prev) == 'legacy-bound-prev'


def test_owner_gate_canary_hold_on_landed_lineage_still_refuses_new_root(q, monkeypatch):
    """Acceptance #2: owner_gate / canary HOLD receipts remain unchanged."""
    _live_lineage(q, approve=True, rounds=1, approved_sha=HEAD_A)
    now = time.time()
    with q._connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO tokenomics_shadow_receipts (task_id, decision_source, "
            "actual_execution_json, created_at, updated_at, canary_applied, "
            "canary_cea_receipt_id) VALUES (?, 'test', '{}', ?, ?, 1, 'r-hold')",
            ('l1-root', now, now),
        )
    _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged(HEAD_A)})
    denied(q, _new_root('blocked-by-canary'), 'owner_gate:canary_HELD')


# ── Finding 1: pinned artifact identity & actual result/merge chronology ──────


def test_f1_approved_head_a_but_merged_head_b_is_refused(q, monkeypatch):
    """Approve of old HEAD A does not satisfy a merged PR at HEAD B."""
    _live_lineage(q, approve=True, rounds=1, approved_sha=HEAD_A)
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged(HEAD_B)})
    denied(q, _new_root('head-mismatch'), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == [(ATHENA_REPO, PR_LANDED)]


def test_f1_approve_without_reviewed_sha_or_with_conflicting_sha_is_refused(q, monkeypatch):
    """Approve review lacking canonical reviewed_sha or with conflicting head_sha fails closed."""
    _live_lineage(q, approve=True, rounds=1, approved_sha=None)
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged(HEAD_A)})
    denied(q, _new_root('unpinned-approve'), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == []

    # Conflicting head_sha vs reviewed_sha on the approve review also fails closed.
    q.enqueue(_athena_task('l1-rev-conflict', 'review', prev_task_id='l1-fix1',
                           reviewed_sha=HEAD_A, expected_head_sha=HEAD_B))
    _complete(q, 'l1-rev-conflict', verdict='approve')
    denied(q, _new_root('conflicting-sha-approve'), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == []


def test_f1_approve_with_absent_pr_identity_is_refused(q, monkeypatch):
    """A completed approve row with no PR is NOT accepted even with 1 distinct PR in lineage."""
    _, last = _live_lineage(q, approve=False, rounds=1, pr_number=PR_LANDED)
    q.enqueue(_athena_task('l1-no-pr-approve', 'review', pr_number=None,
                           prev_task_id=last, reviewed_sha=HEAD_A))
    _complete(q, 'l1-no-pr-approve', pr_number=None, verdict='approve')
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged(HEAD_A)})
    denied(q, _new_root('no-pr-approve'), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == []


def test_f1_approve_with_conflicting_pr_identity_is_refused(q, monkeypatch):
    """Conflicting row.pr_number vs context.pr_number fails closed."""
    _, last = _live_lineage(q, approve=False, rounds=1, pr_number=PR_LANDED)
    q.enqueue(_athena_task('l1-conflict-pr', 'review', pr_number=PR_LANDED,
                           prev_task_id=last, reviewed_sha=HEAD_A))
    # Result posts a different PR number into tasks.pr_number while context keeps PR_LANDED.
    _complete(q, 'l1-conflict-pr', pr_number=PR_LANDED + 1, verdict='approve')
    calls = _mock_pr_metadata(monkeypatch, {
        (ATHENA_REPO, PR_LANDED): _merged(HEAD_A),
        (ATHENA_REPO, PR_LANDED + 1): _merged(HEAD_A),
    })
    denied(q, _new_root('conflicting-pr'), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == []


def test_f1_reversed_result_order_rc_after_approve_refuses_even_if_created_earlier(q, monkeypatch):
    """RC created=10 result=40, approve created=20 result=30 -> last verdict is RC -> refused."""
    q.enqueue(_athena_task('l1-root'))
    _complete(q, 'l1-root')
    q.enqueue(_athena_task('l1-rc', 'review', prev_task_id='l1-root', reviewed_sha=HEAD_A,
                           allow_duplicate_review=True))
    _complete(q, 'l1-rc', verdict='request_changes')
    q.enqueue(_athena_task('l1-ap', 'review', prev_task_id='l1-root', reviewed_sha=HEAD_A,
                           allow_duplicate_review=True))
    _complete(q, 'l1-ap', verdict='approve')
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET created_at=10, result_posted_at=40, status_changed_at=40 "
                     "WHERE task_id='l1-rc'")
        conn.execute("UPDATE tasks SET created_at=20, result_posted_at=30, status_changed_at=30 "
                     "WHERE task_id='l1-ap'")
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged(HEAD_A, merged_at=50.0)})
    denied(q, _new_root('late-rc-wins'), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == []


def test_f1_older_created_approve_resolving_later_created_rc_admits(q, monkeypatch):
    """Approve created=10 result=40 resolves RC created=20 result=30 when merged at HEAD_A."""
    q.enqueue(_athena_task('l1-root'))
    _complete(q, 'l1-root')
    q.enqueue(_athena_task('l1-ap', 'review', prev_task_id='l1-root', reviewed_sha=HEAD_A,
                           allow_duplicate_review=True))
    _complete(q, 'l1-ap', verdict='approve')
    q.enqueue(_athena_task('l1-rc', 'review', prev_task_id='l1-root', reviewed_sha=HEAD_A,
                           allow_duplicate_review=True))
    _complete(q, 'l1-rc', verdict='request_changes')
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET created_at=10, result_posted_at=40, status_changed_at=40 "
                     "WHERE task_id='l1-ap'")
        conn.execute("UPDATE tasks SET created_at=20, result_posted_at=30, status_changed_at=30 "
                     "WHERE task_id='l1-rc'")
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged(HEAD_A, merged_at=50.0)})
    assert q.enqueue(_new_root('later-result-approve-wins')) == 'later-result-approve-wins'
    assert calls == [(ATHENA_REPO, PR_LANDED)]


def test_f1_tied_or_missing_result_timestamp_or_pre_rc_merge_fails_closed(q, monkeypatch):
    """Exact tie, missing result_posted_at, or PR merged before RC all fail closed."""
    q.enqueue(_athena_task('l1-root'))
    _complete(q, 'l1-root')
    q.enqueue(_athena_task('l1-rc', 'review', prev_task_id='l1-root', reviewed_sha=HEAD_A,
                           allow_duplicate_review=True))
    _complete(q, 'l1-rc', verdict='request_changes')
    q.enqueue(_athena_task('l1-ap', 'review', prev_task_id='l1-root', reviewed_sha=HEAD_A,
                           allow_duplicate_review=True))
    _complete(q, 'l1-ap', verdict='approve')

    # 1. Exact tie in result_posted_at (no lexical task_id tie-break).
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET created_at=10, result_posted_at=30, status_changed_at=30 "
                     "WHERE task_id='l1-rc'")
        conn.execute("UPDATE tasks SET created_at=20, result_posted_at=30, status_changed_at=30 "
                     "WHERE task_id='l1-ap'")
    _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged(HEAD_A, merged_at=50.0)})
    denied(q, _new_root('tie-refused'), 'UNKNOWN_LINEAGE:work_intent_unresolved')

    # 2. Missing result_posted_at on approve.
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET result_posted_at=NULL WHERE task_id='l1-ap'")
    denied(q, _new_root('missing-approve-ts'), 'UNKNOWN_LINEAGE:work_intent_unresolved')

    # 3. Valid approve_at > rc_at, but PR merged_at <= rc_at (merge predates the RC).
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET result_posted_at=30, status_changed_at=30 WHERE task_id='l1-rc'")
        conn.execute("UPDATE tasks SET result_posted_at=40, status_changed_at=40 WHERE task_id='l1-ap'")
    _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged(HEAD_A, merged_at=25.0)})
    denied(q, _new_root('pre-rc-merge-refused'), 'UNKNOWN_LINEAGE:work_intent_unresolved')


def test_failed_test_row_after_approve_requires_matching_approved_merged_artifact(q, monkeypatch):
    """Post-approval failed test exception applies ONLY when approved merged artifact matches."""
    _, approve_id = _live_lineage(q, approve=True, rounds=1, approved_sha=HEAD_A)
    q.enqueue(_athena_task('l1-test-flake', 'test', prev_task_id=approve_id,
                           reviewed_sha=HEAD_A))
    _complete(q, 'l1-test-flake', status='failed')

    # Open or unknown PR -> refused.
    _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _open(HEAD_A)})
    denied(q, _new_root('still-open'), 'UNKNOWN_LINEAGE:work_intent_unresolved')

    _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _unknown()})
    denied(q, _new_root('still-unknown'), 'UNKNOWN_LINEAGE:work_intent_unresolved')

    # Merged at HEAD B (mismatching approved HEAD A) -> refused.
    _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged(HEAD_B)})
    denied(q, _new_root('merged-wrong-head'), 'UNKNOWN_LINEAGE:work_intent_unresolved')

    # Merged at matching HEAD A after the flake -> admitted.
    _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged(HEAD_A)})
    assert q.enqueue(_new_root('after-flake-merged')) == 'after-flake-merged'

    # A post-approval failed test pinned to a DIFFERENT head HEAD_B invalidates landing.
    q.enqueue(_athena_task('l1-test-head-b', 'test', prev_task_id=approve_id,
                           reviewed_sha=HEAD_B))
    _complete(q, 'l1-test-head-b', status='failed')
    denied(q, _new_root('test-other-head-refused'), 'UNKNOWN_LINEAGE:work_intent_unresolved')


def test_failed_test_row_without_approve_is_not_landed_even_when_merged(q, monkeypatch):
    """A test failure after the implementation requires a fix or pinned approval."""
    q.enqueue(_athena_task('t-root'))
    _complete(q, 't-root')
    q.enqueue(_athena_task('t-fail', 'test', prev_task_id='t-root', reviewed_sha=HEAD_A))
    _complete(q, 't-fail', status='failed')
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged(HEAD_A)})
    denied(q, _new_root('no-approve'), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == []


def test_request_changes_after_approve_is_not_landed_even_when_merged(q, monkeypatch):
    """A request_changes review after an earlier approve invalidates landing."""
    _, approve_id = _live_lineage(q, approve=True, rounds=1, approved_sha=HEAD_A)
    q.enqueue(_athena_task('l1-late-fix', prev_task_id=approve_id, fix_round=2))
    _complete(q, 'l1-late-fix')
    q.enqueue(_athena_task('l1-late-rc', 'review', prev_task_id='l1-late-fix',
                           reviewed_sha=HEAD_B))
    _complete(q, 'l1-late-rc', verdict='request_changes')
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, PR_LANDED): _merged(HEAD_A)})
    denied(q, _new_root('after-late-rc'), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == []


# ── Finding 2: authoritative PR / supersession disposition & fail-closed membership ─


def test_f2_later_old_pr_approve_cannot_hide_newer_open_rc_same_root(q, monkeypatch):
    """Counterexample: old PR 1298 merged, newer PR 1299 open & RC, then later approve of 1298."""
    _, approve_id = _live_lineage(q, approve=True, rounds=1, pr_number=1298, approved_sha=HEAD_A)
    q.enqueue(_athena_task('l1-pr2-impl', prev_task_id=approve_id, pr_number=1299))
    _complete(q, 'l1-pr2-impl', pr_number=1299)
    q.enqueue(_athena_task('l1-pr2-rev', 'review', prev_task_id='l1-pr2-impl',
                           pr_number=1299, reviewed_sha=HEAD_B))
    _complete(q, 'l1-pr2-rev', pr_number=1299, verdict='request_changes')
    # A later-created AND later-completed approve on old PR 1298 must NOT select 1298 as latest!
    q.enqueue(_athena_task('l1-late-old-approve', 'review', prev_task_id='l1-fix1',
                           pr_number=1298, reviewed_sha=HEAD_A, allow_duplicate_review=True))
    _complete(q, 'l1-late-old-approve', pr_number=1298, verdict='approve')
    calls = _mock_pr_metadata(monkeypatch, {
        (ATHENA_REPO, 1298): _merged(HEAD_A),
        (ATHENA_REPO, 1299): _open(HEAD_B),
    })
    denied(q, _new_root('hidden-by-old-pr-approve'), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == []


def test_f2_cyclic_pr_backlink_from_newer_open_pr_to_old_merged_pr_refuses(q, monkeypatch):
    """A late approve on old PR 1298 linking prev_task_id to PR 1299 forms a PR cycle -> refused."""
    _, approve_id = _live_lineage(q, approve=True, rounds=1, pr_number=1298, approved_sha=HEAD_A)
    q.enqueue(_athena_task('l1-pr2-impl', prev_task_id=approve_id, pr_number=1299))
    _complete(q, 'l1-pr2-impl', pr_number=1299)
    q.enqueue(_athena_task('l1-pr2-rev', 'review', prev_task_id='l1-pr2-impl',
                           pr_number=1299, reviewed_sha=HEAD_B))
    _complete(q, 'l1-pr2-rev', pr_number=1299, verdict='request_changes')
    q.enqueue(_athena_task('l1-back-approve', 'review', prev_task_id='l1-pr2-rev',
                           pr_number=1298, reviewed_sha=HEAD_A, allow_duplicate_review=True))
    _complete(q, 'l1-back-approve', pr_number=1298, verdict='approve')
    _mock_pr_metadata(monkeypatch, {
        (ATHENA_REPO, 1298): _merged(HEAD_A),
        (ATHENA_REPO, 1299): _open(HEAD_B),
    })
    denied(q, _new_root('cyclic-pr-refused'), 'UNKNOWN_LINEAGE:work_intent_unresolved')


def test_f2_multi_pr_same_root_older_closed_newer_merged_after_approve_is_landed(q, monkeypatch):
    """Valid same-root progression: PR 1298 RC -> PR 1299 fix -> PR 1299 pinned approve & merge."""
    q.enqueue(_athena_task('l1-root', pr_number=1298))
    _complete(q, 'l1-root', pr_number=1298)
    q.enqueue(_athena_task('l1-rev1', 'review', prev_task_id='l1-root',
                           pr_number=1298, reviewed_sha=HEAD_A))
    _complete(q, 'l1-rev1', pr_number=1298, verdict='request_changes')
    q.enqueue(_athena_task('l1-pr2-fix', prev_task_id='l1-rev1', pr_number=1299, fix_round=1))
    _complete(q, 'l1-pr2-fix', pr_number=1299)
    q.enqueue(_athena_task('l1-pr2-approve', 'review', prev_task_id='l1-pr2-fix',
                           pr_number=1299, reviewed_sha=HEAD_B))
    _complete(q, 'l1-pr2-approve', pr_number=1299, verdict='approve')
    calls = _mock_pr_metadata(monkeypatch, {
        (ATHENA_REPO, 1298): _closed(HEAD_A),
        (ATHENA_REPO, 1299): _merged(HEAD_B),
    }, ancestors={(HEAD_A, HEAD_B)})
    assert q.enqueue(_new_root('after-pr2-merged')) == 'after-pr2-merged'
    assert calls == [(ATHENA_REPO, 1299)]


def test_f2_superseding_root_older_merged_newer_open_plus_late_old_approve_refuses(q, monkeypatch):
    """Superseding root on PR 1299 open & RC stays refused even after a later approve on PR 1298."""
    _live_lineage(q, approve=True, rounds=1, pr_number=1298, prefix='old', approved_sha=HEAD_A)
    super_rca = {**RCA, 'superseded_pr': 1298, 'evidence_ref': 'old-rev0'}
    q.enqueue(_athena_task('super-root', pr_number=1299, supersedes=1298, failure_rca=super_rca))
    _complete(q, 'super-root', pr_number=1299)
    q.enqueue(_athena_task('super-rev', 'review', prev_task_id='super-root',
                           pr_number=1299, reviewed_sha=HEAD_B))
    _complete(q, 'super-rev', pr_number=1299, verdict='request_changes')
    # Later approve on old PR 1298 cannot mask superseding root's open RC on PR 1299.
    q.enqueue(_athena_task('old-late-approve', 'review', prev_task_id='old-fix1',
                           pr_number=1298, reviewed_sha=HEAD_A, allow_duplicate_review=True))
    _complete(q, 'old-late-approve', pr_number=1298, verdict='approve')
    _mock_pr_metadata(monkeypatch, {
        (ATHENA_REPO, 1298): _merged(HEAD_A),
        (ATHENA_REPO, 1299): _open(HEAD_B),
    })
    denied(q, _new_root('blocked-by-super-open'), 'UNKNOWN_LINEAGE:work_intent_unresolved')


def test_f2_superseding_root_reversed_completion_order_refuses(q, monkeypatch):
    """Superseding root's approve posted BEFORE old-rev's RC result does not land old-rev."""
    q.enqueue(_athena_task('old-root', pr_number=1298))
    _complete(q, 'old-root', pr_number=1298)
    q.enqueue(_athena_task('old-rev', 'review', prev_task_id='old-root',
                           pr_number=1298, reviewed_sha=HEAD_A))
    _complete(q, 'old-rev', pr_number=1298, verdict='request_changes')
    super_rca = {**RCA, 'superseded_pr': 1298, 'evidence_ref': 'old-rev'}
    q.enqueue(_athena_task('super-root', pr_number=1299, supersedes=1298, failure_rca=super_rca))
    _complete(q, 'super-root', pr_number=1299)
    q.enqueue(_athena_task('super-approve', 'review', prev_task_id='super-root',
                           pr_number=1299, reviewed_sha=HEAD_B))
    _complete(q, 'super-approve', pr_number=1299, verdict='approve')
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET created_at=10, result_posted_at=40, status_changed_at=40 "
                     "WHERE task_id='old-rev'")
        conn.execute("UPDATE tasks SET created_at=20, result_posted_at=30, status_changed_at=30 "
                     "WHERE task_id='super-approve'")
    _mock_pr_metadata(monkeypatch, {
        (ATHENA_REPO, 1298): _closed(HEAD_A),
        (ATHENA_REPO, 1299): _merged(HEAD_B, merged_at=50.0),
    }, ancestors={(HEAD_A, HEAD_B)})
    denied(q, _new_root('super-earlier-result-refused'), 'UNKNOWN_LINEAGE:work_intent_unresolved')


def _approved_successor(q):
    q.enqueue(_athena_task('old-root', pr_number=1298))
    _complete(q, 'old-root', pr_number=1298)
    q.enqueue(_athena_task('old-rev', 'review', prev_task_id='old-root',
                           pr_number=1298, reviewed_sha=HEAD_A))
    _complete(q, 'old-rev', pr_number=1298, verdict='request_changes')
    super_rca = {**RCA, 'superseded_pr': 1298, 'evidence_ref': 'old-rev'}
    q.enqueue(_athena_task('super-root', pr_number=1299, supersedes=1298, failure_rca=super_rca))
    _complete(q, 'super-root', pr_number=1299)
    q.enqueue(_athena_task('super-approve', 'review', prev_task_id='super-root',
                           pr_number=1299, reviewed_sha=HEAD_B))
    _complete(q, 'super-approve', pr_number=1299, verdict='approve')
    assert q.get_task('super-root').context['cap_inherited_from']['root_task_ids'] == ['old-root']

    with q._connect() as conn:
        for tid, at in [('old-root', 20), ('old-rev', 30), ('super-root', 32), ('super-approve', 40)]:
            conn.execute("UPDATE tasks SET result_posted_at=?, status_changed_at=? WHERE task_id=?",
                         (at, at, tid))


@pytest.mark.parametrize('merged_at', [35, 40, 50])
def test_successor_merge_must_follow_approval(q, monkeypatch, merged_at):
    _approved_successor(q)
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, 1299): _merged(HEAD_B, merged_at)},
                              ancestors={(HEAD_A, HEAD_B)})
    if merged_at > 40:
        assert q.enqueue(_new_root('after-approval')) == 'after-approval'
    else:
        denied(q, _new_root('too-early'), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == [(ATHENA_REPO, 1299)]


def _landed_index(q):
    with q._connect() as conn:
        parsed = gate._project_rows(conn, 'agent_crew')
    return gate._build_landed_index({r['task_id']: (r, c) for r, c, *_ in parsed}, parsed)


@pytest.mark.parametrize('prs,valid', [
    ([1298], True), ([], True), ([999], False), ([1298, 999], False), ([1299], False),
])
def test_successor_requires_each_declared_predecessor_pr(q, monkeypatch, prs, valid):
    _approved_successor(q)
    ctx = q.get_task('super-root').context
    ctx['cap_inherited_from']['pr_numbers'] = prs
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET context=? WHERE task_id='super-root'", (json.dumps(ctx),))
    calls = _mock_pr_metadata(monkeypatch, {(ATHENA_REPO, 1299): _merged(HEAD_B, 50)},
                              ancestors={(HEAD_A, HEAD_B)})
    if valid:
        assert q.enqueue(_new_root('valid-pr')) == 'valid-pr'
        assert calls == [(ATHENA_REPO, 1299)]
    else:
        assert {'old-root', 'super-root'} <= _landed_index(q)[3]
        denied(q, _new_root('invalid-pr'), 'UNKNOWN_LINEAGE:work_intent_unresolved')
        assert not calls


@pytest.mark.parametrize('claim,valid', [
    ({'repo': ATHENA_REPO}, False),
    ({'repo': ATHENA_REPO, 'prev_task_id': 'missing'}, False),
    ({'repo': ATHENA_REPO, 'pr_number': 999}, False),
    ({'repo': 'other/repo'}, True),
])
def test_predecessor_pr_ownership_is_unique_within_repo(q, claim, valid):
    _approved_successor(q)
    ctx = q.get_task('super-root').context
    # Even two explicitly named roots cannot resolve an ambiguous PR.
    if claim == {'repo': ATHENA_REPO}:
        ctx['cap_inherited_from']['root_task_ids'].append('other')
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET context=? WHERE task_id='super-root'", (json.dumps(ctx),))
        conn.execute(
            "INSERT INTO tasks (task_id, task_type, description, branch, priority, context, "
            "status, created_at, project, pr_number, receipt_id) VALUES "
            "('other', 'implement', 'd', 'b', 3, ?, 'completed', 1, 'agent_crew', 1298, 'r-other')",
            (json.dumps(claim),))
    _, candidates, successors, tainted, _ = _landed_index(q)
    if valid:
        assert successors['old-root'] == {'super-root'}
        assert 'super-root' in candidates
    else:
        assert {'old-root', 'super-root'} <= tainted


def test_f2_superseding_root_older_failed_newer_merged_after_approve_is_landed(q, monkeypatch):
    """Valid superseding control: failed PR 1298 superseded by PR 1299 pinned approve & merge."""
    _approved_successor(q)
    _mock_pr_metadata(monkeypatch, {
        (ATHENA_REPO, 1298): _closed(HEAD_A),
        (ATHENA_REPO, 1299): _open(HEAD_B),
    })
    denied(q, _new_root('super-not-merged-yet'), 'UNKNOWN_LINEAGE:work_intent_unresolved')

    _mock_pr_metadata(monkeypatch, {
        (ATHENA_REPO, 1298): _closed(HEAD_A),
        (ATHENA_REPO, 1299): _merged(HEAD_B),
    }, ancestors={(HEAD_A, HEAD_B)})
    # A request bound to the superseding lineage (by prev_task_id or same PR) still does
    # NOT take the unbound new-root exception.
    denied(q, _new_root('bound-to-super-prev', prev_task_id='super-approve'),
           'UNKNOWN_LINEAGE:work_intent_unresolved')
    denied(q, _athena_task('bound-to-super-pr', pr_number=1299),
           'UNKNOWN_LINEAGE:work_intent_unresolved')
    # Meanwhile, a genuinely unbound new root on the same issue IS admitted.
    assert q.enqueue(_new_root('after-super-merged')) == 'after-super-merged'


def test_f2_unresolved_member_or_contradictory_supersession_binding_fails_closed(q, monkeypatch):
    """Broken lineage member or missing/contradictory cap_inherited_from fails closed."""
    _live_lineage(q, approve=True, rounds=1, pr_number=1298, prefix='l1', approved_sha=HEAD_A)
    _mock_pr_metadata(monkeypatch, {
        (ATHENA_REPO, 1298): _merged(HEAD_A),
        (ATHENA_REPO, 1299): _merged(HEAD_B),
    }, ancestors={(HEAD_A, HEAD_B)})

    # 1. Unresolved/malformed child attached to l1-root taints l1-root.
    with q._connect() as conn:
        conn.execute(
            "INSERT INTO tasks (task_id, task_type, description, branch, priority, context, "
            "status, created_at, project, pr_number, receipt_id) VALUES (?, 'implement', 'd', 'b', 3, ?, "
            "'completed', ?, 'agent_crew', 1298, 'r-broken-1')",
            ('l1-broken-child', json.dumps({
                'repo': ATHENA_REPO, 'issue': UMBRELLA_ISSUE, 'pr_number': 1298,
                'prev_task_id': 'l1-root', 'retry_of': 'missing-ancestor',
            }), time.time()),
        )
    assert 'l1-root' in _landed_index(q)[3]
    denied(q, _new_root('broken-member-refused'), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    with q._connect() as conn:
        conn.execute("DELETE FROM tasks WHERE task_id='l1-broken-child'")

    # 2. Malformed/unresolved superseding row naming l1-root in cap_inherited_from taints l1-root.
    with q._connect() as conn:
        conn.execute(
            "INSERT INTO tasks (task_id, task_type, description, branch, priority, context, "
            "status, created_at, project, pr_number, receipt_id) VALUES (?, 'implement', 'd', 'b', 3, ?, "
            "'completed', ?, 'agent_crew', 1299, 'r-broken-2')",
            ('ghost-super', json.dumps({
                'repo': ATHENA_REPO, 'issue': UMBRELLA_ISSUE, 'pr_number': 1299,
                'prev_task_id': 'missing-parent',
                'cap_inherited_from': {
                    'pr_numbers': [1298], 'root_task_ids': ['l1-root'],
                    'fix_rounds': 1, 'extra_rounds': 0, 'corrective_rounds': 0,
                    'exhausted': False,
                },
            }), time.time()),
        )
    denied(q, _new_root('broken-super-refused'), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    with q._connect() as conn:
        conn.execute("DELETE FROM tasks WHERE task_id='ghost-super'")

    # 3. Superseding root naming a missing prior root in cap_inherited_from fails closed.
    with q._connect() as conn:
        conn.execute(
            "INSERT INTO tasks (task_id, task_type, description, branch, priority, context, "
            "status, created_at, project, pr_number, receipt_id) VALUES (?, 'implement', 'd', 'b', 3, ?, "
            "'completed', ?, 'agent_crew', 1299, 'r-broken-3')",
            ('missing-prior-super', json.dumps({
                'repo': ATHENA_REPO, 'issue': UMBRELLA_ISSUE, 'pr_number': 1299,
                'cap_inherited_from': {
                    'pr_numbers': [1298], 'root_task_ids': ['l1-root', 'missing-root'],
                    'fix_rounds': 1, 'extra_rounds': 0, 'corrective_rounds': 0,
                    'exhausted': False,
                },
            }), time.time()),
        )
    denied(q, _new_root('missing-prior-refused'), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    with q._connect() as conn:
        conn.execute("DELETE FROM tasks WHERE task_id='missing-prior-super'")

    # Once clean again, the genuinely independent new root admits.
    assert q.enqueue(_new_root('clean-after-controls')) == 'clean-after-controls'


def test_f2_parallel_pr_fork_under_same_root_with_one_open_refuses(q, monkeypatch):
    """Parallel PR branches under one root (1298 merged, 1299 open RC) have no unique latest PR."""
    q.enqueue(_athena_task('fork-root', pr_number=None))
    _complete(q, 'fork-root', pr_number=None)
    q.enqueue(_athena_task('fork-b1', prev_task_id='fork-root', pr_number=1298))
    _complete(q, 'fork-b1', pr_number=1298)
    q.enqueue(_athena_task('fork-b1-ap', 'review', prev_task_id='fork-b1',
                           pr_number=1298, reviewed_sha=HEAD_A))
    _complete(q, 'fork-b1-ap', pr_number=1298, verdict='approve')
    q.enqueue(_athena_task('fork-b2', prev_task_id='fork-root', pr_number=1299))
    _complete(q, 'fork-b2', pr_number=1299)
    q.enqueue(_athena_task('fork-b2-rc', 'review', prev_task_id='fork-b2',
                           pr_number=1299, reviewed_sha=HEAD_B))
    _complete(q, 'fork-b2-rc', pr_number=1299, verdict='request_changes')
    calls = _mock_pr_metadata(monkeypatch, {
        (ATHENA_REPO, 1298): _merged(HEAD_A),
        (ATHENA_REPO, 1299): _open(HEAD_B),
    })
    denied(q, _new_root('parallel-fork-refused'), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == []


def test_f2_landed_plus_unlanded_lineage_on_same_issue_still_refuses_new_root(q, monkeypatch):
    """Not a blanket cap relaxation: an unlanded failed lineage on the same issue still blocks."""
    _live_lineage(q, approve=True, rounds=1, pr_number=1298, prefix='landed', approved_sha=HEAD_A)
    _mock_pr_metadata(monkeypatch, {
        (ATHENA_REPO, 1298): _merged(HEAD_A),
        (ATHENA_REPO, 1299): _open(HEAD_B),
    })
    _live_lineage(q, approve=False, rounds=1, pr_number=1299, prefix='unlanded')
    denied(q, _new_root('still-blocked-by-unlanded'), 'UNKNOWN_LINEAGE:work_intent_unresolved')


def test_cross_repo_same_issue_number_stays_isolated(q, monkeypatch):
    """Target is (repo, issue): landed lineage in repo A does not affect repo B."""
    repo_a = 'truhojunbot-tech/repo-a'
    repo_b = 'truhojunbot-tech/repo-b'
    _live_lineage(q, approve=True, rounds=1, repo=repo_a, issue=1293,
                  pr_number=50, prefix='a', approved_sha=HEAD_A, rc_sha_prefix='1')
    _live_lineage(q, approve=True, rounds=1, repo=repo_b, issue=1293,
                  pr_number=50, prefix='b', approved_sha=HEAD_B, rc_sha_prefix='2')
    calls = _mock_pr_metadata(monkeypatch, {
        (repo_a, 50): _merged(HEAD_A),
        (repo_b, 50): _open(HEAD_B),
    })
    assert q.enqueue(_new_root('new-a', repo=repo_a, issue=1293)) == 'new-a'
    denied(q, _new_root('new-b', repo=repo_b, issue=1293),
           'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert (repo_a, 50) in calls and (repo_b, 50) in calls


# ── Lock safety: no network / gh call inside BEGIN IMMEDIATE ──────────────────


@pytest.mark.parametrize('broken,cancelled', [
    (None, True), (None, False), ({}, False),
    ({'repo': ATHENA_REPO, 'issue': 888, 'prev_task_id': 'missing'}, False),
])
def test_pr_metadata_lookup_runs_outside_write_lock_even_on_refresh(
        q, trace, monkeypatch, broken, cancelled):
    """github.pr_landing_metadata is never called while a SQLite write lock is held."""
    if cancelled:
        _cancelled_rereview(q)
    else:
        _live_lineage(q, approve=True, rounds=2, approved_sha=HEAD_A)
    if broken is not None:
        with q._connect() as conn:
            conn.execute(
                "INSERT INTO tasks (task_id, task_type, description, branch, priority, context, "
                "status, created_at, project, receipt_id) VALUES "
                "('unrelated', 'implement', 'd', 'b', 3, ?, 'completed', 1, 'agent_crew', 'r-other')",
                (json.dumps(broken),))
        assert 'l1-root' in _landed_index(q)[1]
    observed = []

    def guarded_pr_metadata(pr_number, repo=None, timeout=20.0, cwd=None):
        observed.append((repo, int(pr_number), trace.write_open()))
        return _merged(HEAD_A)

    _mock_target_landing(monkeypatch)
    monkeypatch.setattr(github, 'pr_landing_metadata', guarded_pr_metadata)

    # 1. Normal path: lookup runs before BEGIN IMMEDIATE, never inside it.
    trace.statements.clear()
    assert q.enqueue(_new_root('normal-root')) == 'normal-root'
    assert observed == [(ATHENA_REPO, PR_LANDED, False)]
    assert len(begins(trace)) >= 1

    # 2. Racing commit between precheck and BEGIN IMMEDIATE forces the final
    # fallback: pr_landing_metadata must still NEVER be called inside the write lock.
    observed.clear()
    precheck = TaskQueue._admission_precheck
    index = gate._build_landed_index
    index_locks = []

    def record_index(*args, **kwargs):
        index_locks.append(trace.write_open())
        return index(*args, **kwargs)

    monkeypatch.setattr(gate, '_build_landed_index', record_index)

    def racing(self, conn, request, *args, **kwargs):
        snapshot = precheck(self, conn, request, *args, **kwargs)
        if request.task_id == 'raced-root':
            other = sqlite3.connect(q.db_path)
            try:
                other.execute(
                    "INSERT INTO task_exec_events (task_id, event, at, fields) "
                    "VALUES ('elsewhere', 'probe', 0, '{}')"
                )
                other.commit()
            finally:
                other.close()
        return snapshot

    monkeypatch.setattr(TaskQueue, '_admission_precheck', racing)
    assert q.enqueue(_new_root('raced-root')) == 'raced-root'
    assert observed == [(ATHENA_REPO, PR_LANDED, False)]
    assert index_locks and not any(index_locks)  # #1404: even the final refresh runs unlocked.

    # 3. If precheck returns None (forcing a cold fallback with empty pr_states),
    # the fallback fails closed with ZERO pr_landing_metadata calls under the write lock.
    observed.clear()
    monkeypatch.setattr(TaskQueue, '_admission_precheck', lambda *a, **kw: None)
    denied(q, _new_root('cold-locked-root'), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert observed == []
