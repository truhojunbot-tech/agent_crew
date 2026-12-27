"""#1414: admit a fresh implement root with a fresh fix budget and provenance
when every earlier chain on the issue is terminal (merged, or closed-unmerged
retired per #1290), while keeping live/open chains counted as today.

Covers:
1. Issue with a merged chain (exhausted -> extra round -> approved -> merged,
   including multi-PR superseded merged chains like PR 1384/1396 and chains with
   a pre-approval failed implement attempt) + new implement root:
   - admitted with budget 0/N (runs full N auto-fix rounds + fresh extra rounds);
   - provenance preserved in ``continuation_of`` and ``lineage_root_task_id`` on
     the new chain's children points to the new root (not the old root);
   - explicit ``continuation_of`` declaration (including on clean merged chains)
     is accepted over HTTP ``POST /tasks`` and normalized to root IDs.
2. Issue with an open chain:
   - still counted: new implement root refused, real fix round on live chain
     refused ``fix_budget_exhausted`` (even if caller tries to pass
     ``continuation_of``);
   - mixed issue (one merged chain + one open chain): still refused.
3. Closed-unmerged chain:
   - follows #1290's rule: refused before ``retire_closed_lineage``, admitted
     with fresh budget 0/N and ``continuation_of`` provenance after retirement.
4. Failure cases & validation:
   - malformed, unresolved, cross-issue, non-root, or non-terminal
     ``continuation_of`` fails closed;
   - real fix rounds / bound requests (``prev_task_id``, ``lineage_root_task_id``,
     same PR, old ``work_intent``) on a terminal chain still keep the old cap;
   - no GitHub lookup runs inside SQLite ``BEGIN IMMEDIATE`` (#1194).
"""
import json
import time

import pytest
from fastapi.testclient import TestClient

from agent_crew import github
from agent_crew.pipeline import auto_enqueue_fix, auto_enqueue_review
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app

from tests.unit.test_issue_1081cr_lineage_admission import (  # noqa: F401
    RCA, denied, q,
)
from tests.unit.test_issue_1194_lock_hold_r2 import trace  # noqa: F401


ATHENA_REPO = 'truhojunbot-tech/athena'
HEAD_A = 'a' * 40
HEAD_B = 'b' * 40
HEAD_C = 'c' * 40
CLOSED_AT = '2026-12-25T05:00:00Z'


def _merged(head_sha=HEAD_A, merged_at=None):
    return {
        'state': 'merged',
        'head_sha': head_sha,
        'merged_at': time.time() + 60.0 if merged_at is None else merged_at,
    }


def _open(head_sha=HEAD_A):
    return {'state': 'open', 'head_sha': head_sha, 'merged_at': None}


def _closed_landing(head_sha=HEAD_A):
    return {'state': 'closed', 'head_sha': head_sha, 'merged_at': None}


def _closed_unmerged(closed_at=CLOSED_AT):
    return {'state': 'closed', 'merged': False, 'closed_at': closed_at}


def _mock_landing(monkeypatch, records):
    calls = []

    def fake(pr_number, repo=None, timeout=20.0, cwd=None):
        calls.append((repo, int(pr_number)))
        return records.get((repo, int(pr_number)), {'state': 'unknown', 'head_sha': '', 'merged_at': None})

    monkeypatch.setattr(github, 'pr_landing_metadata', fake)
    return calls


def _mock_closure(monkeypatch, records):
    calls = []

    def fake(pr_number, repo=None, timeout=20.0, cwd=None):
        calls.append((repo, int(pr_number)))
        return records.get((repo, int(pr_number)), {'state': 'unknown', 'merged': None, 'closed_at': None})

    monkeypatch.setattr(github, 'pr_closure_metadata', fake)
    return calls


def _athena_task(name, kind='implement', *, repo=ATHENA_REPO, issue=1382,
                 pr_number=1384, project='agent_crew', **context):
    ctx = {
        'repo': repo,
        'issue': issue,
        'risk_tier': 1,
        'crew_run_branch': True,
        **context,
    }
    if pr_number is not None and 'pr_number' not in context:
        ctx['pr_number'] = pr_number
    return TaskRequest(
        task_id=name, task_type=kind, description='bounded fix',
        project=project, branch=f'agent/{name}',
        pr_number=pr_number, context=ctx,
    )


def _complete(q, name, *, pr_number=1384, verdict=None, status='completed', commit=HEAD_A):
    findings = ['HIGH src/x.py:1 - finding'] if verdict == 'request_changes' else []
    q.submit_result(name, TaskResult(
        task_id=name, status=status, summary='result',
        pr_number=pr_number, verdict=verdict, findings=findings,
        commit=commit if status == 'completed' else '',
    ))


def _extra_grant(*, repo=ATHENA_REPO, issue=1382, parent='l1-rev0', finding='c7207904048'):
    from agent_crew.lineage_human_gate import _finding_id
    rca = {**RCA, 'finding': _finding_id(finding) or finding, 'evidence_ref': parent}
    return {
        'grant_kind': 'technical_extra_round',
        'authority_version': '405-v1.1',
        'issue': f'{repo}#{issue}',
        'finding': finding,
        'authorizer': 'coordinator',
        'source': 'owner:17253',
        'failure_rca': rca,
    }


def _exhausted_and_approved_chain(q, *, prefix='l1', repo=ATHENA_REPO, issue=1382,
                                  pr_number=1384, approved_sha=HEAD_A):
    """Build a chain that exhausts its fix cap, takes an extra round, and gets pinned approve."""
    root_id = f'{prefix}-root'
    rev0_id = f'{prefix}-rev0'
    extra_id = f'{prefix}-extra1'
    approve_id = f'{prefix}-approve'
    q.enqueue(_athena_task(root_id, repo=repo, issue=issue, pr_number=pr_number, fix_round_grant=0))
    _complete(q, root_id, pr_number=pr_number)
    q.enqueue(_athena_task(rev0_id, 'review', repo=repo, issue=issue, pr_number=pr_number,
                           prev_task_id=root_id, fix_round_grant=0, reviewed_sha='0' * 40))
    _complete(q, rev0_id, pr_number=pr_number, verdict='request_changes')
    assert auto_enqueue_fix(
        q, rev0_id, repo=repo, pr_state_fn=lambda _: 'open',
        head_sha_fn=lambda *a, **k: '0' * 40,
        already_announced_fn=lambda *a, **k: True,
        comment_fn=lambda *a: None, coordinator_notify_fn=lambda _: True,
    ) is None
    assert q.get_task(rev0_id).context['lineage_terminal_reason'].startswith('successor_refused: fix_')
    q.enqueue(_athena_task(
        extra_id, repo=repo, issue=issue, pr_number=pr_number,
        prev_task_id=rev0_id, fix_round_grant=0,
        technical_extra_round=_extra_grant(repo=repo, issue=issue, parent=rev0_id),
    ))
    _complete(q, extra_id, pr_number=pr_number, commit=approved_sha)
    q.enqueue(_athena_task(
        approve_id, 'review', repo=repo, issue=issue, pr_number=pr_number,
        prev_task_id=extra_id, fix_round_grant=0, reviewed_sha=approved_sha,
    ))
    _complete(q, approve_id, pr_number=pr_number, verdict='approve')
    return root_id, rev0_id, approve_id


# ── Case 1: Merged chain + new implement root -> admitted, budget 0/N, provenance kept ──


def test_merged_chain_admits_new_implement_root_with_fresh_budget_and_provenance(q, monkeypatch):
    """Issue with an exhausted-then-merged chain admits a new implement root with
    budget 0/N (full N auto-fix rounds) and records continuation_of provenance."""
    monkeypatch.setenv('AGENT_CREW_REVIEW_FIX_MAX_ROUNDS', '2')
    root1, _, _ = _exhausted_and_approved_chain(
        q, prefix='l1', repo=ATHENA_REPO, issue=1382, pr_number=1384, approved_sha=HEAD_A,
    )
    calls = _mock_landing(monkeypatch, {(ATHENA_REPO, 1384): _merged(HEAD_A)})

    # Enqueue a new implement root on the same issue (no PR yet, no ancestry links).
    new_root = _athena_task(
        'impl-athena1382-okx-ta-gate', repo=ATHENA_REPO, issue=1382,
        pr_number=None, fix_round_grant=2,
    )
    assert q.enqueue(new_root) == 'impl-athena1382-okx-ta-gate'
    assert calls == [(ATHENA_REPO, 1384)]

    stored = q.get_task('impl-athena1382-okx-ta-gate')
    assert stored.context['continuation_of'] == [root1]
    assert 'cap_inherited_from' not in stored.context
    assert stored.context.get('fix_round', 0) == 0

    # Complete the new root on PR 1450 and exercise its full fresh 0/2 -> 1/2 -> 2/2 fix budget.
    _complete(q, 'impl-athena1382-okx-ta-gate', pr_number=1450, commit=HEAD_B)
    r0 = auto_enqueue_review(q, 'impl-athena1382-okx-ta-gate', pr_number=1450,
                             pr_state_fn=lambda _: 'open')
    assert r0 is not None
    assert q.get_task(r0).context['lineage_root_task_id'] == 'impl-athena1382-okx-ta-gate'
    _complete(q, r0, pr_number=1450, verdict='request_changes')

    # Round 1/2 admitted cleanly (never counted against merged PR 1384).
    fix1 = auto_enqueue_fix(
        q, r0, repo=ATHENA_REPO, pr_state_fn=lambda _: 'open',
        head_sha_fn=lambda *a, **k: HEAD_B,
        already_announced_fn=lambda *a, **k: True,
        comment_fn=lambda *a: None, coordinator_notify_fn=lambda _: True,
    )
    assert fix1 is not None
    fix1_ctx = q.get_task(fix1).context
    assert fix1_ctx['fix_round'] == 1
    assert fix1_ctx['lineage_root_task_id'] == 'impl-athena1382-okx-ta-gate'
    assert 'continuation_of' not in fix1_ctx

    _complete(q, fix1, pr_number=1450, commit=HEAD_C)
    r1 = auto_enqueue_review(q, fix1, pr_number=1450, pr_state_fn=lambda _: 'open')
    assert r1 is not None
    _complete(q, r1, pr_number=1450, verdict='request_changes')

    # Round 2/2 admitted cleanly.
    fix2 = auto_enqueue_fix(
        q, r1, repo=ATHENA_REPO, pr_state_fn=lambda _: 'open',
        head_sha_fn=lambda *a, **k: HEAD_C,
        already_announced_fn=lambda *a, **k: True,
        comment_fn=lambda *a: None, coordinator_notify_fn=lambda _: True,
    )
    assert fix2 is not None
    assert q.get_task(fix2).context['fix_round'] == 2
    assert q.get_task(fix2).context['lineage_root_task_id'] == 'impl-athena1382-okx-ta-gate'

    # Round 3/2 exceeds the fresh root's OWN cap (2) and stops.
    _complete(q, fix2, pr_number=1450, commit='d' * 40)
    r2 = auto_enqueue_review(q, fix2, pr_number=1450, pr_state_fn=lambda _: 'open')
    assert r2 is not None
    _complete(q, r2, pr_number=1450, verdict='request_changes')
    assert auto_enqueue_fix(
        q, r2, repo=ATHENA_REPO, pr_state_fn=lambda _: 'open',
        head_sha_fn=lambda *a, **k: 'd' * 40,
        already_announced_fn=lambda *a, **k: True,
        comment_fn=lambda *a: None, coordinator_notify_fn=lambda _: True,
    ) is None
    assert q.get_task(r2).context['lineage_terminal_reason'] == 'successor_refused: fix_grant_exhausted'

    # While PR 1450 is still OPEN, a real fix round on PR 1450 hits fix_budget_exhausted
    # and a third implement root on the issue is refused (cap is NOT bypassed).
    denied(
        q,
        _athena_task('unauth-fix-r3', repo=ATHENA_REPO, issue=1382, pr_number=1450, prev_task_id=r2),
        'fix_budget_exhausted',
    )
    denied(
        q,
        _athena_task('impl-third-while-open', repo=ATHENA_REPO, issue=1382, pr_number=None),
        'UNKNOWN_LINEAGE:work_intent_unresolved',
    )


def test_merged_multi_pr_superseded_chain_preserves_full_provenance(q, monkeypatch):
    """athena#1382 shape: PR 1384 failed -> superseded by PR 1396 -> PR 1396 merged.
    New implement root is admitted with budget 0/N and continuation_of citing both roots."""
    q.enqueue(_athena_task('root-1384', repo=ATHENA_REPO, issue=1382, pr_number=1384, fix_round_grant=0))
    _complete(q, 'root-1384', pr_number=1384)
    q.enqueue(_athena_task('rev-1384', 'review', repo=ATHENA_REPO, issue=1382, pr_number=1384,
                           prev_task_id='root-1384', fix_round_grant=0, reviewed_sha=HEAD_A))
    _complete(q, 'rev-1384', pr_number=1384, verdict='request_changes')
    assert auto_enqueue_fix(
        q, 'rev-1384', repo=ATHENA_REPO, pr_state_fn=lambda _: 'open',
        head_sha_fn=lambda *a, **k: HEAD_A,
        already_announced_fn=lambda *a, **k: True,
        comment_fn=lambda *a: None, coordinator_notify_fn=lambda _: True,
    ) is None

    super_rca = {**RCA, 'superseded_pr': 1384, 'evidence_ref': 'rev-1384'}
    q.enqueue(_athena_task('root-1396', repo=ATHENA_REPO, issue=1382, pr_number=1396,
                           supersedes=1384, failure_rca=super_rca))
    _complete(q, 'root-1396', pr_number=1396, commit=HEAD_B)
    q.enqueue(_athena_task('rev-1396-approve', 'review', repo=ATHENA_REPO, issue=1382, pr_number=1396,
                           prev_task_id='root-1396', reviewed_sha=HEAD_B))
    _complete(q, 'rev-1396-approve', pr_number=1396, verdict='approve')

    _mock_landing(monkeypatch, {
        (ATHENA_REPO, 1384): _closed_landing(HEAD_A),
        (ATHENA_REPO, 1396): _merged(HEAD_B),
    })

    new_root = _athena_task('impl-fresh-1382', repo=ATHENA_REPO, issue=1382, pr_number=None)
    assert q.enqueue(new_root) == 'impl-fresh-1382'
    stored = q.get_task('impl-fresh-1382')
    assert stored.context['continuation_of'] == ['root-1384', 'root-1396']
    assert 'cap_inherited_from' not in stored.context


def test_merged_chain_with_pre_approval_failed_implement_attempt_still_admits(q, monkeypatch):
    """A failed implement attempt strictly before the final pinned approve does not
    prevent a merged chain from being recognized as terminal."""
    q.enqueue(_athena_task('l1-root', repo=ATHENA_REPO, issue=1561, pr_number=1562, fix_round_grant=0))
    _complete(q, 'l1-root', pr_number=1562)
    q.enqueue(_athena_task('l1-rev0', 'review', repo=ATHENA_REPO, issue=1561, pr_number=1562,
                           prev_task_id='l1-root', fix_round_grant=0, reviewed_sha='0' * 40))
    _complete(q, 'l1-rev0', pr_number=1562, verdict='request_changes')
    monkeypatch.setattr(TaskQueue, '_resolve_implement_head', lambda *a: '0' * 40)
    assert auto_enqueue_fix(
        q, 'l1-rev0', repo=ATHENA_REPO, pr_state_fn=lambda _: 'open',
        head_sha_fn=lambda *a, **k: '0' * 40,
        already_announced_fn=lambda *a, **k: True,
        comment_fn=lambda *a: None, coordinator_notify_fn=lambda _: True,
    ) is None

    # Failed extra attempt (pre-dispatch failure before approval), followed by a clean replacement.
    q.enqueue(_athena_task(
        'l1-extra-failed', repo=ATHENA_REPO, issue=1561, pr_number=1562,
        prev_task_id='l1-rev0', fix_round_grant=0,
        technical_extra_round=_extra_grant(repo=ATHENA_REPO, issue=1561, parent='l1-rev0'),
    ))
    with q._connect() as conn:
        conn.execute(
            "UPDATE tasks SET status='failed', error_info=?, status_changed_at=150 "
            "WHERE task_id='l1-extra-failed'",
            (json.dumps({'kind': 'config_error', 'reason': 'pre_dispatch'}),),
        )
    # Successful replacement implement on the same chain, then pinned approve + merge.
    q.enqueue(_athena_task(
        'l1-extra-ok', repo=ATHENA_REPO, issue=1561, pr_number=1562,
        prev_task_id='l1-rev0', replaces_task_id='l1-extra-failed', fix_round_grant=0,
        technical_extra_round=_extra_grant(repo=ATHENA_REPO, issue=1561, parent='l1-rev0'),
    ))
    _complete(q, 'l1-extra-ok', pr_number=1562, commit=HEAD_A)
    q.enqueue(_athena_task(
        'l1-approve', 'review', repo=ATHENA_REPO, issue=1561, pr_number=1562,
        prev_task_id='l1-extra-ok', reviewed_sha=HEAD_A,
    ))
    _complete(q, 'l1-approve', pr_number=1562, verdict='approve')

    # Ensure strict chronology: failed attempt < approve < merge.
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET result_posted_at=100, status_changed_at=100 WHERE task_id='l1-rev0'")
        conn.execute("UPDATE tasks SET result_posted_at=150, status_changed_at=150 WHERE task_id='l1-extra-failed'")
        conn.execute("UPDATE tasks SET result_posted_at=200, status_changed_at=200 WHERE task_id='l1-extra-ok'")
        conn.execute("UPDATE tasks SET result_posted_at=300, status_changed_at=300 WHERE task_id='l1-approve'")

    _mock_landing(monkeypatch, {(ATHENA_REPO, 1562): _merged(HEAD_A, merged_at=400.0)})
    fresh = _athena_task('impl-fresh-1561', repo=ATHENA_REPO, issue=1561, pr_number=None)
    assert q.enqueue(fresh) == 'impl-fresh-1561'
    assert q.get_task('impl-fresh-1561').context['continuation_of'] == ['l1-root']

    # Negative control: a failed implement AT OR AFTER approve_at still disqualifies.
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET result_posted_at=350, status_changed_at=350 WHERE task_id='l1-extra-failed'")
    denied(
        q,
        _athena_task('impl-blocked-late-fail', repo=ATHENA_REPO, issue=1561, pr_number=None),
        'UNKNOWN_LINEAGE:work_intent_unresolved',
    )


# ── Case 2: Open chain -> still counted (cap NOT bypassed) ────────────────────


def test_open_chain_still_counted_for_new_root_and_fix_rounds(q, monkeypatch):
    """An open chain on the issue keeps today's counting for both real fix rounds
    and new implement roots, even if continuation_of is passed."""
    root1, rev0, _ = _exhausted_and_approved_chain(
        q, prefix='open', repo=ATHENA_REPO, issue=1400, pr_number=1401, approved_sha=HEAD_A,
    )
    _mock_landing(monkeypatch, {(ATHENA_REPO, 1401): _open(HEAD_A)})

    # Unbound new root against open chain -> refused.
    denied(
        q,
        _athena_task('impl-new-while-open', repo=ATHENA_REPO, issue=1400, pr_number=None),
        'UNKNOWN_LINEAGE:work_intent_unresolved',
    )
    # Explicit continuation_of against open chain -> refused.
    denied(
        q,
        _athena_task('impl-cont-open', repo=ATHENA_REPO, issue=1400, pr_number=None,
                     continuation_of=root1),
        'continuation_of_not_terminal',
    )
    # Real fix round on open exhausted chain -> fix_budget_exhausted.
    denied(
        q,
        _athena_task('real-fix-open', repo=ATHENA_REPO, issue=1400, pr_number=1401,
                     prev_task_id=rev0),
        'fix_budget_exhausted',
    )
    # Real fix round trying to smuggle continuation_of -> refused, never bypasses cap.
    denied(
        q,
        _athena_task('fix-with-cont', repo=ATHENA_REPO, issue=1400, pr_number=1401,
                     prev_task_id=rev0, continuation_of=root1),
        'invalid_continuation_of:not_root',
    )


def test_mixed_merged_and_open_chains_still_refuse_new_root(q, monkeypatch):
    """Every earlier chain on the issue must be terminal; one merged + one open still refuses."""
    root1, _, _ = _exhausted_and_approved_chain(
        q, prefix='merged', repo=ATHENA_REPO, issue=1402, pr_number=1403, approved_sha=HEAD_A,
    )
    _mock_landing(monkeypatch, {
        (ATHENA_REPO, 1403): _merged(HEAD_A),
        (ATHENA_REPO, 1404): _open(HEAD_B),
    })
    # Open second chain on the same issue with an unresolved request_changes.
    q.enqueue(_athena_task('open-root', repo=ATHENA_REPO, issue=1402, pr_number=1404))
    _complete(q, 'open-root', pr_number=1404)
    q.enqueue(_athena_task('open-rev', 'review', repo=ATHENA_REPO, issue=1402, pr_number=1404,
                           prev_task_id='open-root', reviewed_sha=HEAD_B))
    _complete(q, 'open-rev', pr_number=1404, verdict='request_changes')

    denied(
        q,
        _athena_task('impl-mixed-refused', repo=ATHENA_REPO, issue=1402, pr_number=None),
        'UNKNOWN_LINEAGE:work_intent_unresolved',
    )
    denied(
        q,
        _athena_task('impl-mixed-cont-refused', repo=ATHENA_REPO, issue=1402, pr_number=None,
                     continuation_of=root1),
        'UNKNOWN_LINEAGE:work_intent_unresolved',
    )


# ── Case 3: Closed-unmerged chain -> follows #1290's rule ─────────────────────


def test_closed_unmerged_chain_follows_1290_rule_and_preserves_provenance(q, monkeypatch):
    """athena#1268 / PR 1269 shape: closed-unmerged exhausted chain blocks until
    retired via #1290, then admits a fresh root with budget 0/N and continuation_of."""
    monkeypatch.setenv('AGENT_CREW_REVIEW_FIX_MAX_ROUNDS', '2')
    q.enqueue(_athena_task('root-1269', repo=ATHENA_REPO, issue=1268, pr_number=1269, fix_round_grant=0))
    _complete(q, 'root-1269', pr_number=1269)
    q.enqueue(_athena_task('rev-1269', 'review', repo=ATHENA_REPO, issue=1268, pr_number=1269,
                           prev_task_id='root-1269', fix_round_grant=0, reviewed_sha=HEAD_A))
    _complete(q, 'rev-1269', pr_number=1269, verdict='request_changes')
    assert auto_enqueue_fix(
        q, 'rev-1269', repo=ATHENA_REPO, pr_state_fn=lambda _: 'open',
        head_sha_fn=lambda *a, **k: HEAD_A,
        already_announced_fn=lambda *a, **k: True,
        comment_fn=lambda *a: None, coordinator_notify_fn=lambda _: True,
    ) is None

    _mock_landing(monkeypatch, {(ATHENA_REPO, 1269): _closed_landing(HEAD_A)})
    fresh = _athena_task('impl-fresh-1268', repo=ATHENA_REPO, issue=1268,
                         pr_number=None, fix_round_grant=2)

    # Before #1290 retirement: closed-unmerged chain still blocks (with or without continuation_of).
    denied(q, fresh, 'UNKNOWN_LINEAGE:work_intent_unresolved')
    denied(
        q,
        _athena_task('impl-fresh-1268-cont', repo=ATHENA_REPO, issue=1268,
                     pr_number=None, continuation_of='root-1269'),
        'continuation_of_not_terminal',
    )

    # Retire PR 1269 via #1290.
    _mock_closure(monkeypatch, {(ATHENA_REPO, 1269): _closed_unmerged(CLOSED_AT)})
    res = q.retire_closed_lineage('rev-1269', authority='alfred', reason='PR #1269 closed unmerged')
    assert res['retired'] is True
    assert res['root_task_id'] == 'root-1269'

    # After #1290 retirement: admitted with budget 0/2 and provenance to root-1269!
    assert q.enqueue(fresh) == 'impl-fresh-1268'
    stored = q.get_task('impl-fresh-1268')
    assert stored.context['continuation_of'] == ['root-1269']
    assert 'cap_inherited_from' not in stored.context

    # Fresh fix round 1/2 succeeds on the new PR 1460.
    _complete(q, 'impl-fresh-1268', pr_number=1460, commit=HEAD_B)
    r0 = auto_enqueue_review(q, 'impl-fresh-1268', pr_number=1460,
                             pr_state_fn=lambda _: 'open')
    assert r0 is not None
    _complete(q, r0, pr_number=1460, verdict='request_changes')
    fix1 = auto_enqueue_fix(
        q, r0, repo=ATHENA_REPO, pr_state_fn=lambda _: 'open',
        head_sha_fn=lambda *a, **k: HEAD_B,
        already_announced_fn=lambda *a, **k: True,
        comment_fn=lambda *a: None, coordinator_notify_fn=lambda _: True,
    )
    assert fix1 is not None
    assert q.get_task(fix1).context['fix_round'] == 1
    assert q.get_task(fix1).context['lineage_root_task_id'] == 'impl-fresh-1268'


# ── Explicit continuation_of validation, HTTP admission & lock safety ─────────


@pytest.mark.parametrize('bad_value', [
    None, True, 123, '', '  ', ' root-1 ', [], [''], ['root-1', 'root-1'], ['impl-bad-cont'],
])
def test_invalid_continuation_of_shape_fails_closed(q, bad_value):
    req = _athena_task('impl-bad-cont', repo=ATHENA_REPO, issue=1410,
                       pr_number=None, continuation_of=bad_value)
    denied(q, req, 'invalid_continuation_of')


def test_unresolved_and_cross_issue_continuation_of_fails_closed(q, monkeypatch):
    # Unresolved task ID.
    denied(
        q,
        _athena_task('impl-unres', repo=ATHENA_REPO, issue=1411,
                     pr_number=None, continuation_of='does-not-exist'),
        'unresolved_continuation_of',
    )
    # Cross-issue terminal root cannot be cited as continuation_of.
    root_other, _, _ = _exhausted_and_approved_chain(
        q, prefix='other', repo=ATHENA_REPO, issue=9999, pr_number=9998, approved_sha=HEAD_A,
    )
    _mock_landing(monkeypatch, {(ATHENA_REPO, 9998): _merged(HEAD_A)})
    denied(
        q,
        _athena_task('impl-cross-issue', repo=ATHENA_REPO, issue=1411,
                     pr_number=None, continuation_of=root_other),
        'conflicting_continuation_of',
    )


def test_explicit_continuation_of_on_clean_merged_chain_http_and_lock_safe(
        tmp_path, monkeypatch, trace):
    """HTTP POST /tasks accepts continuation_of; clean merged chain verifies
    PR merge outside BEGIN IMMEDIATE and normalizes continuation_of to [root]."""
    monkeypatch.setenv('AGENT_CREW_CEA_MODE', 'off')
    db_path = str(tmp_path / 'crew.db')
    app = create_app(db_path=db_path, project='agent_crew',
                     watchdog_disabled=True, anomaly_disabled=True)
    queue = TaskQueue(db_path)

    # Clean merged chain (no request_changes at all).
    queue.enqueue(_athena_task('clean-root', repo=ATHENA_REPO, issue=1414, pr_number=1415))
    _complete(queue, 'clean-root', pr_number=1415, commit=HEAD_A)
    queue.enqueue(_athena_task('clean-approve', 'review', repo=ATHENA_REPO, issue=1414,
                               pr_number=1415, prev_task_id='clean-root', reviewed_sha=HEAD_A))
    _complete(queue, 'clean-approve', pr_number=1415, verdict='approve')

    observed = []

    def guarded_landing(pr_number, repo=None, timeout=20.0, cwd=None):
        observed.append((repo, int(pr_number), trace.write_open()))
        return _merged(HEAD_A)

    monkeypatch.setattr(github, 'pr_landing_metadata', guarded_landing)

    headers = {'X-Agent-Crew-Project': 'agent_crew'}
    with TestClient(app) as client:
        # While PR is open -> 409 continuation_of_not_terminal.
        monkeypatch.setattr(github, 'pr_landing_metadata', lambda *a, **k: _open(HEAD_A))
        r_open = client.post('/tasks', headers=headers, json={
            'task_id': 'impl-http-open',
            'task_type': 'implement',
            'project': 'agent_crew',
            'description': 'follow-up root',
            'branch': 'agent/impl-http-open',
            'context': {
                'repo': ATHENA_REPO,
                'issue': 1414,
                'risk_tier': 1,
                'continuation_of': 'clean-root',
            },
        })
        assert r_open.status_code == 409, r_open.text
        assert r_open.json()['detail']['reason'] == 'continuation_of_not_terminal'

        # Once PR is merged -> 201 admitted, lookup outside BEGIN IMMEDIATE, normalized to list.
        monkeypatch.setattr(github, 'pr_landing_metadata', guarded_landing)
        trace.statements.clear()
        r_ok = client.post('/tasks', headers=headers, json={
            'task_id': 'impl-http-merged',
            'task_type': 'implement',
            'project': 'agent_crew',
            'description': 'follow-up root',
            'branch': 'agent/impl-http-merged',
            'context': {
                'repo': ATHENA_REPO,
                'issue': 1414,
                'risk_tier': 1,
                'continuation_of': 'clean-approve',  # non-root member resolves to clean-root
            },
        })
        assert r_ok.status_code == 201, r_ok.text
        assert observed == [(ATHENA_REPO, 1415, False)]
        stored = queue.get_task('impl-http-merged')
        assert stored.context['continuation_of'] == ['clean-root']
        assert 'cap_inherited_from' not in stored.context


# ── Finding 1 regressions: root-only continuation_of across all retry/recovery paths ──


def _extra_grant_event_count(q):
    with q._connect() as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM task_exec_events WHERE event='lineage_extra_round_admitted'"
        ).fetchone()[0]


def test_ordinary_failed_root_retry_and_forged_descendant_continuation(
        tmp_path, monkeypatch):
    """Real enqueue -> ordinary failed root retry keeps continuation_of on C,
    never copies it onto retry-C-a1, preserves C's fresh cap and audit link
    across restart/readback, and denies forged descendant continuations."""
    monkeypatch.setenv('AGENT_CREW_CEA_MODE', 'off')
    monkeypatch.setenv('AGENT_CREW_REVIEW_FIX_MAX_ROUNDS', '2')
    db_path = str(tmp_path / 'retry.db')
    app = create_app(db_path=db_path, project='agent_crew',
                     watchdog_disabled=True, anomaly_disabled=True)
    queue = TaskQueue(db_path)

    root_a, _, _ = _exhausted_and_approved_chain(
        queue, prefix='a', repo=ATHENA_REPO, issue=1501, pr_number=1502, approved_sha=HEAD_A,
    )
    grants_before = _extra_grant_event_count(queue)
    _mock_landing(monkeypatch, {(ATHENA_REPO, 1502): _merged(HEAD_A)})

    headers = {'X-Agent-Crew-Project': 'agent_crew'}
    with TestClient(app) as client:
        r_c = client.post('/tasks', headers=headers, json={
            'task_id': 'root-c',
            'task_type': 'implement',
            'project': 'agent_crew',
            'description': 'fresh root C',
            'branch': 'agent/root-c',
            'context': {
                'repo': ATHENA_REPO,
                'issue': 1501,
                'risk_tier': 1,
                'fix_round_grant': 2,
            },
        })
        assert r_c.status_code == 201, r_c.text
        assert queue.get_task('root-c').context['continuation_of'] == [root_a]

        # Fail C with a transient error through real POST /tasks/{id}/result -> _auto_retry_failed_task.
        claimed = queue.dequeue(agent='codex', role='implementer')
        assert claimed is not None and claimed.task_id == 'root-c'
        queue.record_dispatch('root-c', channel='pane', agent='codex')
        r_fail = client.post('/tasks/root-c/result', headers=headers, json={
            'task_id': 'root-c',
            'status': 'failed',
            'summary': 'transient provider timeout',
            'error_info': {'kind': 'transient', 'reason': 'timeout'},
        })
        assert r_fail.status_code == 200, r_fail.text

        # Forged descendant continuation via HTTP must be denied.
        r_forged = client.post('/tasks', headers=headers, json={
            'task_id': 'forged-descendant',
            'task_type': 'implement',
            'project': 'agent_crew',
            'description': 'forged continuation on child',
            'branch': 'agent/root-c',
            'context': {
                'repo': ATHENA_REPO,
                'issue': 1501,
                'risk_tier': 1,
                'prev_task_id': 'root-c',
                'continuation_of': [root_a],
            },
        })
        assert r_forged.status_code == 409, r_forged.text
        assert r_forged.json()['detail']['reason'] == 'invalid_continuation_of:not_root'

    # Restart/reload from disk: C retains continuation_of durably; retry-root-c-a1
    # omits continuation_of while retaining lineage link and zero extra grant writes.
    reloaded = TaskQueue(db_path)
    c_reloaded = reloaded.get_task('root-c')
    retry_reloaded = reloaded.get_task('retry-root-c-a1')
    assert c_reloaded is not None and c_reloaded.context['continuation_of'] == [root_a]
    assert retry_reloaded is not None
    assert 'continuation_of' not in retry_reloaded.context
    assert 'cap_inherited_from' not in retry_reloaded.context
    assert retry_reloaded.context['lineage_root_task_id'] == 'root-c'
    assert retry_reloaded.context['original_task_id'] == 'root-c'
    assert retry_reloaded.context['retry_of'] == 'root-c'
    assert _extra_grant_event_count(reloaded) == grants_before

    # Forged descendant continuations via queue API are also denied.
    denied(
        reloaded,
        _athena_task('forged-by-root', repo=ATHENA_REPO, issue=1501, pr_number=None,
                     lineage_root_task_id='root-c', continuation_of=[root_a]),
        'invalid_continuation_of:not_root',
    )

    # Valid retry completes on PR 1510 and exercises C's fresh 0/2 fix cap.
    _complete(reloaded, 'retry-root-c-a1', pr_number=1510, commit=HEAD_B)
    rev0 = auto_enqueue_review(reloaded, 'retry-root-c-a1', pr_number=1510,
                               pr_state_fn=lambda _: 'open')
    assert rev0 is not None
    assert reloaded.get_task(rev0).context['lineage_root_task_id'] == 'root-c'
    _complete(reloaded, rev0, pr_number=1510, verdict='request_changes')
    fix1 = auto_enqueue_fix(
        reloaded, rev0, repo=ATHENA_REPO, pr_state_fn=lambda _: 'open',
        head_sha_fn=lambda *a, **k: HEAD_B,
        already_announced_fn=lambda *a, **k: True,
        comment_fn=lambda *a: None, coordinator_notify_fn=lambda _: True,
    )
    assert fix1 is not None
    assert reloaded.get_task(fix1).context['fix_round'] == 1
    assert reloaded.get_task(fix1).context['lineage_root_task_id'] == 'root-c'
    assert 'continuation_of' not in reloaded.get_task(fix1).context
    assert _extra_grant_event_count(reloaded) == grants_before


def test_multiple_capacity_readmits_succeed_and_cancel_prior_attempts(tmp_path, monkeypatch):
    """Repeated capacity readmits on a #1414 fresh root strip continuation_of via
    successor_context, reach cancel-after-successor, and preserve provenance on C."""
    from agent_crew.pipeline import successor_context
    from agent_crew.queue import _CEA_SYSTEM_SUCCESSOR_PROVENANCE

    db_path = str(tmp_path / 'capacity.db')
    queue = TaskQueue(db_path)
    root_a, _, _ = _exhausted_and_approved_chain(
        queue, prefix='cap-a', repo=ATHENA_REPO, issue=1503, pr_number=1504, approved_sha=HEAD_A,
    )
    grants_before = _extra_grant_event_count(queue)
    _mock_landing(monkeypatch, {(ATHENA_REPO, 1504): _merged(HEAD_A)})

    assert queue.enqueue(_athena_task('cap-c', repo=ATHENA_REPO, issue=1503, pr_number=None)) == 'cap-c'
    assert queue.get_task('cap-c').context['continuation_of'] == [root_a]

    # Simulate _readmit_provider_capacity twice in a row (a1 -> a2).
    current_id = 'cap-c'
    for count in (1, 2):
        claimed = queue.dequeue(agent='codex', role='implementer')
        assert claimed is not None and claimed.task_id == current_id
        orig = queue.get_task(current_id)
        ctx = successor_context(orig.context)
        ctx['lineage_root_task_id'] = ctx.get('lineage_root_task_id') or current_id
        root = str(ctx.get('provider_capacity_root') or current_id)
        ctx.update({
            'original_task_id': current_id,
            'retry_of': current_id,
            'provider_capacity_root': root,
            'push_not_before': time.time() - 1.0,
            'push_refusal_reason': 'codex_capacity',
            'provider_capacity_count': count,
            'provider_capacity_since': time.time() - 10.0,
        })
        succ_id = f'retry-{root}-a{count}'
        succ = TaskRequest(
            task_id=succ_id, task_type='implement', description=orig.description,
            branch=orig.branch, priority=orig.priority, context=ctx, project=orig.project,
        )
        assert queue.enqueue(
            succ, ingress='retry.failed_task',
            _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE,
        ) == succ_id
        assert queue.cancel(current_id, reason=f'provider_capacity_readmitted:{succ_id}',
                            expected_status='in_progress')
        current_id = succ_id

    reloaded = TaskQueue(db_path)
    assert reloaded.get_task('cap-c').status == 'cancelled'
    assert reloaded.get_task('cap-c').context['continuation_of'] == [root_a]
    assert reloaded.get_task('retry-cap-c-a1').status == 'cancelled'
    assert 'continuation_of' not in reloaded.get_task('retry-cap-c-a1').context
    a2 = reloaded.get_task('retry-cap-c-a2')
    assert a2 is not None and a2.status == 'pending'
    assert 'continuation_of' not in a2.context
    assert a2.context['lineage_root_task_id'] == 'cap-c'
    assert a2.context['original_task_id'] == 'retry-cap-c-a1'
    assert _extra_grant_event_count(reloaded) == grants_before


def test_no_pr_recovery_retries_fresh_root_without_continuation_of(tmp_path, monkeypatch):
    """auto_enqueue_review no-PR recovery on a #1414 fresh root strips continuation_of
    from retry-C-a1 while keeping continuation_of durably on C."""
    db_path = str(tmp_path / 'nopr.db')
    queue = TaskQueue(db_path)
    root_a, _, _ = _exhausted_and_approved_chain(
        queue, prefix='nopr-a', repo=ATHENA_REPO, issue=1505, pr_number=1506, approved_sha=HEAD_A,
    )
    grants_before = _extra_grant_event_count(queue)
    _mock_landing(monkeypatch, {(ATHENA_REPO, 1506): _merged(HEAD_A)})

    assert queue.enqueue(_athena_task(
        'nopr-c', repo=ATHENA_REPO, issue=1505, pr_number=None, crew_run_branch=False,
    )) == 'nopr-c'
    _complete(queue, 'nopr-c', pr_number=None, commit=HEAD_B)
    monkeypatch.setattr(github, 'pr_number_for_branch', lambda *a, **k: None)

    assert auto_enqueue_review(
        queue, 'nopr-c', pr_number=None,
        pr_state_fn=lambda _: 'open', coordinator_notify_fn=lambda _: True,
    ) is None

    reloaded = TaskQueue(db_path)
    c_row = reloaded.get_task('nopr-c')
    retry_row = reloaded.get_task('retry-nopr-c-a1')
    assert c_row.context['continuation_of'] == [root_a]
    assert retry_row is not None
    assert retry_row.context['retry_reason'] == 'no_pr_for_review'
    assert retry_row.context['prev_task_id'] == 'nopr-c'
    assert retry_row.context['lineage_root_task_id'] == 'nopr-c'
    assert 'continuation_of' not in retry_row.context
    assert _extra_grant_event_count(reloaded) == grants_before


def test_parked_owner_conflict_recovery_strips_continuation_of(tmp_path, monkeypatch):
    """Parked OWNER_CONFLICT root C with continuation_of=['A'] re-admits cleanly via
    readmit_parked_owner_conflicts() across restart without copying continuation_of."""
    from agent_crew.cea.engine import EngineConfig, intent_hash
    from agent_crew.cea.providers import (
        CapabilityLookup, PolicySnapshotRef, SignatureStatus,
    )
    from agent_crew.cea.receipt import (
        BudgetClass, DecisionRev, MatchedCapability, ProviderBudget, RegistryRef,
    )
    from agent_crew.cea.runtime_state import RuntimeState, RuntimeStateSnapshot
    from agent_crew.queue import intent_for_task
    from tests.unit.test_sev0_cea_s2c_writer_callsites import (
        Budget, DECISION, Registry, Runtime, Snapshot, WIRED,
    )

    db_path = str(tmp_path / 'owner.db')
    seed_q = TaskQueue(db_path)
    root_a, _, _ = _exhausted_and_approved_chain(
        seed_q, prefix='own-a', repo=ATHENA_REPO, issue=1507, pr_number=1508, approved_sha=HEAD_A,
    )
    grants_before = _extra_grant_event_count(seed_q)
    _mock_landing(monkeypatch, {(ATHENA_REPO, 1508): _merged(HEAD_A)})

    owner_match = MatchedCapability(
        id='shared.owner-capability', owner='other_project', repo=ATHENA_REPO,
    )

    class OwnerRegistry(Registry):
        def lookup(self, intent):
            return CapabilityLookup(
                registry=RegistryRef(generation='1', hash='r' * 16),
                matches=(owner_match,),
            )

    class OwnerSnapshot(Snapshot):
        generation = 7
        grant = None

        def current(self, intent=None):
            decisions = (DECISION,) + ((self.grant,) if self.grant else ())
            return PolicySnapshotRef(
                generation=self.generation, hash=f'h{self.generation}' * 8,
                produced_at=None, decisions=decisions, in_scope=decisions,
                signature=SignatureStatus.VALID, available=True, tier='T0',
            )

    class OwnerRuntime(Runtime):
        def current(self):
            return RuntimeStateSnapshot(state=RuntimeState.ACTIVE, epoch=3, read_failed=False)

    class OwnerBudget(Budget):
        def budget(self, provider):
            return ProviderBudget(provider=provider, state=BudgetClass.OK, observed_at=None)

    snapshot = OwnerSnapshot()
    providers = {
        **WIRED,
        'snapshots': snapshot,
        'capabilities': OwnerRegistry(),
        'runtime': OwnerRuntime(),
        'budgets': OwnerBudget(),
    }
    key_file = tmp_path / 'cea.key'
    key_file.write_bytes(b'test-owner-signing-key-32-bytes!')
    cea_cfg = EngineConfig(mode='test', key_path=str(key_file))
    q_cea = TaskQueue(db_path, cea_config=cea_cfg, cea_providers=providers)
    c_req = _athena_task(
        'own-c', repo=ATHENA_REPO, issue=1507, pr_number=None,
        authority_decision_ids=[DECISION.decision_id], scope_anchors=['src/new.py'],
    )
    q_cea.enqueue(c_req)
    parked = q_cea.get_task('own-c')
    assert parked.status == 'needs_human'
    assert parked.context['continuation_of'] == [root_a]
    assert 'owner_conflict' in parked.context

    # Owner approves on generation 8; restart TaskQueue and re-admit parked root.
    snapshot.generation = 8
    snapshot.grant = DecisionRev(
        'OWNER-1507', 'c' * 32,
        capabilities=(f'reuse:{owner_match.id}',),
        projects=('agent_crew',),
        intent_hash=intent_hash(
            intent_for_task(c_req, context=q_cea._enqueue_context(c_req),
                            queue_identity='agent_crew').identity),
    )
    restarted = TaskQueue(db_path, cea_config=cea_cfg, cea_providers=providers)
    admitted = restarted.readmit_parked_owner_conflicts()
    assert admitted == ['owner-readmit-own-c-g8']

    reloaded = TaskQueue(db_path)
    c_after = reloaded.get_task('own-c')
    succ = reloaded.get_task('owner-readmit-own-c-g8')
    assert c_after.status == 'cancelled'
    assert c_after.context['continuation_of'] == [root_a]
    assert succ is not None and succ.status == 'pending'
    assert 'continuation_of' not in succ.context
    assert succ.context['prev_task_id'] == 'own-c'
    assert succ.context['original_task_id'] == 'own-c'
    assert succ.context['retry_of'] == 'own-c'
    assert _extra_grant_event_count(reloaded) == grants_before


# ── Finding 2 regressions: complete prior-root discovery & orphaned markers ──


def _clean_approved_chain(q, *, prefix='clean', repo=ATHENA_REPO, issue=1510,
                          pr_number=1511, approved_sha=HEAD_B):
    """Build a clean chain (no request_changes, no cap refusal) with pinned approve."""
    root_id = f'{prefix}-root'
    approve_id = f'{prefix}-approve'
    q.enqueue(_athena_task(root_id, repo=repo, issue=issue, pr_number=pr_number))
    _complete(q, root_id, pr_number=pr_number, commit=approved_sha)
    q.enqueue(_athena_task(
        approve_id, 'review', repo=repo, issue=issue, pr_number=pr_number,
        prev_task_id=root_id, reviewed_sha=approved_sha,
    ))
    _complete(q, approve_id, pr_number=pr_number, verdict='approve')
    return root_id, approve_id


def test_clean_only_merged_prior_root_auto_discovered_lock_safe(tmp_path, monkeypatch, trace):
    """A clean-only pinned-approved merged prior chain B is fetched outside BEGIN IMMEDIATE
    and recorded automatically in continuation_of without requiring caller declaration."""
    db_path = str(tmp_path / 'clean_only.db')
    queue = TaskQueue(db_path)
    root_b, approve_b = _clean_approved_chain(
        queue, prefix='b-only', repo=ATHENA_REPO, issue=1520, pr_number=1521, approved_sha=HEAD_B,
    )
    with queue._connect() as conn:
        approve_at = conn.execute(
            'SELECT result_posted_at FROM tasks WHERE task_id=?', (approve_b,),
        ).fetchone()[0]

    # Negative controls: equal approval/merge time, open, and unknown stay nonterminal.
    for state_name, meta in (
        ('equal-ts', _merged(HEAD_B, merged_at=approve_at)),
        ('open', _open(HEAD_B)),
        ('unknown', {'state': 'unknown', 'head_sha': '', 'merged_at': None}),
    ):
        _mock_landing(monkeypatch, {(ATHENA_REPO, 1521): meta})
        denied(
            queue,
            _athena_task(f'explicit-{state_name}', repo=ATHENA_REPO, issue=1520,
                         pr_number=None, continuation_of=root_b),
            'continuation_of_not_terminal',
        )

    # Merged strictly after approval: fetched outside write lock and stamped automatically.
    observed = []

    def guarded(pr_number, repo=None, timeout=20.0, cwd=None):
        observed.append((repo, int(pr_number), trace.write_open()))
        return _merged(HEAD_B, merged_at=approve_at + 60.0)

    monkeypatch.setattr(github, 'pr_landing_metadata', guarded)
    trace.statements.clear()
    assert queue.enqueue(_athena_task('impl-after-clean-b', repo=ATHENA_REPO,
                                      issue=1520, pr_number=None)) == 'impl-after-clean-b'
    assert observed == [(ATHENA_REPO, 1521, False)]

    reloaded = TaskQueue(db_path)
    stored = reloaded.get_task('impl-after-clean-b')
    assert stored.context['continuation_of'] == [root_b]
    assert 'cap_inherited_from' not in stored.context
    assert _extra_grant_event_count(reloaded) == 0


def test_exhausted_merged_plus_clean_merged_discovers_both_and_normalizes_refs(
        tmp_path, monkeypatch, trace):
    """Exhausted-then-merged A plus clean approved merged B fetches BOTH outside the
    write lock, stamps complete continuation_of=[A, B], and normalizes reversed refs."""
    db_path = str(tmp_path / 'both_merged.db')
    queue = TaskQueue(db_path)
    root_a, _, _ = _exhausted_and_approved_chain(
        queue, prefix='aa', repo=ATHENA_REPO, issue=1530, pr_number=1531, approved_sha=HEAD_A,
    )
    grants_before = _extra_grant_event_count(queue)
    _mock_landing(monkeypatch, {(ATHENA_REPO, 1531): _merged(HEAD_A)})
    root_b, _ = _clean_approved_chain(
        queue, prefix='bb', repo=ATHENA_REPO, issue=1530, pr_number=1532, approved_sha=HEAD_B,
    )

    observed = []

    def guarded(pr_number, repo=None, timeout=20.0, cwd=None):
        observed.append((repo, int(pr_number), trace.write_open()))
        if int(pr_number) == 1531:
            return _merged(HEAD_A)
        if int(pr_number) == 1532:
            return _merged(HEAD_B)
        return {'state': 'unknown', 'head_sha': '', 'merged_at': None}

    monkeypatch.setattr(github, 'pr_landing_metadata', guarded)
    trace.statements.clear()

    # Duplicate refs refused; same-PR and bound controls still refuse.
    denied(
        queue,
        _athena_task('dup-refs', repo=ATHENA_REPO, issue=1530, pr_number=None,
                     continuation_of=[root_a, root_a]),
        'invalid_continuation_of',
    )
    denied(
        queue,
        _athena_task('same-pr-cont', repo=ATHENA_REPO, issue=1530, pr_number=1531,
                     continuation_of=[root_a, root_b]),
        'invalid_continuation_of:not_root',
    )
    denied(
        queue,
        _athena_task('same-pr-bare', repo=ATHENA_REPO, issue=1530, pr_number=1531),
        'fix_budget_exhausted',
    )
    denied(
        queue,
        _athena_task('bound-root-bare', repo=ATHENA_REPO, issue=1530, pr_number=None,
                     lineage_root_task_id=root_a),
        'fix_budget_exhausted',
    )

    # Reversed explicit refs normalize to sorted [root_a, root_b].
    observed.clear()
    trace.statements.clear()
    assert queue.enqueue(_athena_task(
        'impl-reversed-explicit', repo=ATHENA_REPO, issue=1530, pr_number=None,
        continuation_of=[root_b, root_a],
    )) == 'impl-reversed-explicit'
    assert sorted(observed) == [(ATHENA_REPO, 1531, False), (ATHENA_REPO, 1532, False)]

    # Fresh queue for implicit discovery (without impl-reversed-explicit pending).
    db_path2 = str(tmp_path / 'both_merged_implicit.db')
    q2 = TaskQueue(db_path2)
    ra2, _, _ = _exhausted_and_approved_chain(
        q2, prefix='aa', repo=ATHENA_REPO, issue=1530, pr_number=1531, approved_sha=HEAD_A,
    )
    grants2 = _extra_grant_event_count(q2)
    _mock_landing(monkeypatch, {(ATHENA_REPO, 1531): _merged(HEAD_A)})
    rb2, _ = _clean_approved_chain(
        q2, prefix='bb', repo=ATHENA_REPO, issue=1530, pr_number=1532, approved_sha=HEAD_B,
    )
    observed.clear()
    monkeypatch.setattr(github, 'pr_landing_metadata', guarded)
    assert q2.enqueue(_athena_task('impl-auto-both', repo=ATHENA_REPO,
                                   issue=1530, pr_number=None)) == 'impl-auto-both'
    assert sorted(observed) == [(ATHENA_REPO, 1531, False), (ATHENA_REPO, 1532, False)]

    reloaded1 = TaskQueue(db_path)
    reloaded2 = TaskQueue(db_path2)
    assert reloaded1.get_task('impl-reversed-explicit').context['continuation_of'] == [root_a, root_b]
    assert reloaded2.get_task('impl-auto-both').context['continuation_of'] == [ra2, rb2]
    assert _extra_grant_event_count(reloaded1) == grants_before
    assert _extra_grant_event_count(reloaded2) == grants2


@pytest.mark.parametrize('b_state', ['open', 'unknown', 'closed_unretired'])
def test_exhausted_merged_plus_clean_nonterminal_refuses_explicit_and_implicit_unbound(
        tmp_path, monkeypatch, trace, b_state):
    """A merged + B clean approved but OPEN/UNKNOWN/closed-unretired queries BOTH PRs
    outside the write lock and refuses BOTH explicit continuation_of and omitted-declaration
    unbound roots; retiring closed-unmerged B makes all prior chains terminal -> [A, B]."""
    db_path = str(tmp_path / f'mixed_{b_state}.db')
    queue = TaskQueue(db_path)
    root_a, _, _ = _exhausted_and_approved_chain(
        queue, prefix='ma', repo=ATHENA_REPO, issue=1540, pr_number=1541, approved_sha=HEAD_A,
    )
    grants_before = _extra_grant_event_count(queue)
    _mock_landing(monkeypatch, {(ATHENA_REPO, 1541): _merged(HEAD_A)})
    root_b, _ = _clean_approved_chain(
        queue, prefix='mb', repo=ATHENA_REPO, issue=1540, pr_number=1542, approved_sha=HEAD_B,
    )

    b_meta = {
        'open': _open(HEAD_B),
        'unknown': {'state': 'unknown', 'head_sha': '', 'merged_at': None},
        'closed_unretired': _closed_landing(HEAD_B),
    }[b_state]
    observed = []

    def guarded(pr_number, repo=None, timeout=20.0, cwd=None):
        observed.append((repo, int(pr_number), trace.write_open()))
        if int(pr_number) == 1541:
            return _merged(HEAD_A)
        if int(pr_number) == 1542:
            return b_meta
        return {'state': 'unknown', 'head_sha': '', 'merged_at': None}

    monkeypatch.setattr(github, 'pr_landing_metadata', guarded)

    # Explicit continuation_of citing A, B, or [A, B] all refuse because B is nonterminal.
    for label, refs in (('only-a', [root_a]), ('only-b', [root_b]), ('both', [root_a, root_b])):
        observed.clear()
        denied(
            queue,
            _athena_task(f'exp-{label}', repo=ATHENA_REPO, issue=1540, pr_number=None,
                         continuation_of=refs),
            'continuation_of_not_terminal',
        )
        assert (ATHENA_REPO, 1542, False) in observed

    # Implicit unbound root (omitted continuation_of, no work_intent/scope) queries BOTH PRs
    # outside the write lock and refuses instead of getting a silently fresh budget.
    observed.clear()
    denied(
        queue,
        _athena_task('impl-not-certified', repo=ATHENA_REPO, issue=1540, pr_number=None),
        'UNKNOWN_LINEAGE:work_intent_unresolved',
    )
    assert sorted(observed) == [(ATHENA_REPO, 1541, False), (ATHENA_REPO, 1542, False)]
    reloaded = TaskQueue(db_path)
    assert reloaded.get_task('impl-not-certified') is None
    assert _extra_grant_event_count(reloaded) == grants_before

    # When B is closed unmerged, retiring B via #1290 makes all prior roots terminal -> [A, B].
    if b_state == 'closed_unretired':
        _mock_closure(monkeypatch, {(ATHENA_REPO, 1542): _closed_unmerged(CLOSED_AT)})
        assert reloaded.retire_closed_lineage(root_b, authority='alfred')['retired'] is True
        observed.clear()
        assert reloaded.enqueue(_athena_task(
            'impl-after-b-retired', repo=ATHENA_REPO, issue=1540, pr_number=None,
        )) == 'impl-after-b-retired'
        assert observed == [(ATHENA_REPO, 1541, False)]
        stored = TaskQueue(db_path).get_task('impl-after-b-retired')
        assert stored.context['continuation_of'] == [root_a, root_b]
        assert _extra_grant_event_count(TaskQueue(db_path)) == grants_before


def test_orphaned_correction_and_replacement_markers_refused(q, monkeypatch):
    """Orphaned fix_round / replaces_task_id / retry markers without actual lineage
    binding must never be certified as a fresh terminal root or admitted unbound."""
    root_a, _, _ = _exhausted_and_approved_chain(
        q, prefix='orph', repo=ATHENA_REPO, issue=1550, pr_number=1551, approved_sha=HEAD_A,
    )
    grants_before = _extra_grant_event_count(q)
    _mock_landing(monkeypatch, {(ATHENA_REPO, 1551): _merged(HEAD_A)})

    # With explicit continuation_of: all non-root markers fail closed as not_root.
    for name, extra in (
        ('orph-cont-fixround', {'continuation_of': [root_a], 'fix_round': 1}),
        ('orph-cont-replaces', {'continuation_of': [root_a], 'replaces_task_id': 'orph-extra1'}),
        ('orph-cont-retry-attempt', {'continuation_of': [root_a], 'retry_attempt': 1}),
        ('orph-cont-retry-reason', {'continuation_of': [root_a], 'retry_reason': 'no_pr_for_review'}),
    ):
        denied(
            q,
            _athena_task(name, repo=ATHENA_REPO, issue=1550, pr_number=None, **extra),
            'invalid_continuation_of:not_root',
        )

    # Without continuation_of: orphaned replacement and correction markers also fail closed.
    denied(
        q,
        _athena_task('orph-bare-replaces', repo=ATHENA_REPO, issue=1550,
                     pr_number=None, replaces_task_id='orph-extra1'),
        'invalid_replaces_task_id',
    )
    for name, extra in (
        ('orph-bare-fixround', {'fix_round': 1}),
        ('orph-bare-retry-attempt', {'retry_attempt': 1}),
        ('orph-bare-retry-reason', {'retry_reason': 'no_pr_for_review'}),
    ):
        denied(
            q,
            _athena_task(name, repo=ATHENA_REPO, issue=1550, pr_number=None, **extra),
            'UNKNOWN_LINEAGE:orphaned_correction_marker',
        )
    assert _extra_grant_event_count(q) == grants_before


def test_disjoint_scope_independent_admission_preserved_without_forged_continuation(
        q, monkeypatch):
    """Ordinary disjoint-scope work_intent admission still works when A is merged and B
    is failed-open (without continuation_of), while explicit continuation_of is refused."""
    root_a, _, _ = _exhausted_and_approved_chain(
        q, prefix='ind-a', repo=ATHENA_REPO, issue=1560, pr_number=1561, approved_sha=HEAD_A,
    )
    _mock_landing(monkeypatch, {
        (ATHENA_REPO, 1561): _merged(HEAD_A),
        (ATHENA_REPO, 1562): _open(HEAD_B),
    })

    # Open failed chain B on the same issue with recorded work_intent and scope.
    q.enqueue(_athena_task('ind-b-root', repo=ATHENA_REPO, issue=1560, pr_number=1562,
                           changed_paths=['src/module_b.py']))
    _complete(q, 'ind-b-root', pr_number=1562)
    q.enqueue(_athena_task('ind-b-rev', 'review', repo=ATHENA_REPO, issue=1560, pr_number=1562,
                           prev_task_id='ind-b-root', reviewed_sha=HEAD_B,
                           changed_paths=['src/module_b.py']))
    _complete(q, 'ind-b-rev', pr_number=1562, verdict='request_changes')
    with q._connect() as conn:
        for op_id, ids in (('op-b', ('ind-b-root', 'ind-b-rev')), ('op-c', ())):
            q._insert_work_intent_on(conn, dict(
                external_operation_id=op_id, project='agent_crew',
                repo=ATHENA_REPO, issue=1560,
                coordinator_identity='coordinator', coordinator_session='session',
                priority=1, risk_tier=1, execution_slo_s=300,
            ), None, 1)
            for nid in ids:
                q._bind_work_intent_on(conn, op_id, nid, 2, project='agent_crew')

    # Disjoint-scope request trying to claim continuation_of=[A] while B is open -> refused!
    denied(
        q,
        _athena_task('ind-c-forged-cont', repo=ATHENA_REPO, issue=1560, pr_number=None,
                     external_operation_id='op-c', changed_paths=['src/module_c.py'],
                     continuation_of=[root_a]),
        'continuation_of_not_terminal',
    )

    # Ordinary disjoint-scope request (no continuation_of) -> admitted without continuation_of!
    assert q.enqueue(_athena_task(
        'ind-c-clean', repo=ATHENA_REPO, issue=1560, pr_number=None,
        external_operation_id='op-c', changed_paths=['src/module_c.py'],
    )) == 'ind-c-clean'
    assert 'continuation_of' not in q.get_task('ind-c-clean').context


# ── r2 regressions (c8102013916): candidate superset, omitted mixed-state, unresolved intents ──


@pytest.mark.parametrize('with_cancelled_review', [False, True])
def test_unreviewed_or_cancelled_review_completed_impl_implicit_explicit_parity(
        tmp_path, monkeypatch, trace, with_cancelled_review):
    """Completed PR-bound implement with exact head and no review (or only cancelled
    reviews) achieves implicit/explicit parity, fetches outside BEGIN IMMEDIATE,
    normalizes continuation_of=['A'] across restart, writes zero grants, and fails
    closed on open, unknown, mismatched SHA, and earlier/equal merge timestamps."""
    suffix = 'cancelled' if with_cancelled_review else 'norev'
    issue = 1610 if not with_cancelled_review else 1611
    pr_num = 1615 if not with_cancelled_review else 1616

    def _seed_queue(db_file):
        queue = TaskQueue(str(db_file))
        queue.enqueue(_athena_task('prior-a', repo=ATHENA_REPO, issue=issue, pr_number=pr_num))
        _complete(queue, 'prior-a', pr_number=pr_num, commit=HEAD_A)
        queue.merge_task_context('prior-a', {'result_commit': HEAD_A})
        with queue._connect() as conn:
            conn.execute(
                "UPDATE tasks SET result_posted_at=100.0, status_changed_at=100.0 "
                "WHERE task_id='prior-a'",
            )
        if with_cancelled_review:
            queue.enqueue(_athena_task(
                'prior-a-rev-cancelled', 'review', repo=ATHENA_REPO, issue=issue,
                pr_number=pr_num, prev_task_id='prior-a', reviewed_sha=HEAD_A,
            ))
            assert queue.cancel('prior-a-rev-cancelled')
        return queue

    # Negative controls: open, unknown, mismatched SHA, earlier merge, equal merge.
    for label, meta in (
        ('open', _open(HEAD_A)),
        ('unknown', {'state': 'unknown', 'head_sha': '', 'merged_at': None}),
        ('wrong-sha', _merged(HEAD_B, merged_at=200.0)),
        ('earlier-ts', _merged(HEAD_A, merged_at=90.0)),
        ('equal-ts', _merged(HEAD_A, merged_at=100.0)),
    ):
        neg_q = _seed_queue(tmp_path / f'unrev_neg_{suffix}_{label}.db')
        observed = []

        def guarded_neg(pr_number, repo=None, timeout=20.0, cwd=None, _meta=meta):
            observed.append((repo, int(pr_number), trace.write_open()))
            return _meta

        monkeypatch.setattr(github, 'pr_landing_metadata', guarded_neg)
        denied(
            neg_q,
            _athena_task(f'exp-{label}', repo=ATHENA_REPO, issue=issue, pr_number=None,
                         continuation_of=['prior-a']),
            'continuation_of_not_terminal',
        )
        assert observed == [(ATHENA_REPO, pr_num, False)]
        observed.clear()
        assert neg_q.enqueue(
            _athena_task(f'imp-{label}', repo=ATHENA_REPO, issue=issue, pr_number=None)
        ) == f'imp-{label}'
        assert observed == [(ATHENA_REPO, pr_num, False)]
        assert 'continuation_of' not in neg_q.get_task(f'imp-{label}').context
        assert _extra_grant_event_count(neg_q) == 0

    # Positive controls: implicit and explicit both fetch outside write lock and stamp ['prior-a'].
    for mode in ('implicit', 'explicit'):
        db_file = tmp_path / f'unrev_pos_{suffix}_{mode}.db'
        pos_q = _seed_queue(db_file)
        observed = []

        def guarded_pos(pr_number, repo=None, timeout=20.0, cwd=None):
            observed.append((repo, int(pr_number), trace.write_open()))
            return _merged(HEAD_A, merged_at=200.0)

        monkeypatch.setattr(github, 'pr_landing_metadata', guarded_pos)
        extra_ctx = {'continuation_of': 'prior-a'} if mode == 'explicit' else {}
        assert pos_q.enqueue(_athena_task(
            f'fresh-{mode}', repo=ATHENA_REPO, issue=issue, pr_number=None, **extra_ctx,
        )) == f'fresh-{mode}'
        assert observed == [(ATHENA_REPO, pr_num, False)]
        reloaded = TaskQueue(str(db_file))
        stored = reloaded.get_task(f'fresh-{mode}')
        assert stored is not None
        assert stored.context['continuation_of'] == ['prior-a']
        assert 'cap_inherited_from' not in stored.context
        assert _extra_grant_event_count(reloaded) == 0


def test_mixed_merged_a_and_clean_open_b_disjoint_scope_and_bound_correction_controls(
        tmp_path, monkeypatch, trace):
    """A exhausted+merged + B clean pinned-approved OPEN on another PR:
    - explicit and omitted declarations both refuse an unbound fresh root;
    - verified disjoint-scope work_intent admits without continuation_of (while
      overlapping scope or explicit continuation_of still refuses);
    - a bound correction on B retains B's fix budget;
    - once B also merges, all-terminal A+B admits with fresh budget and [A, B] persisted."""
    db_path = str(tmp_path / 'mixed_controls.db')
    queue = TaskQueue(db_path)
    root_a, _, _ = _exhausted_and_approved_chain(
        queue, prefix='ca', repo=ATHENA_REPO, issue=1620, pr_number=1621, approved_sha=HEAD_A,
    )
    grants_before = _extra_grant_event_count(queue)
    _mock_landing(monkeypatch, {(ATHENA_REPO, 1621): _merged(HEAD_A)})

    # Clean pinned-approved chain B on PR 1622 with recorded work_intent and scope.
    queue.enqueue(_athena_task(
        'cb-root', repo=ATHENA_REPO, issue=1620, pr_number=1622,
        fix_round_grant=0, changed_paths=['src/module_b.py'],
    ))
    _complete(queue, 'cb-root', pr_number=1622, commit=HEAD_B)
    queue.enqueue(_athena_task(
        'cb-approve', 'review', repo=ATHENA_REPO, issue=1620, pr_number=1622,
        prev_task_id='cb-root', reviewed_sha=HEAD_B, fix_round_grant=0,
        changed_paths=['src/module_b.py'],
    ))
    _complete(queue, 'cb-approve', pr_number=1622, verdict='approve')
    with queue._connect() as conn:
        for op_id, ids in (('op-cb', ('cb-root', 'cb-approve')), ('op-cc', ()), ('op-overlap', ())):
            queue._insert_work_intent_on(conn, dict(
                external_operation_id=op_id, project='agent_crew',
                repo=ATHENA_REPO, issue=1620,
                coordinator_identity='coordinator', coordinator_session='session',
                priority=1, risk_tier=1, execution_slo_s=300,
            ), None, 1)
            for nid in ids:
                queue._bind_work_intent_on(conn, op_id, nid, 2, project='agent_crew')

    observed = []

    def guarded_open(pr_number, repo=None, timeout=20.0, cwd=None):
        observed.append((repo, int(pr_number), trace.write_open()))
        if int(pr_number) == 1621:
            return _merged(HEAD_A)
        if int(pr_number) == 1622:
            return _open(HEAD_B)
        return {'state': 'unknown', 'head_sha': '', 'merged_at': None}

    monkeypatch.setattr(github, 'pr_landing_metadata', guarded_open)

    # Unbound omitted declaration and explicit continuation_of both refuse.
    denied(
        queue,
        _athena_task('unbound-omitted', repo=ATHENA_REPO, issue=1620, pr_number=None),
        'UNKNOWN_LINEAGE:work_intent_unresolved',
    )
    assert sorted(observed) == [(ATHENA_REPO, 1621, False), (ATHENA_REPO, 1622, False)]
    denied(
        queue,
        _athena_task('unbound-explicit', repo=ATHENA_REPO, issue=1620, pr_number=None,
                     continuation_of=[root_a]),
        'continuation_of_not_terminal',
    )

    # Overlapping scope and forged continuation_of under a disjoint intent both refuse.
    denied(
        queue,
        _athena_task('overlap-c', repo=ATHENA_REPO, issue=1620, pr_number=None,
                     external_operation_id='op-overlap', changed_paths=['src/module_b.py']),
        'UNKNOWN_LINEAGE:independence_unproven',
    )
    denied(
        queue,
        _athena_task('disjoint-forged-cont', repo=ATHENA_REPO, issue=1620, pr_number=None,
                     external_operation_id='op-cc', changed_paths=['src/module_c.py'],
                     continuation_of=[root_a]),
        'continuation_of_not_terminal',
    )

    # Verified disjoint-scope intent control admits without continuation_of!
    assert queue.enqueue(_athena_task(
        'disjoint-c', repo=ATHENA_REPO, issue=1620, pr_number=None,
        external_operation_id='op-cc', changed_paths=['src/module_c.py'],
    )) == 'disjoint-c'
    assert 'continuation_of' not in queue.get_task('disjoint-c').context

    # Bound correction on B retains B's own cap (exhausting B blocks bound fixes on B).
    queue.enqueue(_athena_task(
        'cb-rc', 'review', repo=ATHENA_REPO, issue=1620, pr_number=1622,
        prev_task_id='cb-root', reviewed_sha=HEAD_C, fix_round_grant=0,
    ))
    _complete(queue, 'cb-rc', pr_number=1622, verdict='request_changes')
    assert auto_enqueue_fix(
        queue, 'cb-rc', repo=ATHENA_REPO, pr_state_fn=lambda _: 'open',
        head_sha_fn=lambda *a, **k: HEAD_C,
        already_announced_fn=lambda *a, **k: True,
        comment_fn=lambda *a: None, coordinator_notify_fn=lambda _: True,
    ) is None
    denied(
        queue,
        _athena_task('cb-bound-fix', repo=ATHENA_REPO, issue=1620, pr_number=1622,
                     prev_task_id='cb-rc'),
        'fix_budget_exhausted',
    )
    assert _extra_grant_event_count(queue) == grants_before

    # Separate clean DB: all-terminal A+B admits with fresh budget and [A, B] persisted.
    db_all = str(tmp_path / 'mixed_all_terminal.db')
    q_all = TaskQueue(db_all)
    ra, _, _ = _exhausted_and_approved_chain(
        q_all, prefix='ta', repo=ATHENA_REPO, issue=1620, pr_number=1621, approved_sha=HEAD_A,
    )
    grants_all = _extra_grant_event_count(q_all)
    _mock_landing(monkeypatch, {(ATHENA_REPO, 1621): _merged(HEAD_A)})
    rb, _ = _clean_approved_chain(
        q_all, prefix='tb', repo=ATHENA_REPO, issue=1620, pr_number=1622, approved_sha=HEAD_B,
    )
    _mock_landing(monkeypatch, {
        (ATHENA_REPO, 1621): _merged(HEAD_A),
        (ATHENA_REPO, 1622): _merged(HEAD_B),
    })
    assert q_all.enqueue(_athena_task(
        'fresh-ab', repo=ATHENA_REPO, issue=1620, pr_number=None,
    )) == 'fresh-ab'
    reloaded = TaskQueue(db_all)
    assert reloaded.get_task('fresh-ab').context['continuation_of'] == [ra, rb]
    assert 'cap_inherited_from' not in reloaded.get_task('fresh-ab').context
    assert _extra_grant_event_count(reloaded) == grants_all


def test_unresolved_work_intent_members_refuse_terminal_certification(
        tmp_path, monkeypatch, trace):
    """Unresolved same-target work_intents task_ids (missing-only, dangling-only, or
    mixed known/missing) refuse terminal certification instead of being dropped;
    empty not-yet-admitted current intent, wrong-target dangling intent, actual pending
    member omitting issue, and all-resolvable terminal members behave as required."""
    def _add_intent(queue, op_id, task_ids, *, repo=ATHENA_REPO, issue=1630):
        with queue._connect() as conn:
            queue._insert_work_intent_on(conn, dict(
                external_operation_id=op_id, project='agent_crew',
                repo=repo, issue=issue,
                coordinator_identity='coordinator', coordinator_session='session',
                priority=1, risk_tier=1, execution_slo_s=300,
            ), None, 1)
            for nid in task_ids:
                queue._bind_work_intent_on(conn, op_id, nid, 2, project='agent_crew')

    # 1. Missing-only same-target work_intent alongside merged A: refuses both explicit & implicit.
    q1 = TaskQueue(str(tmp_path / 'missing_alongside_a.db'))
    root_a, _ = _clean_approved_chain(
        q1, prefix='ua', repo=ATHENA_REPO, issue=1630, pr_number=1631, approved_sha=HEAD_A,
    )
    _add_intent(q1, 'op-missing', ['missing-prior'])
    _mock_landing(monkeypatch, {(ATHENA_REPO, 1631): _merged(HEAD_A)})
    denied(
        q1,
        _athena_task('exp-missing', repo=ATHENA_REPO, issue=1630, pr_number=None,
                     continuation_of=[root_a]),
        'continuation_of_not_terminal',
    )
    denied(
        q1,
        _athena_task('imp-missing', repo=ATHENA_REPO, issue=1630, pr_number=None),
        'UNKNOWN_LINEAGE:work_intent_binding',
    )

    # 2. Dangling-only group (no extant tasks on the target at all): refuses implicit root.
    q2 = TaskQueue(str(tmp_path / 'dangling_only.db'))
    _add_intent(q2, 'op-dangling-only', ['missing-prior'], issue=1632)
    denied(
        q2,
        _athena_task('imp-dangling-only', repo=ATHENA_REPO, issue=1632, pr_number=None),
        'UNKNOWN_LINEAGE:work_intent_binding',
    )

    # 3. Mixed known + missing members in one same-target work_intent: refuses both.
    q3 = TaskQueue(str(tmp_path / 'mixed_known_missing.db'))
    ra3, _ = _clean_approved_chain(
        q3, prefix='um', repo=ATHENA_REPO, issue=1633, pr_number=1634, approved_sha=HEAD_A,
    )
    _add_intent(q3, 'op-mixed', [ra3, 'missing-prior'], issue=1633)
    _mock_landing(monkeypatch, {(ATHENA_REPO, 1634): _merged(HEAD_A)})
    denied(
        q3,
        _athena_task('exp-mixed', repo=ATHENA_REPO, issue=1633, pr_number=None,
                     continuation_of=[ra3]),
        'UNKNOWN_LINEAGE:continuation_of',
    )
    denied(
        q3,
        _athena_task('imp-mixed', repo=ATHENA_REPO, issue=1633, pr_number=None),
        'UNKNOWN_LINEAGE:work_intent_binding',
    )

    # 4. Positive control: actual extant pending row B omitting issue, bound to same-target intent.
    q4 = TaskQueue(str(tmp_path / 'pending_member.db'))
    ra4, _ = _clean_approved_chain(
        q4, prefix='up', repo=ATHENA_REPO, issue=1635, pr_number=1636, approved_sha=HEAD_A,
    )
    pending_b = TaskRequest(
        task_id='pending-b-no-issue', task_type='implement', description='pending',
        project='agent_crew', branch='agent/pending-b', pr_number=None,
        context={'repo': ATHENA_REPO, 'risk_tier': 1, 'crew_run_branch': True},
    )
    assert q4.enqueue(pending_b) == 'pending-b-no-issue'
    _add_intent(q4, 'op-pending-b', ['pending-b-no-issue'], issue=1635)
    _mock_landing(monkeypatch, {(ATHENA_REPO, 1636): _merged(HEAD_A)})
    denied(
        q4,
        _athena_task('exp-pending-b', repo=ATHENA_REPO, issue=1635, pr_number=None,
                     continuation_of=[ra4]),
        'continuation_of_not_terminal',
    )
    denied(
        q4,
        _athena_task('imp-pending-b', repo=ATHENA_REPO, issue=1635, pr_number=None),
        'UNKNOWN_LINEAGE:work_intent_unresolved',
    )

    # 5. Wrong-target exclusion + legitimate empty current intent + all-resolvable terminal
    #    members (including a merged root omitting issue in its own context) + restart readback.
    db5 = str(tmp_path / 'all_resolvable_terminal.db')
    q5 = TaskQueue(db5)
    ra5, _ = _clean_approved_chain(
        q5, prefix='ut', repo=ATHENA_REPO, issue=1637, pr_number=1638, approved_sha=HEAD_A,
    )
    # Chain B omits issue in its own task contexts, bound via same-target work_intent.
    b_no_issue = TaskRequest(
        task_id='tb-no-issue', task_type='implement', description='b',
        project='agent_crew', branch='agent/tb-no-issue', pr_number=1639,
        context={'repo': ATHENA_REPO, 'pr_number': 1639, 'risk_tier': 1, 'crew_run_branch': True},
    )
    assert q5.enqueue(b_no_issue) == 'tb-no-issue'
    _complete(q5, 'tb-no-issue', pr_number=1639, commit=HEAD_B)
    b_approve = TaskRequest(
        task_id='tb-no-issue-approve', task_type='review', description='approve b',
        project='agent_crew', branch='agent/tb-no-issue', pr_number=1639,
        context={'repo': ATHENA_REPO, 'pr_number': 1639, 'prev_task_id': 'tb-no-issue',
                 'reviewed_sha': HEAD_B, 'risk_tier': 1},
    )
    assert q5.enqueue(b_approve) == 'tb-no-issue-approve'
    _complete(q5, 'tb-no-issue-approve', pr_number=1639, verdict='approve')
    _add_intent(q5, 'op-tb', ['tb-no-issue', 'tb-no-issue-approve'], issue=1637)
    # Empty not-yet-admitted current intent for the incoming root: allowed!
    _add_intent(q5, 'op-incoming-empty', [], issue=1637)
    # Wrong-target dangling intent on another issue: excluded!
    _add_intent(q5, 'op-wrong-target-missing', ['missing-other-issue'], issue=9999)

    observed = []

    def guarded_all(pr_number, repo=None, timeout=20.0, cwd=None):
        observed.append((repo, int(pr_number), trace.write_open()))
        if int(pr_number) == 1638:
            return _merged(HEAD_A)
        if int(pr_number) == 1639:
            return _merged(HEAD_B)
        return {'state': 'unknown', 'head_sha': '', 'merged_at': None}

    monkeypatch.setattr(github, 'pr_landing_metadata', guarded_all)
    assert q5.enqueue(_athena_task(
        'fresh-all-resolvable', repo=ATHENA_REPO, issue=1637, pr_number=None,
        external_operation_id='op-incoming-empty',
    )) == 'fresh-all-resolvable'
    assert sorted(observed) == [(ATHENA_REPO, 1638, False), (ATHENA_REPO, 1639, False)]

    reloaded5 = TaskQueue(db5)
    stored5 = reloaded5.get_task('fresh-all-resolvable')
    assert stored5 is not None
    assert stored5.context['continuation_of'] == sorted([ra5, 'tb-no-issue'])
    assert 'cap_inherited_from' not in stored5.context
    assert _extra_grant_event_count(reloaded5) == 0
