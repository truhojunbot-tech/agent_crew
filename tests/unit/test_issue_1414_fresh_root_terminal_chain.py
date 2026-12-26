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
