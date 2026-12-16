"""#1092: a landed lineage is not a failed correction for a new root.

Covers:
- 3a. live shape (3 request_changes -> approve -> PR merged -> new root admitted)
- 3b. approved but PR open / closed -> still refused UNKNOWN_LINEAGE:work_intent_unresolved
- 3c. merged state unknown / lookup exception -> fail closed, still refused
- 3d. request_changes with no approve (even if PR merged) -> still refused
- 3e. requests bound to landed L1 (prev_task_id, same PR, work_intent) still keep L1's cap history,
      and owner_gate / canary HOLD receipts still refuse new roots
- failure cases:
  - failed test row after approve in a landed lineage -> admitted once merged, refused if open/unapproved
  - request_changes after approve -> not landed, still refused
  - multi-PR lineage (same root and superseding roots): older merged + newer open is not landed;
    older failed + newer merged after approve is landed
  - cross-repo same issue number stays isolated by (repo, issue)
  - no network / gh call ever runs inside the SQLite write lock (including on locked re-read)
"""
import sqlite3
import time

import pytest

from agent_crew import github
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue

from tests.unit.test_issue_1081cr_lineage_admission import (  # noqa: F401
    RCA, REPO, denied, extra, finish, q, refuse, review, task,
)
from tests.unit.test_issue_1194_lock_hold_r2 import begins, trace  # noqa: F401
from tests.unit.test_issue_1216_rev3 import intent


ATHENA_REPO = 'truhojunbot-tech/athena'
UMBRELLA_ISSUE = 1293
PR_LANDED = 1298


def _athena_task(name, kind='implement', *, repo=ATHENA_REPO, issue=UMBRELLA_ISSUE,
                 pr_number=PR_LANDED, **context):
    ctx = {'repo': repo, 'issue': issue, 'risk_tier': 1, 'crew_run_branch': True,
           'fix_round_grant': 0, **context}
    if pr_number is not None:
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
                  issue=UMBRELLA_ISSUE, pr_number=PR_LANDED, prefix='l1'):
    """Build a lineage with ``rounds`` request_changes reviews and an optional later approve."""
    root_id = f'{prefix}-root'
    q.enqueue(_athena_task(root_id, repo=repo, issue=issue, pr_number=pr_number))
    _complete(q, root_id, pr_number=pr_number)
    parent = root_id
    for idx in range(rounds):
        rev_id = f'{prefix}-rev{idx}'
        q.enqueue(_athena_task(rev_id, 'review', repo=repo, issue=issue,
                               pr_number=pr_number, prev_task_id=parent))
        _complete(q, rev_id, pr_number=pr_number, verdict='request_changes')
        fix_id = f'{prefix}-fix{idx + 1}'
        q.enqueue(_athena_task(fix_id, 'implement', repo=repo, issue=issue,
                               pr_number=pr_number, prev_task_id=rev_id,
                               fix_round=idx + 1))
        _complete(q, fix_id, pr_number=pr_number)
        parent = fix_id
    if approve:
        approve_id = f'{prefix}-rev-approve'
        q.enqueue(_athena_task(approve_id, 'review', repo=repo, issue=issue,
                               pr_number=pr_number, prev_task_id=parent))
        _complete(q, approve_id, pr_number=pr_number, verdict='approve')
        return root_id, approve_id
    return root_id, parent


def _new_root(name='impl-new-root', *, repo=ATHENA_REPO, issue=UMBRELLA_ISSUE, **context):
    return _athena_task(name, repo=repo, issue=issue, pr_number=None, **context)


def _mock_pr_state(monkeypatch, states):
    calls = []

    def fake_pr_state(pr_number, repo=None, timeout=20.0, cwd=None):
        calls.append((repo, int(pr_number)))
        value = states.get((repo, int(pr_number)), 'unknown')
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(github, 'pr_state', fake_pr_state)
    return calls


# ── Acceptance 3a-3e ──────────────────────────────────────────────────────────


def test_3a_live_shape_landed_lineage_admits_new_root(q, monkeypatch):
    """3 request_changes reviews then approve + PR merged -> new root admitted."""
    _live_lineage(q, approve=True, rounds=3)
    calls = _mock_pr_state(monkeypatch, {(ATHENA_REPO, PR_LANDED): 'merged'})
    assert q.enqueue(_new_root('impl-athena1293-falsifier-lint-gemini')) == (
        'impl-athena1293-falsifier-lint-gemini'
    )
    assert calls == [(ATHENA_REPO, PR_LANDED)]


@pytest.mark.parametrize('state', ['open', 'closed'])
def test_3b_approved_but_unmerged_pr_still_refused(q, monkeypatch, state):
    """Approved lineage whose PR is still open or closed-unmerged still refuses."""
    _live_lineage(q, approve=True, rounds=3)
    calls = _mock_pr_state(monkeypatch, {(ATHENA_REPO, PR_LANDED): state})
    denied(q, _new_root(), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == [(ATHENA_REPO, PR_LANDED)]


@pytest.mark.parametrize('outcome', ['unknown', TimeoutError('gh timeout'), OSError('gh missing')])
def test_3c_unknown_or_failing_pr_state_lookup_fails_closed(q, monkeypatch, outcome):
    """Unknown state or lookup exception must fail closed (never admit)."""
    _live_lineage(q, approve=True, rounds=3)
    calls = _mock_pr_state(monkeypatch, {(ATHENA_REPO, PR_LANDED): outcome})
    denied(q, _new_root(), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == [(ATHENA_REPO, PR_LANDED)]


def test_3d_request_changes_without_approve_still_refused(q, monkeypatch):
    """Lineage with request_changes and no approve is never landed even if PR merged."""
    _live_lineage(q, approve=False, rounds=2)
    calls = _mock_pr_state(monkeypatch, {(ATHENA_REPO, PR_LANDED): 'merged'})
    denied(q, _new_root(), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == []  # No approve candidate -> no GitHub call needed.


def test_3e_bound_requests_to_landed_lineage_keep_cap_history(q, monkeypatch):
    """A request bound to landed L1 (prev_task_id, same PR, work_intent) still gets L1's cap."""
    q.enqueue(task('root'))
    review(q, 'root', 'review', verdict='request_changes')
    refuse(q, 'review')
    # Extra round admitted on L1, then approved and merged.
    assert q.enqueue(extra('extra1', parent='review', finding='c7207904048')) == 'extra1'
    review(q, 'extra1', 'rev2', verdict='approve')
    intent(q, 'l1-intent', ['root'])
    _mock_pr_state(monkeypatch, {(REPO, 1090): 'merged'})

    # 1. Bound via prev_task_id (omitting pr_number) still hits L1's durable refusal.
    bound_prev = task('bound-prev', prev_task_id='rev2')
    bound_prev.context.pop('pr_number')
    denied(q, bound_prev, 'fix_budget_exhausted')

    # 2. Bound via prev_task_id with grant reusing review still sees L1's admission ledger.
    denied(q, extra('bound-reuse', parent='review', finding='c7207904048'), 'review_already_used')

    # 3. Bound via same PR (no prev_task_id) still inherits L1's cap history.
    denied(q, task('bound-same-pr'), 'fix_budget_exhausted')

    # 4. Bound via L1's work_intent (no prev_task_id, no pr_number) still inherits L1's cap.
    bound_intent = task('bound-intent', external_operation_id='l1-intent')
    bound_intent.context.pop('pr_number')
    denied(q, bound_intent, 'fix_budget_exhausted')

    # 5. Meanwhile, an UNBOUND new root on the same issue IS admitted.
    fresh = task('fresh-root-after-land')
    fresh.context.pop('pr_number')
    assert q.enqueue(fresh) == 'fresh-root-after-land'


def test_owner_gate_canary_hold_on_landed_lineage_still_refuses_new_root(q, monkeypatch):
    """Acceptance #2: owner_gate / canary HOLD receipts remain unchanged."""
    _live_lineage(q, approve=True, rounds=1)
    now = time.time()
    with q._connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO tokenomics_shadow_receipts (task_id, decision_source, "
            "actual_execution_json, created_at, updated_at, canary_applied, "
            "canary_cea_receipt_id) VALUES (?, 'test', '{}', ?, ?, 1, 'r-hold')",
            ('l1-root', now, now),
        )
    _mock_pr_state(monkeypatch, {(ATHENA_REPO, PR_LANDED): 'merged'})
    denied(q, _new_root('blocked-by-canary'), 'owner_gate:canary_HELD')


# ── Failure cases ─────────────────────────────────────────────────────────────


def test_failed_test_row_after_approve_in_landed_lineage_is_admitted(q, monkeypatch):
    """A test row (status=failed) after approve in a merged lineage still counts as landed."""
    _, approve_id = _live_lineage(q, approve=True, rounds=1)
    q.enqueue(_athena_task('l1-test-flake', 'test', prev_task_id=approve_id))
    _complete(q, 'l1-test-flake', status='failed')

    _mock_pr_state(monkeypatch, {(ATHENA_REPO, PR_LANDED): 'open'})
    denied(q, _new_root('still-open'), 'UNKNOWN_LINEAGE:work_intent_unresolved')

    _mock_pr_state(monkeypatch, {(ATHENA_REPO, PR_LANDED): 'merged'})
    assert q.enqueue(_new_root('after-flake-merged')) == 'after-flake-merged'


def test_failed_test_row_without_approve_is_not_landed_even_when_merged(q, monkeypatch):
    """Merged PR without an approve review never counts as landed."""
    q.enqueue(_athena_task('t-root'))
    _complete(q, 't-root')
    q.enqueue(_athena_task('t-fail', 'test', prev_task_id='t-root'))
    _complete(q, 't-fail', status='failed')
    calls = _mock_pr_state(monkeypatch, {(ATHENA_REPO, PR_LANDED): 'merged'})
    denied(q, _new_root('no-approve'), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == []


def test_request_changes_after_approve_is_not_landed_even_when_merged(q, monkeypatch):
    """A request_changes review after an earlier approve invalidates landing."""
    _, approve_id = _live_lineage(q, approve=True, rounds=1)
    q.enqueue(_athena_task('l1-late-fix', prev_task_id=approve_id, fix_round=2))
    _complete(q, 'l1-late-fix')
    q.enqueue(_athena_task('l1-late-rc', 'review', prev_task_id='l1-late-fix'))
    _complete(q, 'l1-late-rc', verdict='request_changes')
    calls = _mock_pr_state(monkeypatch, {(ATHENA_REPO, PR_LANDED): 'merged'})
    denied(q, _new_root('after-late-rc'), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert calls == []


def test_multi_pr_same_root_older_merged_newer_open_is_not_landed(q, monkeypatch):
    """Same lineage root with an older merged PR and a newer open failing PR is NOT landed."""
    _, approve_id = _live_lineage(q, approve=True, rounds=1, pr_number=1298)
    q.enqueue(_athena_task('l1-pr2-impl', prev_task_id=approve_id, pr_number=1299))
    _complete(q, 'l1-pr2-impl', pr_number=1299)
    q.enqueue(_athena_task('l1-pr2-rev', 'review', prev_task_id='l1-pr2-impl', pr_number=1299))
    _complete(q, 'l1-pr2-rev', pr_number=1299, verdict='request_changes')
    _mock_pr_state(monkeypatch, {
        (ATHENA_REPO, 1298): 'merged',
        (ATHENA_REPO, 1299): 'open',
    })
    denied(q, _new_root('after-two-prs-open'), 'UNKNOWN_LINEAGE:work_intent_unresolved')


def test_multi_pr_same_root_older_closed_newer_merged_after_approve_is_landed(q, monkeypatch):
    """Same lineage root where older PR failed/closed and newer PR approved & merged IS landed."""
    q.enqueue(_athena_task('l1-root', pr_number=1298))
    _complete(q, 'l1-root', pr_number=1298)
    q.enqueue(_athena_task('l1-rev1', 'review', prev_task_id='l1-root', pr_number=1298))
    _complete(q, 'l1-rev1', pr_number=1298, verdict='request_changes')
    q.enqueue(_athena_task('l1-pr2-fix', prev_task_id='l1-rev1', pr_number=1299, fix_round=1))
    _complete(q, 'l1-pr2-fix', pr_number=1299)
    q.enqueue(_athena_task('l1-pr2-approve', 'review', prev_task_id='l1-pr2-fix', pr_number=1299))
    _complete(q, 'l1-pr2-approve', pr_number=1299, verdict='approve')
    calls = _mock_pr_state(monkeypatch, {
        (ATHENA_REPO, 1298): 'closed',
        (ATHENA_REPO, 1299): 'merged',
    })
    assert q.enqueue(_new_root('after-pr2-merged')) == 'after-pr2-merged'
    assert calls == [(ATHENA_REPO, 1299)]


def test_superseding_root_older_merged_newer_open_failing_is_not_landed(q, monkeypatch):
    """Superseding root on PR #1299 still open/failing keeps the lineage unlanded."""
    _live_lineage(q, approve=True, rounds=1, pr_number=1298, prefix='old')
    super_rca = {**RCA, 'superseded_pr': 1298, 'evidence_ref': 'old-rev0'}
    q.enqueue(_athena_task('super-root', pr_number=1299, supersedes=1298, failure_rca=super_rca))
    _complete(q, 'super-root', pr_number=1299)
    q.enqueue(_athena_task('super-rev', 'review', prev_task_id='super-root', pr_number=1299))
    _complete(q, 'super-rev', pr_number=1299, verdict='request_changes')
    _mock_pr_state(monkeypatch, {
        (ATHENA_REPO, 1298): 'merged',
        (ATHENA_REPO, 1299): 'open',
    })
    denied(q, _new_root('blocked-by-super-open'), 'UNKNOWN_LINEAGE:work_intent_unresolved')


def test_superseding_root_older_failed_newer_merged_after_approve_is_landed(q, monkeypatch):
    """Failed root1 superseded by super2 whose PR approved & merged counts as landed."""
    q.enqueue(_athena_task('old-root', pr_number=1298))
    _complete(q, 'old-root', pr_number=1298)
    q.enqueue(_athena_task('old-rev', 'review', prev_task_id='old-root', pr_number=1298))
    _complete(q, 'old-rev', pr_number=1298, verdict='request_changes')
    super_rca = {**RCA, 'superseded_pr': 1298, 'evidence_ref': 'old-rev'}
    q.enqueue(_athena_task('super-root', pr_number=1299, supersedes=1298, failure_rca=super_rca))
    _complete(q, 'super-root', pr_number=1299)
    q.enqueue(_athena_task('super-approve', 'review', prev_task_id='super-root', pr_number=1299))
    _complete(q, 'super-approve', pr_number=1299, verdict='approve')
    assert q.get_task('super-root').context['cap_inherited_from']['root_task_ids'] == ['old-root']

    _mock_pr_state(monkeypatch, {
        (ATHENA_REPO, 1298): 'closed',
        (ATHENA_REPO, 1299): 'open',
    })
    denied(q, _new_root('super-not-merged-yet'), 'UNKNOWN_LINEAGE:work_intent_unresolved')

    _mock_pr_state(monkeypatch, {
        (ATHENA_REPO, 1298): 'closed',
        (ATHENA_REPO, 1299): 'merged',
    })
    assert q.enqueue(_new_root('after-super-merged')) == 'after-super-merged'


def test_cross_repo_same_issue_number_stays_isolated(q, monkeypatch):
    """Target is (repo, issue): landed lineage in repo A does not affect repo B."""
    repo_a = 'truhojunbot-tech/repo-a'
    repo_b = 'truhojunbot-tech/repo-b'
    _live_lineage(q, approve=True, rounds=1, repo=repo_a, issue=1293, pr_number=50, prefix='a')
    _live_lineage(q, approve=True, rounds=1, repo=repo_b, issue=1293, pr_number=50, prefix='b')
    calls = _mock_pr_state(monkeypatch, {
        (repo_a, 50): 'merged',
        (repo_b, 50): 'open',
    })
    assert q.enqueue(_new_root('new-a', repo=repo_a, issue=1293)) == 'new-a'
    denied(q, _new_root('new-b', repo=repo_b, issue=1293),
           'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert (repo_a, 50) in calls and (repo_b, 50) in calls


# ── Lock safety: no network / gh call inside BEGIN IMMEDIATE ──────────────────


def test_pr_state_lookup_runs_outside_write_lock_even_on_locked_reread(q, trace, monkeypatch):
    """github.pr_state is never called while a SQLite write lock is held."""
    _live_lineage(q, approve=True, rounds=2)
    observed = []

    def guarded_pr_state(pr_number, repo=None, timeout=20.0, cwd=None):
        observed.append((repo, int(pr_number), trace.write_open()))
        return 'merged'

    monkeypatch.setattr(github, 'pr_state', guarded_pr_state)

    # 1. Normal path: lookup runs before BEGIN IMMEDIATE, never inside it.
    trace.statements.clear()
    assert q.enqueue(_new_root('normal-root')) == 'normal-root'
    assert observed == [(ATHENA_REPO, PR_LANDED, False)]
    assert len(begins(trace)) >= 1

    # 2. Racing commit between precheck and BEGIN IMMEDIATE forces the locked
    # fallback: pr_state must still NEVER be called inside the write lock.
    observed.clear()
    precheck = TaskQueue._admission_precheck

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
    assert all(in_write is False for _, _, in_write in observed)

    # 3. If precheck returns None (forcing a cold locked fallback with empty pr_states),
    # the locked path fails closed with ZERO pr_state calls under the write lock.
    observed.clear()
    monkeypatch.setattr(TaskQueue, '_admission_precheck', lambda *a, **kw: None)
    denied(q, _new_root('cold-locked-root'), 'UNKNOWN_LINEAGE:work_intent_unresolved')
    assert observed == []
