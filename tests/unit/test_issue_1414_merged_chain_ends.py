"""#1414 — a task chain that ended in merged PRs does not block a new root.

One test per failure case of design v2, numbered as in the design. Cases 17-24
are rule 5: an owner denial on a finished task of such a chain ends with it.
"""
# ruff: noqa: F811  # Imported pytest fixtures
import json
import subprocess
from datetime import datetime, timezone

import pytest

from agent_crew import github
from agent_crew import lineage_human_gate as gate
from agent_crew.pipeline import auto_enqueue_fix
from tests.unit.test_issue_1081cr_lineage_admission import RCA, denied, q  # noqa: F401
from tests.unit.test_issue_1092_landed_lineage import ATHENA_REPO as REPO
from tests.unit.test_issue_1092_landed_lineage import _athena_task, _complete
from tests.unit.test_issue_1194_lineage_read_once import _append_receipt_state, canary
from tests.unit.test_issue_1194_lock_hold_r2 import trace  # noqa: F401
from tests.unit.test_issue_1290_retire_closed_lineage import _closed_unmerged, _mock_closure
from tests.unit.test_issue_1484_landed_lineage import _row

pytestmark = pytest.mark.real_merged_pr_times

ISSUE = 1414
NEW = 'impl-new-root'
UNRESOLVED = 'UNKNOWN_LINEAGE:work_intent_unresolved'
FAILED_AT = 1_790_000_000
MERGED_AT = FAILED_AT + 100
SHA = 'a' * 40
CAP = 'successor_refused: fix_grant_exhausted'


def _iso(at):
    return datetime.fromtimestamp(at, timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _node(number, state='MERGED', at=MERGED_AT):
    return {'number': number, 'state': state, 'mergedAt': _iso(at) if state == 'MERGED' else None}


@pytest.fixture
def gh(monkeypatch, trace):
    """Serve GraphQL from ``prs`` and fail every REST landing read."""
    class Gh:
        prs = {}
        reply = None
        calls = []

    api = Gh()
    api.calls = []
    real = subprocess.run

    def run(args, *a, **kw):
        if args[:2] != ['gh', 'api']:
            return real(args, *a, **kw)
        assert not trace.write_open(), 'network call inside the write lock'
        if args[2] != 'graphql':
            return subprocess.CompletedProcess(args, 1, '', '')
        api.calls.append((args[-1], kw['timeout']))
        if api.reply is not None:
            return api.reply(args)
        nodes = {f'p{n}': node for n, node in api.prs.items() if f'p{n}:' in args[-1]}
        return subprocess.CompletedProcess(
            args, 0, json.dumps({'data': {'repository': nodes}}), '')

    monkeypatch.setattr(github, 'check_gh_installed', lambda: True)
    monkeypatch.setattr(subprocess, 'run', run)
    return api


def _refuse(q, name, at):
    with q._connect() as conn:
        conn.execute(
            "INSERT INTO task_exec_events (task_id, event, at, fields) VALUES (?, ?, ?, ?)",
            (name, 'successor_refused', at, json.dumps({'terminal_reason': CAP})))


def _chain(q, pr=10, prefix='old', *, at=FAILED_AT, **context):
    """A root whose review on ``pr`` failed at ``at``."""
    context.setdefault('repo', REPO)
    _row(q, f'{prefix}-root', 'implement', pr, at - 10, issue=ISSUE, **context)
    _row(q, f'{prefix}-review', 'review', pr, at, issue=ISSUE, verdict='request_changes',
         prev_task_id=f'{prefix}-root', repo=context['repo'], reviewed_sha=SHA)
    _refuse(q, f'{prefix}-review', at)
    return f'{prefix}-root'


def _root(name=NEW, *, pr_number=None, **context):
    return _athena_task(name, issue=ISSUE, pr_number=pr_number, **context)


def _stamp(*roots, prs=()):
    return {'root_task_ids': list(roots), 'pr_numbers': list(prs),
            'fix_rounds': 0, 'extra_rounds': 0, 'corrective_rounds': 0}


def test_case_01_all_prs_merged_after_refusal_admits(q, gh):
    _chain(q)
    _row(q, 'old-fix', 'implement', 11, FAILED_AT + 5, issue=ISSUE, prev_task_id='old-review')
    gh.prs = {10: _node(10, at=FAILED_AT - 5), 11: _node(11)}
    assert q.enqueue(_root()) == NEW
    context = q.get_task(NEW).context
    assert 'cap_inherited_from' not in context  # budget 0/N
    assert context.get('lineage_root_task_id') in (None, NEW)
    assert len(gh.calls) == 1


def test_case_02_one_pr_still_open_counts(q, gh):
    _chain(q)
    _row(q, 'old-fix', 'implement', 11, FAILED_AT + 5, issue=ISSUE, prev_task_id='old-review')
    gh.prs = {10: _node(10), 11: _node(11, 'OPEN')}
    denied(q, _root(), UNRESOLVED)


def test_case_03_closed_unmerged_counts(q, gh):
    _chain(q)
    gh.prs = {10: _node(10, 'CLOSED')}
    denied(q, _root(), UNRESOLVED)


def test_case_04_closed_with_valid_retirement_admits(q, gh, monkeypatch):
    _chain(q)
    gh.prs = {10: _node(10, 'CLOSED')}
    _mock_closure(monkeypatch, {(REPO, 10): _closed_unmerged()})
    q.retire_closed_lineage('old-root', authority='alfred', reason='closed')
    assert q.enqueue(_root()) == NEW


@pytest.mark.parametrize('failed_at', [MERGED_AT, MERGED_AT + 1])
def test_case_05_refusal_not_before_last_merge_counts(q, gh, failed_at):
    _chain(q, at=failed_at)
    gh.prs = {10: _node(10)}
    denied(q, _root(), UNRESOLVED)


def test_case_05_later_cap_refusal_event_counts(q, gh):
    _chain(q)
    gh.prs = {10: _node(10)}
    _refuse(q, 'old-review', MERGED_AT + 1)
    denied(q, _root(), UNRESOLVED)


@pytest.mark.parametrize('status', ['pending', 'queued', 'in_progress'])
def test_case_06_active_chain_row_counts(q, gh, status):
    assert status in gate._ACTIVE_TASK_STATUSES
    _chain(q)
    _row(q, 'old-test', 'test', 10, FAILED_AT + 5, issue=ISSUE, status=status,
         prev_task_id='old-root')
    gh.prs = {10: _node(10)}
    denied(q, _root(), UNRESOLVED)


def test_case_07_fix_or_extra_round_keeps_counting(q, gh):
    """The other, merged chain still counts for anything but a new root."""
    _chain(q)
    _chain(q, 20, 'own')
    _row(q, 'own-fix', 'implement', 20, FAILED_AT + 5, issue=ISSUE, prev_task_id='own-review')
    gh.prs = {10: _node(10), 20: _node(20)}
    denied(q, _root('fix', prev_task_id='own-review', pr_number=20, fix_round=1),
           'fix_budget_exhausted')
    denied(q, _root('extra', technical_extra_round={'failure_rca': RCA}))
    assert gh.calls == []
    assert q.enqueue(_root()) == NEW


def test_case_08_new_root_on_the_merged_pr_stays_bound(q, gh):
    _chain(q)
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET pr_number=10 WHERE task_id='old-review'")
    gh.prs = {10: _node(10)}
    denied(q, _root(pr_number=10), 'fix_budget_exhausted')
    assert gh.calls == []


@pytest.mark.parametrize('link', ['prev_task_id', 'lineage_root_task_id'])
def test_case_09_linked_root_stays_bound(q, gh, link):
    _chain(q)
    gh.prs = {10: _node(10)}
    denied(q, _root(**{link: 'old-root'}), 'fix_budget_exhausted')
    assert gh.calls == []


@pytest.mark.parametrize('stamp', [
    _stamp('old-root', prs=[10]),
    # A declaration that proves nothing still adds its PRs to the chain.
    _stamp('old-root', 'missing-root', prs=[10]),
    _stamp('missing-root', prs=[10]),
])
@pytest.mark.parametrize('state', ['OPEN', 'MERGED'])
def test_case_10_replacement_pr_must_be_merged_too(q, gh, stamp, state):
    _chain(q)
    _row(q, 'replacement', 'implement', 11, FAILED_AT + 5, issue=ISSUE, cap_inherited_from=stamp)
    gh.prs = {10: _node(10), 11: _node(11, state)}
    if state == 'OPEN':
        denied(q, _root(), UNRESOLVED)
    else:
        assert q.enqueue(_root()) == NEW


def _raise(exc):
    raise exc


@pytest.mark.parametrize('reply', [
    lambda args: _raise(subprocess.TimeoutExpired(args, 10)),
    lambda args: _raise(OSError('no gh')),
    lambda args: subprocess.CompletedProcess(args, 1, '', 'HTTP 502'),
    lambda args: subprocess.CompletedProcess(args, 0, '{"data": null}', ''),
    lambda args: subprocess.CompletedProcess(args, 0, '{"data": {"repository": []}}', ''),
])
def test_case_11_lookup_failure_counts_without_raising(q, gh, reply):
    _chain(q)
    gh.reply = reply
    denied(q, _root(), UNRESOLVED)
    assert len(gh.calls) == 1 and gh.calls[0][1] <= 10


def test_case_11_pr_missing_from_reply_counts_only_its_chain(q, gh):
    _chain(q)
    _chain(q, 20, 'other')
    # gh exits 1 with the partial data when one PR does not resolve.
    data = {'data': {'repository': {'p10': _node(10), 'p20': None}}, 'errors': [{}]}
    gh.reply = lambda args: subprocess.CompletedProcess(args, 1, json.dumps(data), 'gh: error')
    assert denied(q, _root(), UNRESOLVED).blocking_task_id == 'other-review'


def test_case_11_total_wait_is_bounded_across_batches(gh, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(github.time, 'monotonic', lambda: clock[0])

    def slow(args):
        clock[0] += 6
        raise subprocess.TimeoutExpired(args, 6)

    gh.reply = slow
    assert github.merged_pr_times(REPO, range(1, 302)) == {}
    assert [timeout for _, timeout in gh.calls] == [10, 4]


def test_batches_split_only_above_100_prs(gh):
    gh.prs = {n: _node(n) for n in range(1, 102)}
    assert set(github.merged_pr_times(REPO, range(1, 101))) == set(range(1, 101))
    assert len(gh.calls) == 1
    assert set(github.merged_pr_times(REPO, range(1, 102))) == set(range(1, 102))
    assert len(gh.calls) == 3


def test_case_12_same_number_in_another_repo_is_no_evidence(q, gh):
    _chain(q, repo='someone/else')
    with q._connect() as conn:  # an intent ties the foreign chain to this issue
        q._insert_work_intent_on(conn, dict(
            external_operation_id='op', project='agent_crew', repo=REPO, issue=ISSUE,
            coordinator_identity='coordinator', coordinator_session='session',
            priority=1, risk_tier=1, execution_slo_s=300), None, 1)
        q._bind_work_intent_on(conn, 'op', 'old-root', 2, project='agent_crew')
    gh.prs = {10: _node(10)}
    denied(q, _root(), UNRESOLVED)
    assert gh.calls == []


def test_case_13_chain_without_pr_counts(q, gh):
    _chain(q, None)
    denied(q, _root(), UNRESOLVED)
    assert gh.calls == []


@pytest.mark.parametrize('before,after,admitted', [
    ('MERGED', 'CLOSED', True), ('OPEN', 'MERGED', False)])
def test_case_14_state_read_before_the_lock_decides(q, gh, monkeypatch, before, after, admitted):
    _chain(q)
    gh.prs = {10: _node(10, before)}
    real = github.merged_pr_times

    def read_then_change(*args, **kwargs):
        found = real(*args, **kwargs)
        gh.prs = {10: _node(10, after)}
        with q._connect() as conn:  # and a commit forces a second snapshot
            conn.execute("UPDATE tasks SET priority=2 WHERE task_id='old-root'")
        return found

    monkeypatch.setattr(github, 'merged_pr_times', read_then_change)
    if admitted:
        assert q.enqueue(_root()) == NEW
    else:
        denied(q, _root(), UNRESOLVED)
    assert len(gh.calls) == 1


def test_case_15_tainted_root_counts(q, gh):
    _chain(q)
    _row(q, 'broken', 'review', 10, FAILED_AT + 5, issue=ISSUE,
         prev_task_id='old-root', root_task_id='missing-root')
    gh.prs = {10: _node(10)}
    denied(q, _root())


def test_case_15_cyclic_supersession_counts(q, gh):
    _chain(q, 10, 'a', cap_inherited_from=_stamp('b-root', prs=[20]))
    _chain(q, 20, 'b', cap_inherited_from=_stamp('a-root', prs=[10]))
    gh.prs = {10: _node(10), 20: _node(20)}
    denied(q, _root(), UNRESOLVED)


@pytest.mark.parametrize('kind', ['review', 'test'])
def test_case_16_review_and_test_roots_unchanged(q, gh, kind):
    _chain(q)
    gh.prs = {10: _node(10)}
    name = f'new-{kind}'
    assert q.enqueue(_athena_task(name, kind, issue=ISSUE, pr_number=30, reviewed_sha=SHA)) == name
    assert gh.calls == []


def test_switch_is_read_at_each_enqueue(q, gh, monkeypatch):
    _chain(q)
    gh.prs = {10: _node(10)}
    monkeypatch.setenv('AGENT_CREW_MERGED_CHAIN_ENDS', '0')
    denied(q, _root(), UNRESOLVED)
    assert gh.calls == []
    monkeypatch.delenv('AGENT_CREW_MERGED_CHAIN_ENDS')
    assert q.enqueue(_root()) == NEW


RECEIPT = 'owner_gate:receipt'
DENIED = {'decision': 'BLOCK', 'runtime_state': 'ACTIVE', 'human_gate_state': '"DENIED"',
          'authority_source': '{"decision_ids": [], "tier": null}'}


def _deny(q, name, at=FAILED_AT, **fields):
    """Store the receipt the seeded row ``name`` already points to."""
    with q._connect() as conn:
        columns = [r['name'] for r in conn.execute('PRAGMA table_info(authorization_receipts)')
                   if r['name'] != 'row_id']
        values = {**dict.fromkeys(columns, ''), **DENIED, 'receipt_id': f'r-{name}',
                  'seq': 1, 'task_id': name, 'issued_at': _iso(at) if at else '',
                  'receipt_json': '{}', 'recorded_at': 1.0, **fields}
        conn.execute(
            f"INSERT INTO authorization_receipts ({', '.join(columns)}) "
            f"VALUES ({', '.join('?' * len(columns))})", [values[c] for c in columns])


def _clean(q, pr=10, name='clean', **kw):
    """A finished implement on ``pr`` without any failed correction."""
    kw.setdefault('repo', REPO)
    _row(q, name, 'implement', pr, FAILED_AT - 10, issue=ISSUE, **kw)
    return name


@pytest.mark.parametrize('state', ['"DENIED"', '{"state": "DENIED"}'])
@pytest.mark.parametrize('failed', [False, True])
def test_case_17_denied_then_merged_admits(q, gh, failed, state):
    _deny(q, _chain(q) if failed else _clean(q), human_gate_state=state)
    gh.prs = {10: _node(10)}
    assert q.enqueue(_root()) == NEW
    assert len(gh.calls) == 1


def test_case_17_denied_row_reached_only_through_a_shared_pr(q, gh):
    """The probe also reaches rows of other issues; their PRs are read too."""
    _clean(q)
    _row(q, 'elsewhere', 'implement', 10, FAILED_AT, issue=77, repo=REPO)
    _row(q, 'far', 'implement', 11, FAILED_AT, issue=77, repo=REPO)
    _deny(q, 'far')
    gh.prs = {10: _node(10), 11: _node(11)}
    assert q.enqueue(_root()) == NEW
    assert len(gh.calls) == 1


@pytest.mark.parametrize('remote,admitted', [
    (f'git@github.com:{REPO}', True), (f'https://github.com/{REPO}.git', True),
    ('git@github.com:other/repo', False), (f'git@example.com:{REPO}', False)])
def test_case_17_repo_stored_as_git_remote(q, gh, remote, admitted):
    """Rows until 2026-10-08 hold the repo as a remote; only the same repo ends."""
    _deny(q, _clean(q, repo=remote))
    gh.prs = {10: _node(10)}
    if admitted:
        assert q.enqueue(_root()) == NEW
    else:
        denied(q, _root(), RECEIPT)


@pytest.mark.parametrize('ours,theirs', [
    (REPO, f'git@github.com:{REPO}'), (f'git@github.com:{REPO}', REPO)])
def test_active_row_on_the_pr_holds_under_either_repo_spelling(q, gh, ours, theirs):
    _deny(q, _clean(q, repo=ours))
    _row(q, 'busy', 'implement', 10, FAILED_AT, issue=77, repo=theirs, status='in_progress')
    gh.prs = {10: _node(10)}
    denied(q, _root(), RECEIPT)


@pytest.mark.parametrize('denied_at', [MERGED_AT, MERGED_AT + 1])
@pytest.mark.parametrize('failed', [False, True])
def test_case_18_denied_not_before_last_merge_holds(q, gh, failed, denied_at):
    _deny(q, _chain(q) if failed else _clean(q), denied_at)
    gh.prs = {10: _node(10)}
    denied(q, _root(), RECEIPT)


def test_case_19_denied_chain_without_pr_holds(q, gh):
    _deny(q, _clean(q, None))
    denied(q, _root(), RECEIPT)
    assert gh.calls == []


@pytest.mark.parametrize('state', ['OPEN', 'CLOSED'])
def test_case_20_denied_chain_with_unmerged_pr_holds(q, gh, state):
    _deny(q, _clean(q))
    _row(q, 'next', 'implement', 11, FAILED_AT, issue=ISSUE, repo=REPO, prev_task_id='clean')
    gh.prs = {10: _node(10), 11: _node(11, state)}
    denied(q, _root(), RECEIPT)


OTHER_HOLDS = [
    {'human_gate_state': '"PENDING"'},
    {'human_gate_state': '{"state": "PENDING"}'},
    {'runtime_state': 'HOLD'},
    {'runtime_state': 'STOP'},
    {'runtime_state': 'PARK'},
    {'human_gate_state': '{"state": "DENIED", "state": "DENIED"}'},
    {'human_gate_state': '{"state": "DENIED", "extra": 1}'},
    {'decision': 'HUMAN_GATE'},
]


@pytest.mark.parametrize('fields', [*OTHER_HOLDS, {'human_gate_state': 'not json'}])
def test_case_21_any_other_hold_on_a_merged_chain_holds(q, gh, fields):
    _deny(q, _clean(q), **fields)
    gh.prs = {10: _node(10)}
    denied(q, _root(), RECEIPT)


@pytest.mark.parametrize('fields', OTHER_HOLDS)
@pytest.mark.parametrize('denial_first', [True, False])
def test_case_21_another_version_of_the_receipt_holds(q, gh, fields, denial_first):
    _deny(q, _clean(q), **({} if denial_first else fields))
    with q._connect() as conn:
        _append_receipt_state(conn, 'clean', **{**DENIED, **({} if not denial_first else fields)})
    gh.prs = {10: _node(10)}
    denied(q, _root(), RECEIPT)


@pytest.mark.parametrize('status', ['needs_human', 'blocked', 'pending', 'in_progress'])
def test_case_21_denial_on_an_open_row_holds(q, gh, status):
    _deny(q, _clean(q, status=status))
    gh.prs = {10: _node(10)}
    denied(q, _root(), RECEIPT)


def test_case_22_fix_and_extra_round_keep_the_hold(q, gh):
    _deny(q, _clean(q))
    _chain(q, 20, 'own')
    gh.prs = {10: _node(10), 20: _node(20)}
    denied(q, _root('fix', prev_task_id='own-review', pr_number=20, fix_round=1), RECEIPT)
    denied(q, _root('extra', prev_task_id='own-review', pr_number=20,
                    technical_extra_round={'failure_rca': RCA}), RECEIPT)
    assert gh.calls == []


@pytest.mark.parametrize('kind', ['review', 'test'])
def test_case_22_review_and_test_rows_unchanged(q, gh, kind):
    _deny(q, _clean(q))
    gh.prs = {10: _node(10)}
    name = f'new-{kind}'
    assert q.enqueue(_athena_task(name, kind, issue=ISSUE, pr_number=30, reviewed_sha=SHA)) == name
    assert gh.calls == []


def test_case_23_switch_off_holds(q, gh, monkeypatch):
    _deny(q, _clean(q))
    gh.prs = {10: _node(10)}
    monkeypatch.setenv('AGENT_CREW_MERGED_CHAIN_ENDS', '0')
    denied(q, _root(), RECEIPT)
    assert gh.calls == []
    monkeypatch.delenv('AGENT_CREW_MERGED_CHAIN_ENDS')
    assert q.enqueue(_root()) == NEW


@pytest.mark.parametrize('reply', [
    lambda args: _raise(subprocess.TimeoutExpired(args, 10)),
    lambda args: subprocess.CompletedProcess(args, 1, '', 'HTTP 502'),
])
def test_case_23_failed_pr_read_holds(q, gh, reply):
    _deny(q, _clean(q))
    gh.reply = reply
    denied(q, _root(), RECEIPT)
    assert len(gh.calls) == 1


@pytest.mark.parametrize('source', [
    '{"decision_ids": ["D-7"], "tier": null}',
    '', 'not json', 'null', '[]', '{}', '{"decision_ids": null}',
    '{"decision_ids": ["D-7"], "decision_ids": []}',
])
@pytest.mark.parametrize('state', ['MERGED', 'OPEN'])
def test_case_24_named_decision_or_unreadable_source_holds(q, gh, source, state):
    _deny(q, _clean(q), authority_source=source)
    gh.prs = {10: _node(10, state)}
    denied(q, _root(), RECEIPT)


@pytest.mark.parametrize('issued_at', ['', 'yesterday', '2026-10-05T09:56:57', '1790000000'])
def test_unreadable_issue_time_holds(q, gh, issued_at):
    _deny(q, _clean(q), issued_at=issued_at)
    gh.prs = {10: _node(10)}
    denied(q, _root(), RECEIPT)


@pytest.mark.parametrize('second_at,admitted', [(MERGED_AT - 1, True), (MERGED_AT + 1, False)])
@pytest.mark.parametrize('same_row', [True, False])
def test_two_denials_both_have_to_pass(q, gh, second_at, admitted, same_row):
    _deny(q, _clean(q))
    if same_row:
        with q._connect() as conn:
            _append_receipt_state(conn, 'clean', issued_at=_iso(second_at))
    else:
        _row(q, 'second', 'test', 10, FAILED_AT, issue=ISSUE, repo=REPO, prev_task_id='clean')
        _deny(q, 'second', second_at)
    gh.prs = {10: _node(10)}
    if admitted:
        assert q.enqueue(_root()) == NEW
    else:
        denied(q, _root(), RECEIPT)


def test_denial_committed_after_the_read_is_judged_on_the_read_facts(q, gh, monkeypatch):
    """The locked recheck sees the new denial, but never asks GitHub again."""
    _deny(q, _clean(q))
    _clean(q, 11, 'late')
    gh.prs = {10: _node(10), 11: _node(11)}
    real = github.merged_pr_times

    def read_then_deny(*args, **kwargs):
        found = real(*args, **kwargs)
        _deny(q, 'late')
        return found

    monkeypatch.setattr(github, 'merged_pr_times', read_then_deny)
    denied(q, _root(), RECEIPT)
    assert len(gh.calls) == 1
    monkeypatch.setattr(github, 'merged_pr_times', real)
    assert q.enqueue(_root()) == NEW


# c8225697671: follow the admitted root into its own review and fix rounds.
@pytest.fixture
def reviewed(q, gh):
    """Shared exhaustion triggers the owner probe. PR 10 reaches two other issues."""
    _chain(q)
    for issue, pr, kind in [(77, 11, 'implement'), (78, 12, 'review')]:
        _row(q, f'bridge-{issue}', 'implement', 10, FAILED_AT, issue=issue)
        name = f'denied-{pr}'
        _row(q, name, kind, pr, FAILED_AT, issue=issue)
        _deny(q, name)
    gh.prs = {n: _node(n) for n in (10, 11, 12)}
    assert q.enqueue(_root(fix_round_grant=2)) == NEW
    _complete(q, NEW, pr_number=30)
    q.enqueue(_athena_task('review', 'review', issue=ISSUE, pr_number=30,
                           prev_task_id=NEW, reviewed_sha=SHA, fix_round_grant=2))
    _complete(q, 'review', pr_number=30, verdict='request_changes')
    gh.calls.clear()
    with q._connect() as conn:
        return conn.execute('SELECT created_at FROM tasks WHERE task_id=?', (NEW,)).fetchone()[0]


def _fix(parent='review', pr=30, **context):
    return _root('fix', prev_task_id=parent, pr_number=pr, fix_round=1,
                 fix_round_grant=2, **context)


@pytest.mark.parametrize('automatic', [False, True])
def test_followup_01_first_fix_admitted_as_round_one(q, gh, reviewed, automatic):
    if automatic:
        name = auto_enqueue_fix(q, 'review', repo=REPO, pr_state_fn=lambda _: 'open',
                                head_sha_fn=lambda _: SHA, suppress_side_effects=True,
                                coordinator_notify_fn=lambda _: True)
        assert name
    else:
        name = q.enqueue(_fix())
    ctx = q.get_task(name).context
    assert ctx['prev_task_id'] == 'review' and ctx['fix_round'] == 1
    assert len(gh.calls) == 1
    query, _ = gh.calls[0]
    assert 'p11:' in query and 'p12:' in query and 'p10:' not in query


def test_followup_02_denial_after_admission_holds(q, reviewed):
    with q._connect() as conn:
        _append_receipt_state(conn, 'denied-11', issued_at=_iso(reviewed + 1))
    denied(q, _fix(), RECEIPT)


def test_followup_03_named_decision_holds(q, reviewed):
    with q._connect() as conn:
        _append_receipt_state(conn, 'denied-12', authority_source='{"decision_ids":["D-7"]}')
    denied(q, _fix(), RECEIPT)


@pytest.mark.parametrize('offset', [0, 1])
def test_followup_04_merge_not_before_admission_holds(q, gh, reviewed, offset):
    with q._connect() as conn:
        conn.execute('UPDATE tasks SET created_at=? WHERE task_id=?', (MERGED_AT + 5, NEW))
    gh.prs[12] = _node(12, at=MERGED_AT + 5 + offset)
    denied(q, _fix(), RECEIPT)


def test_followup_05_own_limit_still_refuses(q, reviewed):
    _refuse(q, 'review', reviewed + 1)
    denied(q, _fix(), 'fix_budget_exhausted')


def test_followup_06_other_lineage_on_existing_pr_holds(q, reviewed):
    # All merges predate this second root, but its PR was already recorded.
    _row(q, 'prior', 'implement', 40, FAILED_AT, issue=ISSUE)
    _row(q, 'other', 'implement', 40, reviewed + 2, issue=ISSUE)
    _row(q, 'other-review', 'review', 40, reviewed + 3, issue=ISSUE,
         prev_task_id='other', verdict='request_changes')
    denied(q, _fix('other-review', 40), RECEIPT)


@pytest.mark.parametrize('missing', [False, True])
def test_followup_07_unreadable_or_incomplete_merge_facts_hold(q, gh, reviewed, missing):
    if missing:
        del gh.prs[12]
    else:
        gh.reply = lambda args: subprocess.CompletedProcess(args, 1, '', 'HTTP 502')
    denied(q, _fix(), RECEIPT)
    assert len(gh.calls) == 1


def test_followup_08_second_fix_review_and_test_admitted(q, reviewed, monkeypatch):
    monkeypatch.setenv('AGENT_CREW_REVIEW_FIX_MAX_ROUNDS', '2')
    assert q.enqueue(_fix()) == 'fix'
    _complete(q, 'fix', pr_number=30)
    assert q.enqueue(_athena_task('review2', 'review', issue=ISSUE, pr_number=30,
                                 prev_task_id='fix', fix_round_grant=2, reviewed_sha='b' * 40)) == 'review2'
    _complete(q, 'review2', pr_number=30, verdict='request_changes')
    assert q.enqueue(_root('fix2', prev_task_id='review2', lineage_root_task_id=NEW,
                           pr_number=30, fix_round_grant=2, fix_round=2)) == 'fix2'
    _complete(q, 'fix2', pr_number=30)
    assert q.enqueue(_athena_task('test', 'test', issue=ISSUE, pr_number=30,
                                 prev_task_id='fix2', reviewed_sha='c' * 40)) == 'test'


@pytest.mark.parametrize('hold', ['HOLD', 'STOP', 'PARK', 'PENDING', 'unreadable', 'canary'])
def test_followup_09_other_hold_still_blocks_fix(q, reviewed, hold):
    reason = RECEIPT
    if hold == 'canary':
        with q._connect() as conn:
            canary(conn, 'bridge-77')
        reason = 'owner_gate:canary_HELD'
    elif hold == 'unreadable':
        _deny(q, 'bridge-77', human_gate_state='not json')
        reason = 'owner_gate:receipt_corrupt'
    elif hold == 'PENDING':
        _deny(q, 'bridge-77', human_gate_state='"PENDING"')
    else:
        _deny(q, 'bridge-77', runtime_state=hold, human_gate_state='"APPROVED"')
    denied(q, _fix(), reason)


def test_followup_10_parents_with_different_roots_hold(q, reviewed):
    _row(q, 'other', 'implement', 40, reviewed + 2, issue=ISSUE)
    denied(q, _fix(parent_task_id='other'), RECEIPT)


def test_followup_switch_off_keeps_denials(q, gh, reviewed, monkeypatch):
    monkeypatch.setenv('AGENT_CREW_MERGED_CHAIN_ENDS', '0')
    denied(q, _fix(), RECEIPT)
    assert gh.calls == []


@pytest.mark.parametrize('change', [
    {'technical_extra_round': {'grant_kind': 'technical_extra_round'}},
    {'repo': 'someone/else'},
    {'parent_task_id': 'missing'},
    {'prev_task_id': 'review'},
])
def test_followup_invalid_root_or_ancestry_holds(q, reviewed, change):
    with q._connect() as conn:
        conn.execute('UPDATE tasks SET context=json_patch(context, ?) WHERE task_id=?',
                     (json.dumps(change), NEW))
    denied(q, _fix())


def test_followup_rechecks_root_time_without_second_lookup(q, gh, reviewed, monkeypatch):
    real = github.merged_pr_times

    def read_then_change(*args, **kwargs):
        found = real(*args, **kwargs)
        with q._connect() as conn:
            conn.execute('UPDATE tasks SET created_at=0 WHERE task_id=?', (NEW,))
        return found

    monkeypatch.setattr(github, 'merged_pr_times', read_then_change)
    denied(q, _fix(), RECEIPT)
    assert len(gh.calls) == 1
