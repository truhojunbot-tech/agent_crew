"""#1414 — a task chain that ended in merged PRs does not block a new root.

One test per failure case of design v2, numbered as in the design.
"""
# ruff: noqa: F811  # Imported pytest fixtures
import json
import subprocess
from datetime import datetime, timezone

import pytest

from agent_crew import github
from agent_crew import lineage_human_gate as gate
from tests.unit.test_issue_1081cr_lineage_admission import RCA, denied, q  # noqa: F401
from tests.unit.test_issue_1092_landed_lineage import ATHENA_REPO as REPO
from tests.unit.test_issue_1092_landed_lineage import _athena_task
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
