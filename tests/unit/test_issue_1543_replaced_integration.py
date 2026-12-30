"""#1543 — a replaced integration stops blocking once its approved work lands.

One test per failure case of design v1, numbered as in the design. The PR
numbers are the live shape: #1768 integrated #1767, #1635 and #1771, was
approved and closed; #1777 landed #1767 and #1771 later; #1635 is still open.
"""
# ruff: noqa: F811  # Imported pytest fixtures
import json
import subprocess
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from agent_crew import github
from agent_crew import lineage_human_gate as gate
from tests.unit.test_issue_1081cr_lineage_admission import denied, q  # noqa: F401
from tests.unit.test_issue_1092_landed_lineage import ATHENA_REPO as REPO
from tests.unit.test_issue_1092_landed_lineage import _athena_task
from tests.unit.test_issue_1194_lock_hold_r2 import trace  # noqa: F401
from tests.unit.test_issue_1216_supersede_rca_gate import ROOT_RCA
from tests.unit.test_issue_1420_root_fresh_cap import EXHAUSTED
from tests.unit.test_issue_1484_landed_lineage import _row

ISSUE = 1765
NEW = 'impl-new-root'
UNRESOLVED = 'UNKNOWN_LINEAGE:work_intent_unresolved'
REFUSED_AT = 1_790_000_000
APPROVED_AT = REFUSED_AT + 100
LANDED_AT = REFUSED_AT + 200
INTEGRATION, BATCH, DROPPED = 1768, 1777, 1635
HEAD, BATCH_HEAD, BATCH_MERGE, TIP = ('1' * 40, '2' * 40, '3' * 40, '4' * 40)
SHAS = {1767: 'a' * 40, 1771: 'b' * 40, DROPPED: 'c' * 40}
OTHER = 'd' * 40


def _iso(at):
    return datetime.fromtimestamp(at, timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _line(*numbers):
    return 'Integration-of: ' + ' '.join(f'#{n}@{SHAS[n]}' for n in numbers)


def _pull(number, head, *, state='closed', merged_at=None, merge_commit=None, body='', ref='main'):
    return {'number': number, 'state': state, 'merged': merged_at is not None,
            'merged_at': _iso(merged_at) if merged_at else None,
            'merge_commit_sha': merge_commit, 'body': body, 'head': {'sha': head},
            'base': {'ref': ref, 'repo': {'full_name': REPO}}}


@pytest.fixture
def gh(monkeypatch, trace):
    """GitHub REST for the live shape; a test changes ``pulls`` before it enqueues."""
    api = SimpleNamespace(calls=[], fail=set(), ancestors=set(), carried=set(SHAS.values()), pulls={
        INTEGRATION: _pull(INTEGRATION, HEAD, body='Batch\n\n' + _line(1767, DROPPED, 1771)),
        BATCH: _pull(BATCH, BATCH_HEAD, merged_at=LANDED_AT, merge_commit=BATCH_MERGE,
                     body=_line(1767, 1771)),
        1767: _pull(1767, SHAS[1767]),
        1771: _pull(1771, SHAS[1771]),
        DROPPED: _pull(DROPPED, SHAS[DROPPED], state='open'),
    })
    real = subprocess.run

    def reply(path):
        kind, _, rest = path.partition('/')
        if kind == 'pulls':
            return api.pulls.get(int(rest))
        if kind == 'branches':
            return {'name': rest, 'commit': {'sha': TIP}}
        if kind == 'compare':
            base, head = rest.split('...')
            carried = (head == BATCH_HEAD and base in api.pulls[BATCH]['body']
                       or head == api.pulls[INTEGRATION]['head']['sha'] and base in api.carried)
            ahead = carried or (base, head) in api.ancestors | {(BATCH_MERGE, TIP)}
            return {'status': 'ahead' if ahead else 'diverged', 'base_commit': {'sha': base},
                    'merge_base_commit': {'sha': base if ahead else 'f' * 40}}
        sha = rest.removesuffix('/pulls')  # the PRs whose history holds this commit
        return [p for p in api.pulls.values() if p['number'] != INTEGRATION and (
            p['merge_commit_sha'] == sha or p['head']['sha'] == sha or sha in p['body'])]

    def run(args, *a, **kw):
        if args[:2] != ['gh', 'api']:
            return real(args, *a, **kw)
        assert not trace.write_open(), 'network call inside the write lock'
        assert kw['timeout'], 'unbounded read'
        path = args[2].split('?')[0].removeprefix(f'repos/{REPO}/')
        api.calls.append(path)
        data = None if path in api.fail else reply(path)
        return subprocess.CompletedProcess(args, int(data is None), json.dumps(data), '')

    monkeypatch.setattr(github, 'check_gh_installed', lambda: True)
    monkeypatch.setattr(subprocess, 'run', run)
    return api


def _review(q, name, at, verdict, sha=HEAD, pr=INTEGRATION, **context):
    _row(q, name, 'review', pr, at, issue=ISSUE, verdict=verdict, reviewed_sha=sha, **context)


def _integration(q):
    """The recorded reviews of #1768: each one is its own root, as in production."""
    _review(q, 'int-refused', REFUSED_AT, 'request_changes', sha=OTHER)
    _review(q, 'int-approved', APPROVED_AT, 'approve')


def _slots(q, *named):
    """Replacement roots that were admitted to replace the PRs in ``named``."""
    for number, prs in enumerate(named, 1781):
        _row(q, f'slot-{number}', 'implement', number, APPROVED_AT + 10, issue=ISSUE,
             cap_inherited_from={'root_task_ids': ['int-refused'], 'pr_numbers': prs,
                                 'fix_rounds': 0, 'extra_rounds': 0, 'corrective_rounds': 0})


def _root(name=NEW, **context):
    return _athena_task(name, issue=ISSUE, pr_number=None, **context)


def _replacement(name='impl-replacement'):
    return _root(name, supersedes=INTEGRATION, failure_rca={
        **ROOT_RCA, 'superseded_pr': INTEGRATION, 'evidence_ref': 'int-refused'})


def test_case_01_live_shape_stops_blocking_and_returns_both_slots(q, gh):
    _integration(q)
    _slots(q, [INTEGRATION], [INTEGRATION])
    assert q.enqueue(_replacement()) == 'impl-replacement'
    q.cancel('impl-replacement')
    assert q.enqueue(_root()) == NEW
    assert 'cap_inherited_from' not in q.get_task(NEW).context


def test_case_01_open_constituent_may_have_moved_on(q, gh):
    _integration(q)
    gh.pulls[DROPPED]['head']['sha'] = OTHER
    denied(q, _root(), UNRESOLVED)
    gh.ancestors = {(SHAS[DROPPED], OTHER)}
    assert q.enqueue(_root()) == NEW


def _blocks(q):
    """Both parts refuse: the plain root, and a third replacement root."""
    _slots(q, [INTEGRATION], [INTEGRATION])
    denied(q, _root(), UNRESOLVED)
    denied(q, _replacement(), EXHAUSTED)


def test_case_02_no_constituent_landed_blocks(q, gh):
    _integration(q)
    del gh.pulls[BATCH]
    for number in (1767, 1771):
        gh.pulls[number]['state'] = 'open'
    _blocks(q)


def test_case_03_constituent_landed_at_another_sha_blocks(q, gh):
    _integration(q)
    gh.pulls[1767]['head']['sha'] = OTHER
    gh.pulls[BATCH]['body'] = gh.pulls[BATCH]['body'].replace(SHAS[1767], OTHER)
    _blocks(q)


@pytest.mark.parametrize('how', ['review', 'test', 'cap'])
def test_case_04_refusal_after_the_approval_blocks(q, gh, how):
    _integration(q)
    if how == 'review':
        _review(q, 'int-refused-again', APPROVED_AT + 5, 'request_changes')
    elif how == 'test':
        _row(q, 'int-test', 'test', INTEGRATION, APPROVED_AT + 5, issue=ISSUE, status='failed')
        with q._connect() as conn:
            conn.execute("UPDATE tasks SET error_info=? WHERE task_id='int-test'",
                         (json.dumps({'kind': 'test_failure'}),))
    else:
        with q._connect() as conn:
            conn.execute(
                "INSERT INTO task_exec_events (task_id, event, at, fields) VALUES (?, ?, ?, ?)",
                ('int-refused', 'successor_refused', APPROVED_AT + 5,
                 json.dumps({'terminal_reason': 'successor_refused: fix_grant_exhausted'})))
    _blocks(q)


def test_case_05_approval_not_at_final_head_blocks(q, gh):
    _integration(q)
    gh.pulls[INTEGRATION]['head']['sha'] = OTHER
    _blocks(q)


def test_case_06_dropped_constituent_closed_without_landing_blocks(q, gh):
    _integration(q)
    gh.pulls[DROPPED]['state'] = 'closed'
    _blocks(q)


def test_case_07_refused_constituent_blocks_only_by_its_own_chain(q, gh):
    _integration(q)
    _row(q, 'dropped-root', 'implement', DROPPED, REFUSED_AT - 20, issue=1597)
    _row(q, 'dropped-refused', 'review', DROPPED, APPROVED_AT + 5, issue=1597,
         verdict='request_changes', reviewed_sha=SHAS[DROPPED], prev_task_id='dropped-root')
    assert q.enqueue(_root()) == NEW
    denied(q, _athena_task('impl-1597', issue=1597, pr_number=None), UNRESOLVED)


@pytest.mark.parametrize('state', ['open', 'closed'])
def test_case_08_later_integration_not_merged_blocks(q, gh, state):
    _integration(q)
    gh.pulls[BATCH].update(state=state, merged=False, merged_at=None, merge_commit_sha=None)
    _blocks(q)


def test_case_09_later_integration_merged_into_another_branch_blocks(q, gh):
    _integration(q)
    gh.pulls[BATCH]['base']['ref'] = 'release'
    _blocks(q)


def test_case_10_landing_older_than_the_approval_blocks(q, gh):
    _integration(q)
    gh.pulls[BATCH]['merged_at'] = _iso(APPROVED_AT - 5)
    _blocks(q)


@pytest.mark.parametrize('body', [
    '', _line(1767, 1771) + '\n' + _line(DROPPED), _line(1767) + ' #1771@' + 'b' * 39,
    _line(1767, 1767), 'Integration-of:',
], ids=['missing', 'two-lines', 'malformed', 'doubled-pr', 'empty'])
def test_case_11_unusable_integration_line_blocks(q, gh, body):
    _integration(q)
    gh.pulls[INTEGRATION]['body'] = body
    _blocks(q)


@pytest.mark.parametrize('path', [
    f'pulls/{INTEGRATION}', 'branches/main', 'pulls/1767', 'pulls/1771', f'pulls/{DROPPED}',
    f'compare/{SHAS[1767]}...{HEAD}', f'compare/{SHAS[DROPPED]}...{HEAD}',
    f'commits/{SHAS[1771]}/pulls', f'commits/{BATCH_MERGE}/pulls', f'compare/{BATCH_MERGE}...{TIP}',
])
def test_case_12_failed_read_blocks_and_keeps_slots(q, gh, path):
    _integration(q)
    gh.fail = {path}
    _blocks(q)
    assert path in gh.calls


def test_case_12_no_read_starts_after_the_time_limit(q, gh, monkeypatch):
    _integration(q)
    monkeypatch.setattr(gate, '_REPLACED_INTEGRATION_READ_S', 0.0)
    _blocks(q)
    assert 'pulls/1767' not in gh.calls


def test_case_13_root_naming_two_prs_needs_both_landed(q, gh):
    _integration(q)
    _slots(q, [INTEGRATION, DROPPED], [INTEGRATION, DROPPED])
    denied(q, _replacement(), EXHAUSTED)
    gh.pulls[DROPPED] = _pull(DROPPED, SHAS[DROPPED], merged_at=LANDED_AT, merge_commit=OTHER)
    gh.ancestors = {(OTHER, TIP)}
    assert q.enqueue(_replacement()) == 'impl-replacement'


def test_case_14_other_refused_pr_on_the_issue_still_blocks(q, gh):
    _integration(q)
    gh.pulls[1800] = _pull(1800, OTHER, state='open')
    _review(q, 'other-refused', REFUSED_AT, 'request_changes', sha=OTHER, pr=1800)
    denied(q, _root(), UNRESOLVED)


@pytest.mark.parametrize('switch', ['1', '0'])
@pytest.mark.parametrize('pr', [BATCH, 1767], ids=['direct', 'batch'])
def test_case_15_direct_merge_and_single_batch_unchanged(q, gh, monkeypatch, pr, switch):
    monkeypatch.setenv('AGENT_CREW_REPLACED_INTEGRATION_LANDS', switch)
    sha = gh.pulls[pr]['head']['sha']
    _row(q, 'leaf-root', 'implement', pr, REFUSED_AT - 20, issue=ISSUE)
    _review(q, 'leaf-refused', REFUSED_AT, 'request_changes', sha=sha, pr=pr,
            prev_task_id='leaf-root')
    _row(q, 'leaf-fix', 'implement', pr, REFUSED_AT + 10, issue=ISSUE,
         prev_task_id='leaf-refused', fix_round=1)
    _review(q, 'leaf-approved', APPROVED_AT, 'approve', sha=sha, pr=pr, prev_task_id='leaf-fix')
    assert q.enqueue(_root()) == NEW
    assert 'pulls/1771' not in gh.calls


def test_case_16_switch_off_keeps_todays_results(q, gh, monkeypatch):
    _integration(q)
    monkeypatch.setenv('AGENT_CREW_REPLACED_INTEGRATION_LANDS', '0')
    _blocks(q)
    assert not {'pulls/1767', 'pulls/1771', f'pulls/{DROPPED}'} & set(gh.calls)
    monkeypatch.setenv('AGENT_CREW_REPLACED_INTEGRATION_LANDS', '1')  # read at each enqueue
    assert q.enqueue(_root()) == NEW


def _claim_integration_head(q, gh, monkeypatch, _):
    """The snapshot's head is not the head of the pull whose line is read."""
    meta = {'state': 'closed', 'head_sha': OTHER, 'pull': gh.pulls[INTEGRATION]}
    read = {'deadline': float('inf')}
    assert github.replaced_integration_at(REPO, INTEGRATION, meta, 'main', TIP, **read) is None
    meta['head_sha'] = HEAD
    assert github.replaced_integration_at(REPO, INTEGRATION, meta, 'main', TIP, **read) == LANDED_AT


def _claim_listed_sha(q, gh, monkeypatch, number):
    """The line names a commit that the integration never held."""
    _integration(q)
    gh.carried.discard(SHAS[number])
    _blocks(q)


def _claim_open_constituent(q, gh, monkeypatch, _):
    _integration(q)
    gh.pulls[DROPPED]['head']['sha'] = OTHER
    _blocks(q)


def _claim_carrier(q, gh, monkeypatch, _):
    """The later integration names #1767 but does not hold its commit."""
    _integration(q)
    monkeypatch.setattr(github, 'commit_contains', lambda repo, head, sha, real=github.commit_contains, **kw: (
        (head, sha) != (BATCH_HEAD, SHAS[1767]) and real(repo, head, sha, **kw)))
    _blocks(q)


def _claim_approval_repo(q, gh, monkeypatch, repo):
    """An approval that states no repository is not one of this PR's."""
    _review(q, 'int-refused', REFUSED_AT, 'request_changes', sha=OTHER)
    _review(q, 'int-approved', APPROVED_AT, 'approve', repo=repo)
    _blocks(q)


def _claim_slot_repo(q, gh, monkeypatch, repo):
    """Request and slots agree on having no repository: nothing is looked up."""
    guessed = []
    monkeypatch.setattr(github, 'get_repo', lambda cwd=None: guessed.append(cwd) or REPO)
    _integration(q)
    for number in (1781, 1782):
        _row(q, f'slot-{number}', 'implement', number, APPROVED_AT + 10, issue=ISSUE, repo=repo,
             cap_inherited_from={'root_task_ids': ['int-refused'], 'pr_numbers': [INTEGRATION]})
    with q._connect() as conn:
        parsed = gate._project_rows(conn, 'agent_crew')
        context, states = {'repo': repo, 'issue': ISSUE}, {}
        gate._read_replacement_slots(conn, parsed, context, {'int-refused'}, states,
                                     tips={}, deadline=float('inf'))
        by_id = {row['task_id']: (row, ctx) for row, ctx, *_ in parsed}
        counted = gate._replacement_root_count(
            conn, parsed, by_id, {'int-refused'}, context, pr_states=states)
    assert (guessed, gh.calls, states, counted) == ([], [], {}, 2)


@pytest.mark.parametrize('claim, value', [
    pytest.param(_claim_integration_head, None, id='integration-head'),
    pytest.param(_claim_listed_sha, 1767, id='listed-sha-landed'),
    pytest.param(_claim_listed_sha, DROPPED, id='listed-sha-open'),
    pytest.param(_claim_open_constituent, None, id='open-constituent-head'),
    pytest.param(_claim_carrier, None, id='later-integration-line'),
    pytest.param(_claim_approval_repo, None, id='approval-repo-none'),
    pytest.param(_claim_approval_repo, '', id='approval-repo-empty'),
    pytest.param(_claim_slot_repo, None, id='slot-repo-none'),
    pytest.param(_claim_slot_repo, '', id='slot-repo-empty'),
])
def test_unproven_claim_never_counts_as_landed(q, gh, monkeypatch, claim, value):
    """A PR body line or a stored row is a claim; each place proves it or keeps blocking."""
    claim(q, gh, monkeypatch, value)
