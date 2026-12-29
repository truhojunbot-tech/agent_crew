"""#1092: a refused review counts only against its own build, not a sibling's.

The stored shape is athena#1465 (c8179991256): one approved design review with
two builds. The §6A build's review was refused; the ranking build has no PR yet.
"""
import json
from dataclasses import replace

import pytest

from agent_crew.protocol import TaskRequest
from tests.unit.test_issue_1081cr_lineage_admission import (
    REPO, denied, extra, q, task,  # noqa: F401 (q is a fixture)
)

ISSUE = 1465
DESIGN, BUILD, SIBLING = 1735, 1743, 1744
BRANCHES = {DESIGN: 'docs/1465c', BUILD: 'agent/6a', SIBLING: 'agent/ranking'}
APPROVED_DESIGN = 'review-design-r1'
REFUSED = 'review-6a-r1'
APPROVAL = 'review-6a-x1'
BUDGET = 'fix_budget_exhausted'


def store(q, name, kind, parent, pr, verdict=None, *, column=True, **context):
    """One finished row, in creation order, as the pipeline leaves it."""
    q.enqueue(task(name, 'review', pr_number=pr, issue=ISSUE))
    ctx = {'repo': REPO, 'issue': ISSUE, 'pr_number': pr, 'risk_tier': 1, 'fix_round_grant': 0,
           **({'prev_task_id': parent} if parent else {}),
           **({'reviewed_sha': f'{pr:040x}'} if kind == 'review' else {}), **context}
    with q._connect() as conn:
        at = 1_797_000_000 + conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] * 10
        conn.execute(
            "UPDATE tasks SET task_type=?, status='completed', verdict=?, pr_number=?, branch=?, "
            "context=?, created_at=?, result_posted_at=?, status_changed_at=? WHERE task_id=?",
            (kind, verdict, pr if column else None, BRANCHES[pr], json.dumps(ctx),
             at, at + 5, at + 5, name))


def refuse(q, name):
    q.record_successor_refusal(name, 'fix_rounds_exhausted')
    assert q.get_task(name).context['lineage_terminal_reason'] == (
        'successor_refused: fix_rounds_exhausted')


@pytest.fixture
def athena(q):
    store(q, 'review-design', 'review', None, DESIGN, 'request_changes')
    store(q, 'fix-design', 'implement', 'review-design', DESIGN)
    store(q, APPROVED_DESIGN, 'review', 'fix-design', DESIGN, 'approve',
          lineage_root_task_id='review-design')
    store(q, 'impl-6a', 'implement', APPROVED_DESIGN, BUILD)
    store(q, 'review-6a', 'review', 'impl-6a', BUILD, 'request_changes')
    store(q, 'fix-6a', 'implement', 'review-6a', BUILD, lineage_root_task_id='impl-6a')
    # Live: the refused review never got its tasks.pr_number column.
    store(q, REFUSED, 'review', 'fix-6a', BUILD, 'request_changes', column=False,
          lineage_root_task_id='impl-6a')
    refuse(q, REFUSED)
    return q


def approve_build(q):
    """The refused build's own extra round, admitted by the gate, then approved."""
    q.enqueue(grant('fix-6a-x1', REFUSED, BUILD))
    store_result(q, 'fix-6a-x1', BUILD)
    store(q, APPROVAL, 'review', 'fix-6a-x1', BUILD, 'approve', lineage_root_task_id='fix-6a-x1')


def store_result(q, name, pr):
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET status='completed', pr_number=?, branch=? WHERE task_id=?",
                     (pr, BRANCHES[pr], name))


def grant(name, parent, pr, finding='c7207904048'):
    request = extra(name, parent, finding, pr_number=pr, issue=ISSUE)
    record = request.context['technical_extra_round']
    record['issue'] = f'{REPO}#{ISSUE}'
    record['failure_rca']['evidence_ref'] = parent
    return replace(request, branch=BRANCHES[pr])


def row(parent, *, pr=None, branch='agent/new', **context):
    return TaskRequest(
        task_id='new-row', task_type='implement', description='bounded build', branch=branch,
        project='agent_crew',
        context={'repo': REPO, 'issue': ISSUE, 'risk_tier': 1, 'prev_task_id': parent,
                 **({'pr_number': pr} if pr else {}), **context})


# (case, request, expected before approval, expected after); None = admitted.
CASES = [
    ('ancestor: new round on the refused build',
     lambda: row(REFUSED, pr=BUILD, branch=BRANCHES[BUILD]), BUDGET, BUDGET),
    ('ancestor: same, hiding its PR and branch',
     lambda: row(REFUSED), BUDGET, BUDGET),
    ('ancestor: same, declaring another PR',
     lambda: row(REFUSED, pr=1799), BUDGET, BUDGET),
    ('ancestor: continues the build from its first row',
     lambda: row('impl-6a'), BUDGET, BUDGET),
    ('ancestor: sibling parent, but the refused root as its own',
     lambda: row(APPROVED_DESIGN, lineage_root_task_id='impl-6a'), BUDGET, BUDGET),
    ('sibling build, other branch, no PR',
     lambda: row(APPROVED_DESIGN), None, None),
    ('sibling build on a different PR',
     lambda: row(APPROVED_DESIGN, pr=SIBLING, branch=BRANCHES[SIBLING]), None, None),
    ('child of the refused review: its extra round',
     lambda: grant('fix-6a-x1b', REFUSED, BUILD, 'c222'), None, 'review_already_used'),
    ('row naming the refused PR',
     lambda: row(APPROVED_DESIGN, pr=BUILD), BUDGET, BUDGET),
    ('row naming the refused PR, parent is the later approval',
     lambda: row(APPROVAL, pr=BUILD), 'n/a', None),
    ('row on the refused branch',
     lambda: row(APPROVED_DESIGN, branch=BRANCHES[BUILD]), BUDGET, BUDGET),
    ('row on the refused branch, parent is the later approval',
     lambda: row(APPROVAL, branch=BRANCHES[BUILD]), 'n/a', None),
    ('join row whose parent is the later approval',
     lambda: row(APPROVAL), 'n/a', None),
]


@pytest.mark.parametrize('approved', [False, True], ids=['before', 'after'])
@pytest.mark.parametrize('case, request_row, before, after', CASES, ids=[c[0] for c in CASES])
def test_refused_review_scope(athena, case, request_row, before, after, approved):
    expected = after if approved else before
    if expected == 'n/a':
        pytest.skip('there is no approval to name yet')
    if approved:
        approve_build(athena)
    request = request_row()
    if expected is None:
        assert athena.enqueue(request) == request.task_id
    else:
        denied(athena, request, expected)


def test_refusal_after_the_approval_counts_again(athena):
    approve_build(athena)
    store(athena, 'review-6a-late', 'review', APPROVAL, BUILD, 'request_changes')
    refuse(athena, 'review-6a-late')
    assert denied(athena, row(APPROVAL), BUDGET).blocking_task_id == 'review-6a-late'
    assert athena.enqueue(row(APPROVED_DESIGN)) == 'new-row'


@pytest.mark.parametrize('parent', [APPROVED_DESIGN, APPROVAL], ids=['sibling', 'join'])
def test_a_separate_build_spends_its_own_rounds(athena, parent):
    """Both builds share the design root the ledger is keyed on; the refused
    build's spent round is neither this build's round nor its predecessor."""
    approve_build(athena)
    store(athena, 'impl-new', 'implement', parent, SIBLING)
    store(athena, 'review-new', 'review', 'impl-new', SIBLING, 'request_changes')
    refuse(athena, 'review-new')
    denied(athena, row('review-new', pr=SIBLING, branch=BRANCHES[SIBLING]), BUDGET)
    assert athena.enqueue(grant('new-x1', 'review-new', SIBLING, 'c222')) == 'new-x1'


@pytest.mark.parametrize('parent', [APPROVED_DESIGN, APPROVAL], ids=['sibling', 'join'])
def test_a_separate_build_gets_its_ordinary_fix_rounds(athena, parent):
    approve_build(athena)
    store(athena, 'impl-new', 'implement', parent, SIBLING)
    store(athena, 'review-new', 'review', 'impl-new', SIBLING, 'request_changes')
    assert athena.enqueue(row('review-new', pr=SIBLING, branch=BRANCHES[SIBLING])) == 'new-row'


def refused_sibling(q):
    """The refused build spent its round; the sibling now has its own refusal."""
    approve_build(q)
    store(q, 'impl-new', 'implement', APPROVED_DESIGN, SIBLING)
    store(q, 'review-new', 'review', 'impl-new', SIBLING, 'request_changes')
    refuse(q, 'review-new')


def test_uniqueness_still_spans_sibling_builds(athena):
    """Only the spent-round tally is per build; one finding, one review and one
    replacement target are still single-use across the whole chain."""
    refused_sibling(athena)
    denied(athena, grant('new-x1', 'review-new', SIBLING), 'extra_round_finding_reused')
    stolen = grant('new-x1', 'review-new', SIBLING, 'c222')
    stolen.context['replaces_task_id'] = 'fix-6a-x1'
    denied(athena, stolen, 'invalid_replaces_task_id')
    assert athena.enqueue(grant('new-x1', 'review-new', SIBLING, 'c222')) == 'new-x1'
    denied(athena, grant('new-x2', 'review-new', SIBLING, 'c333'), 'review_already_used')


def test_a_terminal_round_closes_only_its_own_build(athena):
    refused_sibling(athena)
    with athena._connect() as conn:
        conn.execute("UPDATE task_exec_events SET fields=json_set(fields, '$.grant_kind', "
                     "'terminal_cause_round') WHERE event='lineage_extra_round_admitted'")
    denied(athena, grant('fix-6a-x2', REFUSED, BUILD, 'c222'), 'terminal_rounds_exhausted')
    # The finding stays used even though the sibling does not owe that round.
    denied(athena, grant('new-x1', 'review-new', SIBLING), 'extra_round_finding_reused')
    assert athena.enqueue(grant('new-x1', 'review-new', SIBLING, 'c222')) == 'new-x1'


def patch_row(q, name, columns=None, context=None):
    with q._connect() as conn:
        for key, value in (columns or {}).items():
            conn.execute(f'UPDATE tasks SET {key}=? WHERE task_id=?', (value, name))
        for key, value in (context or {}).items():
            conn.execute("UPDATE tasks SET context=json_set(context, '$.' || ?, ?) WHERE task_id=?",
                         (key, value, name))


def refused_at(q):
    with q._connect() as conn:
        return conn.execute('SELECT result_posted_at FROM tasks WHERE task_id=?',
                            (REFUSED,)).fetchone()[0]


@pytest.mark.parametrize('columns, context', [
    ({'result_posted_at': None}, {}),
    ({'result_posted_at': 'later'}, {}),
    ({'result_posted_at': 0}, {}),
    ({'result_posted_at': -1}, {}),
    ({}, {'reviewed_sha': None}),
    ({}, {'reviewed_sha': 'abc'}),
    ({}, {'head_sha': 'f' * 40}),
    ({}, {'repo': None}),
    ({}, {'pr_number': SIBLING}),
    ({'status': 'failed'}, {}),
    ({'verdict': 'request_changes'}, {}),
], ids=['no result time', 'malformed result time', 'tied', 'earlier', 'no sha', 'malformed sha',
        'conflicting sha', 'no repo', 'conflicting PR', 'failed', 'not an approval'])
def test_unproven_approval_keeps_the_refusal(athena, columns, context):
    approve_build(athena)
    at = columns.get('result_posted_at')
    if type(at) is int:  # offset from the refused review's own result
        columns = {'result_posted_at': refused_at(athena) + at}
    patch_row(athena, APPROVAL, columns, context)
    denied(athena, row(APPROVAL), BUDGET)
    denied(athena, row(APPROVAL, pr=BUILD), BUDGET)


def test_unknown_refusal_time_keeps_the_refusal(athena):
    approve_build(athena)
    patch_row(athena, REFUSED, {'result_posted_at': None, 'status_changed_at': None})
    denied(athena, row(APPROVAL), BUDGET)


def test_an_approval_of_another_pr_clears_nothing(athena):
    store(athena, 'impl-new', 'implement', APPROVED_DESIGN, SIBLING)
    store(athena, 'approve-new', 'review', 'impl-new', SIBLING, 'approve')
    denied(athena, row('approve-new', pr=BUILD), BUDGET)
    denied(athena, row('approve-new', branch=BRANCHES[BUILD]), BUDGET)


@pytest.mark.parametrize('created, allowed', [(-1, False), (0, False), (1, True)])
def test_a_parallel_approval_must_start_after_the_refusal(athena, created, allowed):
    """An approval that does not descend from the refused review may be of an older head."""
    store(athena, 'approve-6a-parallel', 'review', 'impl-6a', BUILD, 'approve')
    at = refused_at(athena)
    patch_row(athena, 'approve-6a-parallel',
              {'created_at': at + created, 'result_posted_at': at + 50})
    if allowed:
        assert athena.enqueue(row('approve-6a-parallel')) == 'new-row'
    else:
        denied(athena, row('approve-6a-parallel'), BUDGET)
