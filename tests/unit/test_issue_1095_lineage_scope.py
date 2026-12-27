"""PR 810 / issue 705: shared issue history is not refusal ancestry."""
import json

import pytest

from tests.unit.test_issue_1081cr_lineage_admission import (
    q, task, extra, exhausted, independent, review, refuse, denied, REPO,
)


def move(q, name, pr, issue, **context):
    with q._connect() as conn:
        row = conn.execute("SELECT context FROM tasks WHERE task_id=?", (name,)).fetchone()
        ctx = {**json.loads(row['context']), 'pr_number': pr,
               'issue': issue, 'issue_number': issue, **context}
        conn.execute("UPDATE tasks SET pr_number=?, context=? WHERE task_id=?",
                     (pr, json.dumps(ctx), name))


def request(name='extra1', parent='review', finding='c7207904048', issue=705):
    result = extra(name, parent, finding, pr_number=810, issue=issue)
    result.context['technical_extra_round']['issue'] = f'{REPO}#{issue}'
    return result


def current(q):
    exhausted(q)
    for name in ('root', 'review'):
        move(q, name, 810, 705)


def history(q, pr, issue, state, prefix):
    # Persist three rows as in the old implement/review/test lineages.
    for index, kind in enumerate(('implement', 'review', 'test')):
        name = f'{prefix}-{index}'
        q.enqueue(task(name, kind, pr_number=None, issue=issue))
        context = {'prev_task_id': f'{prefix}-{index - 1}'} if index else {}
        move(q, name, pr, issue, pr_state=state, **context)
        with q._connect() as conn:
            conn.execute("UPDATE tasks SET status='completed' WHERE task_id=?", (name,))


@pytest.mark.parametrize('state', ['merged', 'closed'])
def test_pr810_refusal_ignores_terminal_issue705_history(q, state):
    for pr in (710, 722, 784):
        history(q, pr, 705, state, f'old-{pr}')
    history(q, 722, 722, state, 'other-issue-722')
    current(q)
    assert q.enqueue(request()) == 'extra1'


def test_open_other_pr_conflicting_alias_is_separate(q):
    history(q, 784, 705, 'open', 'other')
    current(q)
    q.merge_task_context('other-0', {'issue_number': 722})
    assert q.enqueue(request()) == 'extra1'


def test_open_other_pr_admissions_do_not_consume_rounds_or_findings(q):
    history(q, 784, 705, 'open', 'other')
    with q._connect() as conn:
        for finding in ('7207904048', '222'):
            conn.execute(
                "INSERT INTO task_exec_events (task_id,event,at,fields) VALUES (?,?,?,?)",
                ('other-0', 'lineage_extra_round_admitted', 1, json.dumps({
                    'finding': finding, 'review_task_id': 'other-1',
                    'admitted_task_id': 'other-2'})))
    current(q)
    assert q.enqueue(request()) == 'extra1'
    review(q, 'extra1', 'review2')
    move(q, 'extra1', 810, 705)
    move(q, 'review2', 810, 705)
    refuse(q, 'review2')
    assert q.enqueue(request('extra2', 'review2', 'c222')) == 'extra2'


@pytest.mark.parametrize('edge', ['prev_task_id', 'parent_task_id', 'lineage_root_task_id'])
def test_changed_issue_in_persisted_ancestry_cannot_escape(q, edge):
    history(q, 722, 722, 'merged', 'ancestor')
    current(q)
    q.merge_task_context('root', {edge: 'ancestor-0'})
    denied(q, request(), 'conflicting_lineage_issue')


def test_changed_issue_after_two_rounds_cannot_reset_count(q):
    current(q)
    q.enqueue(request())
    for parent, reviewer in [('extra1', 'review2'), ('extra2', 'review3')]:
        review(q, parent, reviewer)
        move(q, parent, 810, 705)
        move(q, reviewer, 810, 705)
        refuse(q, reviewer)
        if parent == 'extra1':
            q.enqueue(request('extra2', reviewer, 'c222'))
    denied(q, request('third', 'review3', 'c333', issue=722),
           'extra_rounds_exhausted|conflicting_lineage_issue')


def test_open_same_pr_lineage_still_conflicts(q):
    history(q, 810, 722, 'open', 'same-pr')
    current(q)
    denied(q, request(), 'conflicting_lineage_issue')


def test_terminal_same_pr_sibling_does_not_conflict(q):
    history(q, 810, 722, 'closed', 'same-pr')
    current(q)
    assert q.enqueue(request()) == 'extra1'


@pytest.mark.parametrize('control', ['other-pr', 'same-pr', 'unresolved', 'owner-hold', 'canary',
                                     'owner-hold-no-cap', 'canary-no-cap'])
def test_j808mm_fresh_existing_pr_against_exhausted_pr444(q, control):
    # c7242860769: issue 441 merge-main task targets PR 808, with no
    # prev_task_id and no technical_extra_round; old PR 444 is exhausted.
    capped = not control.endswith('-no-cap')
    if not capped:
        q.enqueue(task('root', pr_number=444, issue=441))
        control = control.removesuffix('-no-cap')
    else:
        exhausted(q)
        for name in ('root', 'review'):
            move(q, name, 808 if control == 'same-pr' else 444, 441)
    if control == 'owner-hold':
        with q._connect() as conn:
            columns = [row['name'] for row in conn.execute(
                'PRAGMA table_info(authorization_receipts)') if row['name'] != 'row_id']
            expressions = ['seq + 1' if col == 'seq' else
                           "'HOLD'" if col == 'runtime_state' else col for col in columns]
            conn.execute(
                f"INSERT INTO authorization_receipts ({', '.join(columns)}) "
                f"SELECT {', '.join(expressions)} FROM authorization_receipts "
                "WHERE receipt_id=(SELECT receipt_id FROM tasks WHERE task_id='root') "
                "ORDER BY seq DESC LIMIT 1")
    if control == 'canary':
        with q._connect() as conn:
            conn.execute("UPDATE tokenomics_shadow_receipts SET canary_applied=1, "
                         "canary_cea_receipt_id='held' WHERE task_id='root'")
    context = {'prev_task_id': 'missing-review'} if control == 'unresolved' else {}
    incoming = task('j808mm', pr_number=808, issue=441, **context)
    if capped and control in ('other-pr', 'owner-hold', 'canary'):
        # rev3.1 D1: PR 808 alone is not independence from PR 444's exhausted
        # lineage. Unknown without an admitted intent and a disjoint recorded
        # scope; with them, the shared owner checks still apply.
        denied(q, incoming, 'UNKNOWN_LINEAGE:work_intent_unresolved')
        incoming = independent(q, 'j808mm', pr_number=808, issue=441)
    if control == 'other-pr':
        assert q.enqueue(incoming) == 'j808mm'
    else:
        denied(q, incoming, {'same-pr': 'fix_budget_exhausted',
                            'unresolved': 'unresolved_lineage_reference',
                            'owner-hold': 'owner_gate:receipt',
                            'canary': 'owner_gate:canary_HELD'}[control])
