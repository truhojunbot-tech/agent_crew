"""#1580: A landed row's stored root may name another issue's chain (athena PR 1899).

review-pr592-6c62d8a3-r1 (issue 578, PR 592, landed) was stored with the root of
issue 256, although its own parent is a row of issue 578. Nine rows of issue 256
then joined the chain of every later build of issue 578.
"""
from datetime import datetime, timezone

import pytest

from tests.unit.test_issue_1081cr_lineage_admission import (  # noqa: F401
    denied, extra, q as q, refuse,
)
from tests.unit.test_issue_1092_landed_lineage import (
    ATHENA_REPO, HEAD_A, _athena_task, _complete, _live_lineage,
)
from tests.unit.test_issue_1515_design_rebuild_round import MERGE, gh as gh, pull  # noqa: F401

CONFLICT = 'conflicting_lineage_issue'
TARGET = dict(repo=ATHENA_REPO, issue=578, pr_number=1899)


@pytest.mark.parametrize('marker', ['lineage_root_task_id', 'lineage_root_id', 'root_task_id'])
@pytest.mark.parametrize('case, refusal', [
    ('landed', None),
    ('open', CONFLICT),
    ('closed', CONFLICT),
    ('unknown', CONFLICT),
    ('after-landing', CONFLICT),
    ('no-parent', CONFLICT),
    ('foreign-parent', CONFLICT),
    ('live-row', CONFLICT),
    ('same-pr', CONFLICT),
    ('second-path', CONFLICT),
    ('on-own-pr', CONFLICT),
    ('sibling-on-own-pr', CONFLICT),
    ('pending', CONFLICT),
    ('in_progress', CONFLICT),
    ('waiting_pool', CONFLICT),
    ('queued', CONFLICT),
    ('claimed', CONFLICT),
    ('needs_human', None),
])
def test_foreign_root_joins_nothing_only_behind_a_landing(
        q, monkeypatch, gh, case, refusal, marker):  # noqa: F811
    landed = datetime(2026, 12, 24, 12, tzinfo=timezone.utc).timestamp()
    foreign_pr = 1899 if case == 'on-own-pr' else 257
    q.enqueue(_athena_task('movers-256', issue=256, pr_number=foreign_pr))
    _complete(q, 'movers-256', pr_number=foreign_pr)
    if case == 'sibling-on-own-pr':
        q.enqueue(_athena_task('sibling', prev_task_id='movers-256', **TARGET))
        _complete(q, 'sibling', pr_number=1899)
    old_pr = 1899 if case == 'same-pr' else 592
    root, approval = _live_lineage(q, issue=578, pr_number=old_pr, rounds=0)
    q.enqueue(_athena_task('build', prev_task_id=approval, **TARGET))
    _complete(q, 'build', pr_number=1899)
    q.enqueue(_athena_task('review', 'review', prev_task_id='build', **TARGET))
    _complete(q, 'review', pr_number=1899, verdict='request_changes')
    refuse(q, 'review')

    with q._connect() as conn:
        conn.executemany("UPDATE tasks SET created_at=? WHERE task_id=?", [
            (landed - 90, 'movers-256'), (landed - 60, root),
            (landed + 60 if case == 'after-landing' else landed - 40, approval),
            (landed + 3600, 'build'), (landed + 7200, 'review')])
        if case in ('pending', 'in_progress', 'waiting_pool', 'queued', 'claimed', 'needs_human'):
            conn.execute("UPDATE tasks SET status=? WHERE task_id=?", (case, approval))
    q.patch_context('build' if case == 'live-row' else approval, {marker: 'movers-256'})
    if case == 'no-parent':
        with q._connect() as conn:
            conn.execute("UPDATE tasks SET context=json_remove(context, '$.prev_task_id') "
                         "WHERE task_id=?", (approval,))
    if case == 'foreign-parent':
        q.patch_context(approval, {'prev_task_id': 'movers-256'})
    if case == 'second-path':
        q.patch_context('review', {'parent_task_id': 'movers-256'})

    old = pull(old_pr, HEAD_A, 'agent/578', merged=case not in ('open', 'closed'))
    if old['merged']:
        old['merged_at'] = '2026-12-24T12:00:00Z'
    if case == 'closed':
        old['state'] = 'closed'
    if case != 'unknown':
        gh[f'repos/{ATHENA_REPO}/pulls/{old_pr}'] = old
        gh[f'repos/{ATHENA_REPO}/commits/{MERGE}/pulls'] = [old]

    request = extra('x1')
    request.context.update(TARGET)
    request.context['technical_extra_round']['issue'] = f'{ATHENA_REPO}#578'
    if refusal:
        denied(q, request, refusal)
    else:
        assert q.enqueue(request) == 'x1'


def test_foreign_row_on_the_own_pr_conflicts_without_the_marker_too(q, gh):  # noqa: F811
    """The stored root changes nothing here: the destination PR is its own connection."""
    q.enqueue(_athena_task('movers-256', issue=256, pr_number=1899))
    _complete(q, 'movers-256', pr_number=1899)
    q.enqueue(_athena_task('build', **TARGET))
    _complete(q, 'build', pr_number=1899)
    q.enqueue(_athena_task('review', 'review', prev_task_id='build', **TARGET))
    _complete(q, 'review', pr_number=1899, verdict='request_changes')
    refuse(q, 'review')
    request = extra('x1')
    request.context.update(TARGET)
    request.context['technical_extra_round']['issue'] = f'{ATHENA_REPO}#578'
    denied(q, request, CONFLICT)
