"""#1495 — landed roots hidden by a later supersession or an intermediate branch."""
# ruff: noqa: F811  # Imported pytest fixtures
import pytest

from tests.unit.test_issue_1081cr_lineage_admission import RCA, denied, q  # noqa: F401
from tests.unit.test_issue_1092_landed_lineage import _new_root
from tests.unit.test_issue_1194_lock_hold_r2 import trace  # noqa: F401
from tests.unit.test_issue_1484_landed_lineage import (
    ALPHA, BATCH_HEAD, LEAF, MERGE, REFUSAL, TIP, _api, _pull, _row, _stamp,
)

ROOT = 'impl-athena1468'
BLOCKER = 'review-cont-athena1468-verify-cx-r0'
BLOCKED = '44d9340990fa93b43f04295821daf19e9cec8ce1'
LATER = {1714: '1' * 40, 1716: '2' * 40}
DEV_HEAD = '94ca25219b44cc08b43a3cab921855a1b907fd73'
DEV_MERGE = 'efabed69b5b87dc96d69560c64ba6cb965c90c8b'
DEV_BLOCKED = '3' * 40


def _athena1465(q, *, failed_after=False):
    """PR 1468 approved at LEAF, then named by two later superseding roots."""
    _row(q, ROOT, 'implement', 1468, 1797833008, issue=1465)
    _row(q, BLOCKER, 'review', 1468, 1797844738, issue=1465, prev_task_id=ROOT,
         reviewed_sha=BLOCKED, verdict='request_changes')
    _row(q, 'fix', 'implement', 1468, 1797895284, issue=1465, prev_task_id=BLOCKER)
    _row(q, 'approved', 'review', 1468, 1797905923, issue=1465, prev_task_id='fix',
         reviewed_sha=LEAF, verdict='approve')
    if failed_after:
        _row(q, 'late', 'review', 1468, 1798100000, issue=1465, prev_task_id='fix',
             reviewed_sha=LEAF, verdict='request_changes')
    for at, (number, head) in enumerate(LATER.items(), 1798400000):
        name = f'design-{number}'
        _row(q, name, 'implement', number, at, issue=1465, supersedes=1468,
             cap_inherited_from=_stamp(ROOT, 1468),
             failure_rca=dict(RCA, superseded_pr=1468, evidence_ref=BLOCKER))
        _row(q, f'approve-{number}', 'review', number, at + 10, issue=1465,
             prev_task_id=name, reviewed_sha=head, verdict='approve')


@pytest.mark.parametrize('later_merged', [False, True])
@pytest.mark.parametrize('case', ['landed', 'unlanded', 'not_in_main', 'failed_after'])
def test_superseded_root_keeps_its_own_landing(q, monkeypatch, trace, case, later_merged):
    _athena1465(q, failed_after=case == 'failed_after')
    leaf = _pull(1468, LEAF)
    batch = _pull(1525, BATCH_HEAD, '2026-12-22T15:16:41Z', merge_commit_sha=MERGE,
                  body=f'Integration-of: #1468@{LEAF}')
    later = [_pull(n, head, '2026-12-28T10:00:00Z' if later_merged else None,
                   merge_commit_sha=head) for n, head in LATER.items()]
    # Squashed: BLOCKED is in LEAF's history but in neither later head.
    _api(monkeypatch, trace, [leaf, batch, *later],
         associated=[] if case == 'unlanded' else [batch],
         ancestors={(BLOCKED, LEAF), (LEAF, BATCH_HEAD)} | {(h, TIP) for h in LATER.values()},
         tip='4' * 40 if case == 'not_in_main' else TIP)
    request = _new_root('impl-athena1465a-read-first-cl', issue=1465)
    if case == 'landed':
        assert q.enqueue(request) == request.task_id
        assert 'cap_inherited_from' not in q.get_task(request.task_id).context
    else:
        denied(q, request, REFUSAL)


@pytest.mark.parametrize('case', ['in_main', 'dev_only', 'failed_after', 'binding_base'])
def test_merge_through_dev_lands_when_main_contains_it(q, monkeypatch, trace, case):
    target = {'repo': ALPHA, 'issue': 4810}
    _row(q, 'impl-98f475e2', 'implement', 6013, 1792540000, **target)
    _row(q, 'review-impl-98f475e2-r0', 'review', 6013, 1792541000,
         prev_task_id='impl-98f475e2', reviewed_sha=DEV_BLOCKED, verdict='request_changes', **target)
    _row(q, 'fix', 'implement', 6013, 1792542000, prev_task_id='review-impl-98f475e2-r0', **target)
    at = 1792900000 if case == 'failed_after' else 1792543000
    _row(q, 'approve', 'review', 6013, at, prev_task_id='fix', reviewed_sha=DEV_HEAD,
         verdict='approve', **target)
    pull = _pull(6013, DEV_HEAD, '2026-10-21T03:55:47Z', merge_commit_sha=DEV_MERGE, repo=ALPHA)
    pull['base']['ref'] = 'dev'
    reverse = [dict(pull, base=dict(pull['base'], ref='main'))] if case == 'binding_base' else None
    ancestors = {(DEV_BLOCKED, DEV_HEAD)}
    if case != 'dev_only':
        ancestors.add((DEV_MERGE, TIP))
    calls = _api(monkeypatch, trace, [pull], ancestors=ancestors, repo=ALPHA, reverse=reverse)
    request = _new_root('impl-4810-okx-crypto-names-r0', **target)
    if case == 'in_main':
        assert q.enqueue(request) == request.task_id
    else:
        denied(q, request, REFUSAL)
    if case in ('in_main', 'dev_only'):
        assert f'compare/{DEV_MERGE}...{TIP}' in calls
