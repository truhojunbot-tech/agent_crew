"""#1537 — an invalid stamp cannot taint later valid replacements."""
# ruff: noqa: F811  # Imported pytest fixtures
from itertools import permutations

import pytest

from agent_crew import lineage_human_gate as gate
from tests.unit.test_issue_1081cr_lineage_admission import RCA, bind_intent, denied, q  # noqa: F401
from tests.unit.test_issue_1092_landed_lineage import _new_root
from tests.unit.test_issue_1194_lock_hold_r2 import trace  # noqa: F401
from tests.unit.test_issue_1484_landed_lineage import (
    FINAL,
    R0,
    REFUSAL,
    _api,
    _pull,
    _row,
    _stamp,
)

ORDERS = [''.join(order) for order in permutations('ABC')]


def _named(root, number):
    return {
        'supersedes': [root, number],
        'cap_inherited_from': _stamp(root, number),
        'failure_rca': dict(RCA, lineage_root_task_id=root, superseded_pr=number,
                            evidence_ref=f'failed-{root}'),
    }


def _invalid_prior(q, issue=1310):
    # A has a stamp but no replayable declaration.
    _row(q, 'old', 'implement', 1315, 10, issue=1310)
    _row(q, 'A', 'implement', 1353, 20, issue=issue, cap_inherited_from=_stamp('old', 1315))
    _row(q, 'failed-A', 'review', 1353, 21, issue=issue, prev_task_id='A',
         reviewed_sha=R0, verdict='request_changes')
    _row(q, 'approve-A', 'review', 1353, 22, issue=issue, prev_task_id='A',
         reviewed_sha=FINAL, verdict='approve')


def _chain(q, *, same_issue=False, bad_b=False):
    _invalid_prior(q, issue=1366 if same_issue else 1310)
    declaration = _named('A', 1353)
    if bad_b:
        declaration['failure_rca']['evidence_ref'] = 'missing-review'
    _row(q, 'B', 'implement', 1378, 30, issue=1366, **declaration)
    _row(q, 'failed-B', 'review', 1378, 31, issue=1366, prev_task_id='B',
         reviewed_sha=R0, verdict='request_changes')
    if bad_b:
        _row(q, 'approve-B', 'review', 1378, 32, issue=1366, prev_task_id='B',
             reviewed_sha=FINAL, verdict='approve')
    _row(q, 'C', 'implement', 1388, 40, issue=1366, **_named('B', 1378))
    _row(q, 'approve-C', 'review', 1388, 41, issue=1366, prev_task_id='C',
         reviewed_sha=FINAL, verdict='approve')


def _stamp_order(monkeypatch, order):
    # Force both prefetch and admission to see this order regardless of the SQLite plan.
    build = gate._build_landed_index

    def ordered(by_id, parsed, **kwargs):
        rows = sorted(parsed, key=lambda entry: order.find(entry[0]['task_id']))
        return build(by_id, rows, **kwargs)

    monkeypatch.setattr(gate, '_build_landed_index', ordered)


def _index(q):
    with q._connect() as conn:
        parsed = gate._project_rows(conn, 'agent_crew')
        ids = {r['task_id']: (r, ctx) for r, ctx, *_ in parsed}
        _, candidates, graph, tainted, _ = gate._build_landed_index(
            ids, parsed, intents=gate._read_work_intents(conn, 'agent_crew'), landing_conn=conn)
        return candidates, graph, tainted


def _landing(monkeypatch, trace, state='merged'):
    pull = _pull(1388, FINAL, '2026-12-18T14:13:59Z' if state == 'merged' else None)
    if state == 'open':
        pull['state'] = 'open'
    return _api(monkeypatch, trace, [pull], ancestors={(R0, FINAL)})


@pytest.mark.parametrize('order', ORDERS)
def test_merged_replacement_admits_plain_root(q, monkeypatch, trace, order):
    _stamp_order(monkeypatch, order)
    _chain(q)
    _landing(monkeypatch, trace)
    request = _new_root(issue=1366)
    assert q.enqueue(request) == request.task_id
    assert 'cap_inherited_from' not in q.get_task(request.task_id).context
    candidates, graph, tainted = _index(q)
    assert tainted == {'old', 'A'}
    assert set(candidates) == {'C'}
    assert graph == {'B': {'C'}}


@pytest.mark.parametrize('state', ['closed', 'open'])
def test_unmerged_replacement_still_blocks(q, monkeypatch, trace, state):
    _chain(q)
    calls = _landing(monkeypatch, trace, state)
    assert denied(q, _new_root(issue=1366), REFUSAL).blocking_task_id == 'failed-B'
    assert 'pulls/1388' in calls


@pytest.mark.parametrize('order', ORDERS)
def test_tainted_prior_still_blocks_its_issue(q, monkeypatch, trace, order):
    _stamp_order(monkeypatch, order)
    _chain(q, same_issue=True)
    _landing(monkeypatch, trace)
    assert denied(q, _new_root(issue=1366), REFUSAL).blocking_task_id == 'failed-A'


def test_bad_declaration_taints_its_own_root(q, monkeypatch, trace):
    _chain(q, bad_b=True)
    _landing(monkeypatch, trace)
    candidates, graph, tainted = _index(q)
    assert tainted == {'old', 'A', 'B'}
    assert set(candidates) == {'C'}
    assert graph == {}
    assert denied(q, _new_root(issue=1366), REFUSAL).blocking_task_id == 'failed-B'


@pytest.mark.parametrize('order', ['AB', 'BA'])
@pytest.mark.parametrize('prs', [[], [1354], [1353, 1354]], ids=['roots', 'partial', 'both'])
@pytest.mark.parametrize('taint', ['stamp', 'intent'])
def test_mixed_claims_add_no_edges(q, monkeypatch, trace, order, prs, taint):
    _stamp_order(monkeypatch, order)
    if taint == 'stamp':
        _invalid_prior(q)
    else:
        _row(q, 'A', 'implement', 1353, 20, issue=1310)
        _row(q, 'unrelated', 'implement', 999, 21, issue=999)
        bind_intent(q, 'ambiguous', ['A', 'unrelated'], issue=1310)
    _row(q, 'clean', 'implement', 1354, 25, issue=1366)
    _row(q, 'failed-clean', 'review', 1354, 26, issue=1366, prev_task_id='clean',
         reviewed_sha=R0, verdict='request_changes')
    declaration = {
        'supersedes': ['A', 'clean', *prs],
        'failure_rca': dict(RCA, lineage_root_task_id='clean', evidence_ref='failed-clean'),
    }
    with q._connect() as conn:
        stamp = gate.admit_superseding_root(conn, project='agent_crew', description='d',
                                            task_context=declaration, task_id='B')
    assert stamp['cap_inherited_from']['pr_numbers'] == prs
    _row(q, 'B', 'implement', 1388, 30, issue=1366, **declaration, **stamp)
    _row(q, 'approve-B', 'review', 1388, 31, issue=1366, prev_task_id='B',
         reviewed_sha=FINAL, verdict='approve')
    _landing(monkeypatch, trace)
    candidates, graph, tainted = _index(q)
    assert tainted == {'A', 'old' if taint == 'stamp' else 'unrelated'}
    assert set(candidates) == {'B'}
    assert graph == {}
    assert denied(q, _new_root(issue=1366), REFUSAL).blocking_task_id == 'failed-clean'
