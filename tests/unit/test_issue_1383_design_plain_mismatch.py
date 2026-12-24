"""#1383: a plain admission under a design capability counts as plain."""
import json

import pytest

from agent_crew.lineage_human_gate import LineageHumanGateError, _reconcile_design_history
from tests.unit.test_issue_1081cr_lineage_admission import (
    denied,
    design,
    exhausted,
    extra,
    finish,
    q as q,  # noqa: PLC0414 - expose the shared pytest fixture
    refuse,
    review,
    signed_queue,
    task,
)

MISMATCH = 'invalid_technical_extra_round:design_capability_mismatch'


def admissions(q):
    return [e for e in q.get_exec_state('root')['events']
            if e['event'] == 'lineage_extra_round_admitted']


def mislabelled_second_plain(q, tmp_path):
    """fix-1363-dr-cl: admitted plain, but its row and receipt say design."""
    exhausted(q)
    q.enqueue(task('sibling', 'review', prev_task_id='root'))
    finish(q, 'sibling', 'request_changes')
    refuse(q, 'sibling')
    q.enqueue(extra('extra1'))
    review(q, 'extra1', 'review2')
    refuse(q, 'review2')
    (tmp_path / 'plain').mkdir()
    signed_queue(q, tmp_path / 'plain').enqueue(extra('extra2', 'review2', 'c222'))
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET context=json_set(context,'$.capability_id',"
                     "'lineage_design_round') WHERE task_id='extra2'")
        receipt_id = conn.execute(
            "SELECT receipt_id FROM tasks WHERE task_id='extra2'").fetchone()[0]
        assert receipt_id is not None
        # Model the stored history; the live receipt was issued this way.
        conn.execute("DROP TRIGGER trg_authorization_receipts_no_update")
        changed = conn.execute(
            "UPDATE authorization_receipts SET provenance=json_set(CASE WHEN "
            "json_valid(provenance) THEN provenance ELSE '{}' END,"
            "'$.intent_identity.capability_id','lineage_design_round') "
            "WHERE receipt_id=? AND task_id='extra2'", (receipt_id,)).rowcount
        assert changed
    review(q, 'extra2', 'review3')
    refuse(q, 'review3')


def test_design_round_admitted_after_mislabelled_plain(q, tmp_path):
    mislabelled_second_plain(q, tmp_path)
    assert signed_queue(q, tmp_path).enqueue(design('third', 'review3')) == 'third'
    events = admissions(q)
    assert [('design_reconciliation' in e) for e in events] == [False, False, True]
    review(q, 'third', 'review4')
    refuse(q, 'review4')
    denied(q, design('fourth', 'review4', 7671297930, finding='c444'), 'extra_rounds_exhausted')


def test_third_plain_still_refused_after_mislabelled_plain(q, tmp_path):
    mislabelled_second_plain(q, tmp_path)
    denied(q, extra('extra3', 'review3', 'c333'), 'extra_rounds_exhausted')
    assert len(admissions(q)) == 2


def test_capability_and_grant_must_agree_at_enqueue(q, tmp_path):
    mislabelled_second_plain(q, tmp_path)
    denied(q, extra('plain-as-design', 'review3', 'c333', capability_id='lineage_design_round'),
           MISMATCH)
    no_capability = design('design-as-plain', 'review3')
    no_capability.context.pop('capability_id')
    denied(q, no_capability, MISMATCH)
    other = design('design-other', 'review3')
    other.context['capability_id'] = 'technical.queue'
    denied(q, other, MISMATCH)
    assert len(admissions(q)) == 2


@pytest.mark.parametrize('strip', [('design_decision_id',),
                                   ('design_decision_id', 'design_reconciliation')])
def test_malformed_design_event_still_held(q, tmp_path, strip):
    mislabelled_second_plain(q, tmp_path)
    signed_queue(q, tmp_path).enqueue(design('third', 'review3'))
    paths = ','.join(f"'$.{key}'" for key in strip)
    with q._connect() as conn:
        conn.execute(f"UPDATE task_exec_events SET fields=json_remove(fields,{paths}) "
                     "WHERE event='lineage_extra_round_admitted' "
                     "AND json_extract(fields,'$.admitted_task_id')='third'")
    review(q, 'third', 'review4')
    refuse(q, 'review4')
    denied(q, design('fourth', 'review4', 7671297930, finding='c444'),
           'UNKNOWN_LINEAGE:cap_history')


def test_reconcile_counts_sole_plain_event_as_plain(q, tmp_path):
    mislabelled_second_plain(q, tmp_path)
    with q._connect() as conn:
        members = [(row, json.loads(row['context'])) for row in conn.execute(
            "SELECT * FROM tasks WHERE task_id IN ('root','extra1','extra2')")]
        events = [(e['event_id'], e['task_id'], json.loads(e['fields'])) for e in conn.execute(
            "SELECT event_id, task_id, fields FROM task_exec_events "
            "WHERE event='lineage_extra_round_admitted'")]
        _reconcile_design_history(conn, members, events)
        # A second admission for the same child is no longer a sole plain record.
        duplicate = events + [(0, 'root', events[-1][2])]
        with pytest.raises(LineageHumanGateError, match='cap_history'):
            _reconcile_design_history(conn, members, duplicate)
