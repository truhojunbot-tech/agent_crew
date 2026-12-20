"""Print the decision ID for a proposed POST /tasks body without touching the queue.

Run python -m agent_crew.design_decision_id tasks.db request.json with
context.capability_id set to lineage_design_round. Give the printed ID to
Alfred for record-technical, then submit the unchanged request.

For a split PR, retain grant_kind=corrective_round and its RCA, add the
design_reconciliation comment ID, and name the produced pr_number and
task_id in the grant. The decision binds the PR and grant kind as well.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from agent_crew.cea.store import consumed_by_execute_start
from agent_crew.lineage_human_gate import LineageHumanGateError, admit_lineage_extra_round
from agent_crew.protocol import normalize_pr_number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('database', type=Path)
    parser.add_argument('request', type=Path)
    args = parser.parse_args(argv)
    try:
        task = json.loads(args.request.read_text())
        context = task['context']
        if (task['task_type'] != 'implement'
                or context.get('capability_id') != 'lineage_design_round'
                or 'design_reconciliation' not in context['technical_extra_round']):
            parser.error('expected a lineage_design_round implement request')
        with closing(sqlite3.connect(args.database.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute('BEGIN')
            _, fields = admit_lineage_extra_round(
                conn, project=task['project'], task_id=task['task_id'], task_context=context,
                issue_number=context.get('issue', context.get('issue_number')),
                pr_number=normalize_pr_number(task.get('pr_number') or context.get('pr_number')),
                record=False, verify_execute_start=consumed_by_execute_start)
            print(fields['design_decision_id'])
    except (OSError, sqlite3.Error, LineageHumanGateError, KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
