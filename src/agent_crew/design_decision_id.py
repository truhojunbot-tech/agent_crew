"""Print the decision ID for a proposed POST /tasks body without touching the queue.

Run python -m agent_crew.design_decision_id tasks.db request.json with
context.capability_id set to lineage_design_round. Have the project's coordinator record
the printed ID with record-technical, then submit the unchanged request.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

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
            admission = dict(
                project=task['project'], task_id=task['task_id'], task_context=context,
                issue_number=context.get('issue', context.get('issue_number')),
                pr_number=normalize_pr_number(task.get('pr_number') or context.get('pr_number')),
                record=False, pr_states={}, design_prs={})
            # As in queue admission, never hold a read lock across GitHub.
            # On a racing commit, decide again with only the cached evidence.
            version = conn.execute('PRAGMA data_version').fetchone()[0]
            refusal = None
            try:
                _, fields = admit_lineage_extra_round(conn, **admission, allow_pr_state_lookup=True)
            except LineageHumanGateError as exc:
                refusal = exc
            if conn.execute('PRAGMA data_version').fetchone()[0] != version:
                conn.execute('BEGIN')
                _, fields = admit_lineage_extra_round(conn, **admission, allow_pr_state_lookup=False)
            elif refusal is not None:
                raise refusal
            print(fields['design_decision_id'])
    except (OSError, sqlite3.Error, LineageHumanGateError, KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
