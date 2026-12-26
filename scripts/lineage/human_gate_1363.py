"""The one audited human-gate record for the refusal lost before #1363's fix.

Usage (coordinator, after serve): python scripts/lineage/human_gate_1363.py TASKS_DB TASK_ID

Authority: agent_crew#1363 ruling c7988025405. TASK_ID must be
review-fix-1328-xr2-cl-r0; any other id exits 2 before the database is
opened. The existing audited writer (record_successor_refusal backfill) checks
the row again, names the reason and the evidence ids, and writes once: a
second run finds the durable refusal and writes nothing.
"""
import argparse
import json
import sys

from agent_crew.queue import TaskQueue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('database')
    parser.add_argument('task_id')
    args = parser.parse_args()
    if args.task_id != TaskQueue.LOST_REFUSAL_1363[1]:
        print(json.dumps({'task_id': args.task_id, 'refused': 'not the named row'}))
        sys.exit(2)
    queue = TaskQueue(args.database)
    state = queue.record_successor_refusal(args.task_id, backfill=True)
    print(json.dumps({'task_id': args.task_id, 'refusal_state': state}))


if __name__ == '__main__':
    main()
