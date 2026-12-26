"""Coordinator-only one-time repairs after serve; never writes SQL directly.

Usage: python scripts/lineage/backfill_1216.py TASKS_DB TASK_ID [--release]
--release writes a missing lineage_extra_round_released for an already-cancelled,
never-dispatched admitted task (#1365); the cancel writer re-checks the full
pre-dispatch evidence and refuses anything else. Without it the refusal writer
runs. The existing writers enforce scope and return fail-closed outcomes.
"""
import argparse
import json

from agent_crew.queue import TaskQueue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('database')
    parser.add_argument('task_id')
    parser.add_argument('--release', action='store_true',
                        help='release the extra round of a cancelled, never-dispatched admission')
    args = parser.parse_args()
    queue = TaskQueue(args.database)
    if args.release:
        released, status, _ = queue.cancel_with_binding(args.task_id, release_backfill=True)
        result = {'released': released, 'status': status}
    else:
        result = {'refusal_state': queue.record_successor_refusal(args.task_id, backfill=True)}
    print(json.dumps({'task_id': args.task_id, **result}))


if __name__ == '__main__':
    main()
