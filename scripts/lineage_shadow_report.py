"""Read one crew's shadow answers over a half-open ISO time range."""
import argparse
import collections
import json
import math
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agent_crew.lineage_reader import timestamp


def report(path, since, until):
    counts = collections.Counter()
    durations, differences = [], []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for tid, old, raw, elapsed in db.execute(
            "SELECT task_id,old,answer,duration FROM lineage_shadow WHERE at>=? AND at<? ORDER BY at",
            (since, until),
        ):
            a = json.loads(raw)
            durations.append(elapsed)
            counts["unrelated"] += len(a.get("unrelated", []))
            counts["questions"] += a.get("code") == "round_needs:supersedes"
            if a.get("error"):
                counts["errors"] += 1
                differences.append(f"{tid} error {a['error']}")
            elif a["missing"]:
                counts["not_available"] += 1
                differences.append(f"{tid} not available {a['missing']}")
            else:
                counts["compared"] += 1
                admitted = json.loads(old) == "admitted"
                if admitted == bool(a["code"]):
                    change = "newly_refused" if admitted else "newly_admitted"
                    counts[change] += 1
                    differences.append(f"{tid} {change} {a['code'] or 'step ' + str(a['step'])} {a['block']}")
                else:
                    counts["same"] += 1
    for key in ["compared", "same", "newly_refused", "newly_admitted", "not_available", "errors", "questions", "unrelated"]:
        print(key, counts[key])
    print("p95_seconds", sorted(durations)[math.ceil(.95 * len(durations)) - 1] if durations else "n/a")
    for line in differences:
        print(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path, help="crew tasks.db")
    parser.add_argument("since", type=timestamp)
    parser.add_argument("until", type=timestamp)
    args = parser.parse_args()
    report(args.database, args.since, args.until)
