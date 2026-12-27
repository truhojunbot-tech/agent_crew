#!/usr/bin/env python3
"""Read-only before/after query timings for alfred#564.

Run with PYTHONPATH=src python3 scripts/benchmark_memory_readpath.py.
Every connection uses mode=ro; no store initializer, schema changes, cache flush,
or writes. "first" is the first observed run, not a guaranteed OS-cold cache.
"""
import argparse
import json
import re
import sqlite3
import statistics
import sys
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from agent_crew.memory_hybrid import HybridMemoryStorage
from agent_crew.memory_runtime import MemoryScope, SQLiteMemoryStorage


_NOT_CHECKPOINT = ') NOT layer:"checkpoint"'


class Capture:
    def __init__(self, columns=()):
        self.statements = []
        self.columns = columns

    def execute(self, sql, params=()):
        self.statements.append((sql, params))
        return self

    def fetchall(self):
        return []

    def fetchone(self):
        return None

    def __iter__(self):
        return iter(self.columns)

    def close(self):
        pass


def queries(path, project, term, columns):
    scope = MemoryScope(project=project)
    capture = Capture()
    HybridMemoryStorage.__new__(HybridMemoryStorage)._candidates(capture, scope, term)
    # Only the ranked reads; _candidates also looks up the FTS DDL (#1160).
    hybrid = [(sql, params) for sql, params in capture.statements if "adr001_memory" in sql]
    runtime = Capture(columns)
    with patch("agent_crew.memory_runtime.sqlite3.connect", return_value=runtime):
        SQLiteMemoryStorage.existing(str(path)).retrieve(scope, layers={"failure_pattern"})
    failure = next((sql, params) for sql, params in runtime.statements
                   if sql.startswith("SELECT layer,key,value,scope,version"))
    result = []
    for name, (sql, params) in zip(("fts", "recent"), hybrid):
        old = sql.replace("SELECT m.rowid FROM", "SELECT m.rowid,m.layer,m.key,m.value,m.scope,m.version,m.created FROM")
        # Before = no layer bound, no NOT in the MATCH, project index usable.
        old = re.sub(r"m\.layer IN \([^)]*\) AND ", "", old).replace("+COALESCE(", "COALESCE(")
        old_params = [value[1:-len(_NOT_CHECKPOINT)]
                      if isinstance(value, str) and value.endswith(_NOT_CHECKPOINT) else value
                      for value in params]
        result.append((name, (old, old_params), (sql, params), True))
    sql, params = failure
    result.insert(1, ("failure_pattern",
                     (sql.replace("layer IN (?) AND ", ""), params[1:]), failure, False))
    return result


def run_query(db, statement, fetch_payloads):
    rows = db.execute(*statement).fetchall()
    if fetch_payloads and rows:
        ids = [row[0] for row in rows]
        payloads = {row[0]: row for row in db.execute(
            "SELECT rowid,layer,key,value,scope,version,created FROM adr001_memory "
            "WHERE rowid IN (" + ",".join("?" for _ in ids) + ")", ids)}
        return [payloads[rowid] for rowid in ids if rowid in payloads]
    return rows


def benchmark(path, term):
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        columns = db.execute("PRAGMA table_info(adr001_memory)").fetchall()
    output = {"database": str(path), "term": term, "runs": 3,
              "cache_note": "first observed run; OS cache not flushed, true cold not established",
              "results": []}
    for project in ("alfred", "athena", "agent_crew"):
        for name, before, after, hybrid in queries(path, project, term, columns):
            entry = {"project": project, "query": name}
            for label, statement in (("before", before), ("after", after)):
                timings = []
                # New connection for each variant, reused for its three runs.
                with closing(sqlite3.connect(uri, uri=True)) as db:
                    for _ in range(3):
                        start = time.perf_counter()
                        rows = run_query(db, statement, hybrid and label == "after")
                        timings.append((time.perf_counter() - start) * 1000)
                entry[label] = {"first_ms": timings[0], "min_ms": min(timings),
                                "median_ms": statistics.median(timings), "rows": len(rows)}
            output["results"].append(entry)
            print(json.dumps(entry), file=sys.stderr, flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path.home() / ".agent_crew/memory/adr001_memory.db")
    parser.add_argument("--term", default="memory")
    args = parser.parse_args()
    result = benchmark(args.db, args.term)
    print(json.dumps(result, indent=2))
