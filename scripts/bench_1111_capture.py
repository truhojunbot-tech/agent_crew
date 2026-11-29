#!/usr/bin/env python3
"""Read-only Athena capture CPU benchmark for #1111 (not collected by pytest).

Replays Athena's decision_context memory capture (tools/read/memory_contract.py
``read``: authority, procedural, episodic ranked read) against the
memory_runtime of two git revisions, on a sqlite backup copy of the memory DB.
Runs are interleaved base/head, each in a fresh process, and the median
process CPU seconds per side are reported.

The live DB is never benchmarked: ``--snapshot`` (and every worker) refuses
the canonical live DB and any ``--live`` path, including symlink/hard-link
aliases, and ``--make-snapshot`` only reads it through ``sqlite3.backup`` into
a new file. A run whose base and head captures differ is INVALID (exit 1).

    python3 scripts/bench_1111_capture.py --make-snapshot /tmp/bench1111/snap.db
    python3 scripts/bench_1111_capture.py --snapshot /tmp/bench1111/snap.db \\
        --base e13e1117 --head HEAD --runs 5
"""
import argparse
import hashlib
import json
import os
import sqlite3
import statistics
import subprocess
import sys
import tarfile
import tempfile
import io
from pathlib import Path

LIVE_DB = Path.home() / ".agent_crew" / "memory" / "adr001_memory.db"
QUERY = "owner statement decision"
# Athena tools/read/memory_contract.py bounds.
LAYER_ROWS = 256
LAYER_BYTES = 1_000_000


def is_live(path, extra=()):
    """True if ``path`` is, or aliases, the canonical live DB or any ``extra`` one.

    The canonical LIVE_DB is always checked: ``--live`` adds a path, it never
    replaces the canonical one (a mistyped --live must not unguard it).
    """
    path = Path(path)
    for live in (LIVE_DB, *map(Path, extra)):
        if path.resolve() == live.resolve():
            return True
        try:
            if path.exists() and live.exists() and os.path.samefile(path, live):
                return True
        except OSError:
            return True
    return False


def make_snapshot(live, dest):
    dest = Path(dest)
    if dest.exists() or is_live(dest, [live]):
        raise SystemExit(f"refusing to overwrite {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(Path(live).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        with sqlite3.connect(dest) as out:
            src.backup(out)
    finally:
        src.close()
    dest.chmod(0o444)
    print(f"snapshot: {dest} ({dest.stat().st_size} bytes)")


def materialize(rev, root):
    sha = subprocess.check_output(["git", "rev-parse", rev], text=True).strip()
    target = Path(root) / sha
    if not target.exists():
        blob = subprocess.check_output(["git", "archive", sha, "src"])
        with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
            tar.extractall(target)
    return sha, target / "src"


def worker(src, db, query):
    import time
    from dataclasses import asdict
    sys.path.insert(0, src)
    from agent_crew import memory_runtime as runtime
    assert Path(runtime.__file__).resolve().is_relative_to(Path(src).resolve())
    storage = runtime.SQLiteMemoryStorage.existing(db)
    scope = runtime.MemoryScope(project="athena")
    cpu = {}

    def timed(name, fn):
        start = time.process_time()
        result = fn()
        cpu[name] = time.process_time() - start
        return result

    authority = timed("authority", lambda: runtime.effective_owner_statements(storage, "athena"))
    procedural = timed("procedural", lambda: [
        r for r in storage.retrieve(scope, layers={"procedural"})
        if r.layer == "procedural"
        and runtime.procedural_row_servable("procedural", r.value, key=r.key)])
    episodic = timed("ranked_retrieve", lambda: storage.retrieve_layer_ranked(
        scope, "episodic", query, LAYER_ROWS, LAYER_BYTES))
    cpu["total_capture"] = sum(cpu.values())
    digest = hashlib.sha256(json.dumps(
        [authority, procedural, episodic], default=asdict, sort_keys=True).encode()).hexdigest()
    print(json.dumps({"cpu": cpu, "digest": digest, "episodic_status": episodic["status"],
                      "episodic_reason": episodic["reason"],
                      "episodic_rows": len(episodic["rows"])}))


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--live", default=str(LIVE_DB))
    parser.add_argument("--make-snapshot", metavar="DEST")
    parser.add_argument("--snapshot")
    parser.add_argument("--base", default="e13e1117")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--query", default=QUERY)
    # The 0.25 s default deadline cuts the slower side short (UNKNOWN), which
    # would hide its CPU; both sides get the same generous bound instead.
    parser.add_argument("--timeout", default="10")
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        src, db, query = args.worker
        if is_live(db, [args.live]):
            raise SystemExit(f"refusing to benchmark the live memory DB {db}")
        return worker(src, db, query)
    if args.make_snapshot:
        return make_snapshot(args.live, args.make_snapshot)
    if not args.snapshot:
        parser.error("--snapshot or --make-snapshot is required")
    if is_live(args.snapshot, [args.live]):
        raise SystemExit(f"refusing to benchmark the live memory DB {args.snapshot}; "
                         "use --make-snapshot to take a backup copy")
    if args.runs < 5:
        parser.error("--runs must be at least 5 per side")
    snap = Path(args.snapshot)
    before_stat = (snap.stat().st_size, snap.stat().st_mtime_ns)
    root = tempfile.mkdtemp(prefix="bench1111-src-")
    sides = {"before": materialize(args.base, root), "after": materialize(args.head, root)}
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("AGENT_CREW_") and k != "PYTHONPATH"}
    env["AGENT_CREW_SHADOW_MEMORY_TIMEOUT_SECONDS"] = args.timeout
    samples = {"before": [], "after": []}
    status = {"before": [], "after": []}
    digests = {"before": set(), "after": set()}
    for i in range(args.runs):
        # Interleave and alternate which side goes first.
        for side in (("before", "after") if i % 2 == 0 else ("after", "before")):
            out = subprocess.check_output(
                [sys.executable, "-I", __file__, "--live", args.live,
                 "--worker", str(sides[side][1]), str(snap), args.query], env=env, text=True)
            run = json.loads(out.strip().splitlines()[-1])
            samples[side].append(run["cpu"])
            status[side].append(run["episodic_status"])
            digests[side].add(run["digest"])
            print(f"run {i} {side}: " + " ".join(f"{k}={v:.4f}" for k, v in run["cpu"].items())
                  + f" episodic={run['episodic_status']}/{run['episodic_reason']}"
                  f"/{run['episodic_rows']}", flush=True)
    statuses = {s for side in status.values() for s in side}
    if statuses != {"AVAILABLE"}:
        raise SystemExit(f"benchmark invalid: episodic ranked read returned {statuses}")
    if (snap.stat().st_size, snap.stat().st_mtime_ns) != before_stat:
        raise SystemExit("snapshot changed during the benchmark")
    parity = digests["before"] == digests["after"] and len(digests["before"]) == 1
    if not parity:
        raise SystemExit("benchmark INVALID: capture parity failed (before digests "
                         f"{sorted(digests['before'])}, after {sorted(digests['after'])}); "
                         "not a matched workload, no improvement reported")
    print(f"\nbefore={args.base} ({sides['before'][0]}) after={args.head} ({sides['after'][0]})")
    print(f"query={args.query!r} runs/side={args.runs} timeout={args.timeout}s capture parity=True")
    for key in ("ranked_retrieve", "total_capture", "authority", "procedural"):
        before = statistics.median(s[key] for s in samples["before"])
        after = statistics.median(s[key] for s in samples["after"])
        cut = (1 - after / before) * 100 if before else float("nan")
        print(f"median {key} CPU-s: before={before:.4f} after={after:.4f} cut={cut:.1f}%")


if __name__ == "__main__":
    main()
