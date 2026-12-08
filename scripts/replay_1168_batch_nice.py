#!/usr/bin/env python3
"""Offline paired replay for #1168 (not collected by pytest).

Times the memory paths a latency-sensitive writer uses while a synthetic batch
load runs, once with the load spawned plain ("base") and once through
``proc_priority.batch_argv`` ("policy"). Runs are interleaved and alternate
which side goes first.

Isolation: one SQLite DB is seeded under a temp dir from a fixed seed and
copied fresh for every run, so both sides start from byte-identical DB state. The live memory
DB is never opened. Cold cache: after seeding, the DB file is fsynced and its
pages evicted with ``posix_fadvise(DONTNEED)`` (no root needed to drop only
this file's page cache).

Load (identical on both sides apart from priority): ``nproc`` CPU burners, one
fsync-heavy IO writer, and one batch memory writer that holds short
``BEGIN IMMEDIATE`` transactions on the same DB so lock waits are real.

Measured in this (nice 0) process, per attempt, reported separately:
  retrieve_ranked   HybridMemoryStorage.retrieve_ranked (common retrieval)
  put               SQLiteMemoryStorage.put (Athena-style writer path)
  prejudgment_read  effective_owner_statements + procedural + episodic ranked read
Every attempt keeps its outcome: ``ok``, or the exception that ended it. A put
counts as ``ok`` only when it returned *and* its row reads back from a separate
connection afterwards, so a fast error is a miss, never a fast success.

Lock waits are timed inside put's own transaction, not on a probe connection:
the put connection's SQLite trace callback stamps each statement as it starts
(before any busy wait), so ``begin_wait`` is BEGIN IMMEDIATE start -> next
statement start and ``commit_wait`` is COMMIT start -> put return. Thread CPU
is reported beside them.

Not measured: the full Athena capture hook (one synthetic put is not a capture)
and therefore hook p95. Those need a real hook replay.

    python3 scripts/replay_1168_batch_nice.py --runs 3 --load-seconds 10
"""
import argparse
import json
import os
import random
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_crew import memory_runtime  # noqa: E402
from agent_crew.memory_hybrid import HybridMemoryStorage  # noqa: E402
from agent_crew.memory_runtime import (MemoryRecord, MemoryScope,  # noqa: E402
                                       SQLiteMemoryStorage, effective_owner_statements)
from agent_crew.proc_priority import batch_argv  # noqa: E402

LIVE_DB = (Path.home() / ".agent_crew" / "memory" / "adr001_memory.db").resolve()
SCOPE = MemoryScope(project="athena")
DEADLINE_S = 5.0
WORDS = ("owner decision market risk position hedge exposure signal regime "
         "volatility liquidity drawdown entry exit stop target review").split()

BURNER = "import time\nend=time.time()+{s}\nwhile time.time()<end: pass\n"
IO_WRITER = ("import os,time\nend=time.time()+{s}\np={p!r}\n"
             "while time.time()<end:\n"
             "    with open(p,'wb') as f:\n"
             "        f.write(os.urandom(4<<20)); f.flush(); os.fsync(f.fileno())\n")
BATCH_WRITER = ("import sqlite3,time\nend=time.time()+{s}\ni=0\n"
                "while time.time()<end:\n"
                "    db=sqlite3.connect({db!r},timeout=30); db.execute('BEGIN IMMEDIATE')\n"
                "    db.execute(\"INSERT OR REPLACE INTO adr001_memory(layer,key,value,scope,version,created)"
                " VALUES('episodic',?,'{{}}','{{\\\"project\\\":\\\"crew\\\"}}',1,?)\",(f'batch:{{i}}',time.time()))\n"
                "    t=time.time()\n    while time.time()-t<0.02: pass\n"
                "    db.commit(); db.close(); i+=1; time.sleep(0.005)\n")


def _text(rng, n):
    return " ".join(rng.choice(WORDS) for _ in range(n))


def evict(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def seed(path, rows):
    rng = random.Random(1168)
    storage = HybridMemoryStorage(str(path), embedder=None)
    for i in range(20):
        storage.put(MemoryRecord("authoritative", f"owner:{i}",
                                 {"text": _text(rng, 30)}, SCOPE))
    for i in range(200):
        storage.put(MemoryRecord("procedural", f"proc:{i}",
                                 {"text": _text(rng, 40)}, SCOPE))
    for i in range(rows):
        storage.put(MemoryRecord("episodic", f"ep:{i}",
                                 {"text": _text(rng, 60), "summary": _text(rng, 12)}, SCOPE))
    with sqlite3.connect(path) as db:  # fold any WAL into the file before copying it
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def pressure(kind):
    try:
        line = Path(f"/proc/pressure/{kind}").read_text().splitlines()[0]
        return {k: float(v) for k, v in (f.split("=") for f in line.split()[1:])}
    except OSError:
        return None


def attempt(fn):
    """One call: wall, thread CPU, and how it ended (an error is kept, not dropped)."""
    wall, cpu = time.perf_counter(), time.thread_time()
    outcome = "ok"
    try:
        fn()
    except sqlite3.Error as exc:
        outcome = f"{type(exc).__name__}: {exc}"
    return {"wall_s": time.perf_counter() - wall, "cpu_s": time.thread_time() - cpu,
            "outcome": outcome}


class _TracedSqlite:
    """``memory_runtime.sqlite3`` stand-in whose connections stamp each statement start."""

    def __init__(self):
        self.events = None

    def __getattr__(self, name):
        return getattr(sqlite3, name)

    def connect(self, *args, **kwargs):
        db = sqlite3.connect(*args, **kwargs)
        if self.events is not None:
            events = self.events
            db.set_trace_callback(lambda sql: events.append((sql.strip().upper(), time.perf_counter())))
        return db


TRACED = _TracedSqlite()


def traced_put(storage, record, db_path):
    """put() with its own transaction's BEGIN/COMMIT waits and a durable read-back."""
    TRACED.events = events = []
    try:
        sample = attempt(lambda: storage.put(record))
        done = time.perf_counter()
    finally:
        TRACED.events = None
    stamps = [t for _, t in events]
    begin = next((i for i, (sql, _) in enumerate(events) if sql.startswith("BEGIN")), None)
    if begin is not None:
        after = stamps[begin + 1] if begin + 1 < len(stamps) else done
        sample["begin_wait_s"] = after - stamps[begin]
    commit = next((i for i, (sql, _) in enumerate(events) if sql == "COMMIT"), None)
    sample["commit_wait_s"] = done - stamps[commit] if commit is not None else None
    if sample["outcome"] == "ok":
        with sqlite3.connect(db_path, timeout=DEADLINE_S) as check:
            found = check.execute("SELECT 1 FROM adr001_memory WHERE layer=? AND key=?",
                                  (record.layer, record.key)).fetchone()
        if not found:
            sample["outcome"] = "returned but row not found on read-back"
    return sample


def one_run(side, args, workdir, run):
    db = workdir / f"{side}-{run}.db"
    shutil.copyfile(workdir / "template.db", db)
    evict(db)
    load_s = args.load_seconds + 2
    wrap = batch_argv if side == "policy" else list
    env = {k: v for k, v in os.environ.items() if k != "AGENT_CREW_BATCH_NICE"}
    procs = [subprocess.Popen(wrap([sys.executable, "-c", BURNER.format(s=load_s)]), env=env)
             for _ in range(os.cpu_count() or 1)]
    procs.append(subprocess.Popen(wrap([sys.executable, "-c", IO_WRITER.format(
        s=load_s, p=str(workdir / f"io-{side}-{run}.bin"))]), env=env))
    procs.append(subprocess.Popen(wrap([sys.executable, "-c", BATCH_WRITER.format(
        s=load_s, db=str(db))]), env=env))
    time.sleep(1.0)
    before = {"loadavg": os.getloadavg()[0], "cpu": pressure("cpu"), "io": pressure("io")}
    hybrid = HybridMemoryStorage(str(db), embedder=None)
    plain = SQLiteMemoryStorage.existing(str(db))
    samples = {"retrieve_ranked": [], "put": [], "prejudgment_read": []}
    rng = random.Random(run)
    end = time.monotonic() + args.load_seconds
    i = 0
    while time.monotonic() < end:
        query = _text(rng, 3)
        samples["retrieve_ranked"].append(attempt(
            lambda: hybrid.retrieve_ranked(SCOPE, query, "implementer", 32, 200_000)))
        rec = MemoryRecord("episodic", f"athena:decision:{run}:{i}",
                           {"text": _text(rng, 40)}, SCOPE)
        samples["put"].append(traced_put(plain, rec, str(db)))
        samples["prejudgment_read"].append(attempt(lambda: (
            effective_owner_statements(plain, "athena"),
            plain.retrieve(SCOPE, layers={"procedural"}),
            plain.retrieve_layer_ranked(SCOPE, "episodic", query, 256, 1_000_000))))
        i += 1
    for op in samples.values():
        for sample in op:
            sample.update(side=side, run=run)
    after = {"loadavg": os.getloadavg()[0], "cpu": pressure("cpu"), "io": pressure("io")}
    for p in procs:
        p.wait()
    db.unlink(missing_ok=True)
    (workdir / f"io-{side}-{run}.bin").unlink(missing_ok=True)
    return samples, {"before": before, "after": after}


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def _dist(values):
    if not values:
        return None
    return {"n": len(values), "p50_s": statistics.median(values), "p95_s": pct(values, 0.95),
            "max_s": max(values)}


def summary(samples):
    """Per op. ``deadline_share`` = attempts that failed or took >= DEADLINE_S."""
    out = {}
    for op in ("retrieve_ranked", "put", "prejudgment_read"):
        rows = samples[op]
        ok = [r for r in rows if r["outcome"] == "ok"]
        errors: dict = {}
        for r in rows:
            if r["outcome"] != "ok":
                errors[r["outcome"]] = errors.get(r["outcome"], 0) + 1
        out[op] = {"attempts": len(rows), "ok": len(ok), "errors": errors,
                   "deadline_share": sum(r["outcome"] != "ok" or r["wall_s"] >= DEADLINE_S
                                         for r in rows) / len(rows),
                   "wall_all_attempts": _dist([r["wall_s"] for r in rows]),
                   "wall_ok_only": _dist([r["wall_s"] for r in ok]),
                   "cpu_p50_s": statistics.median(r["cpu_s"] for r in rows)}
    puts = samples["put"]
    out["put"]["begin_wait"] = _dist([r["begin_wait_s"] for r in puts if "begin_wait_s" in r])
    out["put"]["commit_wait"] = _dist([r["commit_wait_s"] for r in puts
                                       if r.get("commit_wait_s") is not None])
    return out


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--load-seconds", type=float, default=10.0)
    parser.add_argument("--rows", type=int, default=5000)
    args = parser.parse_args()
    memory_runtime.sqlite3 = TRACED  # this process only; put() resolves sqlite3 at call time
    workdir = Path(tempfile.mkdtemp(prefix="replay1168-"))
    assert LIVE_DB.parent not in workdir.resolve().parents
    seed(workdir / "template.db", args.rows)
    merged: dict = {"base": {}, "policy": {}}
    env_records: dict = {"base": [], "policy": []}
    for run in range(args.runs):
        for side in (("base", "policy") if run % 2 == 0 else ("policy", "base")):
            samples, env_record = one_run(side, args, workdir, run)
            env_records[side].append(env_record)
            for k, values in samples.items():
                merged[side].setdefault(k, []).extend(values)
            print(f"run {run} {side}: put n={len(samples['put'])} "
                  f"loadavg={env_record['after']['loadavg']:.1f}", file=sys.stderr, flush=True)
    result = {"base": summary(merged["base"]), "policy": summary(merged["policy"]),
              "environment": env_records, "batch_prefix": batch_argv([]),
              "runs": args.runs, "load_seconds": args.load_seconds, "rows": args.rows}
    base_put, pol_put = result["base"]["put"], result["policy"]["put"]
    # Over every attempt: a failed put contributes its time and counts as a miss.
    result["athena878_writer_thresholds_observed_on_replay"] = {
        "policy_put_max_lt_4s": pol_put["wall_all_attempts"]["max_s"] < 4.0,
        "policy_put_p95_le_half_base": (pol_put["wall_all_attempts"]["p95_s"]
                                        <= 0.5 * base_put["wall_all_attempts"]["p95_s"]),
        "policy_deadline_share_le_5pct": pol_put["deadline_share"] <= 0.05,
        "hook_p95_lt_4_4s": "not measured: the Athena capture hook is not replayed here",
        "note": ("synthetic single put, not a full Athena capture; replay only, the "
                 "organic athena#878 gate is not claimed"),
    }
    result["attempts"] = merged
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
