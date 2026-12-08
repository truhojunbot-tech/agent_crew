#!/usr/bin/env python3
"""Offline paired replay for #1168 (not collected by pytest).

Times the memory paths a latency-sensitive writer uses while a synthetic batch
load runs, once with the load spawned plain ("base") and once through
``proc_priority.batch_argv`` ("policy"). Runs are interleaved and alternate
which side goes first.

Treatment is forced per arm, not inherited: the policy arm passes
``enabled=True`` and the base arm ``enabled=False``, whatever
``AGENT_CREW_BATCH_NICE`` the parent has (round 1 read the parent env, so both
arms ran un-niced). Each arm's argv prefix is recorded, and every load child's
nice (``/proc/<pid>/stat``) and IO priority (``ioprio_get``) is sampled during
load. If the policy prefix lacks nice or ionice, or a sampled child is not
where its arm puts it, the replay prints ``TREATMENT_ABSENT`` and exits 2
without emitting a comparison.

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
import ctypes
import json
import os
import platform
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
from agent_crew.proc_priority import NICE_INCREMENT, batch_prefix  # noqa: E402

LIVE_DB = (Path.home() / ".agent_crew" / "memory" / "adr001_memory.db").resolve()
SCOPE = MemoryScope(project="athena")
DEADLINE_S = 5.0
TREATMENT_ABSENT = 2  # exit status: no comparison emitted
IOPRIO_CLASSES = {0: "none", 1: "realtime", 2: "best-effort", 3: "idle"}
SYS_IOPRIO_GET = {"x86_64": 252, "aarch64": 31}.get(platform.machine())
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


def arm_prefix(side):
    """The arm's treatment, forced: never read from the inherited environment."""
    return batch_prefix(enabled=side == "policy")


def priority(pid):
    """A live process's nice and IO priority, read from the kernel."""
    stat = Path(f"/proc/{pid}/stat").read_text()
    nice = int(stat[stat.rindex(")") + 2:].split()[16])  # field 19
    ioprio = None
    if SYS_IOPRIO_GET is not None:
        value = ctypes.CDLL(None, use_errno=True).syscall(SYS_IOPRIO_GET, 1, pid)
        if value >= 0:
            ioprio = {"class": IOPRIO_CLASSES.get(value >> 13, str(value >> 13)),
                      "level": value & 0x1FFF}
    return {"pid": pid, "nice": nice, "ioprio": ioprio}


def treatment_problems(side, prefix, samples, parent_nice):
    """Why this arm's load did not get its treatment; empty when it did."""
    problems = []
    if side == "policy":
        names = [Path(part).name for part in prefix]
        for tool in ("nice", "ionice"):
            if tool not in names:
                problems.append(f"policy prefix has no {tool}: {prefix}")
        want_nice = min(19, parent_nice + int(NICE_INCREMENT))
    else:
        if prefix:
            problems.append(f"base prefix is not empty: {prefix}")
        want_nice = parent_nice
    if samples is not None and not samples:
        problems.append(f"{side}: no load child was sampled")
    for sample in samples or ():
        if sample["nice"] != want_nice:
            problems.append(f"{side} child {sample['pid']} nice {sample['nice']} != {want_nice}")
        if side == "policy" and sample["ioprio"] != {"class": "best-effort", "level": 7}:
            problems.append(f"policy child {sample['pid']} ioprio {sample['ioprio']} "
                            "!= best-effort 7")
    return problems


def refuse(problems):
    print(json.dumps({"TREATMENT_ABSENT": problems}, indent=1))
    print("TREATMENT_ABSENT: no policy comparison emitted", file=sys.stderr)
    sys.exit(TREATMENT_ABSENT)


def attempt(fn, describe=None):
    """One call: wall, thread CPU, and how it ended (an error is kept, not dropped).

    ``describe`` turns the return value into the probe's result shape (mode,
    fallback, counts), kept apart from the latency numbers.
    """
    wall, cpu = time.perf_counter(), time.thread_time()
    outcome, value = "ok", None
    try:
        value = fn()
    except sqlite3.Error as exc:
        outcome = f"{type(exc).__name__}: {exc}"
    sample = {"wall_s": time.perf_counter() - wall, "cpu_s": time.thread_time() - cpu,
              "outcome": outcome}
    if describe is not None and outcome == "ok":
        sample["result"] = describe(value)
    return sample


def describe_ranked(r):
    return {"mode": r["mode"], "count": len(r["head"]) + len(r["middle"])}


def describe_prejudgment(r):
    owner, procedural, episodic = r
    return {"mode": episodic["status"] + (f"({episodic['reason']})" if episodic["reason"] else ""),
            "count": len(owner) + len(procedural) + len(episodic["rows"]),
            "owner": len(owner), "procedural": len(procedural),
            "episodic": len(episodic["rows"])}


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


def sample_load(procs):
    return [priority(p.pid) for p in procs if p.poll() is None]


def one_run(side, prefix, args, workdir, run):
    db = workdir / f"{side}-{run}.db"
    shutil.copyfile(workdir / "template.db", db)
    evict(db)
    load_s = args.load_seconds + 2

    def wrap(argv):
        return [*prefix, *argv]

    env = {k: v for k, v in os.environ.items() if k != "AGENT_CREW_BATCH_NICE"}
    procs = [subprocess.Popen(wrap([sys.executable, "-c", BURNER.format(s=load_s)]), env=env)
             for _ in range(os.cpu_count() or 1)]
    procs.append(subprocess.Popen(wrap([sys.executable, "-c", IO_WRITER.format(
        s=load_s, p=str(workdir / f"io-{side}-{run}.bin"))]), env=env))
    procs.append(subprocess.Popen(wrap([sys.executable, "-c", BATCH_WRITER.format(
        s=load_s, db=str(db))]), env=env))
    time.sleep(1.0)
    load_priority = {"during_start": sample_load(procs)}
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
            lambda: hybrid.retrieve_ranked(SCOPE, query, "implementer", 32, 200_000),
            describe_ranked))
        rec = MemoryRecord("episodic", f"athena:decision:{run}:{i}",
                           {"text": _text(rng, 40)}, SCOPE)
        samples["put"].append(traced_put(plain, rec, str(db)))
        samples["prejudgment_read"].append(attempt(lambda: (
            effective_owner_statements(plain, "athena"),
            plain.retrieve(SCOPE, layers={"procedural"}),
            plain.retrieve_layer_ranked(SCOPE, "episodic", query, 256, 1_000_000)),
            describe_prejudgment))
        i += 1
    for op in samples.values():
        for sample in op:
            sample.update(side=side, run=run)
    load_priority["during_end"] = sample_load(procs)
    after = {"loadavg": os.getloadavg()[0], "cpu": pressure("cpu"), "io": pressure("io")}
    for p in procs:
        p.wait()
    db.unlink(missing_ok=True)
    (workdir / f"io-{side}-{run}.bin").unlink(missing_ok=True)
    return samples, {"before": before, "after": after, "argv_prefix": prefix,
                     "load_priority": load_priority}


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
        results = [r["result"] for r in rows if "result" in r]
        if results:
            modes: dict = {}
            for r in results:
                modes[r["mode"]] = modes.get(r["mode"], 0) + 1
            counts = [r["count"] for r in results]
            out[op]["result"] = {"modes": modes, "count_min": min(counts),
                                 "count_p50": statistics.median(counts),
                                 "count_max": max(counts)}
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
    prefixes = {side: arm_prefix(side) for side in ("base", "policy")}
    parent_nice = os.nice(0)
    problems = [p for side in prefixes
                for p in treatment_problems(side, prefixes[side], None, parent_nice)]
    if problems:  # before any load: the treatment cannot be applied at all
        refuse(problems)
    memory_runtime.sqlite3 = TRACED  # this process only; put() resolves sqlite3 at call time
    workdir = Path(tempfile.mkdtemp(prefix="replay1168-"))
    assert LIVE_DB.parent not in workdir.resolve().parents
    seed(workdir / "template.db", args.rows)
    merged: dict = {"base": {}, "policy": {}}
    env_records: dict = {"base": [], "policy": []}
    for run in range(args.runs):
        for side in (("base", "policy") if run % 2 == 0 else ("policy", "base")):
            samples, env_record = one_run(side, prefixes[side], args, workdir, run)
            sampled = [s for phase in env_record["load_priority"].values() for s in phase]
            problems = treatment_problems(side, prefixes[side], sampled, parent_nice)
            if problems:
                refuse(problems)
            env_records[side].append(env_record)
            for k, values in samples.items():
                merged[side].setdefault(k, []).extend(values)
            print(f"run {run} {side}: put n={len(samples['put'])} "
                  f"loadavg={env_record['after']['loadavg']:.1f}", file=sys.stderr, flush=True)
    result = {"base": summary(merged["base"]), "policy": summary(merged["policy"]),
              "environment": env_records, "argv_prefix": prefixes, "parent_nice": parent_nice,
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
