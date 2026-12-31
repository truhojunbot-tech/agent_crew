"""Durable observations of admission. Only the existing gate can admit or refuse."""
import contextlib
import contextvars
import fcntl
import functools
import json
import logging
import os
import re
import sqlite3
import subprocess
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from agent_crew import lineage_reader as reader
from agent_crew.lineage import Landing
from agent_crew.role_mapping import provider_family

log = logging.getLogger(__name__)
wire = contextvars.ContextVar("lineage_wire", default=None)
attempt = contextvars.ContextVar("lineage_attempt", default=None)
TIMEOUT = 5
_index_lock = threading.Lock()


def schema(db):
    db.execute("CREATE TABLE IF NOT EXISTS lineage_derived(task_id TEXT PRIMARY KEY, head TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS lineage_moments(task_id TEXT, at REAL, kind TEXT, data TEXT)")
    db.execute("""CREATE TABLE IF NOT EXISTS lineage_facts(
        task_id TEXT PRIMARY KEY, admission TEXT, dispatch TEXT, finish TEXT, decision TEXT)""")
    db.execute("""CREATE TABLE IF NOT EXISTS lineage_shadow(
        id TEXT PRIMARY KEY, at REAL, task_id TEXT, old TEXT, request TEXT, answer TEXT, duration REAL)""")


def safe(fn):
    @functools.wraps(fn)
    def guarded(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - observations cannot veto a gate answer
            log.warning("lineage %s unavailable (%s)", fn.__name__, type(exc).__name__)
    return guarded


def enabled():
    return os.getenv("AGENT_CREW_LINEAGE_SHADOW", "").lower() in ("1", "true", "on")


@safe
def peer(scope):
    if (scope.get("client") or [None])[0] != "127.0.0.1":
        return
    src, dst = scope["client"][1], scope["server"][1]
    data = subprocess.check_output(["ss", "-Hntp", "src", f"127.0.0.1:{src}", "dst",
                                    f"127.0.0.1:{dst}"], timeout=.15)
    pid, = re.findall(rb"pid=(\d+)", data)
    return int(pid)


@safe
def poster(project, pid):
    from agent_crew.lineage_human_gate import lineage_authorizers
    if not pid:
        return
    owner, = lineage_authorizers(project)
    directory = Path(os.environ["AGENT_CREW_CEA_SNAPSHOT_PATH"]).expanduser().parent
    bots = json.loads((directory / "bot_inventory.json").read_text())["bots"]
    session, = [b["session"] for b in bots if b["name"] == owner and b.get("retained", True)]
    panes = subprocess.check_output(["tmux", "list-panes", "-a", "-F",
        "#{pane_pid} #{session_name}:#{window_index}.#{pane_index}"], text=True, timeout=.2)
    targets = dict(line.split(" ", 1) for line in panes.splitlines())
    for _ in range(64):
        if str(pid) in targets:
            name = targets[str(pid)]
            return {"poster": name, "coordinator": name == f"{session}:0.0"}
        if pid <= 1:
            break
        pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
    return {"poster": "unknown", "coordinator": False}


def checkout(path, project):
    root = Path(path).resolve().parent
    state = root / "state.json"
    data = json.loads(state.read_text()) if state.exists() else {}
    trees = data.get("worktrees", {})
    return Path(trees.get("codex") or data.get("repo_path") or next(iter(trees.values()),
                root.parent / "worktrees" / root.name / "codex"))


def default_base(project):
    return "master" if project in ("alfred", "apify-forge", "claude_autonomous_trader") else "main"


@safe
def observe(path, project, branch, x, moment, pinned=None, agent=None, pr=None):
    git = reader.Git(checkout(path, project))
    base = x.get("base_branch") or default_base(project)
    refs = {}
    if git.clone.is_dir():
        raw = git.read("for-each-ref", "--format=%(objectname) %(refname:strip=3)", "refs/remotes/origin")
        if raw is not None:
            refs = dict(line.split(" ", 1)[::-1] for line in raw.decode().splitlines())
    tip = refs.get(base)
    head = pinned or refs.get(branch)
    if not head and moment != "end" and not pr:
        head = tip
    head = head if reader.SHA.fullmatch(head or "") and git.read("cat-file", "-e", head + "^{commit}") == b"" else None
    values = {"repo": git.repository() if git.clone.is_dir() else None, "base": base, "tip": tip, "head": head}
    if moment != "admission":
        values["digest"] = git.delta_at(head, tip)
    if moment == "dispatch":
        values["family"] = provider_family(agent) or None
    if moment == "end" and (x.get("reviewed_sha") or x.get("expected_head_sha")):
        values["design_only"] = git.design_only(head, tip)
    return values


@safe
def prepare(db, path, tid, moment="end", agent=None, result=None, patch=None):
    row = db.execute("SELECT task_type,project,branch,context,pr_number FROM tasks WHERE task_id=?", (tid,)).fetchone()
    if not row or row[0] == "discuss":
        return
    kind, project, branch, context, pr = row
    x = {**json.loads(context), **(patch or {})}
    pinned = x.get("reviewed_sha") or x.get("expected_head_sha") if kind != "implement" else None
    if moment == "dispatch":
        pinned = pinned or x.get("worktree_base_sha")
    elif result:
        pinned = pinned or result.commit
        branch, pr = result.branch or branch, result.pr_number or pr
    values = observe(path, project, branch, x, moment, pinned, agent, pr) or {}
    if moment == "end" and kind == "review":
        values.setdefault("design_only", None)
    return dict(values, pr=pr or x.get("pr_number"))


@safe
def store(db, tid, values, at, moment="finish"):
    row = db.execute("SELECT task_type,dispatched_at,status,verdict,pr_number FROM tasks WHERE task_id=?",
                     (tid,)).fetchone()
    if not row or row[0] == "discuss":
        return
    data = dict.fromkeys(("repo", "base", "tip", "head", "digest"))
    data.update(values or {})
    if moment == "dispatch":
        data.setdefault("family", None)
        data.update(at=at, started=True)
    else:
        if row[2] not in ("completed", "failed", "timed_out", "cancelled", "needs_human"):
            return
        data.update(end=at, status=row[2], verdict=row[3], pr=row[4] or data.get("pr"), started=row[1] is not None)
    data["missing"] = [k for k, v in data.items() if v is None and k != "verdict"]
    db.execute("INSERT INTO lineage_moments VALUES (?,?,?,?)", (tid, time.time(), moment, json.dumps(data)))
    db.execute(f"""INSERT INTO lineage_facts(task_id,{moment}) VALUES (?,?)
                ON CONFLICT(task_id) DO UPDATE SET {moment}=excluded.{moment}""", (tid, json.dumps(data)))


def envelope(path, payload, project):
    http = wire.get() or {}
    x = payload["context"] if isinstance(payload.get("context"), dict) else {}
    pr = payload.get("pr_number") or x.get("pr_number")
    proof = observe(path, project, payload.get("branch"), x, "admission", pr=pr) or {}
    proof["start"] = proof.get("head")
    if not pr:
        proof.pop("head", None)
    proof.update(poster(project, http.get("pid")) or {"poster": "unknown", "coordinator": None})
    return dict(payload, project=project, proof=proof, automatic=False, id=uuid.uuid4().hex,
                shadow=enabled(), created_at=time.time())


@safe
def begin(queue, task):
    data = envelope(queue.db_path, asdict(task), queue.declared_project or task.project or queue.queue_project)
    attempt.set(data)
    if wire.get() is not None:
        wire.get()["data"] = data
    return data


@safe
def bind_receipt(receipt):
    data = attempt.get()
    if not data or receipt["task_id"] != data["task_id"]:
        return
    if reader.server_receipt(receipt) and receipt["caller_provenance"] == "cascade":
        data["automatic"] = True
        data["proof"].update(poster="crew", coordinator=False)


@safe
def evidence(data, states):
    if not data or "landings" in data:
        return
    proof = data["proof"]
    data["landings"] = []
    for key, v in states.items():
        if not isinstance(key, tuple) or len(key) != 2 or not isinstance(v, dict) or key[0] != proof.get("repo") or type(key[1]) is not int:
            continue
        if v.get("landed_at") and v.get("base_branch") == proof.get("base"):
            data["landings"].append([key[1], v["landed_at"]])
        if v.get("state") in ("open", "closed", "merged"):
            proof.setdefault("exists", []).append(key[1])
            if key[1] == (data.get("pr_number") or data["context"].get("pr_number")):
                proof["open_pr"] = v["state"] == "open"


@safe
def admit(db, task, data, head, states, parked):
    if not data or task.task_type == "discuss":
        return
    data["created_at"] = db.execute("SELECT created_at FROM tasks WHERE task_id=?", (task.task_id,)).fetchone()[0]
    proof = data["proof"]
    if head:
        proof["head"] = proof["start"] = head
    evidence(data, states)
    data["missing"] = [k for k in ("repo", "tip", "start", "coordinator") if proof.get(k) is None]
    data["old"] = "held" if parked else "admitted"
    db.execute("INSERT INTO lineage_facts(task_id,admission) VALUES (?,?)", (task.task_id, json.dumps(data)))
    if parked:
        store(db, task.task_id, None, data["created_at"])


@safe
def refused(path, payload, reason, data=None):
    if not enabled() or not isinstance(payload, dict) or payload.get("task_type") != "implement":
        return
    from agent_crew.memory_capture import _redact
    if not data:
        data = envelope(path, payload, Path(path).parent.name)
    data = _redact(data)
    data.update(old=reason, request=_redact(payload), created_at=time.time())
    data["context"] = data["request"].get("context", {})
    data.setdefault("task_id", "unknown")
    # A refusal has no task transaction. Spool before sending, even with SQLite locked.
    file = Path(f"{path}.lineage-{data['id']}")
    with open(file.with_suffix(".tmp-" + data["id"]), "x", opener=lambda p, f: os.open(p, f, 0o600)) as out:
        json.dump(data, out)
    os.replace(out.name, file)
    if wire.get() is not None:
        wire.get()["data"] = data


def watch(fn):
    @functools.wraps(fn)
    def wrapped(queue, task, *args, **kw):
        if task.task_type == "discuss" or attempt.get() is not None:
            return fn(queue, task, *args, **kw)
        token = attempt.set(None)
        data = begin(queue, task)
        try:
            return fn(queue, task, *args, **kw)
        except Exception as exc:
            if wire.get() is None and data:
                refused(queue.db_path, asdict(task), type(exc).__name__, data)
            raise
        finally:
            attempt.reset(token)
            if wire.get() is None and task.task_type == "implement" and data:
                wake(queue.db_path, data["id"])
    return wrapped


@functools.lru_cache(maxsize=8)
def legacy(path, inode, project):
    """Index pre-migration links once. Fetch mutable outcomes separately, as of the request."""
    links = {}
    ownership = {}
    with contextlib.closing(sqlite3.connect(path)) as db:
        for tid, created, branch, pr, x, kind, finished in db.execute("""SELECT task_id,created_at,branch,
                pr_number,context,task_type,coalesce(nullif(status_changed_at,0),result_posted_at)
                FROM tasks t NOT INDEXED WHERE project=? AND task_type!='discuss' AND NOT EXISTS
                (SELECT 1 FROM lineage_facts WHERE task_id=t.task_id AND admission IS NOT NULL)""", (project,)):
            with contextlib.suppress(ValueError, TypeError, AttributeError):
                ctx = json.loads(x)
                if kind == "implement":
                    ownership[tid] = (created, branch, finished, ctx.get("result_commit"))
                q = reader.request({"task_id": tid, "context": ctx})
                links[tid] = (created, branch, pr, q)
    return links, ownership


def relevant(path, db, data):
    project, at = data["project"], data["created_at"]
    # A timed-out cold scan can still be filling the cache. Never start a duplicate.
    with _index_lock:
        index, ownership = legacy(path, os.stat(path).st_ino, project)
    links = index.copy()
    facts = {}
    moments = {(tid, kind): value for tid, kind, value in db.execute(
        "SELECT task_id,kind,data FROM lineage_moments WHERE at<? ORDER BY rowid", (at,))}
    for tid, adm, decision in db.execute("SELECT task_id,admission,decision FROM lineage_facts"):
        a, d, e, answer = (json.loads(x) if x else None for x in
                           (adm, moments.get((tid, "dispatch")), moments.get((tid, "finish")), decision))
        if a and a["project"] == project and a["created_at"] < at:
            with contextlib.suppress(ValueError, TypeError, AttributeError):
                links[tid] = (a["created_at"], a["branch"], (e or {}).get("pr"), reader.request(a))
        if tid in links:
            facts[tid] = (a, d, e, answer)
    q = reader.request(data)
    names = {q.root, q.prev, q.pr, q.other_pr, *q.names} - {None}
    issue = q.issue if not (q.automatic or q.root or q.names or any(
        created < at and (q.pr or q.other_pr) in (other.pr, other.other_pr) and (q.pr or q.other_pr)
        for created, _, _, other in links.values())) else None
    selected = set()
    # Close over links in both directions, including PRs attached at result.
    while True:
        count = len(selected)
        for tid, (created, branch, pr, other) in links.items():
            if created >= at or tid in selected:
                continue
            refs = {tid, pr, other.pr, other.other_pr, other.prev, other.root, *other.names} - {None}
            if names & refs or (issue and str(issue) == str(other.issue)):
                selected.add(tid)
                names.update(refs)
        if count == len(selected):
            break
    rows = reader.read_rows(db, at, list(selected))
    for r in rows:
        a, d, e, decision = facts.get(r["task_id"], (None,) * 4)
        if not a and not d and not e:
            continue
        if a:
            r.update(context=dict(a["context"]), proof=a["proof"],
                     pr_number=None, status="pending", status_changed_at=None, result_posted_at=None,
                     verdict=None, dispatch_agent=None, dispatched_at=None, decision=decision)
            if a.get("pr_number"):
                r["context"]["pr_number"] = a["pr_number"]
        if d and d["at"] < at:
            r.update(dispatch=d, dispatched_at=d["at"], dispatch_agent=d["family"])
        if e and e["end"] < at:
            r.update(finish=e, status=e["status"], status_changed_at=e["end"], result_posted_at=e["end"],
                     verdict=e.get("verdict"), pr_number=e["pr"])
            if "design_only" in e:
                r["design_only"] = e["design_only"]
    return rows, ownership


def derive(git, r, links):
    """Only a unique first-parent advance from the recorded start in an exclusive interval."""
    x, branch, end = r["context"], r["branch"], reader.ended(r)
    before = x.get("worktree_base_sha") or x.get("admission_head_sha")
    since = r.get("dispatched_at") or r.get("claimed_at")
    if not (branch and before and since and since < end and (x.get("pr_number") or r["pr_number"])):
        return
    if branch in ("main", "master", x.get("base_branch")):
        return
    if not re.fullmatch(r"[\w./-]+", branch):
        return
    raw = git.read("log", "--first-parent", "-2", f"--before=@{int(end)}",
                   "--format=%ct %H", "refs/remotes/origin/" + branch, "--")
    if not raw:
        return
    log = [(int(t), h.decode()) for t, h in (line.split() for line in raw.splitlines())]
    stamp, head = log[0]
    if stamp >= end or len(log) < 2 or log[1][0] >= since:
        return
    for tid, (when, b, until, pushed) in links.items():
        if tid != r["task_id"] and when <= end and ((pushed == head and stamp >= since) or
                (b == branch and (not until or until >= since))):
            return
    if (stamp >= since and log[1][1] == before) or (stamp < since and head == before):
        return head


@functools.lru_cache(maxsize=8)
def historical_git(clone):
    git = reader.Git(clone)
    for name in ("independent", "conflict", "design_only"):
        setattr(git, name, functools.lru_cache(maxsize=2048)(getattr(git, name)))
    return git


def recover_heads(git, rows, links, at):
    derived = {}
    for r in rows:
        end = reader.ended(r)
        if (r["task_type"] == "implement" and r["status"] in ("cancelled", "failed", "timed_out")
                and end and end < at and not r.get("finish") and not r["context"].get("result_commit")
                and not r.get("result_commit") and "derived" not in r and reader.started(r, at)):
            head = derive(git, r, links)
            r["result_commit"] = head
            derived[r["task_id"]] = head
    return derived


def backfill(path, project):
    """Optional bulk pass over old rows. Normal admission recovers relevant rows lazily."""
    with path.open("rb") as lock, contextlib.closing(sqlite3.connect(path)) as db:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ids = [tid for tid, in db.execute("""SELECT task_id FROM tasks WHERE project=?
            AND task_type='implement' AND status IN ('failed','cancelled','timed_out')
            AND task_id NOT IN (SELECT task_id FROM lineage_facts)
            AND task_id NOT IN (SELECT task_id FROM lineage_derived)""", (project,))]
        if not ids:
            return 0, 0
        at = time.time()
        _, links = legacy(path, path.stat().st_ino, project)
        values = recover_heads(reader.Git(checkout(path, project)), reader.read_rows(db, at, ids), links, at)
        with db:
            db.executemany("INSERT OR IGNORE INTO lineage_derived VALUES (?,?)", values.items())
        return len(values), sum(bool(v) for v in values.values())


def evaluate(path, data):
    at, project = data["created_at"], data["project"]
    with contextlib.closing(sqlite3.connect(path, timeout=.2)) as db:
        db.execute("BEGIN")
        rows, links = relevant(path, db, data)
    events = tuple(Landing(n, t) for n, t in data.get("landings", ()))
    h = reader.History(checkout(path, project), default_base(project), at, repo=data["proof"].get("repo"),
                       landings=events or None)
    h.known_merges = False  # A partial set of verified landings never proves absence.
    h.git = historical_git(h.git.clone)
    derived = recover_heads(h.git, rows, links, at)
    for r in rows:
        h.add(r)
    answer = asdict(h.ask(data, stored=data["old"] == "admitted"))
    return answer, derived


def process(db, path, data, spool=None):
    tid, at = data["task_id"], data["created_at"]
    if spool and db.execute("SELECT 1 FROM lineage_shadow WHERE id=?", (data["id"],)).fetchone():
        return
    start = time.monotonic()
    result = []

    def compute():
        try:
            result.append(evaluate(path, data))
        except Exception as exc:  # noqa: BLE001 - observations cannot veto a gate answer
            result.append(({"error": type(exc).__name__}, {}))

    worker = threading.Thread(target=compute, daemon=True)
    worker.start()
    worker.join(TIMEOUT)
    answer, derived = result[0] if result else ({"error": "timeout"}, {})
    duration = time.monotonic() - start
    if "error" in answer and isinstance(data.get("context"), dict):
        unrelated = data["context"].get("unrelated_prs")
        if isinstance(unrelated, list):
            answer["unrelated"] = [(n, data["proof"]["poster"]) for n in unrelated]
    with db:
        for key, head in derived.items():
            db.execute("INSERT OR IGNORE INTO lineage_derived VALUES (?,?)", (key, head))
        if not spool:
            db.execute("UPDATE lineage_facts SET decision=? WHERE task_id=?", (json.dumps(answer), tid))
        if data["shadow"]:
            db.execute("INSERT OR IGNORE INTO lineage_shadow VALUES (?,?,?,?,?,?,?)",
                       (data["id"], at, tid, json.dumps(data["old"]), json.dumps(data),
                        json.dumps(answer), duration))


def drain(path, only=None):
    path = Path(path)
    with path.open("rb") as lock, contextlib.closing(sqlite3.connect(path, timeout=10)) as db:
        fcntl.flock(lock, fcntl.LOCK_EX)
        jobs = [(json.loads(a), None) for a, in db.execute(
            "SELECT admission FROM lineage_facts WHERE decision IS NULL AND "
            "json_extract(admission,'$.task_type')='implement'")]
        jobs.extend((json.loads(p.read_text()), p) for p in path.parent.glob(path.name + ".lineage-*"))
        for data, spool in sorted(jobs, key=lambda item: item[0]["created_at"]):
            if only and data["id"] != only:
                continue
            process(db, path, data, spool)
            if spool:
                spool.unlink(missing_ok=True)


@safe
def wake(path, only=None):
    enabled() and threading.Thread(target=safe(drain), args=(path, only), daemon=True).start()


@safe
def recover(path):
    with contextlib.closing(sqlite3.connect(path)) as db:
        if enabled() and db.execute("SELECT 1 FROM lineage_facts WHERE decision IS NULL AND "
                      "json_extract(admission,'$.task_type')='implement' LIMIT 1").fetchone() or any(
                Path(path).parent.glob(Path(path).name + ".lineage-*")):
            wake(path)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=backfill.__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("project")
    args = parser.parse_args()
    checked, found = backfill(args.database, args.project)
    print(f"checked {checked}, derived {found}, missing {checked - found}")
