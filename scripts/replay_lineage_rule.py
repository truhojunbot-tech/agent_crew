"""Read-only #1092 replay. Run with OUTPUT [--home ~/.agent_crew] [--until ISO].

Keep one Python process and at most one local Git child. Never run saved shell,
fetch missing objects, print exceptions containing inputs, or emit payload text.
"""
import argparse
import ast
import bisect
import collections
import datetime as dt
import hashlib
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agent_crew.lineage import Facts, Request, Row, decide, digest
from agent_crew.lineage_human_gate import _receipt_verdicts, _technical_refusal
from agent_crew.role_mapping import provider_family
from agent_crew.task_state import TERMINAL_STATUSES

CREWS = ("athena", "alfred", "agent_crew", "alpha_engine")
NA = "not available"
WINDOW = 30 * 86400
SHA = re.compile("[a-f0-9]{40}")
DEFAULT_END = "2026-12-30T13:57:00+00:00"  # saved refusal corpus, not a moving sample


def timestamp(value):
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def readonly(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def snapshot(path, destination):
    with closing(readonly(path)) as source, closing(sqlite3.connect(destination)) as copy:
        source.backup(copy)
    destination.chmod(0o400)


def request(payload):
    x = payload["context"]
    refs = x.get("supersedes") or []
    if isinstance(refs, dict):
        refs = [refs[k] for k in ("pr_number", "lineage_root_task_id") if refs.get(k)]
    if not isinstance(refs, list):
        refs = [refs]
    finding = x.get("finding")
    if not finding and isinstance(x.get("failure_rca"), dict):
        rca = x["failure_rca"]
        if rca.get("observed") and rca.get("root_cause"):
            finding = [rca["observed"], rca["root_cause"]]
    identity = hashlib.sha256(json.dumps(finding, sort_keys=True).encode()).hexdigest() if finding else ""
    exclusion = _technical_refusal(x, tier3=x.get("risk_tier") == 3) or ""
    return Request(payload["task_id"], x["repo"], int(x["risk_tier"]), x.get("issue"),
                   payload.get("pr_number"), x.get("pr_number"), x.get("prev_task_id"),
                   x.get("lineage_root_task_id"), tuple(refs), identity,
                   automatic="fix_round" in x, prohibited="excluded" if "excluded" in exclusion else "")


class Git:
    """Pin the local target's historical first-parent tip for each observation."""

    def __init__(self, clone):
        self.clone = clone
        self.tips = {}
        self.cache = {}

    def read(self, *args):
        try:
            return subprocess.check_output(
                ["git", "--no-optional-locks", "-C", str(self.clone), *args],
                env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL=""),
                stderr=subprocess.DEVNULL, timeout=15)
        except (OSError, subprocess.SubprocessError):
            return None

    def delta(self, head, branch, at):
        if not isinstance(head, str) or not SHA.fullmatch(head) or not at:
            return None
        if not re.fullmatch(r"[\w./-]+", branch):
            return None
        if branch not in self.tips:
            log = self.read("log", "--first-parent", "--format=%ct %H",
                            "refs/remotes/origin/" + branch, "--")
            self.tips[branch] = sorted((int(t), h.decode()) for t, h in
                                       (line.split() for line in (log or b"").splitlines()))
        tips = self.tips[branch]
        i = bisect.bisect_left(tips, (at,))
        if not i:
            return None
        tip = tips[i-1][1]
        key = (tip, head)
        if key not in self.cache:
            base = self.read("merge-base", tip, head)
            if not base:
                return None
            diff = self.read("diff", "--no-textconv", "--no-ext-diff", "--no-color", "--no-renames",
                             "--full-index", "-U0", base.strip().decode(), head, "--")
            self.cache[key] = digest(diff) if diff is not None else None
        return self.cache[key]


def saved_request(record):
    """Only static, unambiguous JSON. Never interpolate variables or execute a writer."""
    command = record.get("command", "")
    sources = [command]
    for entry in (record.get("disk") or {}).values():
        if entry["mtime"] <= timestamp(record["at"]):
            sources.append(entry["text"])
    for raw in record.get("writers", []):
        try:
            writer = json.loads(raw)
        except ValueError:
            continue
        if isinstance(writer, dict):
            sources.extend(writer.get(key, "") for key in ("command", "content"))
    candidates = {}
    decoder = json.JSONDecoder()
    for source in sources:
        for match in re.finditer(r'\{\s*"(?:task_id|task_type|project|branch|priority|description)"', source):
            try:
                obj, _ = decoder.raw_decode(source[match.start():])
            except ValueError:
                continue
            if obj.get("task_type") == "implement" and obj.get("task_id") and obj.get("context"):
                candidates[json.dumps(obj, sort_keys=True)] = obj
    if not candidates:
        # Accept literal Python dictionaries from heredocs, never calls or expressions.
        for source in sources:
            if len(source) > 100000:
                continue
            for block in re.findall(r"<<['\"]?(\w+)['\"]?[^\n]*\n(.*?)\n\1\b", source, re.DOTALL):
                try:
                    tree = ast.parse(block[1])
                except (SyntaxError, ValueError, RecursionError):
                    continue
                for node in ast.walk(tree):
                    if isinstance(node, ast.Dict):
                        try:
                            obj = ast.literal_eval(node)
                            if obj.get("task_type") == "implement" and obj.get("task_id") and obj.get("context"):
                                candidates[json.dumps(obj, sort_keys=True)] = obj
                        except (TypeError, ValueError, RecursionError):
                            continue
    if len(candidates) == 1:
        return next(iter(candidates.values()))


def cause(answer):
    reasons = re.findall(r'"reason"+\s*:\s*"([\w:]+)', answer.replace("\\", ""))
    for reason in reasons:
        if reason == "POST_FAILED":
            continue
        if reason.startswith("UNKNOWN_LINEAGE"):
            return "independence"
        if "exhausted" in reason:
            return "round limit"
        if "already_used" in reason:
            return "reservation"
        return "grant or other"
    return "unclassified"


def read_rows(path, end):
    with closing(readonly(path)) as db:
        db.row_factory = sqlite3.Row
        rows = [dict(r) for r in db.execute("""
            SELECT task_id, task_type, created_at, context, status, pr_number, receipt_id,
                   status_changed_at, verdict, dispatch_agent, result_posted_at FROM tasks
            WHERE task_type IN ('implement','review','test') AND created_at < ?
            ORDER BY created_at, task_id""", (end,))]
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        opened, finished = {}, {}
        if "authorization_receipts" in tables:
            opened, finished, _ = _receipt_verdicts(db, [(r, None) for r in rows])
        canary = set()
        if "tokenomics_shadow_receipts" in tables:
            canary.update(r[0] for r in db.execute("SELECT task_id FROM tokenomics_shadow_receipts "
                          "WHERE canary_applied=1 AND canary_cea_receipt_id IS NOT NULL"))
    for r in rows:
        x = r["context"] = json.loads(r["context"] or "{}")
        verdicts = finished if r["status"] in TERMINAL_STATUSES else opened
        r["hold"] = verdicts.get(str(r["receipt_id"]), "")
        if r["task_id"] in canary:
            r["hold"] = "canary"
        if _technical_refusal(x, tier3=x.get("risk_tier") == 3) == "owner_gate":
            r["hold"] = "owner"
    return rows


class History:
    """Index typed links in observation order. Only reconstruct selected builds."""

    def __init__(self, clone, default, end):
        self.end = end
        self.git = Git(clone)
        self.default = default
        self.ids = {}
        self.prs = {}
        self.builds = collections.defaultdict(list)
        self.related = collections.defaultdict(set)
        self.roots = collections.defaultdict(set)
        self.takeovers = {}
        self.takeover_builds = set()
        self.first_impl = {}
        self.deltas = {}

    def targets(self, q):
        return {self.prs.get((q.repo, ref)) if isinstance(ref, int) else ref
                for ref in q.supersedes} - {None}

    def add(self, r, in_window):
        x, tid = r["context"], r["task_id"]
        repo = x.get("repo")
        pr = r["pr_number"] or x.get("pr_number")
        previous = self.ids.get(x.get("prev_task_id"), {})
        build = self.prs.get((repo, pr)) or x.get("lineage_root_task_id")
        if not build and previous.get("kind") != "design":
            build = previous.get("build")
        kind = r["task_type"]
        if kind == "review" and r["verdict"] == "approve" and x.get("design_binding"):
            kind = "design"
        parents = set()
        if kind == "implement" and x.get("supersedes") and not self.prs.get((repo, pr)):
            parents = self.targets(request(r))
            build = tid
            self.takeover_builds.add(tid)
            if in_window:
                self.takeovers[tid] = parents
        build = build or tid
        if kind == "implement":
            self.first_impl.setdefault(build, tid)
        if in_window and kind == "implement" and x.get("issue"):
            self.roots[(repo, str(x["issue"]))].add(build)
        if pr:
            self.prs[repo, pr] = build
        self.ids[tid] = r
        r.update(build=build, kind=kind, pr=pr, parents=tuple(parents))
        self.builds[build].append(r)
        for parent in parents:
            self.related[parent].add(build)
            self.related[build].add(parent)

    def changes(self, r):
        tid, x = r["task_id"], r["context"]
        if tid not in self.deltas:
            branch = x.get("base_branch") or self.default
            before = x.get("admission_head_sha") or x.get("worktree_base_sha")
            after = x.get("result_commit")
            self.deltas[tid] = (self.git.delta(before, branch, r["created_at"]),
                                self.git.delta(after, branch, r["status_changed_at"]))
        return self.deltas[tid]

    def row(self, r, at):
        x, tid = r["context"], r["task_id"]
        end = r["status_changed_at"]
        finished = r["status"] in TERMINAL_STATUSES
        if r["kind"] == "implement" and r["status"] == "needs_human":
            posted = r.get("result_posted_at")
            finished = posted is not None and posted <= at
        done = end is not None and end <= at and finished
        if not end and r["status"] in TERMINAL_STATUSES and r["kind"] == "implement":
            raise ValueError("unknown end")
        row = Row(tid, r["build"], x.get("repo"), r["pr"], kind=r["kind"],
                  parents=r["parents"], prev=x.get("prev_task_id"), hold=r["hold"],
                  end=end if done else None, active=not done)
        if row.kind != "implement":
            return replace(row, head=x.get("reviewed_sha") or x.get("expected_head_sha"),
                           adverse=done and (r["verdict"] in ("request_changes", "fail")
                                             or row.kind == "test" and r["status"] == "failed"))
        if not done:
            return row
        before, after = self.changes(r)
        # Counterfactual starts for declared takeovers only. Ordinary rule-1
        # chains retain their original step-zero mapping. Missing pairs make
        # the entire comparison unavailable in evaluate().
        step = None
        if r["build"] in self.takeover_builds:
            step = 3
            for earlier in self.builds[r["build"]]:
                if earlier is r:
                    break
                if earlier["kind"] == "implement":
                    old, new = self.changes(earlier)
                    if old and new and old != new:
                        step += 1
        exclusion = _technical_refusal(x, tier3=x.get("risk_tier") == 3) or ""
        return replace(row, step=step, before=before, after=after, head=x.get("result_commit"),
                       prohibited="excluded" if "excluded" in exclusion else "",
                       start_head=x.get("admission_head_sha") or x.get("worktree_base_sha"),
                       family=provider_family(r["dispatch_agent"]))

    def evaluate(self, payload, at, stored):
        x = payload["context"]
        # tasks.pr_number is a result, often assigned long after enqueue.
        q = request(dict(payload, pr_number=None) if stored else payload)
        builds = self.targets(q) | {
            self.ids.get(q.root, {}).get("build", q.root),
            self.prs.get((q.repo, q.pr or q.context_pr)),
            self.ids.get(q.prev, {}).get("build"),
        } - {None}
        pending = list(builds)
        while pending:
            linked = self.related[pending.pop()] - builds
            pending.extend(linked)
            builds.update(linked)
        rows = [self.row(r, at) for b in sorted(builds) for r in self.builds[b]]
        if any(r.kind == "implement" and not r.active and (not r.before or not r.after) for r in rows):
            return None, "missing history commit", None
        if stored and (not payload["status_changed_at"] or payload["status_changed_at"] > self.end
                       or not all(self.changes(payload))):
            return None, "missing commit or base", None
        rounds = sum(r.kind == "implement" and r.before != r.after and
                     (r.id != self.first_impl[r.build] or bool(r.parents)) for r in rows)
        grant = x.get("fix_round_grant")
        if (not stored and x.get("admission_head_sha") and
                self.git.delta(x["admission_head_sha"], x.get("base_branch") or self.default, at) is None):
            return None, "missing request commit", None
        request_hold = "owner" if _technical_refusal(x, tier3=q.risk == 3) == "owner_gate" else ""
        facts = Facts(at, head=x.get("admission_head_sha") or x.get("worktree_base_sha"),
                      hold=request_hold, limits=(grant,) if type(grant) is int else ())
        answer = decide(q, rows, facts)
        if answer.code in ("unknown_reference", "not_authorized"):
            return None, "missing reference or poster proof", rounds
        if answer.code:
            block = answer.block if answer.block in self.ids else ""
            if answer.code == "held" and block and any(r.id == block and r.hold for r in rows):
                return False, f"held (receipt, owner or canary) on {block}", rounds
            return False, answer.code + (f" on {block}" if block else ""), rounds
        return True, f"step {answer.step}", rounds

    def fit(self):
        depth = collections.Counter()
        changes = collections.Counter()
        for root, parents in self.takeovers.items():
            seen, pending = {root}, set(parents)
            while pending:
                parent = pending.pop()
                seen.add(parent)
                pending.update(self.takeovers.get(parent, set()) - seen)
            known = parents and all(b in self.builds and self.builds[b] for b in seen)
            depth[sum(bool(self.takeovers.get(b)) for b in seen) if known else NA] += 1
            fixes = [r for r in self.builds[root] if r["kind"] == "implement"]
            pairs = [self.changes(r) for r in fixes]
            if not pairs or not all(all(pair) for pair in pairs):
                changes[NA] += 1
            else:
                changes[sum(a != b for a, b in pairs)] += 1
        return {"changed_per_takeover": dict(changes), "takeover_depth": dict(depth)}


def replay(path, clone, saved, end):
    start = end - WINDOW
    history = History(clone, "master" if path.parent.name == "alfred" else "main", end)
    result = {"same": 0, "newly_refused": 0, "newly_admitted": 0, "not_available": 0, "rebuilt": 0, "rows": []}
    events = [(r["created_at"], True, r) for r in read_rows(path, end)]
    for item in saved:
        events.append((timestamp(item["at"]) if item.get("at") else 0, False, item))
    for at, stored, item in sorted(events, key=lambda e: e[0]):
        if stored and (at < start or item["task_type"] != "implement"):
            history.add(item, at >= start)
            continue
        payload = item if stored else None
        admitted, reason, rounds = None, "missing payload or timestamp", None
        group = "implement" if stored else "refused"
        whole = "admitted" if stored else NA
        try:
            answer = item.get("answer", "").replace(chr(92), "")
            if (not stored and start <= at < end and answer.count("LINEAGE_HUMAN_GATE") == 1
                    and re.search(r'"error"\s*:\s*"LINEAGE_HUMAN_GATE"', answer)
                    and len(re.findall(r'"reason"\s*:\s*"POST_FAILED"', answer)) <= 1):
                payload = saved_request(item)
                if payload:
                    whole = "refused"
            if payload:
                admitted, reason, rounds = history.evaluate(payload, at, stored)
        except (ValueError, TypeError, KeyError, AttributeError):
            reason = "incomplete typed facts"
        if stored:
            history.add(item, True)
        if admitted is None:
            outcome = "not_available"
        else:
            result["rebuilt"] += 1
            outcome = "same" if stored == admitted else "newly_refused" if stored else "newly_admitted"
        result[outcome] += 1
        # Output only database IDs and opaque corpus row numbers. No user text.
        identifier = item["task_id"] if stored else f"saved-{item.get('number', 0)}"
        result["rows"].append({"id": identifier, "group": group, "outcome": outcome, "reason": reason,
                                   "whole_enqueue": whole, "new_whole_enqueue": NA, "rounds": rounds,
                                   "cause": cause(item.get("answer", "")) if not stored else ""})
    result.update(history.fit())
    result["admitted_by_cause"] = dict(collections.Counter(
        r["cause"] for r in result["rows"] if r["outcome"] == "newly_admitted"))
    result["roots"] = [len(v) for v in history.roots.values()]
    result["p95"] = percentile(result["roots"])
    result["groups"] = {g: dict(collections.Counter(r["outcome"] for r in result["rows"]
                                                   if r["group"] == g)) for g in ("implement", "refused")}
    return result


def percentile(values):
    return sorted(values)[math.ceil(.95 * len(values))-1] if values else NA


def write_report(results, output, *, excluded=0, until=DEFAULT_END):
    output.mkdir(parents=True, exist_ok=True)
    overall = percentile([n for result in results.values() for n in result["roots"]])
    lines = ["| Crew | Rows | Same | Newly refused | Newly admitted | Rebuilt | Not available | Roots p95 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, result in results.items():
        lines.append(f"| {name} | {len(result['rows'])} | {result['same']} | {result['newly_refused']} "
                     f"| {result['newly_admitted']} | {result['rebuilt']} | {result['not_available']} "
                     f"| {result['p95']} |")
    lines += ["", f"30 days ending {until}. {excluded} saved commands outside the four crews or unidentified.",
              f"Across crews the nearest-rank p95 is {overall} roots per issue.",
              ("Rebuilt overlaps compared rows. Missing evidence never counts as agreement. "
              "Stored tasks show the original enqueue. No new whole enqueue was attempted."),
              ("The local target tip is reconstructed at each observation. No unverified landing "
              "resets steps. Historical receipt states may reflect later changes."),
              "Declared takeovers start at step 3 in this reconstruction. Each changed attempt advances one step.",
              ("Takeovers fit steps 3–6 at up to four changes. Depth fits at up to two. "
              "Histograms below show counts by value, excluding unknowns from conclusions.")]
    for name, result in results.items():
        rows = result["rows"]
        admitted = [r for r in rows if r["outcome"] == "newly_admitted"]
        causes = result["admitted_by_cause"]

        def excess(key, limit, result=result):
            values = result[key]
            above = sum(count for value, count in values.items() if value != NA and int(value) > limit)
            known = sum(values.values()) - values.get(NA, 0)
            return f"{above} of {known} measurable cases exceed the limit"

        lines += ["", "### " + name, "", f"Groups {result['groups']}",
                  f"\nStarting at step 3 gives four changes. {excess('changed_per_takeover', 4)}.",
                  f"\nAt most two takeovers. {excess('takeover_depth', 2)}.",
                  f"\nChanges per declared takeover {result['changed_per_takeover']}",
                  f"\nTakeover depth {result['takeover_depth']}",
                  f"\nNewly admitted by cause {dict(causes)}", "", "Newly admitted with 6+ changed fixes", ""]
        lines.extend([f"- `{r['id']}` ({r['rounds']})" for r in admitted if r["rounds"] >= 6] or ["None."])
        lines += ["", "Newly refused", ""]
        lines.extend(f"- `{r['id']}` — {r['reason']}" for r in rows if r["outcome"] == "newly_refused")
    (output / "lineage.json").write_text(json.dumps(results, indent=2) + "\n")
    (output / "lineage.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--home", type=Path, default=Path.home()/".agent_crew")
    parser.add_argument("--until", default=DEFAULT_END)
    args = parser.parse_args()
    saved = collections.defaultdict(list)
    with (args.home/"replay_payloads_1092/refused.jsonl").open() as source:
        for i, line in enumerate(source, 1):
            item = json.loads(line)
            project = re.search(r"--project[= ]+([\w-]+)", item.get("command", ""))
            name = project[1] if project else item.get("project_dir", "").split("-instances-")[-1]
            name = {"agent-crew": "agent_crew", "athena-ops": "athena",
                    "-home-truhojun-work-alpha-engine": "alpha_engine",
                    "-home-truhojun-alfred": "alfred"}.get(name, name)
            saved[name if name in CREWS else "other"].append(dict(item, number=i))
    results = {}
    for name in CREWS:
        print(f"Replaying {name}", flush=True)
        with TemporaryDirectory() as folder:
            path = Path(folder)/name/"tasks.db"
            path.parent.mkdir()
            snapshot(args.home/name/"tasks.db", path)
            results[name] = replay(path, args.home/"worktrees"/name/"codex",
                                   saved[name], timestamp(args.until))
    write_report(results, args.output, excluded=len(saved["other"]), until=args.until)
    print(f"Out of scope or unidentified saved commands: {len(saved['other'])}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, sqlite3.Error, KeyError, ValueError, TypeError, AttributeError) as exc:
        sys.exit(f"Replay failed ({type(exc).__name__})")
