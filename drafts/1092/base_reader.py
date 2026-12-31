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
import heapq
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
from agent_crew.lineage import (
    Facts,
    Landing,
    Request,
    Row,
    decide,
    digest,
    linked_builds,
    periods,
)
from agent_crew.lineage_human_gate import (
    _is_cleared_human_gate_state,
    _is_live_human_gate_state,
    _strict_json,
    _technical_refusal,
)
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


def canonical(finding):
    if not finding:
        return ""
    if isinstance(finding, list) and len(finding) == 1:
        finding = finding[0]
    return hashlib.sha256(json.dumps(finding, sort_keys=True).encode()).hexdigest()


class MissingFact(ValueError):
    """Only field names and stored IDs may enter the report."""

    def __init__(self, field, tid=None):
        super().__init__(f"missing or invalid {field}" + (f" on {tid}" if tid else ""))
        self.tid = tid


def request(payload, repo=None):
    x = payload["context"]
    if not isinstance(x, dict):
        raise MissingFact("context")
    if not isinstance(payload.get("task_id"), str):
        raise MissingFact("task_id")
    if x.get("eligible_families") is not None and not isinstance(x["eligible_families"], (list, tuple)):
        raise MissingFact("eligible_families")
    for key in ("prev_task_id", "lineage_root_task_id", "repo", "admission_head_sha"):
        if x.get(key) is not None and not isinstance(x[key], str):
            raise MissingFact(key)
    for source in (payload, x):
        if source.get("pr_number") is not None and type(source["pr_number"]) is not int:
            raise MissingFact("pr_number")
    refs = x.get("supersedes") or []
    if isinstance(refs, dict):
        refs = [refs[k] for k in ("pr_number", "lineage_root_task_id") if refs.get(k)]
    if not isinstance(refs, list):
        refs = [refs]
    if any(type(ref) not in (int, str) for ref in refs):
        raise MissingFact("supersedes")
    finding = x.get("finding")
    if not finding:
        for source in (x, x.get("technical_extra_round")):
            rca = source.get("failure_rca") if isinstance(source, dict) else None
            if isinstance(rca, dict) and rca.get("observed") and rca.get("root_cause"):
                finding = [rca["observed"], rca["root_cause"]]
                break
    identity = canonical(finding)
    exclusion = _technical_refusal(x, tier3=x.get("risk_tier") == 3) or ""
    if not (payload.get("pr_number") or x.get("pr_number")):
        repo = x.get("repo")
    return Request(payload["task_id"], repo, x["risk_tier"], x.get("issue"),
                   payload.get("pr_number"), x.get("pr_number"), x.get("prev_task_id"),
                   x.get("lineage_root_task_id"), tuple(refs), identity,
                   automatic=payload.get("automatic") is True, prohibited="excluded" if "excluded" in exclusion else "")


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

    def repository(self):
        remote = self.read("remote", "get-url", "origin")
        match = re.search(rb"github[.]com[:/]([\w.-]+/[\w.-]+)$", (remote or b"").strip())
        return match[1].decode().removesuffix(".git") if match else None

    def tip(self, branch, at):
        if not at:
            return None
        if not re.fullmatch(r"[\w./-]+", branch):
            return None
        if branch not in self.tips:
            log = self.read("log", "--first-parent", "--format=%ct %H",
                            "refs/remotes/origin/" + branch, "--")
            # First-parent order resolves equal commit seconds. A newer
            # descendant cannot be available earlier than its parent.
            ordered = []
            for line in reversed((log or b"").splitlines()):
                t, h = line.split()
                ordered.append((max(int(t), ordered[-1][0] if ordered else 0), h.decode()))
            self.tips[branch] = ordered
        tips = self.tips[branch]
        i = bisect.bisect_left(tips, (at,))
        if not i:
            return None
        return tips[i-1][1]

    def conflict(self, head, tip):
        if not all(SHA.fullmatch(h or "") for h in (head, tip)):
            return None
        objects = self.read("rev-parse", "--git-path", "objects")
        if not objects:
            return None
        # Modern merge-tree writes objects. Isolate those writes from the clone.
        with TemporaryDirectory() as tmp:
            env = dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="",
                       GIT_OBJECT_DIRECTORY=tmp,
                       GIT_ALTERNATE_OBJECT_DIRECTORIES=str((self.clone/objects.decode().strip()).resolve()))
            try:
                result = subprocess.run(
                    ["git", "--no-optional-locks", "-C", str(self.clone), "merge-tree",
                     "--write-tree", head, tip], check=False, env=env, timeout=15,
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            except (OSError, subprocess.SubprocessError):
                return None
        if result.returncode in (0, 1) and re.match(rb"^[0-9a-f]{40}\n", result.stdout):
            return result.returncode == 1
        if result.returncode not in (128, 129):
            return None
        # Git < 2.38. Accept only explicit three-way conflict markers.
        base = self.read("merge-base", "--all", head, tip)
        if not base or len(base.splitlines()) != 1:
            return None
        trial = self.read("merge-tree", base.strip().decode(), head, tip)
        if trial is None:
            return None
        if re.search(rb"(?m)^\+<<<<<<< \.our$[\s\S]*^\+=======$[\s\S]*^\+>>>>>>> \.their$", trial):
            return True
        return None if b"changed in both" in trial else False

    def contains(self, head, commit):
        if not all(SHA.fullmatch(h or "") for h in (head, commit)):
            return None
        base = self.read("merge-base", head, commit)
        return base.strip().decode() == commit if base else None

    def independent(self, branch, start, earlier_branch, earlier, tip):
        if not all((branch, start, earlier_branch, earlier, tip)):
            return None
        if branch == earlier_branch or start == earlier:
            return False
        if not all(SHA.fullmatch(h) for h in (start, earlier, tip)):
            return None
        # Earlier commits not already in the base or starting history.
        own = self.read("rev-list", earlier, "--not", tip, "--")
        missing = self.read("rev-list", earlier, "--not", tip, start, "--")
        if own is not None and missing is not None:
            return not own or bool(missing)

    def delta(self, head, branch, at):
        tip = self.tip(branch, at)
        if not tip or not isinstance(head, str) or not SHA.fullmatch(head):
            return None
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


def receipt_hold(receipt, done):
    try:
        state = _strict_json(receipt["human_gate_state"])
    except (ValueError, TypeError, RecursionError):
        return "unreadable"
    if receipt["runtime_state"] in ("HOLD", "STOP", "PARK"):
        return receipt["runtime_state"]
    if _is_live_human_gate_state(state):
        return (state if isinstance(state, str) else state["state"]).lower()
    if receipt["decision"] == "HUMAN_GATE" and not (done and _is_cleared_human_gate_state(state)):
        return "owner"
    return ""


def hold_at(r, at, done):
    if r.get("hold"):
        return r["hold"]
    if r.get("canary_at") is not None and r["canary_at"] <= at:
        return "canary"
    for receipt in r.get("receipts", ()):
        if receipt["recorded_at"] <= at and (reason := receipt_hold(receipt, done)):
            return reason
    return ""


def read_rows(path, end):
    with closing(readonly(path)) as db:
        db.row_factory = sqlite3.Row
        available = {r[1] for r in db.execute("pragma table_info(tasks)")}
        extra = ", ".join(c if c in available else "NULL AS "+c for c in ("branch", "findings", "admission_pr_open"))
        rows = [dict(r) for r in db.execute(f"""
            SELECT task_id, task_type, created_at, context, status, pr_number, receipt_id,
                   status_changed_at, verdict, dispatch_agent, result_posted_at, {extra} FROM tasks
            WHERE task_type IN ('implement','review','test') AND created_at < ?
            ORDER BY created_at, task_id""", (end,))]
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        receipts = collections.defaultdict(list)
        if "authorization_receipts" in tables:
            for r in db.execute("""SELECT task_id, receipt_id, recorded_at, caller_provenance,
                    issuer, caller_identity, human_gate_state, decision, runtime_state
                    FROM authorization_receipts WHERE recorded_at < ? ORDER BY recorded_at""", (end,)):
                receipts[r["task_id"], r["receipt_id"]].append(r)
        canary = {}
        if "tokenomics_shadow_receipts" in tables:
            canary = dict(db.execute("SELECT task_id, canary_resolved_at FROM tokenomics_shadow_receipts "
                          "WHERE canary_applied=1 AND canary_cea_receipt_id IS NOT NULL"))
    for r in rows:
        x = r["context"] = json.loads(r["context"] or "{}")
        if r["admission_pr_open"] in (0, 1):
            r["admission_pr_open"] = bool(r["admission_pr_open"])
        r["receipts"] = receipts[r["task_id"], r["receipt_id"]]
        origins = {v["caller_provenance"] for v in r["receipts"]
                   if v["recorded_at"] <= r["created_at"] and v["issuer"] == "agent_crew.cea.engine"
                   and v["caller_identity"] == "agent_crew.in_process:" + str(v["caller_provenance"])}
        r["automatic"] = origins == {"cascade"} if len(origins) == 1 else None
        r["canary_at"] = canary.get(r["task_id"])
        r["hold"] = "owner" if _technical_refusal(x, tier3=x.get("risk_tier") == 3) == "owner_gate" else ""
    return rows


def never_started(r):
    return (r["kind"] == "implement" and r["status"] == "cancelled" and not r["status_changed_at"]
            and not any(r.get(k) for k in ("claimed_at", "dispatched_at", "push_at", "result_posted_at"))
            and not r["context"].get("result_commit"))


def incomplete_reason(exc):
    if isinstance(exc, KeyError) and exc.args[0] in {
        "context", "task_id", "risk_tier", "created_at", "status_changed_at", "status",
        "dispatch_agent", "verdict", "task_type", "mtime", "text", "at",
        "recorded_at", "human_gate_state", "runtime_state", "decision",
    }:
        return f"missing {exc.args[0]}"
    if isinstance(exc, json.JSONDecodeError):
        return "invalid findings JSON"
    return "invalid request context"


class History:
    """Store the admission classification once. Expose results only after settlement."""

    def __init__(self, clone, default, end, repo=None, landings=(), posters=()):
        self.end = end
        self.git = Git(clone)
        self.repo = repo or self.git.repository()
        self.landings = landings
        self.by_pr = collections.defaultdict(list)
        for event in landings:
            if event.verified and event.on_base and event.at is not None and event.head:
                self.by_pr[event.repo, event.pr].append(event)
        self.ancestry = {}
        self.posters = posters
        self.default = default
        self.ids = {}
        self.prs = {}
        self.pending = []
        self.builds = collections.defaultdict(list)
        self.related = collections.defaultdict(set)
        self.roots = collections.defaultdict(set)
        self.takeovers = {}
        self.first_impl = {}
        self.deltas = {}
        self.decisions = {}
        self.reservations = collections.defaultdict(list)
        self.pairs = collections.defaultdict(list)
        self.last = None
        self.block = None

    def landed_heads(self, rows, at):
        """Expand exact bindings only with verified Git ancestry on that same PR."""
        events = set()
        for row in rows:
            if row.kind != "implement" or not row.head or row.end is None or not row.pr:
                continue
            for event in self.by_pr[row.repo, row.pr]:
                if not row.end < event.at < at:
                    continue
                if row.head == event.head:
                    events.add(event)
                    continue
                pair = (event.head, row.head)
                if pair not in self.ancestry:
                    self.ancestry[pair] = self.git.contains(*pair)
                if self.ancestry[pair] is True:
                    events.add(replace(event, head=row.head))
        return tuple(events)

    def root_build(self, ref, repo, at):
        named = self.ids.get(ref)
        if not named:
            return None
        posted = named.get("result_posted_at")
        has_pr = named["context"].get("pr_number") or (
            posted is not None and posted < at and named.get("pr_number"))
        actual = self.repo if has_pr else named["context"].get("repo")
        return named["build"] if repo and repo == actual else None

    def advance(self, at):
        while self.pending and self.pending[0][0] < at:
            _, tid = heapq.heappop(self.pending)
            r = self.ids[tid]
            self.prs[self.repo, r["pr_number"]] = r["build"]

    def add(self, r, in_window):
        x, tid = r["context"], r["task_id"]
        at = r.get("created_at", 0)
        self.advance(at)
        pr = x.get("pr_number")
        repo = self.repo if pr else x.get("repo")
        prev = x.get("prev_task_id")
        ref = x.get("lineage_root_task_id")
        root = self.root_build(ref, repo, at)
        build = root or self.prs.get((repo, pr))
        if not build:
            build = (ref if ref not in self.ids else None) or self.root_build(prev, repo, at) or tid
        kind = r["task_type"]
        parents = ()
        if kind == "implement":
            if tid not in self.decisions:
                try:
                    self.evaluate(r, at, True)
                except (ValueError, TypeError, KeyError, AttributeError) as exc:
                    r["unknown"] = incomplete_reason(exc)
            decision = self.decisions.get(tid)
            if decision and decision.code not in ("lineage_conflict", "unknown_reference"):
                build, parents = decision.build, decision.parents
                if decision.free_pair:
                    self.pairs[repo, pr, decision.free_pair[1]].append(tid)
            if parents and in_window:
                self.takeovers[tid] = set(parents)
            if prev:
                self.reservations[prev].append(tid)
            self.first_impl.setdefault(build, tid)
            if in_window and x.get("issue"):
                self.roots[repo, str(x["issue"])].add(build)
        if pr:
            self.prs[repo, pr] = build
        if r.get("pr_number") and r.get("result_posted_at") is not None:
            heapq.heappush(self.pending, (r["result_posted_at"], tid))
        self.ids[tid] = r
        r.update(build=build, kind=kind, parents=parents)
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
        end, posted = r["status_changed_at"], r.get("result_posted_at")
        finished = r["status"] in TERMINAL_STATUSES
        if r["kind"] == "implement" and r["status"] == "needs_human":
            finished = posted is not None and posted <= at
        done = end is not None and end <= at and finished and (posted is None or posted <= at)
        idle = never_started(r)
        if idle:
            end, done = r["created_at"], r["created_at"] < at
        if not idle and not end and r["status"] in TERMINAL_STATUSES and r["kind"] == "implement":
            raise MissingFact("status_changed_at", tid)
        pr = x.get("pr_number")
        if posted is not None and posted < at and r.get("pr_number"):
            if pr and pr != r["pr_number"]:
                raise MissingFact("pr_number binding", tid)
            pr = r["pr_number"]
        repo = self.repo if pr else x.get("repo")
        decision = self.decisions.get(tid)
        row = Row(tid, r["build"], repo, pr, kind=r["kind"], admitted=r.get("created_at"),
                  parents=r["parents"], prev=x.get("prev_task_id"), hold=hold_at(r, at, done),
                  end=end if done else None, active=not done)
        if row.kind != "implement":
            verdict = r["verdict"] if done else ""
            if done and row.kind == "test" and r["status"] == "failed":
                verdict = "fail"
            kind = "design" if verdict == "approve" and x.get("design_binding") else row.kind
            return replace(row, kind=kind, head=x.get("reviewed_sha") or x.get("expected_head_sha"),
                           verdict=verdict, adverse=verdict in ("request_changes", "fail"),
                           finding=canonical(json.loads(r.get("findings") or "[]")) if done else "")
        if not done:
            return row
        if idle:
            cited = self.ids.get(x.get("prev_task_id"), {}).get("context", {})
            start = cited.get("reviewed_sha") or cited.get("expected_head_sha") or x.get("admission_head_sha")
            q = request(dict(r, pr_number=pr), self.repo)
            return replace(row, step=(decision.step if decision.step is not None else decision.threshold) if decision else None,
                           started=False, before="never started", after="never started", head=start, start_head=start,
                           automatic=q.automatic, finding=q.finding, coordinator=tid in self.posters and not q.automatic)
        before, after = self.changes(r)
        pair = decision.free_pair if decision else None
        step = decision.step if decision else None
        if step is None and decision:
            step = decision.threshold
        if step is None and self.builds[row.build][0]["parents"]:
            # A refused historical row still happened. Keep its actual change
            # in the takeover period instead of restarting as a rule-1 root.
            step = 3
            for earlier in self.builds[row.build]:
                if earlier is r:
                    break
                if (earlier["kind"] == "implement" and earlier.get("status_changed_at")
                        and earlier["status_changed_at"] <= at):
                    old, new = self.changes(earlier)
                    prior = self.decisions.get(earlier["task_id"])
                    if old and new and old != new and not (prior and prior.free_pair):
                        step = max(step + 1, (prior.step + 1) if prior and prior.step else 0)
        q = request(dict(r, pr_number=pr), self.repo)
        head = x.get("result_commit")
        return replace(row, step=step, before=before, after=after, head=head,
                       prohibited=q.prohibited, automatic=q.automatic, free_pair=pair,
                       incorporated=self.git.contains(head, pair[1]) if pair and before != after else None,
                       coordinator=tid in self.posters and not q.automatic,
                       coverage=decision.coverage if decision else "", finding=r.get("finding", q.finding),
                       start_head=x.get("admission_head_sha") or x.get("worktree_base_sha"),
                       family=provider_family(r["dispatch_agent"]))

    def evaluate(self, payload, at, stored):
        self.last = self.block = None
        try:
            return self._evaluate(payload, at, stored)
        except MissingFact as exc:
            self.block = exc.tid
            return None, str(exc), None

    def _evaluate(self, payload, at, stored):
        self.advance(at)
        x = payload["context"]
        # Result columns and worker preparation are unavailable at enqueue.
        original = dict(payload, pr_number=None) if stored else dict(payload, automatic=False)
        q = request(original, self.repo)
        pr = q.pr or q.context_pr
        prev = self.ids.get(q.prev, {})
        builds = {self.prs.get((q.repo, ref)) if isinstance(ref, int) else ref
                  for ref in q.supersedes}
        # Include the named row even if foreign. decide checks its repository
        # before resolving the original root reference to that row's build.
        builds.update((self.ids.get(q.root, {}).get("build", q.root),
                       self.prs.get((q.repo, pr)), prev.get("build")))
        builds.discard(None)
        pending = list(builds)
        while pending:
            linked = self.related[pending.pop()] - builds
            pending.extend(linked)
            builds.update(linked)
        records = sorted((r for b in builds for r in self.builds[b]),
                         key=lambda r: (r.get("created_at", 0), r["task_id"]))
        rows = [self.row(r, at) for r in records]
        previous = next((r for r in rows if r.id == q.prev), None)
        approved = (previous and previous.kind == "review" and previous.verdict == "approve"
                    and not previous.hold)
        head = x.get("admission_head_sha") if stored else None
        base = self.git.tip(self.default, at)
        heads, branches = {}, {}
        for row in sorted(rows, key=lambda r: r.end or 0):
            if row.head and row.end and row.kind == "implement":
                branches[row.build] = self.ids[row.id].get("branch")
                if row.before != row.after or row.build not in heads:
                    heads[row.build] = (row.head, row.end)
                else:
                    heads[row.build] = (row.head, heads[row.build][1])
        earlier = heads.get(prev.get("build"), (None,))[0]
        independent = conflict = None
        if approved and pr:
            conflict = self.git.conflict(head, base)
        elif approved and not (q.root or q.supersedes):
            independent = self.git.independent(payload.get("branch"), head or x.get("worktree_base_sha"),
                                               branches.get(previous.build), earlier, base)
        extras = set(self.reservations[q.prev]) | set(self.pairs[q.repo, pr, base])
        prior = tuple(self.row(self.ids[tid], at) for tid in extras if self.ids[tid]["build"] not in builds)
        # A server-stamped head is not proof that the PR was open. Only
        # trusted admission observations may establish that state.
        open_pr = payload.get("admission_pr_open") if stored else None
        if any(l.verified and l.repo == q.repo and l.pr == pr and not l.carrier
               and l.at is not None and l.at < at for l in self.landings):
            open_pr = False
        grant = x.get("fix_round_grant")
        owner = _technical_refusal(x, tier3=q.risk == 3) == "owner_gate"
        facts = Facts(at, head=head, coordinator=q.id in self.posters and not q.automatic,
                      hold=hold_at(payload, at, False) if stored else "owner" if owner else "",
                      limits=(grant,) if type(grant) is int else (),
                      landings=self.landed_heads(rows, at), earlier_head=earlier, independent=independent,
                      heads=heads, prior=prior, base=base, conflict=conflict,
                      open_pr=open_pr is True, family=provider_family(x.get("agent_override") or ""),
                      families=tuple(x.get("eligible_families") or ()))
        answer = self.last = decide(q, rows, facts)
        if stored:
            self.decisions[q.id] = answer
            if approved and not (pr or q.root or q.supersedes) and independent is None:
                self.unrelated = getattr(self, "unrelated", set()) | {q.id}
            if q.automatic and previous:
                payload["finding"] = previous.finding
        reset, parents = periods([r for r in rows if r.kind == "implement"], facts)
        # Raw edges are needed for validation, but a finished chain no longer
        # shares a round total or depends on the other side's later evidence.
        selected = linked_builds(answer.parents or (answer.build,), parents, both_ways=True)
        observed = rows
        rows = [r for r in observed if r.build in selected]
        rounds = sum(r.kind == "implement" and not r.free_pair and r.before != r.after
                     and r.end is not None and r.end >= reset.get(r.build, 0) and
                     (r.id != self.first_impl[r.build] or bool(r.parents)) for r in rows)
        if not q.repo or any(not r.repo for r in rows):
            return None, "missing repository", rounds
        for row in rows:
            record = self.ids[row.id]
            if row.id in getattr(self, "unrelated", ()) and row.id != q.id:
                self.block = row.id
                return None, f"missing approval relation on {row.id}", rounds
            if record.get("unknown"):
                self.block = row.id
                return None, record["unknown"], rounds
            if row.kind == "implement" and not row.active and (not row.before or not row.after):
                self.block = row.id
                field = "before" if not row.before else "after"
                return None, f"missing {field} digest on {row.id}", rounds
        if stored and payload.get("automatic") is None and q.id not in self.posters:
            return None, "missing origin receipt", rounds
        if not stored and x.get("admission_head_sha"):
            return None, "unverified request head", rounds
        if q.automatic and answer.code == "round_needs:coordinator":
            change = next((r for r in reversed(rows) if r.build == answer.build
                           and r.kind == "implement" and not r.free_pair and not r.no_work), None)
            if change and not change.coordinator and self.ids[change.id].get("automatic") is False:
                # The missing proof matters only if verifying it would change
                # this refusal. Never store the hypothetical grant.
                trial = [replace(r, coordinator=True) if r == change else r for r in observed]
                if decide(q, trial, facts).code != answer.code:
                    self.block = change.id
                    return None, f"missing poster proof on {change.id}", rounds
        if answer.code in ("unknown_reference", "not_authorized"):
            return None, "missing reference or poster proof", rounds
        if approved and not (pr or q.root or q.supersedes) and independent is None:
            return None, "missing approval relation", rounds
        if (approved and pr and not q.automatic and conflict is not False and open_pr is not False
                and (conflict is None or open_pr is None)):
            return None, "missing conflict or open PR evidence", rounds
        if answer.code == "round_needs:family" and not facts.families:
            return None, "missing eligible families", rounds
        if (q.automatic and not answer.code and not (
                previous and previous.adverse and previous.finding and head and head == previous.head
                and open_pr and payload.get("branch") not in (None, self.default))):
            return None, "missing cascade guard evidence", rounds
        if answer.code == "held" and ("evidence" in answer.action or "closure" in answer.action):
            return None, "missing required evidence", rounds
        if answer.code:
            block = answer.block if answer.block in self.ids else ""
            return False, answer.code + (f" on {block}" if block else ""), rounds
        return True, "free merge" if answer.free_pair else f"step {answer.step}", rounds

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
            pairs = [self.changes(r) if r.get("status_changed_at") and r["status_changed_at"] < self.end
                     and (r.get("result_posted_at") or 0) < self.end else (None, None)
                     for r in fixes if not (self.decisions.get(r["task_id"]) and
                                            self.decisions[r["task_id"]].free_pair)]
            if not pairs or not all(all(pair) for pair in pairs):
                changes[NA] += 1
            else:
                changes[sum(a != b for a, b in pairs)] += 1
        return {"changed_per_takeover": dict(changes), "takeover_depth": dict(depth)}


def replay(path, clone, saved, end, landings=(), posters=()):
    start = end - WINDOW
    default = "master" if path.parent.name == "alfred" else "main"
    history = History(clone, default, end, landings=landings, posters=posters)
    result = {"same": 0, "newly_refused": 0, "newly_admitted": 0, "not_available": 0, "rebuilt": 0, "rows": []}
    events = [(r["created_at"], True, r) for r in read_rows(path, end)]
    for item in saved:
        events.append((timestamp(item["at"]) if item.get("at") else 0, False, item))
    for at, stored, item in sorted(events, key=lambda e: e[0]):
        if stored and (at < start or item["task_type"] != "implement"):
            history.add(item, at >= start)
            continue
        history.last = history.block = None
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
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            reason = incomplete_reason(exc)
        decision, blocker = history.last, history.block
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
        code = (decision.code or "admitted") if decision and admitted is not None else NA
        block = blocker or (decision.block if decision and decision.block in history.ids else "")
        result["rows"].append({"id": identifier, "code": code, "block": block, "group": group,
                               "outcome": outcome, "reason": reason,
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
              "resets steps. Receipt versions are filtered by observation time."),
              "Declared takeovers start at step 3. Free merges are excluded from charged changes.",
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
        for outcome in ("newly_refused", "newly_admitted"):
            lines += ["", outcome.replace("_", " ").capitalize(), "",
                      "| Row | Code | Blocking row | Reason |", "|---|---|---|---|"]
            lines.extend(f"| `{r['id']}` | {r['code']} | {r['block'] or '—'} | {r['reason']} |"
                         for r in rows if r["outcome"] == outcome)
    (output / "lineage.json").write_text(json.dumps(results, indent=2) + "\n")
    (output / "lineage.md").write_text("\n".join(lines) + "\n")


def inputs(path, name, repo, *, posters=False):
    """JSON by crew. Values are task IDs or verified base landings (pr, head, at, carrier)."""
    if not path:
        return ()
    data = json.loads(path.read_text())
    items = data.get(name, []) if isinstance(data, dict) else data
    if posters:
        return frozenset(items)
    result = []
    for item in items:
        binding = item.get("repo") or (repo if isinstance(data, dict) else None)
        at = item.get("at", item.get("time"))
        if isinstance(at, str):
            at = timestamp(at)
        if binding == repo and binding and isinstance(at, (int, float)) and SHA.fullmatch(item["head"]):
            result.append(Landing(item["pr"], item["head"], at, carrier=item["carrier"],
                                  repo=binding, on_base=item.get("on_base", True) is True,
                                  verified=item.get("verified", True) is True))
    return tuple(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--home", type=Path, default=Path.home()/".agent_crew")
    parser.add_argument("--until", default=DEFAULT_END)
    parser.add_argument("--landings", type=Path, help="JSON by crew of verified {pr, head, at, carrier} lists")
    parser.add_argument("--posters", type=Path, help="JSON by crew of verified coordinator task IDs")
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
        clone = args.home/"worktrees"/name/"codex"
        repo = Git(clone).repository()
        results[name] = replay(args.home/name/"tasks.db", clone, saved[name], timestamp(args.until),
                               inputs(args.landings, name, repo), inputs(args.posters, name, repo, posters=True))
    write_report(results, args.output, excluded=len(saved["other"]), until=args.until)
    print(f"Out of scope or unidentified saved commands: {len(saved['other'])}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, sqlite3.Error, KeyError, ValueError, TypeError, AttributeError) as exc:
        sys.exit(f"Replay failed ({type(exc).__name__})")
