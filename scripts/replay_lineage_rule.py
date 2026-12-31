"""Read-only #1092 replay. Run with OUTPUT [--home ~/.agent_crew] [--until ISO].

Use checkpointed copies in HOME/<crew>/tasks.db and local worktrees in
HOME/worktrees/<crew>/codex. Optional JSON files are keyed by crew. The
landings file is a complete GitHub snapshot of direct and integration merges
(pr, at, base, head, carrier). A missing snapshot differs from an empty list.
Evidence maps task IDs to as-of facts, including verified signatures, designs,
known PRs (exists or absent), coordinator, poster, head and open_pr. Saved
commands are parsed as data. No shell, network, checkout or cache writes.
"""

import argparse
import ast
import bisect
import collections
import datetime as dt
import hashlib
import heapq
import json
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agent_crew.lineage import (
    Design,
    Facts,
    Landing,
    Request,
    Row,
    Signature,
    decide,
    digest,
    landings,
)
from agent_crew.lineage_human_gate import (
    _is_cleared_human_gate_state,
    _is_live_human_gate_state,
    _strict_json,
    _technical_refusal,
)
from agent_crew.role_mapping import provider_family
from agent_crew.task_state import TERMINAL_STATUSES

CREWS = (
    "athena",
    "alfred",
    "agent_crew",
    "alpha_engine",
    "apify-forge",
    "claude_autonomous_trader",
    "halla",
    "quota-core",
    "quota-ops",
)
NA = "not available"
WINDOW = 30 * 86400
SHA = re.compile("[a-f0-9]{40}")
START_MARKS = 1791158400  # 2026-10-05 UTC


def timestamp(value):
    if isinstance(value, (int, float)):
        return value
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def readonly(path):
    # These are offline copies. Never create WAL shared memory or silently skip a WAL.
    wal = Path(str(path) + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("expected a checkpointed database copy")
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)


def canonical(finding):
    if not finding:
        return ""
    if isinstance(finding, list) and len(finding) == 1:
        finding = finding[0]
    return hashlib.sha256(json.dumps(finding, sort_keys=True).encode()).hexdigest()


class MissingFact(ValueError):
    """Only field names and stored IDs may enter the report."""

    def __init__(self, field):
        super().__init__(f"missing or invalid {field}")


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
    raw = x.get("supersedes") or []
    refs = []
    for item in raw if isinstance(raw, list) else [raw]:
        values = [item]
        if isinstance(item, dict):
            values = [item[k] for k in ("pr_number", "lineage_root_task_id", "task_id") if item.get(k)]
        if not values:
            raise MissingFact("supersedes")
        for value in values:
            if type(value) not in (int, str):
                raise MissingFact("supersedes")
            if isinstance(value, str) and value.lstrip("#").isdigit():
                value = int(value.lstrip("#"))
            refs.append(value)
    extra = x.get("technical_extra_round") or {}
    finding = ""
    for source in (x, extra):
        rca = source.get("failure_rca") if isinstance(source, dict) else None
        if isinstance(rca, dict) and rca.get("observed") and rca.get("root_cause"):
            finding = canonical([rca["observed"], rca["root_cause"]])
            break
    exclusion = _technical_refusal(x, tier3=x.get("risk_tier") == 3) or ""
    prohibited = "excluded" if "excluded" in exclusion else ""
    if (x.get("risk_declaration") or {}).get("safety_or_live_change") is True:
        prohibited = "external"
    tid = payload["task_id"]
    root = x.get("lineage_root_task_id")
    repo = repo or x.get("repo")
    return Request(
        tid,
        repo,
        x.get("issue") or x.get("issue_number"),
        payload.get("pr_number"),
        x.get("pr_number"),
        x.get("prev_task_id"),
        root if root != tid else None,
        tuple(refs),
        finding,
        automatic=payload.get("automatic") is True,
        risk=x.get("risk_tier"),
        prohibited=prohibited,
        unrelated=tuple(x.get("unrelated_prs") or ()),
        family=provider_family(x.get("agent_override") or x.get("implementer_agent")),
        hold="owner" if exclusion == "owner_gate" else "",
    )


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
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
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
            log = self.read("log", "--first-parent", "--format=%ct %H", "refs/remotes/origin/" + branch, "--")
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
        return tips[i - 1][1]

    def conflict(self, head, tip):
        if not all(SHA.fullmatch(h or "") for h in (head, tip)):
            return None
        # The three-tree form only reads objects. A modern --write-tree probe
        # would write into the clone, even for a clean merge.
        base = self.read("merge-base", "--all", head, tip)
        if not base or len(base.splitlines()) != 1:
            return None
        trial = self.read("merge-tree", base.strip().decode(), head, tip)
        if trial is None:
            return None
        if re.search(rb"(?m)^\+<<<<<<< \.our$[\s\S]*^\+=======$[\s\S]*^\+>>>>>>> \.their$", trial):
            return True
        return None if b"changed in both" in trial else False

    def independent(self, start, earlier, tip):
        if not all((start, earlier, tip)):
            return None
        if start == earlier:
            return False
        if not all(SHA.fullmatch(h) for h in (start, earlier, tip)):
            return None
        # Earlier commits not already in the base or starting history.
        own = self.read("rev-list", earlier, "--not", tip, "--")
        missing = self.read("rev-list", earlier, "--not", tip, start, "--")
        if own is not None and missing is not None:
            return own == missing

    def delta(self, head, branch, at):
        tip = self.tip(branch, at)
        if not tip or not isinstance(head, str) or not SHA.fullmatch(head):
            return None
        key = (tip, head)
        if key not in self.cache:
            base = self.read("merge-base", tip, head)
            if not base:
                return None
            diff = self.read(
                "diff",
                "--no-textconv",
                "--no-ext-diff",
                "--no-color",
                "--no-renames",
                "--full-index",
                "-U0",
                base.strip().decode(),
                head,
                "--",
            )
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
                obj, _ = decoder.raw_decode(source[match.start() :])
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
                            if (
                                obj.get("task_type") == "implement"
                                and obj.get("task_id")
                                and obj.get("context")
                            ):
                                candidates[json.dumps(obj, sort_keys=True)] = obj
                        except (TypeError, ValueError, RecursionError):
                            continue
    if len(candidates) == 1:
        return next(iter(candidates.values()))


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
    if r.get("canary_at") is not None and r["canary_at"] <= at:
        return "canary"
    for receipt in reversed(r.get("receipts", ())):
        if receipt["recorded_at"] <= at:
            return receipt_hold(receipt, done)
    return ""


def read_rows(path, end):
    with closing(readonly(path)) as db:
        db.row_factory = sqlite3.Row
        available = {r[1] for r in db.execute("pragma table_info(tasks)")}
        fields = (
            "branch",
            "admission_pr_open",
            "pr_number",
            "receipt_id",
            "claimed_at",
            "dispatched_at",
            "push_at",
            "result_commit",
            "status_changed_at",
            "verdict",
            "dispatch_agent",
            "result_posted_at",
        )
        extra = ", ".join(c if c in available else "NULL AS " + c for c in fields)
        rows = [
            dict(r)
            for r in db.execute(
                f"""
            SELECT task_id, task_type, created_at, context, status, {extra} FROM tasks
            WHERE task_type IN ('implement','review','test','design') AND created_at < ?
            ORDER BY created_at, task_id""",
                (end,),
            )
        ]
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        receipts = collections.defaultdict(list)
        earliest = None
        if "task_exec_events" in tables:
            ends = dict(
                db.execute("""SELECT e.task_id, max(e.at) FROM task_exec_events e
                JOIN tasks t ON t.task_id=e.task_id WHERE e.event=t.status AND e.at>=t.created_at
                AND t.status IN ('cancelled','failed','timed_out','completed','needs_human')
                AND NOT coalesce(t.status_changed_at,0) GROUP BY e.task_id""")
            )
            for r in rows:
                r["status_changed_at"] = r["status_changed_at"] or ends.get(r["task_id"])
        if "authorization_receipts" in tables:
            earliest = db.execute("SELECT min(recorded_at) FROM authorization_receipts").fetchone()[0]
            for r in db.execute(
                """SELECT task_id, receipt_id, recorded_at, caller_provenance,
                    issuer, caller_identity, human_gate_state, decision, runtime_state
                    FROM authorization_receipts WHERE recorded_at < ? ORDER BY recorded_at""",
                (end,),
            ):
                receipts[r["task_id"], r["receipt_id"]].append(r)
        canary = {}
        if "tokenomics_shadow_receipts" in tables:
            canary = dict(
                db.execute(
                    "SELECT task_id, canary_resolved_at FROM tokenomics_shadow_receipts "
                    "WHERE canary_applied=1 AND canary_cea_receipt_id IS NOT NULL"
                )
            )
    for r in rows:
        try:
            x = r["context"] = json.loads(r["context"] or "{}")
            if not isinstance(x, dict):
                raise TypeError()
        except (ValueError, TypeError):
            x = r["context"] = {}
            r["invalid"] = "context"
        if r["admission_pr_open"] in (0, 1):
            r["admission_pr_open"] = bool(r["admission_pr_open"])
        r["receipts"] = receipts[r["task_id"], r["receipt_id"]]
        origins = {
            v["caller_provenance"]
            for v in r["receipts"]
            if v["recorded_at"] <= r["created_at"]
            and v["issuer"] == "agent_crew.cea.engine"
            and v["caller_identity"] == "agent_crew.in_process:" + str(v["caller_provenance"])
        }
        legacy = earliest is None or r["created_at"] < earliest
        r["inferred"] = bool(
            legacy
            and not origins
            and re.match(r"fix-(review|test)-", r["task_id"])
            and x.get("fix_round") is not None
        )
        r["automatic"] = origins == {"cascade"} or r["inferred"]
        r["canary_at"] = canary.get(r["task_id"])

    return rows


def ended(r):
    if r["status"] in TERMINAL_STATUSES or r["status"] == "needs_human":
        return r.get("status_changed_at") or r.get("result_posted_at") or None


def result_time(r):
    return r.get("result_posted_at") or ended(r)


def started(r, at):
    if any(0 < (r.get(k) or 0) <= at for k in ("claimed_at", "dispatched_at", "push_at")):
        return True
    if (
        result_time(r)
        and result_time(r) <= at
        and (r.get("result_commit") or r["context"].get("result_commit"))
    ):
        return True
    return False if r["created_at"] >= START_MARKS else None


def design_ref(x):
    extra = x.get("technical_extra_round") or {}
    if not isinstance(extra, dict):
        extra = {}
    for source in (x, extra, extra.get("design_reconciliation") or {}):
        if not isinstance(source, dict):
            continue
        for key in (
            "design_ref",
            "design_review_ref",
            "design_binding",
            "design_review_task_id",
            "design_decision_id",
            "governing_design",
        ):
            if source.get(key):
                return str(source[key])
    return ""


class History:
    """Append in admission order. A later result may attach a PR to an existing build."""

    def __init__(self, clone, default, end, repo=None, landings=(), posters=(), evidence=None):
        self.git = Git(clone)
        self.repo = repo or self.git.repository()
        self.default, self.end = default, end
        self.events = landings or ()
        self.known_merges = landings is not None
        self.posters = posters
        self.evidence = evidence or {}
        self.records = {}
        self.rows = {}
        self.prs = {}
        self.members = collections.defaultdict(list)
        self.issues = collections.defaultdict(list)
        self.pending = []
        self.results = {}
        self.reviewed = {}

    def bind(self, tid, pr):
        build = self.rows[tid].build
        old = self.prs.setdefault(pr, build)
        if old != build:
            # One PR, one build from this moment forward. Previous answers are immutable.
            for member in self.members.pop(build):
                row = self.rows[member]
                self.rows[member] = replace(row, build=old)
                self.members[old].append(member)
                if row.pr:
                    self.prs[row.pr] = old
        self.rows[tid] = replace(self.rows[tid], pr=pr)

    def advance(self, at):
        while self.pending and self.pending[0][0] <= at:
            _, tid, pr = heapq.heappop(self.pending)
            self.bind(tid, pr)

    def add(self, r, a=None):
        at, tid, x = r["created_at"], r["task_id"], r["context"]
        self.advance(at)
        kind = r["task_type"]
        try:
            q = self.parse(r, True)
        except (ValueError, TypeError, AttributeError, KeyError):
            r["invalid"] = "context"
            q = Request(tid, self.repo, other_pr=x.get("pr_number"))
        pr = q.other_pr
        parent = self.rows.get(q.root) or self.rows.get(q.prev)
        build = self.prs.get(pr) or (parent.build if parent else tid)
        if kind == "implement" and not r.get("invalid"):
            a = a or self.ask(r)
            if a.code not in ("lineage_conflict", "unknown_reference"):
                build = a.build
        head = x.get("reviewed_sha") or x.get("expected_head_sha") if kind != "implement" else None
        if head and q.prev in self.rows and self.rows[q.prev].kind == "implement":
            self.reviewed.setdefault(q.prev, (at, head))
        row = Row(
            tid,
            build,
            q.repo,
            pr,
            kind,
            prev=q.prev,
            names=q.names,
            at=at,
            head=head,
            start=x.get("admission_head_sha"),
            prohibited=q.prohibited,
            finding=q.finding,
            design=design_ref(x),
            automatic=q.automatic,
            coordinator=q.coordinator,
        )
        if a:
            row = replace(
                row,
                step=min(6, a.step if a.step is not None else a.would),
                free=a.free,
                covered=a.covered,
                takeover=a.takeover,
                rebuild=a.rebuild,
            )
        self.records[tid] = r
        self.rows[tid] = row
        self.members[build].append(tid)
        if q.issue:
            self.issues[str(q.issue)].append(tid)
        if pr:
            self.bind(tid, pr)
        elif r.get("pr_number") and result_time(r):
            heapq.heappush(self.pending, (result_time(r), tid, r["pr_number"]))

    def view(self, tid, at):
        """Only observations already visible at this admission may enter a decision."""
        r, row = self.records[tid], self.rows[tid]
        x = r["context"]
        end, posted = ended(r), result_time(r)
        done = bool(end and end <= at)
        visible = bool(posted and posted <= at)
        missing = r.get("invalid", "")
        if not end and (r["status"] in TERMINAL_STATUSES or r["status"] == "needs_human"):
            missing = "end"
        # A declaration applied to the original request. Only live evidence carries forward.
        row = replace(row, end=end if done else None, hold=hold_at(r, at, done), missing=missing)
        if row.kind != "implement":
            verdict = (r.get("verdict") or "") if done and visible else ""
            if row.kind == "test" and done and visible and r["status"] == "failed":
                verdict = "fail"
            kind = "design" if verdict == "approve" and x.get("design_binding") else row.kind
            head = row.head or (x.get("result_commit") if visible else None)
            return replace(row, head=head, verdict=verdict, kind=kind)
        before = row.start
        dispatched = r.get("dispatched_at") or r.get("claimed_at")
        if not before and (done or (dispatched and dispatched <= at)):
            before = x.get("worktree_base_sha")
        family = provider_family(r.get("dispatch_agent")) if done or (dispatched and dispatched <= at) else ""
        row = replace(row, start=before, family=family)
        if not done:
            return row
        after = (r.get("result_commit") or x.get("result_commit")) if visible else None
        if not after and tid in self.reviewed and self.reviewed[tid][0] <= at:
            after = self.reviewed[tid][1]
        ran = started(r, at)
        if not ran and posted and posted > at:
            ran = None
        if ran is False:
            return replace(row, started=False)
        key = (tid, before, after)
        if key not in self.results:
            br = x.get("base_branch") or self.default
            first = self.git.delta(before, br, row.at) if before else None
            last = self.git.delta(after, br, end) if after else None
            changed = first != last if first and last else False if before and before == after else None
            self.results[key] = changed
        return replace(row, head=after, changed=self.results[key], started=ran)

    def proof(self, r):
        proof = self.evidence.get(r["task_id"], {})
        if proof.get("at") and timestamp(proof["at"]) > r["created_at"]:
            return {}
        return proof

    def parse(self, r, stored):
        q = request(dict(r, pr_number=None) if stored else dict(r, automatic=False), self.repo)
        x = r["context"]
        proof = self.proof(r)
        design = signature = None
        ref = design_ref(x)
        d = proof.get("design")
        if ref and d and d["id"] == ref:
            design = Design(**d)
            if design.landed:
                design = replace(design, landed=timestamp(design.landed))
        s = proof.get("signature")
        if s:
            signature = Signature(**{**s, "scope": tuple(s["scope"])})
        coordinator = True if q.id in self.posters else proof.get("coordinator")
        return replace(
            q,
            coordinator=coordinator,
            signature=signature,
            design=design,
            poster=proof.get("poster", ""),
        )

    def unlanded(self, q, at, events):
        gone = {event.pr for event in events}
        candidates = set()
        for tid in self.issues.get(str(q.issue), ()):
            row = self.rows[tid]
            if row.pr and row.pr not in gone:
                candidates.add(row.pr)
        certain, uncertain = set(), {}
        for pr in candidates:
            for tid in self.members[self.prs[pr]]:
                row = self.rows[tid]
                if row.pr != pr or (row.kind == "implement" and (not row.step or row.free)):
                    continue
                row = self.view(tid, at)
                if row.adverse or (row.kind == "implement" and (row.changed or row.end is None)):
                    certain.add(pr)
                    break
                if row.changed is None:
                    uncertain[pr] = tid
        return tuple(sorted(certain)), uncertain

    def ask(self, r, stored=True):
        at, x = r["created_at"], r["context"]
        self.advance(at)
        q = self.parse(r, stored)
        q = replace(q, hold=q.hold or r.get("hold") or hold_at(r, at, False))
        pr = q.pr or q.other_pr
        refs = (*q.names, pr, q.root, q.prev)
        builds = {
            self.prs.get(n) if isinstance(n, int) else self.rows[n].build
            for n in refs
            if isinstance(n, int) or n in self.rows
        }
        builds.discard(None)
        rows = sorted(
            (self.view(tid, at) for b in builds for tid in self.members[b]), key=lambda v: (v.at, v.id)
        )
        prev = next((v for v in rows if v.id == q.prev), None)
        target = pr or (prev.pr if prev else None) or next((n for n in q.names if isinstance(n, int)), None)
        proof = self.proof(r)
        head = proof.get("head") or (x.get("admission_head_sha") if stored else None)
        start = head
        observations = {}
        for v in rows:
            if not v.head or not v.pr:
                continue
            observed = v.end if v.kind == "implement" else v.at
            if v.pr not in observations or observed >= observations[v.pr][0]:
                observations[v.pr] = (observed, v.head)
        heads = {n: h for n, (_, h) in observations.items()}
        if head and target:
            heads[target] = head
        head = head or heads.get(target)
        independent = conflict = False
        base = None
        events = landings(self.events, at)
        opened = proof.get("open_pr", r.get("admission_pr_open") if stored else None)
        if any(e.pr == pr and not e.carrier for e in events):
            opened = False
        if prev and prev.verdict == "approve" and prev.kind == "review":
            base = self.git.tip(x.get("base_branch") or self.default, at)
            if pr and not q.automatic:
                conflict = self.git.conflict(head, base)
            elif not (q.root or q.names):
                independent = self.git.independent(start, prev.head, base)
        unlanded, uncertain = (), {}
        if q.issue and not q.automatic and (not builds or independent or (prev and prev.kind == "design")):
            unlanded, uncertain = self.unlanded(q, at, events)
        limits = tuple(
            x[k]
            for k in ("fix_round_grant", "max_fix_rounds", "quota_fix_limit", "crew_fix_limit")
            if type(x.get(k)) is int
        )
        exists = set(proof.get("exists", ()))
        absent = set(proof.get("absent", ()))
        if pr and stored and pr not in absent:
            exists.add(pr)
        unknown = tuple(
            n for n in refs if isinstance(n, int) and n not in self.prs and n not in exists | absent
        )
        f = Facts(
            at,
            head,
            exists=tuple(exists),
            heads=tuple(heads.items()),
            unknown=unknown,
            landings=events,
            limits=limits,
            independent=independent,
            conflict=conflict,
            open_pr=opened,
            base=base,
            families=tuple(x.get("eligible_families") or ()),
            unlanded=unlanded,
        )
        a = decide(q, rows, f)
        if not self.known_merges and not a.missing:
            # The copy alone cannot prove absence of a landing. Compare the
            # same observation with each possible reset before this request.
            if a.code == "round_needs:supersedes":
                return replace(a, missing=f"{q.id}: GitHub landing of {a.block}")
            for v in rows:
                if v.pr and v.end and v.end < at:
                    event = Landing(v.pr, (v.end + at) / 2)
                    alt = decide(q, rows, replace(f, landings=(event,)))
                    if (alt.code, alt.step, alt.free, alt.takeover) != (a.code, a.step, a.free, a.takeover):
                        return replace(a, missing=f"{v.id}: GitHub landing")
        for n, tid in uncertain.items():
            if n not in unlanded and decide(q, rows, replace(f, unlanded=unlanded + (n,))).code != a.code:
                return replace(a, missing=f"{tid}: digest")
        if (
            (
                a.code == "round_needs:design_ref"
                or (a.code == "takeovers_spent" and a.takeover and a.block != "rebuild")
            )
            and design_ref(x)
            and not q.design
        ):
            a = replace(a, missing=f"{q.id}: design evidence")
        if a.code == "not_authorized" and q.coordinator is None:
            a = replace(a, missing=f"{q.id}: coordinator proof")
        if a.missing and ":" not in a.missing:
            a = replace(a, missing=f"{q.id}: {a.missing}")
        if not q.repo:
            a = replace(a, missing=f"{q.id}: repository")
        return a


def comparison(a, stored):
    if a.missing:
        return {"outcome": "not_available", "code": NA, "reason": a.missing, "block": a.missing.split(":")[0]}
    if a.code == "round_needs:supersedes":
        outcome = "asked"
    elif stored == bool(a.code):
        outcome = "newly_refused" if stored else "newly_admitted"
    else:
        outcome = "same"
    return {
        "outcome": outcome,
        "code": a.code or "admitted",
        "block": a.block,
        "action": a.action,
        "actor": a.actor,
        "step": a.step,
        "would": a.would,
        "rounds": a.rounds,
        "build": a.build,
        "takeover": a.takeover,
        "rebuild": a.rebuild,
        "free": a.free,
        "covered": a.covered,
        "unrelated": a.unrelated,
    }


def replay(path, clone, saved, end, landings=(), posters=(), evidence=None):
    default = "master" if path.parent.name in ("alfred", "apify-forge", "claude_autonomous_trader") else "main"
    history = History(clone, default, end, landings=landings, posters=posters, evidence=evidence)
    rows = read_rows(path, end)
    events = [(r["created_at"], True, r) for r in rows]
    for item in saved:
        if not item.get("at"):
            events.append((end, False, item))
        elif end - WINDOW <= timestamp(item["at"]) < end:
            events.append((timestamp(item["at"]), False, item))
    report = []
    for at, stored, r in sorted(events, key=lambda e: e[0]):
        if stored and r["task_type"] != "implement":
            history.add(r)
            continue
        identifier = r["task_id"] if stored else f"saved-{r.get('number', 0)}"
        a = None
        try:
            if not stored and not r.get("at"):
                raise MissingFact("timestamp")
            if stored:
                p = r
            elif r.get("answer", "").count("LINEAGE_HUMAN_GATE") == 1:
                p = saved_request(r)
            else:
                p = None
            if not p or p.get("invalid"):
                raise MissingFact("request")
            a = history.ask(dict(p, created_at=at), stored)
            item = comparison(a, stored)
            item.update(task=p["task_id"], inferred=bool(stored and r.get("inferred")))
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
            reason = str(exc) if isinstance(exc, MissingFact) else "invalid request facts"
            item = {
                "outcome": "not_available",
                "code": NA,
                "block": identifier,
                "reason": f"{identifier}: {reason}",
            }
            if stored:
                r["invalid"] = reason
        if stored:
            history.add(r, a)
        if at >= end - WINDOW:
            report.append(dict(item, id=identifier, stored=stored))
    history.advance(end)
    mismatches = [
        {
            "id": r["task_id"],
            "column": r["pr_number"],
            "context": r["context"]["pr_number"],
            "build": history.rows[r["task_id"]].build,
        }
        for r in rows
        if r.get("pr_number") and r["context"].get("pr_number") and r["pr_number"] != r["context"]["pr_number"]
    ]
    counts = collections.Counter(r["outcome"] for r in report)
    return {
        "same": counts["same"],
        "newly_refused": counts["newly_refused"],
        "newly_admitted": counts["newly_admitted"],
        "not_available": counts["not_available"],
        "asked": counts["asked"],
        "compared": len(report) - counts["not_available"] - counts["asked"],
        "inferred_automatic": sum(bool(r.get("inferred")) for r in report),
        "pr_mismatches": mismatches,
        "rows": report,
    }


def inputs(path, name, default):
    return json.loads(path.read_text()).get(name, default) if path else default


def github(items, repo, base):
    for item in items:
        if item.get("repo", repo) != repo or not item.get("verified", True) or not item.get("on_base", True):
            continue
        if item.get("base", base) != base or (item.get("carrier") and not item.get("head")):
            continue
        yield Landing(item["pr"], timestamp(item["at"]), item.get("head", ""), item.get("carrier"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new JSON report file")
    parser.add_argument(
        "--home",
        type=Path,
        default=Path.home() / ".agent_crew",
        help="checkpointed copies and local worktrees",
    )
    parser.add_argument("--until", default=dt.datetime.now(dt.timezone.utc).isoformat())
    parser.add_argument(
        "--landings", type=Path, help="verified GitHub merges by crew [{pr,at,base,head,carrier}]"
    )
    parser.add_argument("--posters", type=Path, help="verified coordinator task IDs by crew")
    parser.add_argument(
        "--evidence",
        type=Path,
        help="as-of evidence by crew and task ID (at, design, signature, coordinator, poster)",
    )
    args = parser.parse_args()
    end = timestamp(args.until)
    saved = collections.defaultdict(list)
    corpus = args.home / "replay_payloads_1092/refused.jsonl"
    if corpus.is_file():
        with corpus.open() as source:
            for i, line in enumerate(source, 1):
                item = json.loads(line)
                project = re.search(r"--project[= ]+([\w-]+)", item.get("command", ""))
                name = project[1] if project else item.get("project_dir", "").split("-instances-")[-1]
                name = {
                    "agent-crew": "agent_crew",
                    "athena-ops": "athena",
                    "-home-truhojun-work-alpha-engine": "alpha_engine",
                    "-home-truhojun-alfred": "alfred",
                }.get(name, name)
                saved[name].append(dict(item, number=i))
    results = {}
    for name in CREWS:
        path = args.home / name / "tasks.db"
        if not path.exists():
            continue
        clone = args.home / "worktrees" / name / "codex"
        base = "master" if name in ("alfred", "apify-forge", "claude_autonomous_trader") else "main"
        merges = inputs(args.landings, name, None)
        events = tuple(github(merges, Git(clone).repository(), base)) if merges is not None else None
        results[name] = replay(
            path,
            clone,
            saved[name],
            end,
            events,
            inputs(args.posters, name, []),
            inputs(args.evidence, name, {}),
        )
    if not results:
        parser.error("no crew database copies found")
    results["_meta"] = {
        "until": args.until,
        "missing_crews": sorted(set(CREWS) - results.keys()),
        "unidentified": sum(len(v) for k, v in saved.items() if k not in CREWS),
    }
    with args.output.open("x") as out:
        json.dump(results, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
