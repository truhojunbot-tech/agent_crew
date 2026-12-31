"""Pure lineage decision over as-of facts. Rows carry their build from admission."""

import hashlib
import re
from dataclasses import dataclass, replace
from itertools import combinations


def digest(diff: bytes) -> str:
    """Hash git diff --full-index -U0. Text blob IDs change on clean rebases."""
    result = hashlib.sha256()
    for file in re.split(rb"(?m)(?=^diff --git )", diff):
        if b"\nBinary files " not in file and b"\nGIT binary patch\n" not in file:
            file = re.sub(rb"(?m)^index [0-9a-f]+\.\.[0-9a-f]+( [0-7]+)?\n", rb"\1\n", file)
            file = re.sub(rb"(?m)^@@ -\d+(,\d+)? \+\d+(,\d+)? @@", rb"@@ -\1 +\2 @@", file)
        result.update(file)
    return result.hexdigest()


@dataclass(frozen=True)
class Design:
    id: str
    approved: str  # text hash at approval
    current: str
    author: str
    reviewer: str
    issue: int | None = None
    landed: float | None = None
    separated: bool = False

    @property
    def valid(self):
        return bool(
            self.id
            and self.current
            and self.current == self.approved
            and self.author
            and self.reviewer
            and self.author != self.reviewer
        )


@dataclass(frozen=True)
class Signature:
    scope: tuple  # repository, issue, PR, root, head, task
    issued: float
    expires: float
    used: bool = False


@dataclass(frozen=True)
class Request:
    id: str
    repo: str
    issue: int | None = None
    pr: int | None = None
    other_pr: int | None = None
    prev: str | None = None
    root: str | None = None
    names: tuple = ()
    finding: str = ""
    design: Design | None = None
    automatic: bool = False
    coordinator: bool | None = False
    prohibited: str = ""
    family: str = ""
    risk: int | None = None
    signature: Signature | None = None
    hold: str = ""
    unrelated: tuple = ()
    poster: str = ""


@dataclass(frozen=True)
class Row:
    id: str
    build: str
    repo: str
    pr: int | None = None
    kind: str = "implement"
    prev: str | None = None
    names: tuple = ()
    takeover: bool = False
    rebuild: bool = False
    step: int = 0
    at: float = 0
    end: float | None = None  # active, unless missing says otherwise
    head: str | None = None
    start: str | None = None
    changed: bool | None = False
    started: bool | None = True
    family: str = ""
    verdict: str = ""
    finding: str = ""
    design: str = ""
    hold: str = ""
    prohibited: str = ""
    automatic: bool = False
    coordinator: bool | None = False
    covered: str = ""
    free: tuple | None = None
    missing: str = ""

    @property
    def adverse(self):
        return (
            self.kind in ("review", "test")
            and self.end is not None
            and self.verdict in ("fail", "request_changes")
        )


@dataclass(frozen=True)
class Landing:
    pr: int
    at: float
    head: str = ""
    carrier: int | None = None
    on_base: bool = True


@dataclass(frozen=True)
class Facts:
    now: float
    head: str | None = None  # current head, or the target head for a takeover
    exists: tuple = ()  # verified PRs without rows
    unknown: tuple = ()  # unresolved PR lookups
    unlanded: tuple = ()  # same issue, unlanded and adverse or changed at step >= 1
    landings: tuple = ()
    limits: tuple = ()
    independent: bool | None = None
    conflict: bool | None = False
    open_pr: bool | None = True
    base: str = ""
    families: tuple = ()
    heads: tuple = ()  # observed (PR, head) pairs for named takeover targets


@dataclass(frozen=True)
class Decision:
    build: str
    step: int | None = None
    code: str = ""
    block: str = ""
    action: str = ""
    actor: str = ""
    takeover: bool = False
    rebuild: bool = False
    free: tuple | None = None
    covered: str = ""
    would: int = 0  # historical rows were admitted even when today's rule refuses
    rounds: int = 0
    missing: str = ""
    unrelated: tuple = ()


def approval(rows, review):
    if not (review and review.kind == "review" and review.verdict == "approve" and review.end is not None):
        return False
    later = [
        r
        for r in rows
        if r.id != review.id
        and r.pr == review.pr
        and r.end is not None
        and r.end >= review.end
        and (r.kind == "review" or r.adverse)
    ]
    if any(r.head and r.head == review.head for r in later):
        return False
    return None if not review.head or any(not r.head for r in later) else True


def landings(events, now):
    actual = [x for x in events if x.on_base and x.at < now and (not x.carrier or x.head)]
    carriers = {}
    for x in actual:
        if x.carrier:
            carriers.setdefault((x.pr, x.head), set()).add(x.carrier)
    return [x for x in actual if not x.carrier or len(carriers[x.pr, x.head]) == 1]


def counted(rows, events):
    cleared, replaced, reset = set(), set(), set()
    for i, r in enumerate(rows):
        if r.end is None:
            continue
        takeover = r.takeover and r.changed and r.started is not False
        earlier = {x.id for x in rows[:i]} if takeover else set()
        if takeover:
            replaced |= earlier
            if r.rebuild:
                reset |= earlier
        if any(x.pr == r.pr and r.end < x.at for x in events):
            cleared.add(r.id)
            cleared |= earlier
    return cleared, replaced, reset


def remedy(code, why, automatic):
    poster = "coordinator" if automatic else "poster"
    if code == "held":
        if why in ("denied", "pending"):
            return "Ask through Alfred, or stop the work it covers, takeovers included", "coordinator"
        if why in ("github", "unreadable"):
            return "Try again, then contact Alfred after one hour", "crew"
        if why == "signature":
            return "Obtain a signature for this task", "coordinator"
        if why == "evidence":
            return "Try again, then recover evidence one hour after the row ends", "crew, then coordinator"
        if why == "prohibited":
            return "Submit the separated takeover", "coordinator"
        return "Stop until the named authority clears it", "crew"
    if code == "unknown_reference":
        return "Correct the reference and repost", poster
    if code == "lineage_conflict":
        return "Name only one of the two builds and repost", poster
    if code == "sibling_active":
        return "Wait until the named row has ended", "crew"
    if code == "rounds_spent":
        return "Submit a takeover with a new approved design", "coordinator"
    if code == "takeovers_spent":
        return (
            "Bring the findings to Alfred"
            if why == "used"
            else "Merge a revised, approved design for the issue and post the one rebuild with it"
        ), "coordinator"
    if code == "not_authorized":
        return "Repost from this project's coordinator session", "coordinator"
    if code == "round_needs:supersedes":
        return "Replace the named PRs or list them as unrelated and repost", "coordinator"
    if why == "none left":
        return "Obtain Alfred's signed decision", "coordinator"
    return f"Supply {code.split(':')[1]} and repost", "coordinator"


def _digest_trials(undecided):
    """Start with all changed. A9 bounds the number of trials for long histories."""
    if len(undecided) <= 6:
        for n in range(len(undecided), -1, -1):
            yield from map(set, combinations(undecided, n))
        return
    everyone = set(undecided)
    yield everyone
    # A changed takeover can clear earlier rounds when it lands.
    yield {key for key, row in undecided.items() if not row.takeover}
    yield set()
    yield from ({key} for key in undecided)
    yield from (everyone - {key} for key in undecided)


def decide(q, rows, f):
    """Rows in admission order. A missing digest matters only if its alternatives disagree."""
    rows = [r for r in rows if r.repo == q.repo]
    by = {r.id: r for r in rows}
    prs = {r.pr: r.build for r in rows if r.pr}
    pr, prev = q.pr or q.other_pr, by.get(q.prev)
    build = prs.get(pr, q.id)
    state = {"unrelated": tuple((n, q.poster) for n in q.unrelated)}

    def no(code, block, why=""):
        action, actor = remedy(code, why, q.automatic)
        missing = block if why in ("evidence", "unreadable", "github") else ""
        return Decision(build, code=code, block=block, action=action, actor=actor, missing=missing, **state)

    def unknown(row, field):
        return no("held", f"{row}: {field}", "evidence")

    if q.pr and q.other_pr and q.pr != q.other_pr:
        return no("lineage_conflict", f"pr_number {pr} / {q.other_pr}")
    held_parent = prev and any(r.hold for r in rows if r.build == prev.build)
    eligible = not (pr or q.root or q.names or held_parent) and f.independent and prev and prev.pr
    fresh = eligible and approval(rows, prev)
    if eligible and fresh is None:
        return unknown(prev.id, "head")
    plan = prev and prev.kind == "design" and prev.verdict == "approve" and not held_parent
    refs = list(q.names)
    if pr:
        refs.append(pr)
    if pr not in prs:
        if q.root:
            refs.append(q.root)
        if q.prev and not fresh and not plan:
            refs.append(q.prev)
    links = {n: prs.get(n) if isinstance(n, int) else by[n].build if n in by else None for n in refs}
    builds = sorted({v for v in links.values() if v})
    if len(builds) > 1:
        return no("lineage_conflict", " / ".join(builds))
    build = builds[0] if builds else q.id
    for n, target in links.items():
        if not target and n not in f.exists:
            if n in f.unknown:
                return no("held", f"PR {n}", "github")
            return no("unknown_reference", str(n))
    if not builds and not q.automatic:
        left = [n for n in f.unlanded if n not in q.unrelated and not (fresh and prev.pr == n)]
        if left:
            return no("round_needs:supersedes", ", ".join(map(str, left)))
    mine = [r for r in rows if r.build == build]
    for r in mine:
        if r.hold:
            return no("held", f"{r.id}: {r.hold}", r.hold)
    if q.hold and not (q.hold == "github" and not builds and not pr):
        return no("held", q.hold, q.hold)
    work = [r for r in mine if r.kind == "implement" and (r.end is None or r.started is not False)]
    for r in work:
        if r.end is None and not r.missing and ((pr and r.pr == pr) or (f.head and r.start == f.head)):
            return no("sibling_active", r.id)
    for r in work:
        if r.missing:
            return unknown(r.id, r.missing)
        if r.end is None and not (f.head and r.start):
            return unknown(r.id, "start head")
    events = landings(f.landings, f.now)
    cleared, replaced, reset = counted(mine, events)
    undecided = {}
    for r in reversed(work):
        if r.changed is not None or r.end is None or (r.id in cleared and not r.takeover):
            continue
        if (
            r.id in reset
            and not r.rebuild
            and not set(r.names).intersection(q.names)
            and not (q.finding and r.finding == q.finding)
            and not (q.design and r.design == q.design.id)
        ):
            continue
        undecided[r.id] = r
    if undecided:

        def trial(ids):
            resolved = [replace(r, changed=r.id in ids) if r.id in undecided else r for r in rows]
            return decide(q, resolved, f)

        def answer(a):
            return a.code, a.step, a.block, a.free, a.rebuild, a.takeover, a.covered

        trials = _digest_trials(undecided)
        first = trial(next(trials))
        empty = blocker = None
        for ids in trials:
            result = answer(trial(ids))
            # Prefer a single row whose change alone explains the disagreement.
            if not ids:
                empty = result
            if len(ids) == 1 and empty and result != empty:
                return unknown(next(iter(ids)), "digest")
            if result != answer(first):
                omitted = next(key for key in undecided if key not in ids)
                if len(undecided) <= 6 or len(ids) == len(undecided) - 1:
                    return unknown(omitted, "digest")
                blocker = blocker or omitted
        return unknown(blocker, "digest") if blocker else first

    changed = [r for r in work if r.changed or r.end is None]
    counts = [r for r in changed if r.id not in cleared | reset]
    steps = [r for r in counts if r.id not in replaced and not r.free]
    spent = {n for r in changed if r.id not in cleared for n in r.names}
    targets = [r for n in q.names if n not in spent for r in steps if n in (r.id, r.pr)]
    takeover = bool(targets)
    step = 3 if takeover else 1 + max((r.step for r in steps), default=-1)
    rounds = sum(r.step > 0 and not r.free for r in counts)
    state.update(takeover=takeover, would=step, rounds=rounds)
    free = False
    if (
        not takeover
        and not q.automatic
        and pr
        and prev
        and prev.pr == pr
        and approval(mine, prev) is not False
        and f.open_pr is not False
        and f.conflict is not False
        and (not f.head or not prev.head or prev.head == f.head)
        and not any(r.free and r.free[1] == f.base for r in counts)
    ):
        if not (approval(mine, prev) and f.head and f.base and f.open_pr and f.conflict):
            return unknown(prev.id, "head, open PR or Git conflict")
        free = True
        state.update(free=(f.head, f.base))

    rebuilt = any(r.rebuild for r in changed)
    design = q.design
    valid = design and design.valid and not any(r.design == design.id and r.id not in cleared for r in changed)
    # A landing clears ordinary citations, but not the date a rebuild must beat.
    adverse = [r for r in mine if r.adverse and r.id not in reset]
    if not free and (rounds >= 14 or (takeover and (rebuilt or sum(r.takeover for r in counts) >= 2))):
        last = max((r.end for r in adverse), default=0)
        if not (
            takeover
            and not rebuilt
            and valid
            and q.issue
            and design.issue == q.issue
            and design.landed
            and last < design.landed < f.now
        ):
            return no(
                "takeovers_spent",
                "rebuild" if rebuilt else "14 rounds" if rounds >= 14 else "2 takeovers",
                "used" if rebuilt else "",
            )
        state.update(rebuild=True)
    if not free and step > 6:
        return no("rounds_spent", f"step {step}")

    bad = next(
        (
            r.id
            for r in mine
            if r.prohibited
            and r.id not in cleared | replaced | reset
            and (r.kind != "implement" or r in changed)
        ),
        "",
    )
    if step >= 3 and (q.prohibited or (bad and not (takeover and valid and design.separated))):
        return no("held", q.prohibited or bad, "prohibited")
    covered = ""
    if q.automatic:
        limited = step > 2 or sum(r.automatic for r in steps) >= min((2, *f.limits))
        last = steps[-1] if steps else None
        if (
            last
            and last.step
            and not last.automatic
            and prev
            and prev.adverse
            and prev.build == build
            and (
                prev.prev == last.id
                or (
                    prev.kind == "test"
                    and by.get(prev.prev)
                    and by[prev.prev].kind == "review"
                    and by[prev.prev].prev == last.id
                )
            )
            and not any(r.covered == last.id for r in counts)
        ):
            if last.coordinator is None and limited:
                return unknown(last.id, "coordinator")
            if last.coordinator:
                covered = last.id
                state.update(covered=covered)
        if not covered and limited:
            return no("round_needs:coordinator", f"step {step}")
    elif step >= 3 and not q.coordinator:
        return no("not_authorized", "coordinator")

    if step >= 3 and not free:
        about = targets[-1].pr if takeover else pr or (prev.pr if prev else steps[-1].pr)
        if steps and not takeover and not about:
            about = steps[-1].pr
        head = dict(f.heads).get(about, f.head) if takeover else f.head
        reviews = [r for r in adverse if r.pr == about and r.id not in cleared]
        for r in sorted(reviews, key=lambda r: r.end, reverse=True):
            if not r.head or not head:
                return unknown(r.id, "head")
            if r.head == head:
                if r != prev:
                    return no("round_needs:finding", "cite " + r.id)
                break
        if not takeover and pr in prs and any(r.pr for r in steps) and not any(r.pr == pr for r in steps):
            return no("round_needs:finding", "that PR was replaced")
        used = [r for r in changed if q.finding and r.finding == q.finding and r.id not in cleared]
        if step == 4 and len(used) == 1 and used[0].step == 3:
            step = 5
            state.update(would=step)
        elif used and not covered:
            return no("round_needs:finding", used[0].id)
        if step in (3, 4, 6) and not covered and not q.finding:
            return no("round_needs:finding", "failure_rca")
        if (step == 5 or takeover) and not valid:
            return no("round_needs:design_ref", "design_ref")
        if step == 6:
            writers = [r for r in steps if r.step][-2:]
            wrote = {r.family for r in writers}
            if q.family and q.family in wrote:
                none = f.families and not set(f.families) - wrote
                return no("round_needs:family", "family", "none left" if none else "")
            if not q.family or "" in wrote:
                return unknown(next((r.id for r in writers if not r.family), q.id), "family")
    if step >= 3 and q.risk is None:
        return no("round_needs:risk", "risk_tier")
    if step >= 3 and q.risk == 3:
        s = q.signature
        if s and not f.head:
            return unknown(q.id, "head")
        if not (
            s
            and not s.used
            and s.issued <= f.now < s.expires <= s.issued + 48 * 3600
            and f.head
            and s.scope == (q.repo, q.issue, pr, build, f.head, q.id)
        ):
            return no("held", "signature", "signature")
    return Decision(build, step, **state)
