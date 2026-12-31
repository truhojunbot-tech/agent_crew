"""Draft of the cut rule (#1092). Pure: rows of the touched builds in, one answer out."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Row:
    id: str
    build: str
    kind: str = "implement"          # implement, review, test, design (approved design review)
    pr: int | None = None
    prev: str | None = None
    names: tuple = ()                # supersedes as posted
    takeover: bool = False           # names counted when it was admitted
    step: int | None = None
    at: float = 0                    # admission
    end: float | None = None         # None while a worker may still write
    head: str | None = None
    changed: bool = False            # digest before and after differ
    started: bool = True
    family: str = ""
    verdict: str = ""
    finding: str = ""
    design: str = ""
    hold: str = ""
    prohibited: str = ""
    automatic: bool = False
    free: tuple | None = None        # (head, base tip) of a free merge
    start: str | None = None
    covered: str = ""
    rebuild: bool = False            # the one takeover past the cap


@dataclass(frozen=True)
class Landing:
    pr: int
    at: float
    heads: frozenset | None = None   # None: the PR itself was merged; else the heads an integration PR carried


@dataclass(frozen=True)
class Request:
    id: str
    pr: int | None = None
    other_pr: int | None = None
    prev: str | None = None
    root: str | None = None
    names: tuple = ()
    finding: str = ""
    design: str = ""
    design_ok: bool = False
    automatic: bool = False
    coordinator: bool = False
    prohibited: str = ""
    separated: bool = False
    family: str = ""
    tier3: bool = False
    signed: bool = False
    hold: str = ""
    unrelated: tuple = ()            # PRs of the issue the poster declares to be other work


@dataclass(frozen=True)
class Facts:
    now: float
    links: dict                      # field -> build, or None when the named thing does not exist
    head: str | None = None          # current head of the PR the request or its assessment is on
    landings: tuple = ()
    used: frozenset = frozenset()    # assessments that another working row already cited
    limit: int = 2
    new_branch: bool = False         # proven: starts outside the approved PR
    conflict: bool = False           # git: head conflicts with the base tip on an open PR
    base: str = ""
    unlanded: tuple = ()             # PRs of the same issue, refused or with a fix round, and not landed
    design_at: float = 0             # newest landing of an approved design for this issue


@dataclass(frozen=True)
class Answer:
    step: int | None = None
    code: str = ""
    block: str = ""
    build: str = ""
    takeover: bool = False
    free: tuple | None = None
    covered: str = ""
    would: int = 0
    rounds: int = 0
    rebuild: bool = False


def approval(rows, review):
    """The newest review of the head approves and no later review or test of that head is adverse."""
    if not review or review.kind != "review" or review.verdict != "approve" or not review.head:
        return False
    same = [r for r in rows if r.kind in ("review", "test") and r.head == review.head and r.pr == review.pr and r.end]
    return not any(r.end >= review.end and r.id != review.id
                   and (r.kind == "review" or r.verdict in ("fail", "request_changes")) for r in same)


def counted(rows, landings):
    """(ids cleared by a landing, ids replaced by a changed takeover)"""
    work = [r for r in rows if r.kind == "implement"]
    cleared, replaced = set(), set()
    behind = lambda t: {r.id for r in work if r.at < t.at and r.id != t.id}
    for r in work:
        if r.takeover and r.changed and r.end:
            replaced |= behind(r)
    for x in landings:
        for r in work:
            if r.pr == x.pr and r.end and r.end < x.at and (x.heads is None or r.head in x.heads):
                cleared.add(r.id)
                if r.takeover and r.changed:
                    cleared |= behind(r)
    return cleared, replaced


def decide(q, rows, f):
    by = {r.id: r for r in rows}
    prev = by.get(q.prev)
    pr = q.pr or q.other_pr
    build = q.id
    state = {}

    def no(code, block=""):
        return Answer(None, code, block, build, **state)

    if q.pr and q.other_pr and q.pr != q.other_pr:
        return no("lineage_conflict", "pr_number")
    fresh = (not (pr or q.root or q.names) and f.new_branch and approval(rows, prev)
             and not any(r.hold for r in rows if r.build == prev.build))
    links = {k: v for k, v in f.links.items() if k not in ("prev", "pr")}
    if pr and f.links.get("pr"):
        links.pop("root", None)
        links["pr"] = f.links["pr"]
    plan = prev and prev.kind == "design" and not any(r.hold for r in rows if r.build == prev.build)
    if not links.get("pr") and q.prev and not fresh and not plan:
        links["prev"] = f.links.get("prev")
    builds = sorted({v for v in links.values() if v})
    if len(builds) > 1:
        return no("lineage_conflict", " / ".join(f"{k}={v}" for k, v in links.items()))
    build = builds[0] if builds else q.id
    for k, v in links.items():
        if v is None:
            return no("unknown_reference", k)
    if not builds and not pr and not q.automatic:
        parent = prev.pr if prev else None
        left = [n for n in f.unlanded if n != parent and n not in q.unrelated]
        if left:
            return no("round_needs:supersedes", "replaces or unrelated: " + ", ".join(map(str, left)))
    mine = [r for r in rows if r.build == build]
    work = [r for r in mine if r.kind == "implement"]
    for r in mine:
        if r.hold:
            return no("held", r.id)
    if q.hold:
        return no("held", q.hold)
    active = [r for r in work if r.end is None]             # queued or running
    for r in active:
        if pr and r.pr == pr or f.head and r.start == f.head:
            return no("sibling_active", r.id)

    cleared, replaced = counted(mine, f.landings)
    changed = [r for r in work if r.changed or r in active]    # an active row counts until it ends
    rebuilt = any(r.rebuild for r in changed)                  # one per build, also while it runs
    since = max((r.at for r in changed if r.rebuild and r.end), default=0)      # a finished rebuild starts a new count
    counts = [r for r in changed if r.id not in cleared and r.at >= since]
    steps = [r for r in counts if r.id not in replaced]
    ids = {r.id for r in steps}
    spent = {n for r in changed for n in r.names}
    takeover = any(n not in spent and any(r.id in ids and (r.pr == n or r.id == n or r.build == n) for r in steps)
                   for n in q.names)
    step = 3 if takeover else max((r.step or 0 for r in steps if not r.free), default=-1) + 1
    rounds = sum(not r.free and (r.step or 0) > 0 for r in counts)
    state.update(takeover=takeover, would=step, rounds=rounds)

    # one free merge of the base branch
    pair = (f.head, f.base)
    free = bool(not takeover and not q.automatic and pr and f.conflict and prev and prev.pr == pr
                and prev.head == f.head and approval(mine, prev) and any(r.pr == pr for r in steps)
                and not any(r.free and (r.free == pair or r.free[1] == f.base) for r in changed))

    capped = "14 rounds" if step > 0 and rounds >= 14 else "2 takeovers" if takeover and (
        rebuilt or sum(r.takeover for r in counts) >= 2) else ""
    refused = max((r.end for r in mine if r.kind in ("review", "test") and r.end
                   and r.verdict in ("fail", "request_changes")), default=0)
    if not free and capped and (rebuilt or not takeover or f.design_at <= refused):
        return no("takeovers_spent", capped + ("" if rebuilt else ": merge a revised design"))
    state.update(rebuild=bool(capped and not free))
    if step > 6 and not free:
        return no("rounds_spent", str(step))
    bad = q.prohibited or next((r.prohibited for r in steps if r.prohibited), "")
    if step >= 3 and bad and not (takeover and q.separated and not q.prohibited):
        return no("held", bad)

    covered = ""
    if q.automatic:
        last = max(steps, key=lambda r: r.at, default=None)
        if (last and not last.automatic and not last.free and last.step and prev and prev.at > last.at
                and not any(r.covered == last.id for r in changed)):
            covered = last.id
        if not covered and (step > 2 or 1 + sum(r.automatic for r in steps) > min(2, f.limit)):
            return no("round_needs:coordinator", str(step))
    elif step >= 3 and not q.coordinator:
        return no("not_authorized")
    if step >= 3 and not free:
        about = prev.pr if prev else pr or next((n for n in q.names if isinstance(n, int)), None)
        adverse = [r for r in mine if r.kind in ("review", "test") and r.pr == about and r.head == f.head
                   and r.end and r.verdict in ("fail", "request_changes")]
        newest = [r for r in adverse if r.end == max(x.end for x in adverse)]
        if newest and prev not in newest:
            return no("round_needs:finding", "cite " + newest[0].id)
        if not takeover and pr and any(r.pr for r in steps) and not any(r.pr == pr for r in steps):
            return no("round_needs:finding", "that PR was replaced")
        third = [r for r in changed if q.finding and r.finding == q.finding and r.id not in cleared]
        if step == 4 and len(third) == 1 and third[0].step == 3:
            step = 5
        elif third and not covered:
            return no("round_needs:finding", "used finding of " + third[0].id)
        if step in (3, 4, 6) and not covered and not q.finding:
            return no("round_needs:finding", "none given")
        if (step == 5 or takeover) and (not q.design_ok or any(r.design == q.design for r in changed)):
            return no("round_needs:design_ref")
        if step == 6:
            wrote = {r.family for r in sorted((r for r in steps if not r.free), key=lambda r: r.end)[-2:]}
            if q.family in wrote:
                return no("round_needs:family")
    if step >= 3 and q.tier3 and not q.signed:
        return no("held", "signature")
    return Answer(step, build=build, covered=covered, free=pair if free else None, **state)
