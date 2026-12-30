"""Pure lineage rule v4.2. All times are UTC seconds. No admission callers yet.

Rows carry normalized typed build IDs. Facts are authoritative observations,
never claims copied from the poster. In particular, pass verified approvals,
signature, landing bindings, holds, poster identity and routing from readers.
"""
import hashlib
import re
from dataclasses import dataclass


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
    takeover: str = ""
    separated: bool = False

    def valid(self, takeover: str | None, reserved: list["Row"]) -> bool:
        if (not self.id or not self.approved or self.approved != self.current
                or not self.author or not self.reviewer or self.author == self.reviewer):
            return False
        return takeover is None or (
            self.takeover == takeover and all(r.design_id != self.id for r in reserved)
        )


@dataclass(frozen=True)
class Signature:
    scope: tuple  # repo, issue, PR, root, review, head, task
    issued: float
    expires: float
    used: bool = False


@dataclass(frozen=True)
class Request:
    id: str
    repo: str
    risk: int
    issue: int | None = None
    pr: int | None = None
    context_pr: int | None = None
    prev: str | None = None
    root: str | None = None
    supersedes: tuple[str | int, ...] = ()
    finding: str = ""  # canonical identity of a validated finding and cause
    design: Design | None = None
    automatic: bool = False
    prohibited: str = ""  # external, irreversible or excluded capability


@dataclass(frozen=True)
class Row:
    id: str
    build: str
    repo: str
    pr: int | None
    kind: str = "implement"  # design denotes an approved design parent only
    prev: str | None = None
    parents: tuple[str, ...] = ()  # superseded build IDs on the takeover root
    step: int | None = None  # None only on rule-1 implementations
    end: float | None = None
    active: bool = False
    settled: bool = True  # no remaining worker, helper or push
    limit: float | None = None
    start_head: str | None = None
    head: str | None = None
    before: str | None = None
    after: str | None = None
    family: str = ""
    adverse: bool = False
    finding: str = ""
    design_id: str = ""
    hold: str = ""
    prohibited: str = ""


@dataclass(frozen=True)
class Landing:
    pr: int
    head: str
    at: float
    carrier: int | None = None
    on_base: bool = True


@dataclass(frozen=True)
class Facts:
    now: float
    head: str | None = None  # superseded head on takeover
    coordinator: bool = False
    family: str = ""
    families: tuple[str, ...] = ()
    limits: tuple[int, ...] = ()  # crew, task, quota and inherited grants
    automatic_guard: str = ""  # failure of an existing pipeline check
    signature: Signature | None = None
    hold: str = ""
    landings: tuple[Landing, ...] = ()
    joined: tuple[str, ...] = ()  # already established joins only
    legacy: bool = False  # ordinary unmixed rule-1 continuation
    impossible: bool = False  # correction or separation impossible
    recognition_failed: bool = False
    recoverable: bool = False
    unresolved: bool = False  # coordinator could not settle the worker


@dataclass(frozen=True)
class Decision:
    step: int | None = None
    code: str = ""
    block: str = ""
    action: str = ""
    actor: str = ""
    legacy: bool = False  # route back, never an admission


REFER = "Stop and refer to Alfred for closure or a design decision"
TAKEOVERS = "Stop and bring the last takeover findings to Alfred for a signed disposition"
HOLDS = {
    "github": ("Retry the required read on recovery", "crew"),
    "suspended": ("Decide the disposition of the posted list", "Alfred"),
    "pending": ("Seek the owner's decision through Alfred", "coordinator"),
    "denied": ("Stop work covered by the denial", "coordinator"),
    "unreadable": ("Restore the authoritative receipt and enforce its disposition", "Alfred"),
    "signature": (("Obtain Alfred's fresh single-use signature bound to project, issue, PR, "
                  "root, review, head and task for at most 48 hours"), "coordinator"),
}


def decide(q: Request, rows: list[Row], f: Facts) -> Decision:
    """Select one step or one blocking fact, action and actor (§10).

    Supply rows in creation order, including earlier attempts, assessment
    parents and declared predecessors. The current request is not a row.
    """
    if f.legacy:
        return Decision(legacy=True)

    def refuse(code, block, action, actor="coordinator"):
        return Decision(None, code, block, action, actor)

    def correct(code, block, action, actor="coordinator"):
        if f.impossible:
            return refuse(code, block, REFER)
        return refuse(code, block, action, actor)

    def conflict(block, stored=False):
        if stored:
            return refuse("lineage_conflict", block, "Stop and refer the record defect to Alfred")
        return correct("lineage_conflict", block, "Reconcile links and PRs to one acyclic "
                       "same-project build and repost", poster)

    def hold(reason, block):
        action, actor = HOLDS.get(reason, (f"Stop affected work until cleared by {reason}", "crew"))
        return refuse("held", block, action, actor)

    def evidence(row):
        if row.end is None or f.now < row.end + 3600:
            return refuse("held", row.id, "Retry evidence recovery at each request", "crew")
        return refuse("held", row.id, "Recover and verify the evidence" if f.recoverable else REFER)

    def need(field, action, block=None):
        return correct("round_needs:" + field, block or field, action)

    poster = "coordinator" if q.automatic else "poster"
    if q.pr and q.context_pr and q.pr != q.context_pr:
        return conflict(f"pr_number {q.pr} / context.pr_number {q.context_pr}")
    pr = q.pr or q.context_pr
    by_id = {r.id: r for r in rows}
    builds = {r.build for r in rows if r.repo == q.repo}
    links = {r.build for r in rows if pr and r.pr == pr and r.repo == q.repo}
    previous = by_id.get(q.prev)
    missing = ""
    if q.prev == q.id or q.id in q.supersedes:
        return conflict(q.id)
    if q.prev and not previous:
        missing = q.prev
    if q.root and q.root != q.id:
        named = by_id.get(q.root)
        if named and named.repo != q.repo:
            return conflict(q.root)
        if named or q.root in builds:
            links.add(named.build if named else q.root)
        elif any(r.build == q.root for r in rows):
            return conflict(q.root)
        else:
            missing = q.root
    # A retry can identify its takeover by PR or root and its assessment
    # by a direct predecessor. Only an unspent takeover may use that link.
    predecessors = {r.build: r.parents for r in rows if r.repo == q.repo and r.parents}
    parent_review = False
    if previous:
        if previous.repo != q.repo:
            return conflict(previous.id)
        parent_review = (not q.supersedes and previous.kind in ("review", "test")
                         and any(previous.build in predecessors.get(b, ()) for b in links))
        if not parent_review and previous.kind in ("implement", "review", "test"):
            links.add(previous.build)
    targets = set()
    for ref in q.supersedes:
        found = {r.build for r in rows if r.repo == q.repo and
                 (r.pr == ref if isinstance(ref, int) else r.build == ref)}
        if not found:
            if ref in by_id or any(r.pr == ref or r.build == ref for r in rows):
                return conflict(str(ref))
            missing = str(ref)
        targets.update(found)
    if len(links) > 1 or (targets and not links <= targets):
        return conflict(" / ".join(sorted(links | targets)))
    root = next(iter(links), q.id)
    parents = predecessors.get(root, ())
    selected = links | targets | set(f.joined)
    # A takeover closes its predecessors, but keeps their holds and reservations.
    while True:
        chain = [r for r in rows if r.repo == q.repo and
                 (r.build in selected or selected.intersection(r.parents))]
        expanded = selected | {r.build for r in chain} | {p for r in chain for p in r.parents}
        if expanded == selected:
            break
        selected = expanded
    closed = {p for r in chain for p in r.parents}
    if closed - builds:
        return conflict(min(closed - builds), stored=True)
    implementations = [r for r in chain if r.kind == "implement"]
    # A cycle of supersedes edges is a stored conflict even without prev links.
    remaining = {r.build: set(r.parents) for r in chain if r.parents}
    while remaining:
        leaves = {b for b, parents in remaining.items() if not parents.intersection(remaining)}
        if not leaves:
            return conflict(min(remaining), stored=True)
        for build in leaves:
            del remaining[build]
    for row in chain:
        seen = set()
        parent = row
        while parent:
            if parent.id in seen or parent.prev == q.id:
                return conflict(row.id, stored=True)
            seen.add(parent.id)
            parent = by_id.get(parent.prev)
        if row.hold:
            return hold(row.hold, row.id)
    if f.hold and (f.hold != "github" or links or targets or pr):
        return hold(f.hold, f.hold)
    for row in implementations:
        if row.active and (row.limit is None or f.now < row.limit):
            return refuse("sibling_active", row.id, "Wait for this row to release its slot", "crew")
        if row.active or not row.settled:
            if row.limit is None or f.now < row.limit + 3600:
                return refuse("held", row.id, "Wait for writers and pushes, stopping the worker "
                              "at its limit", "crew")
            return refuse("held", row.id, REFER if f.unresolved else
                          "Resolve outstanding workers, helpers and pushes")
        if not row.before or not row.after:
            return evidence(row)
    if missing:
        return correct("unknown_reference", missing, "Correct the reference to a valid target "
                       "and repost", poster)
    if type(q.risk) is not int or not 0 <= q.risk <= 3:
        return need("risk", "State the risk tier and repost")

    count = len({r.build for r in chain if r.parents})
    takeover = bool(targets)
    if (takeover and count >= 2) or (not takeover and root in closed and count >= 2):
        return refuse("takeovers_spent", "supersedes", TAKEOVERS)
    if root in closed or targets & closed:
        return conflict("closed predecessor")
    if takeover and len(targets) > 1 and not targets <= set(f.joined) | {root}:
        return conflict("supersedes")

    resets = []
    for landing in f.landings:
        if not landing.on_base or not any(r.build not in closed and r.pr == landing.pr
                                         and r.head == landing.head
                                         for r in implementations):
            continue
        carriers = {x.carrier for x in f.landings if x.pr == landing.pr and
                    x.head == landing.head and x.on_base and x.carrier}
        if not landing.carrier or len(carriers) == 1:
            resets.append(landing.at)
    landed = max(resets, default=0)
    reserved, spent, legacy = [], [], {}
    writers = []
    originals = {}
    joined_rounds = 0
    for row in implementations:
        if row.step is None:
            originals.setdefault(row.build, row.id)
        changed = row.before != row.after
        if changed or not (row.start_head and row.start_head == row.head == f.head):
            reserved.append(row)
        if not changed:
            continue
        if f.joined and (row.end is None or row.end >= landed):
            if row.end is None:
                return evidence(row)
            if row.step not in (None, 0) or (row.step is None and row.id != originals[row.build]):
                joined_rounds += 1
        if takeover or row.build in closed:
            continue
        if row.end is None:
            return evidence(row)
        # Landing resets spent steps, but the last two writers can straddle it.
        if row.step != 0 and row.id != originals.get(row.build):
            writers.append(row)
        if row.end < landed:
            continue
        if row.step is None:
            steps = legacy.setdefault(row.build, 0)
            legacy[row.build] = min(6, steps + int(row.id != originals[row.build]))
        spent.append(row)

    highest = max([r.step for r in spent if r.step is not None] + list(legacy.values()), default=-1)
    retry = bool(parents) and not takeover and highest < 0 and not landed
    if parent_review and not retry:
        return conflict(" / ".join(sorted((root, previous.build))))
    first = takeover or retry
    step = 3 if first else highest + 1
    if joined_rounds >= 14:
        if count >= 2:
            return refuse("takeovers_spent", root, TAKEOVERS)
        return refuse("rounds_spent", root, REFER)
    if step > 6:
        if count >= 2:
            return refuse("takeovers_spent", root, TAKEOVERS)
        return correct("rounds_spent", root, "Submit a takeover with a new approved design "
                       "and all first-row requirements")
    request_root = q.id if takeover else root
    valid_design = q.design is not None and q.design.valid(request_root if first else None, reserved)
    if step >= 3:
        exempt = closed.difference(parents) if retry else closed
        prohibited = q.prohibited or next((r.prohibited for r in implementations
                                          if r.prohibited and r.build not in exempt), "")
        if prohibited and (q.prohibited or not first or not valid_design or not q.design.separated):
            return correct("held", prohibited, "Submit a reversible internal takeover with a new "
                           "independently approved design confirming complete separation")
    if q.automatic:
        if f.automatic_guard:
            return need(f.automatic_guard, "Correct the automatic fix prerequisite and repost")
        if step > min((2, *f.limits)):
            return need("coordinator", "Submit manually from the project coordinator session")
    if step >= 3 and not f.coordinator:
        if f.recognition_failed:
            return refuse("not_authorized", "poster", "Report the recognition defect to Alfred")
        return correct("not_authorized", "poster", "Repost with the correct coordinator name "
                       "from this project's coordinator session", "project coordinator")
    used = {r.prev for r in reserved if r.prev}
    if step >= 3:
        review_builds = parents if retry else targets or {root}
        reviews = [r for r in chain if r.kind in ("review", "test") and r.adverse
                   and r.build in review_builds and r.head == f.head and r.end is not None]
        newest = max((r.end for r in reviews), default=None)
        latest = [r.id for r in reviews if r.end == newest]
        review = q.prev
        if retry and review is None and len(latest) == 1:
            review = latest[0]
        if q.risk == 3:
            sig = f.signature
            scope = (q.repo, q.issue, pr, request_root, review, f.head, q.id)
            if (not sig or sig.used or sig.scope != scope or not q.issue or not f.head
                    or not sig.issued <= f.now < sig.expires or sig.expires - sig.issued > 172800):
                return hold("signature", "signature")
        if not f.head:
            return evidence(previous or implementations[-1]) if previous or implementations else hold("github", "head")
        if len(latest) != 1 or latest[0] in used:
            return need("finding", "Request a fresh adverse review or failed test of the "
                        "required head", "prev_task_id")
        if review != latest[0]:
            return need("finding", "Set prev_task_id to the newest eligible assessment and repost",
                        latest[0])
    elif q.prev in used:
        return need("finding", "Request a fresh assessment of the required head", q.prev)

    repeated = [r for r in reserved if q.finding and q.finding == r.finding]
    if step == 4 and any(r.step == 3 and r in spent for r in repeated):
        step = 5
    elif repeated:
        return need("finding", "Supply a new unused finding and its cause")
    if step in (3, 4, 6) and not q.finding.strip():
        return need("finding", "Supply what failed and why")
    if (step == 5 or first) and not valid_design:
        if repeated:
            return need("design_ref", "Supply the independently approved step-5 design")
        return need("design_ref", "Supply a valid independently approved design_ref")
    if step == 6:
        writers = sorted(writers, key=lambda r: r.end)[-2:]
        if len(writers) < 2:
            return evidence(spent[-1])
        for row in writers:
            if not row.family:
                return evidence(row)
        allowed = set(f.families) - {r.family for r in writers}
        if not allowed:
            return refuse("round_needs:family", "family", "Seek Alfred's signed decision")
        if f.family not in allowed:
            return need("family", "Select an eligible provider family")
    return Decision(step=step)
