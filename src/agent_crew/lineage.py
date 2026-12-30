"""Pure v4.3 rule. Supply authoritative as-of facts and rows in admission order.
Repo is the actual PR repository, including for historical rows. Times are UTC seconds.
"""
import hashlib
import re
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter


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
    admitted: float | None = None
    verdict: str = ""
    coordinator: bool = False
    automatic: bool = False
    coverage: str = ""
    free_pair: tuple[str, str] | None = None
    incorporated: bool | None = None

    @property
    def no_work(self) -> bool:
        return self.settled and not self.active and bool(self.before) and self.before == self.after


@dataclass(frozen=True)
class Landing:
    pr: int
    head: str
    at: float
    carrier: int | None = None
    on_base: bool = True
    repo: str = ""
    verified: bool = False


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
    heads: dict[str, tuple[str, float | None]] | None = None  # target head and last change
    earlier_head: str = ""
    independent: bool | None = None  # verified distinct branch, tip, PR and no commit join
    open_pr: bool = False
    base: str = ""
    conflict: bool | None = None
    prior: tuple[Row, ...] = ()  # reservation owners outside the selected history


@dataclass(frozen=True)
class Decision:
    step: int | None = None
    code: str = ""
    block: str = ""
    action: str = ""
    actor: str = ""
    legacy: bool = False  # route back, never an admission
    build: str = ""
    parents: tuple[str, ...] = ()
    free_pair: tuple[str, str] | None = None
    coverage: str = ""
    threshold: int | None = None  # ordinary step if replaying a refused historical attempt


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


def periods(rows, f):
    """Apply verified landings to the declarations in force at that instant."""
    events = [x for x in f.landings if x.verified and x.on_base and x.head
              and x.at is not None and x.at < f.now]
    reset, finished, applied = {}, set(), set()
    for x in sorted(events, key=lambda x: x.at):
        key = (x.repo, x.pr, x.head)
        if key in applied:
            continue
        if x.carrier and len({y.carrier for y in events if y.carrier and
                              (y.repo, y.pr, y.head) == key}) != 1:
            continue
        for r in rows:
            if (r.repo, r.pr, r.head) != key or r.end is None or r.end >= x.at:
                continue
            if any(a.build == r.build and a.end and r.end < a.end < x.at and a.head != x.head
                   and a.before != a.after for a in rows):
                continue
            applied.add(key)
            earlier = {a.build: a.parents for a in rows if a.parents and
                       a.admitted is not None and a.admitted < x.at and a.build not in finished}
            reset[r.build] = x.at
            successor = any(r.build in a.parents and a.build not in finished
                            and (a.admitted is None or a.admitted <= x.at) for a in rows)
            if r.build in earlier and not successor:
                chain = linked_builds({r.build}, earlier)
                finished.update(chain)
                reset.update(dict.fromkeys(chain, x.at))
    parents = {r.build: r.parents for r in rows if r.parents and r.build not in finished}
    return reset, parents


def linked_builds(seeds, parents, *, both_ways=False):
    """Follow active declarations to predecessors, or throughout the chain for shared guards."""
    members = set(seeds)
    while True:
        size = len(members)
        for build, links in parents.items():
            if build in members or (both_ways and members.intersection(links)):
                members.add(build)
                members.update(links)
        if len(members) == size:
            return members


def decide(q: Request, rows: list[Row], f: Facts) -> Decision:
    """Rows exclude the launching task. Prior reservations may include its own."""
    root, declared, step = q.id, (), None
    if f.legacy and not (q.supersedes or f.joined):
        return Decision(legacy=True)

    def refuse(code, block, action, actor="coordinator"):
        return Decision(None, code, block, action, actor, build=root, parents=declared, threshold=step)

    def correct(code, block, action, actor="coordinator"):
        return refuse(code, block, REFER) if f.impossible else refuse(code, block, action, actor)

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
    if not q.repo:
        return hold("github", q.id)
    if q.pr and q.context_pr and q.pr != q.context_pr:
        return conflict(f"pr_number {q.pr} / context.pr_number {q.context_pr}")
    pr = q.pr or q.context_pr
    by_id = {r.id: r for r in rows}
    previous = by_id.get(q.prev)
    local = [r for r in rows if r.repo == q.repo]
    builds = {r.build for r in local}
    work = [r for r in local if r.kind == "implement"]
    raw = {r.build: r.parents for r in work if r.parents}

    def pr_builds(number):
        matches = {r.build for r in local if r.pr == number}
        return {b for b in matches if b not in linked_builds(matches - {b}, raw)}

    links = pr_builds(pr) if pr else set()
    targets = set()
    missing = None
    references = {q.prev, q.root, pr, *q.supersedes} - {None}
    for row in rows:
        if not row.repo and references.intersection((row.pr, row.id, row.build)):
            return evidence(row)
    if q.prev == q.id or q.id in q.supersedes:
        return conflict(q.id)
    for ref in (q.prev, q.root, *q.supersedes):
        if ref is None or ref == q.id:
            continue
        named = by_id.get(ref)
        if ref == q.prev or ref == q.root and named:
            found = {named.build} if named and named.repo == q.repo else set()
        else:
            found = pr_builds(ref) if isinstance(ref, int) else builds.intersection({ref})
        if len(found) != 1:
            if named or any(ref in (r.build, r.pr) for r in rows):
                return conflict(str(ref))
            missing = str(ref)
        if ref == q.root:
            links.update(found)
        if ref in q.supersedes:
            targets.update(found)
    try:
        TopologicalSorter(raw).prepare()
        TopologicalSorter({r.id: [r.prev] for r in local if r.prev} | {q.id: [q.prev]}).prepare()
    except CycleError as exc:
        return conflict(exc.args[1][0], stored=True)
    if any(p not in builds for r in work for p in r.parents):
        return conflict("supersedes", stored=True)
    reset, parents = periods(work, f)
    heads = f.heads or {}
    for b in targets.intersection(reset):
        target_head, changed = heads.get(b, (None, None))
        unresolved = any(r.build == b and (r.active or not r.settled or not r.after or not r.before
                         or r.end is None or r.end >= reset[b] and r.after != r.before) for r in work)
        covered = any(r.build == b and r.head == target_head and r.end is not None
                      and r.end < reset[b] for r in work)
        if covered and target_head and not unresolved and changed is not None and changed < reset[b]:
            targets.remove(b)

    def latest(builds, head, adverse=False):
        reviews = [r for r in local if r.build in builds and r.kind in ("test", "review")
                   and head and r.head == head and r.end is not None and r.end <= f.now
                   and not r.active and (not adverse or r.adverse)]
        last = max((r.end for r in reviews), default=None)
        winners = [r for r in reviews if r.end == last]
        return winners[0] if len(winners) == 1 else None

    # A cited assessment stays reserved even when its successor split off.
    owners = [r for r in work + list(f.prior) if r.id != q.id and r.repo == q.repo]
    reservations = [r for r in owners
                    if not (r.no_work and r.start_head and r.start_head == r.head == f.head)]
    used = {r.prev for r in reservations if r.prev}
    assessment = previous and previous.kind in ("review", "test")
    approved = assessment and previous.pr and previous.verdict == "approve" and not previous.adverse
    split = (approved and not previous.hold and f.independent
             and not (pr or q.root or q.supersedes or f.joined) and q.prev not in used
             and latest({previous.build}, f.earlier_head) == previous)
    parent_review = assessment and (previous.build in targets or
                                    any(previous.build in parents.get(b, ()) for b in links))
    if previous and previous.kind != "design" and not (parent_review or split):
        links.add(previous.build)
    if len(links) > 1:
        return conflict(" / ".join(sorted(links)))
    root = next(iter(links), q.id)
    if links and targets:
        if root in targets or not targets <= linked_builds({root}, parents):
            return conflict("supersedes")
        targets.clear()
    if len(targets - set(f.joined)) > 1:
        return conflict("supersedes")
    declared = tuple(sorted(targets))
    selected = linked_builds(links | targets | set(f.joined), parents, both_ways=True)
    chain = [r for r in local if r.build in selected]
    prior = [r for r in owners if r.build in selected or (pr and r.pr == pr)]
    reserved = [r for r in reservations if r.build in selected]
    if selected - builds:
        return conflict(min(selected - builds), stored=True)
    closed = {p for b in selected for p in parents.get(b, ())}
    implementations = [r for r in chain if r.kind == "implement"]
    for row in chain:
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
        if row.free_pair and row.before != row.after and (not row.head or row.incorporated is None):
            return evidence(row)
    if missing is not None:
        return correct("unknown_reference", missing, "Correct the reference to a valid target "
                       "and repost", poster)
    if type(q.risk) is not int or not 0 <= q.risk <= 3:
        return need("risk", "State the risk tier and repost")

    count = len(selected.intersection(parents))
    takeover = bool(targets)
    if count >= 2 and (takeover or root in closed):
        return refuse("takeovers_spent", "supersedes", TAKEOVERS)
    if root in closed or targets & closed:
        return conflict("closed predecessor")
    writers, spent = [], []
    legacy, originals = {}, {}
    rounds = 0
    for r in implementations:
        original = r.step is None and originals.setdefault(r.build, r.id) == r.id
        if r.free_pair:
            continue
        if r.end is None and (f.joined or not takeover and r.build not in closed):
            return evidence(r)
        if r.no_work:
            continue
        charged = not original and r.step != 0
        if charged and r.build not in closed:
            writers.append(r)
        if r.end is None or r.end < reset.get(r.build, 0):
            continue
        rounds += charged
        if takeover or r.build in closed:
            continue
        spent.append(r)
        if r.step is None:
            legacy[r.build] = min(6, legacy.get(r.build, 0) + int(not original))
    highest = max([r.step for r in spent if r.step is not None] + list(legacy.values()), default=-1)
    current = [r for r in spent if r.build == root]
    retry = root in parents and not current
    if parent_review and not (retry or takeover):
        return conflict(previous.id)
    first = takeover or retry
    step = 3 if first else highest + 1
    pair = (f.head, f.base)
    own = next((r for r in f.prior if r.id == q.id), None)
    free = (not first and not q.automatic and pr and f.open_pr and f.base and f.conflict
            and (not own or own.free_pair == pair and own.prev == q.prev)
            and approved and previous.pr == pr and q.prev not in used
            and latest({root}, f.head) == previous and any(r.pr == pr and r.build == root for r in work))
    for r in prior:
        if not r.free_pair or r.no_work:
            continue
        if free and r.free_pair[1] == f.base and (not r.after or not r.head or r.incorporated is None):
            return evidence(r)
        if r.free_pair == pair or r.free_pair[1] == f.base and r.incorporated is not True:
            free = False
    if not free and (step > 6 or f.joined and rounds >= 14):
        if count >= 2:
            return refuse("takeovers_spent", root, TAKEOVERS)
        if f.joined and rounds >= 14:
            return refuse("rounds_spent", root, REFER)
        return correct("rounds_spent", root, "Submit a takeover with a new approved design "
                       "and all first-row requirements")
    valid_design = q.design and q.design.valid(root if first else None, reserved)
    review_builds = set(parents[root]) if retry else targets or {root}
    if step >= 3:
        exempt = closed - review_builds
        prohibited = q.prohibited or next((r.prohibited for r in implementations
                                          if r.prohibited and r.build not in exempt), "")
        if prohibited and (q.prohibited or not first or not valid_design or not q.design.separated):
            return correct("held", prohibited, "Submit a reversible internal takeover with a new "
                           "independently approved design confirming complete separation")
    coverage = ""
    if q.automatic:
        if f.automatic_guard:
            return need(f.automatic_guard, "Correct the automatic fix prerequisite and repost")
        used_grants = {r.coverage for r in prior}
        automatic_count = 1
        for row in reversed(current):
            if (row.coordinator and not row.automatic and row.step
                    and (row.admitted or 0) >= reset.get(root, 0)):
                if (not first and automatic_count == 1 and row.id not in used_grants
                        and (not own or own.coverage == row.id)):
                    coverage = row.id
                break
            automatic_count += row.automatic
        ceiling = min(f.limits, default=2)
        if automatic_count > ceiling or (not coverage and step > min(2, ceiling)):
            return need("coordinator", "Review the attached assessment and submit the correction")
    if step >= 3 and not (f.coordinator or coverage):
        if f.recognition_failed:
            return refuse("not_authorized", "poster", "Report the recognition defect to Alfred")
        return correct("not_authorized", "poster", "Repost with the correct coordinator name "
                       "from this project's coordinator session", "project coordinator")
    head = f.head
    if first:
        cited = assessment and previous.build in review_builds
        target = previous.build if cited else min(review_builds)
        head = heads.get(target, (f.head if len(review_builds) == 1 else None,))[0]
    newest = previous if free else latest(review_builds, head, True)
    review = newest.id if newest and retry and not q.prev else q.prev
    if step >= 3 and q.risk == 3:
        sig = f.signature
        scope = (q.repo, q.issue, pr, root, review, head, q.id)
        if (not sig or sig.used or sig.scope != scope or not q.issue or not head
                or not sig.issued <= f.now < sig.expires or sig.expires - sig.issued > 172800):
            return hold("signature", q.id if q.automatic else "signature")
    if step >= 3 and not head:
        return evidence(previous or chain[-1])
    if review in used or (step >= 3 or coverage) and (not newest or newest.id in used):
        return need("finding", "Request a fresh adverse review or failed test of the "
                    "required head", review or "prev_task_id")
    if (step >= 3 or coverage) and review != newest.id:
        return need("finding", "Set prev_task_id to the newest eligible assessment and repost",
                    newest.id)
    if free:
        return Decision(step, build=root, free_pair=pair)
    finding = newest.finding if coverage and newest else q.finding
    repeated = [r for r in reserved if finding and finding == r.finding]
    if step == 4 and any(r.step == 3 and r in spent for r in repeated):
        step = 5
    elif repeated:
        return need("finding", "Supply a new unused finding and its cause")
    if (coverage and not finding) or (step in (3, 4, 6) and not finding.strip()):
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
    return Decision(step, build=root, parents=declared, coverage=coverage)
