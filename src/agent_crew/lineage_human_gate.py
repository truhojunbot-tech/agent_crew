"""#1081 c-r: admission authority is the cascade's durable cap refusal.

Owner 4085: "enforce existing STOP/HOLD/HUMAN_GATE/cap, no new policy".
405-v1.1: "up to 2 extra bounded rounds, one at a time, each naming its finding".
No status, outbox, or round-disposition inference belongs in this gate.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import re
import time

from agent_crew.risk_tier import risk_declaration
from agent_crew.role_mapping import provider_family


class LineageHumanGateError(Exception):
    code = "LINEAGE_HUMAN_GATE"

    def __init__(self, blocking_task_id, reason, admitted_task_id=None):
        self.blocking_task_id = blocking_task_id
        self.reason = reason
        self.admitted_task_id = admitted_task_id
        super().__init__(f"{self.code}: {reason}; blocking_task_id={blocking_task_id}"
                         f"; admitted_task_id={admitted_task_id}")



class LineageSiblingActiveError(LineageHumanGateError):
    code = "LINEAGE_SIBLING_ACTIVE"

    def __init__(self, survivor):
        super().__init__(survivor, f"sibling_active:{survivor}", survivor)


def active_implement_sibling(conn, *, project, pr_number, task_context, task_id,
                             parsed=None):
    """Identify siblings using explicit edges, never shared issue metadata.

    Called under the queue writer lock. A PR match is independently sufficient;
    without it, both the root and the review/test finding must match.

    #1194: ``parsed`` is :func:`_project_rows` for the same project, already
    read; it is walked in the ``ORDER BY created_at, task_id`` this query used.
    """
    by_id = {}
    if parsed is not None:
        for row, context, _, _ in sorted(parsed, key=lambda entry: _sqlite_desc_key(entry[0])):
            by_id[row["task_id"]] = (row, context)
    else:
        rows = conn.execute(
            "SELECT task_id, task_type, status, pr_number, context FROM tasks "
            "WHERE project=? ORDER BY created_at, task_id", (project,),
        ).fetchall()
        for row in rows:
            try:
                context = json.loads(row["context"])
            except (TypeError, ValueError):
                context = {}
            by_id[row["task_id"]] = (row, context if isinstance(context, dict) else {})

    def identity(context):
        finding = context.get("prev_task_id")
        if not isinstance(finding, str) or not finding:
            return None
        predecessor = by_id.get(finding)
        if predecessor is None or predecessor[0]["task_type"] not in ("review", "test"):
            return None
        seen = set()
        current = context
        node = None
        while True:
            root = current.get("lineage_root_task_id")
            if isinstance(root, str) and root and root != node:
                if root in seen:
                    return None
                seen.add(root)
                node = root
                ancestor = by_id.get(root)
                if ancestor is None:
                    return root, finding
                current = ancestor[1]
                continue
            parent = current.get("prev_task_id")
            if not isinstance(parent, str) or not parent:
                return (node, finding) if node else None
            if parent in seen:
                return None
            seen.add(parent)
            node = parent
            ancestor = by_id.get(parent)
            if ancestor is None:
                return None
            current = ancestor[1]

    incoming = identity(task_context)
    for row, context in by_id.values():
        if (row["task_id"] == task_id or row["task_type"] != "implement"
                or row["status"] not in (
                    "pending", "queued", "waiting_pool", "in_progress", "claimed")):
            continue
        if ((pr_number is not None and row["pr_number"] == pr_number)
                or (incoming is not None and identity(context) == incoming)):
            return row["task_id"]
    return None


_TERMINAL_PREFIXES = (
    "successor_refused: fix_budget_exhausted",
    "successor_refused: fix_rounds_exhausted",
    "successor_refused: fix_grant_exhausted",
)

# 2026-11-28T07:24:19Z: first ebdb54e serve, when the successor_refused
# event writer went live. Only older notices can supply legacy refusal proof.
LEGACY_REFUSAL_CUTOFF = 1795850659

# 2026-11-28T18:40:00Z: fixed serve; no backfill of old lineage ends.
LEGACY_LINEAGE_END_CUTOFF = 1795891200

# First published authority amendment, alfred#405 c7203724080. v1.1
# explicitly preserves non-retroactivity. Existing rows are never rewritten
# to opt them in: ambiguous legacy lineages require verified owner authority.
_TECHNICAL_AUTHORITY_START = datetime(2026, 11, 26, 21, 26, 10, tzinfo=timezone.utc).timestamp()
_LINK_KEYS = ("prev_task_id", "parent_task_id", "lineage_root_id",
              "lineage_root_task_id", "root_task_id", "retry_of", "fallback_of",
              "fallback_from_task_id", "original_task_id")


def _lineage_links(context):
    links = set()
    error = None
    for key in _LINK_KEYS:
        if key not in context:
            continue
        value = context[key]
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            error = "invalid_lineage_reference"
            continue
        links.add(value)
    return links, error


def _project_rows(conn, project):
    """Read the project's tasks once and parse each context once (#1194).

    No ORDER BY: the same WHERE as the former per-call `SELECT *`, so the
    planner returns rows in the order `_resolved_chain` has always walked.
    Each entry is (row, ctx, links, link_error). Only the columns the gate
    reads: `SELECT *` also loaded error_info under the enqueue write lock.
    """
    return refresh_project_rows(conn, project, None)


def refresh_project_rows(conn, project, previous):
    """:func:`_project_rows`, reusing ``previous`` for every unchanged context.

    #1194: admission reads the rows once before the write lock. When another
    connection committed in between, the locked re-read still has to see every
    row, but a context whose stored text is byte-for-byte the one already
    parsed is not parsed again: same text, same dict.

    The rows are fetched before any is parsed: outside a transaction the
    statement's SHARED lock then covers the SQL read only, never the JSON
    work (review c7615047344 of PR #1200).
    """
    known = {entry[0]["task_id"]: entry for entry in previous or ()}
    parsed = []
    for row in conn.execute(
            "SELECT task_id, task_type, status, verdict, created_at, pr_number, "
            "receipt_id, context FROM tasks WHERE project=?", (project,)).fetchall():
        old = known.get(row["task_id"])
        if old is not None and old[0]["context"] == row["context"]:
            parsed.append((row, *old[1:]))
            continue
        try:
            ctx = json.loads(row["context"])
        except (TypeError, ValueError):
            ctx = {}
        if not isinstance(ctx, dict):
            ctx = {}
        parsed.append((row, ctx, *_lineage_links(ctx)))
    return parsed


def _sqlite_desc_key(row):
    """Python key for SQLite's `ORDER BY created_at DESC, task_id DESC`."""
    def key(value):
        # SQLite type order: NULL < numeric < text < blob.
        if value is None:
            return (0, 0)
        if isinstance(value, (int, float)):
            return (1, value)
        if isinstance(value, str):
            return (2, value.encode("utf-8"))
        return (3, bytes(value))
    return key(row["created_at"]), key(row["task_id"])


def _resolved_chain(parsed, seeds, *, validate_cycles=True):
    """Resolve persisted edges independently of shared issue/PR metadata.

    Include descendants so a marker naming a root inherits its durable refusal.
    Only persisted endpoints connect components; two missing legacy references
    are not evidence that otherwise independent tasks belong to one chain.
    """
    rows = {}
    edges = {}
    errors = {}
    for row, ctx, links, error in parsed:
        node = row["task_id"]
        links = set(links)
        # Root self-markers are declarations, not graph edges.
        links.discard(node)
        if any(ctx.get(key) == node for key in _LINK_KEYS
               if key not in ("lineage_root_id", "lineage_root_task_id", "root_task_id")):
            links.add(node)
        rows[node] = (row, ctx)
        edges[node] = links
        errors[node] = error or ("invalid_lineage_metadata" if not ctx else None)
    reverse = {}
    for node, links in edges.items():
        for link in links:
            if link in rows:
                reverse.setdefault(link, set()).add(node)
    selected, missing = set(), set()
    pending = list(seeds)
    while pending:
        node = pending.pop()
        if node in selected or node in missing:
            continue
        if node not in rows:
            missing.add(node)
            continue
        selected.add(node)
        pending.extend(edges[node] | reverse.get(node, set()))
    # Iterative DFS distinguishes cycles from convergent root/parent markers.
    finished, active = set(), set()
    for seed in selected if validate_cycles else ():
        stack = [(seed, False)]
        while stack:
            node, leaving = stack.pop()
            if leaving:
                active.remove(node)
                finished.add(node)
            elif node in active:
                return [], "cyclic_lineage"
            elif node in selected and node not in finished:
                active.add(node)
                stack.append((node, True))
                stack.extend((link, False) for link in edges[node])
    error = next((errors[node] for node in sorted(selected) if errors[node]), None)
    if missing:
        error = "unresolved_lineage_reference"
    return [pair for node, pair in rows.items() if node in selected], error


def _finding_id(value):
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"(?:c|issuecomment-)?([1-9][0-9]*)", value)
    return match[1] if match else None


_RCA_CATEGORIES = frozenset({
    "DESIGN", "REQUIREMENT", "IMPLEMENTATION", "TEST_ENV",
    "INTEGRATION", "PROCESS", "RESOURCE", "UNKNOWN",
})
_RCA_TEXT_FIELDS = ("observed", "expected", "root_cause", "corrective_strategy",
                    "evidence_ref", "acceptance")
#: Provider families a per-task model escalation may name (#1216).
_ESCALATION_FAMILIES = ("claude", "codex", "gemini")
#: A GitHub comment / review reference: bare `c123`, `issuecomment-123`, or a
#: URL ending in one of the comment anchors GitHub emits.
_COMMENT_REF_RE = re.compile(
    r"(?:^|#|/)(?:c|issuecomment-|discussion_r|pullrequestreview-)([1-9][0-9]*)$")
_SHA_RE = re.compile(r"[0-9a-f]{40}")
#: The markers the crew writes when it opens a fresh root in place of an
#: exhausted one: "supersedes #N", "fresh superseding root of PR #N",
#: "(supersedes draft #N)", "supersedes <url>/pull/N" (#1216).
_SUPERSEDE_RE = re.compile(
    r"\bsupersed(?:e|es|ed|ing)\b[^#\n]{0,48}?(?:#|pull/)\s?([1-9][0-9]*)",
    re.IGNORECASE)
#: Context fields whose text a superseding declaration may live in. The task
#: description is the PR body the crew writes; `pr_title` / `issue_title` /
#: `issue_body` are the title and body markers triage copies in.
_SUPERSEDE_TEXT_KEYS = ("pr_title", "issue_title", "issue_body")
#: The keys a successor copies from its parent that would re-trigger
#: detection on a fix round of an already-gated root.
_SUCCESSOR_MARKER_KEYS = ("prev_task_id", "fix_round")


def failure_rca_refusal(value, *, finding=None):
    """Validate a causal handoff; this is NOT authority for another round.

    Require a traceable explanation of the observed mismatch and the proposed
    corrective strategy before a human-authorized technical grant can be used.
    A text-only declaration without a concrete failing evidence reference is
    insufficient. Existing lineage, authority and round-cap checks still apply.

    #1216: the same record gates both doors — an extra round on an exhausted
    lineage (#1188) and a root that supersedes one.
    """
    if not isinstance(value, dict):
        return "missing_failure_rca"
    if finding is not None and value.get("finding") != finding:
        return "invalid_failure_rca:finding_mismatch"
    if value.get("category") not in _RCA_CATEGORIES:
        return "invalid_failure_rca:category"
    for key in _RCA_TEXT_FIELDS:
        field = value.get(key)
        if not isinstance(field, str) or not field.strip() or field != field.strip():
            return f"invalid_failure_rca:{key}"
    if value["category"] == "UNKNOWN":
        proof = value.get("next_proof")
        if not isinstance(proof, str) or not proof.strip():
            return "invalid_failure_rca:next_proof"
    return None


#: #1188 name, kept for its tests and callers.
extra_round_rca_refusal = failure_rca_refusal


def task_failure_rca(context):
    """The RCA record a task carries: its own, or its extra-round grant's."""
    if not isinstance(context, dict):
        return None
    grant = context.get("technical_extra_round")
    if isinstance(grant, dict) and "failure_rca" in grant:
        return grant.get("failure_rca")
    return context.get("failure_rca")


def model_escalation_refusal(context, rca):
    """#1216: a per-task model pin is valid only as an RCA's corrective strategy.

    ``model_escalation`` maps a provider family to the model that one dispatch
    runs on. It is not a crew-wide pin, and it is not a diagnosis: without a
    valid RCA whose ``corrective_strategy`` names that model, it is refused.
    """
    if not isinstance(context, dict) or "model_escalation" not in context:
        return None
    escalation = context["model_escalation"]
    if (not isinstance(escalation, dict) or not escalation
            or any(not isinstance(key, str) or not isinstance(model, str)
                   or not model.strip() or model != model.strip()
                   for key, model in escalation.items())):
        return "invalid_model_escalation:shape"
    for family in escalation:
        if family not in _ESCALATION_FAMILIES:
            return f"invalid_model_escalation:provider:{family}"
    if not isinstance(rca, dict) or failure_rca_refusal(rca):
        return "invalid_model_escalation:rca_required"
    strategy = rca["corrective_strategy"].lower()
    for model in escalation.values():
        if model.lower() not in strategy:
            return "invalid_model_escalation:not_in_corrective_strategy"
    return None


def superseded_targets(description, context):
    """What a root declares it supersedes: ``(pr_numbers, root_task_ids, error)``.

    The typed ``supersedes`` field is read first (an int / "#N" PR, a lineage
    root task id, a dict with ``pr_number`` / ``lineage_root_task_id``, or a
    list of those). Then the title/body markers the crew writes (#1216):
    detection that read only the context let "Supersedes #N" roots through.
    """
    prs, roots = set(), set()
    error = None
    declared = context.get("supersedes") if isinstance(context, dict) else None
    if declared is not None:
        for item in declared if isinstance(declared, list) else [declared]:
            if isinstance(item, bool):
                error = "invalid_supersedes"
            elif isinstance(item, int) and item > 0:
                prs.add(item)
            elif isinstance(item, str) and re.fullmatch(r"#?[1-9][0-9]*", item.strip()):
                prs.add(int(item.strip().lstrip("#")))
            elif isinstance(item, str) and item.strip():
                roots.add(item.strip())
            elif isinstance(item, dict):
                pr, root = item.get("pr_number"), item.get("lineage_root_task_id")
                if type(pr) is int and pr > 0:
                    prs.add(pr)
                if isinstance(root, str) and root.strip():
                    roots.add(root.strip())
                if not ((type(pr) is int and pr > 0)
                        or (isinstance(root, str) and root.strip())):
                    error = "invalid_supersedes"
            else:
                error = "invalid_supersedes"
    texts = [description] + [context.get(key) for key in _SUPERSEDE_TEXT_KEYS]
    for text in texts:
        if isinstance(text, str):
            prs.update(int(number) for number in _SUPERSEDE_RE.findall(text))
    return prs, roots, error


def _parsed_root(by_id, task_id):
    """Walk stored edges in the parsed rows to the lineage root."""
    seen = set()
    node = task_id
    while node in by_id and node not in seen:
        seen.add(node)
        ctx = by_id[node][1]
        marker = ctx.get("lineage_root_task_id")
        if isinstance(marker, str) and marker != node and marker in by_id:
            node = marker
            continue
        prev = ctx.get("prev_task_id")
        if not isinstance(prev, str) or prev not in by_id:
            return node
        node = prev
    return node


def superseded_cap_history(conn, parsed, pr_numbers, root_task_ids):
    """Cap history of the lineages behind the superseded PRs / roots (#1216).

    Returns the record a superseding root inherits, or ``None`` when a named
    root task id does not exist. ``fix_rounds`` sums, per lineage, the highest
    ``fix_round`` reached plus what that lineage had itself inherited;
    ``extra_rounds`` counts its ``lineage_extra_round_admitted`` events the
    same way. ``exhausted`` is a durable cap refusal somewhere in the lineage.
    """
    by_id = {row["task_id"]: (row, ctx) for row, ctx, *_ in parsed}
    roots = set()
    for root in root_task_ids:
        if root not in by_id:
            return None
        roots.add(_parsed_root(by_id, root))
    for row, ctx, *_ in parsed:
        row_pr = row["pr_number"] or ctx.get("pr_number")
        if type(row_pr) is int and row_pr in pr_numbers:
            roots.add(_parsed_root(by_id, row["task_id"]))
    members = {}
    for row, ctx, *_ in parsed:
        root = _parsed_root(by_id, row["task_id"])
        if root in roots:
            members.setdefault(root, []).append((row, ctx))
    fix_rounds = 0
    extra_rounds = 0
    exhausted = False
    member_ids = []
    for root, rows in members.items():
        local = 0
        for row, ctx in rows:
            member_ids.append(row["task_id"])
            used = ctx.get("fix_round")
            if type(used) is int and used > local:
                local = used
            terminal = ctx.get("lineage_terminal_reason")
            if isinstance(terminal, str) and terminal.startswith(_TERMINAL_PREFIXES):
                exhausted = True
        inherited = by_id[root][1].get("cap_inherited_from") if root in by_id else None
        if isinstance(inherited, dict):
            if type(inherited.get("fix_rounds")) is int:
                local += inherited["fix_rounds"]
            if type(inherited.get("extra_rounds")) is int:
                extra_rounds += inherited["extra_rounds"]
            if inherited.get("exhausted") is True:
                exhausted = True
        fix_rounds += local
    if roots:
        extra_rounds += conn.execute(
            "SELECT COUNT(*) FROM task_exec_events "
            "WHERE event='lineage_extra_round_admitted' "
            "AND task_id IN (SELECT value FROM json_each(?))",
            (json.dumps(sorted(roots)),),
        ).fetchone()[0]
    if member_ids and not exhausted:
        exhausted = conn.execute(
            "SELECT 1 FROM task_exec_events WHERE event='successor_refused' "
            "AND task_id IN (SELECT value FROM json_each(?)) "
            "AND json_extract(fields, '$.terminal_reason') IN (SELECT value FROM json_each(?)) "
            "LIMIT 1", (json.dumps(member_ids), json.dumps(_TERMINAL_PREFIXES)),
        ).fetchone() is not None
    return {
        "pr_numbers": sorted(pr_numbers), "root_task_ids": sorted(roots),
        "fix_rounds": fix_rounds, "extra_rounds": extra_rounds,
        "exhausted": exhausted,
    }


def _evidence_ref_resolves(parsed, value):
    """``evidence_ref`` must name a real task, a known gate head, or a comment.

    A task id must exist in the project; a 40-hex head must be one some task
    reviewed, pushed or pinned; a comment reference must carry a comment id.
    Free text that names none of these is not evidence (#1216).
    """
    ref = value.strip()
    if any(row["task_id"] == ref for row, *_ in parsed):
        return True
    low = ref.lower()
    if _SHA_RE.fullmatch(low):
        for _, ctx, *_ in parsed:
            for key in ("reviewed_sha", "result_commit", "head_sha",
                        "expected_head_sha", "approved_sha", "worktree_base_sha"):
                head = ctx.get(key)
                if isinstance(head, str) and head.lower() == low:
                    return True
        return False
    return _COMMENT_REF_RE.search(ref) is not None


def admit_superseding_root(conn, *, project, description, task_context, task_id,
                           parsed=None):
    """#1216: a root that supersedes an exhausted lineage needs the same RCA.

    Returns ``None`` for an ordinary root, or the context fields the admitted
    superseding root is stamped with (``cap_inherited_from``), so its own fix
    rounds count against the history it replaces instead of resetting it.
    Refusals raise :class:`LineageHumanGateError` with a typed reason.
    """
    context = task_context or {}
    if any(key in context for key in _SUCCESSOR_MARKER_KEYS):
        return None  # successors copy the root's text; the root was gated.

    def deny(reason):
        raise LineageHumanGateError(task_id, reason)

    prs, roots, error = superseded_targets(description, context)
    if error:
        return deny(error)
    if not prs and not roots:
        reason = model_escalation_refusal(context, context.get("failure_rca"))
        if reason:
            return deny(reason)
        return None
    rca = context.get("failure_rca")
    if rca is None:
        return deny("superseding_root_requires_rca")
    reason = failure_rca_refusal(rca)
    if reason:
        return deny(reason)
    link_pr, link_root = rca.get("superseded_pr"), rca.get("lineage_root_task_id")
    pr_ok = type(link_pr) is int and link_pr > 0
    root_ok = isinstance(link_root, str) and bool(link_root.strip())
    if (link_pr is not None and not pr_ok) or (link_root is not None and not root_ok):
        return deny("invalid_failure_rca:lineage")
    if not pr_ok and not root_ok:
        return deny("invalid_failure_rca:lineage")
    if pr_ok and prs and link_pr not in prs:
        return deny("invalid_failure_rca:lineage_mismatch")
    if pr_ok:
        prs.add(link_pr)
    if root_ok:
        roots.add(link_root.strip())
    if parsed is None:
        parsed = _project_rows(conn, project)
    history = superseded_cap_history(conn, parsed, prs, roots)
    if history is None:
        return deny("invalid_failure_rca:lineage_unresolved")
    if not _evidence_ref_resolves(parsed, rca["evidence_ref"]):
        return deny("invalid_failure_rca:evidence_ref_unresolved")
    reason = model_escalation_refusal(context, rca)
    if reason:
        return deny(reason)
    return {"cap_inherited_from": history}


def _corrective_round_refusal(context, rca):
    """#1216 §5: what a corrective admission past an exhausted cap must carry."""
    implementer = context.get("agent_override") or context.get("implementer_agent")
    reviewer = context.get("reviewer_agent")
    if (not isinstance(implementer, str) or not implementer.strip()
            or not isinstance(reviewer, str) or not reviewer.strip()):
        return "corrective_round:reviewer_independence_unknown"
    if provider_family(implementer) == provider_family(reviewer):
        return "corrective_round:reviewer_not_independent"
    escalation = context.get("model_escalation")
    if not isinstance(escalation, dict) or provider_family(implementer) not in escalation:
        return "corrective_round:model_escalation_required"
    if rca.get("category") == "DESIGN":
        ref = rca.get("design_review_ref")
        if not isinstance(ref, str) or not _COMMENT_REF_RE.search(ref.strip()):
            return "corrective_round:design_review_required"
    return None


def durable_cap_refusal(conn, task_id):
    """The first cascade cap refusal survives later terminal diagnostics."""
    row = conn.execute(
        "SELECT json_extract(fields, '$.terminal_reason') AS terminal "
        "FROM task_exec_events WHERE task_id=? AND event='successor_refused' "
        "AND json_extract(fields, '$.terminal_reason') IN (SELECT value FROM json_each(?)) "
        "ORDER BY event_id LIMIT 1", (task_id, json.dumps(_TERMINAL_PREFIXES)),
    ).fetchone()
    return row["terminal"] if row else None


def _legacy_lineage_end_refusal(conn, row, context):
    """Require immutable, case-specific historical cap-refusal provenance."""
    if (row["task_type"] != "review" or row["status"] != "completed"
            or row["verdict"] != "request_changes"
            or row["created_at"] >= LEGACY_LINEAGE_END_CUTOFF):
        return False
    task_id = row["task_id"]
    if not conn.execute(
        "SELECT 1 FROM task_exec_events WHERE task_id=? AND event='coordinator_notice' "
        "AND json_extract(fields, '$.kind')='lineage_end' AND at<?",
        (task_id, LEGACY_LINEAGE_END_CUTOFF),
    ).fetchone():
        return False
    child = conn.execute(
        "SELECT 1 FROM tasks WHERE json_extract(context, '$.prev_task_id')=?",
        (task_id,),
    ).fetchone()
    # Once admitted, the admission receipt preserves the fact that this was
    # a refused leaf. Creating its authorized child must not reset the budget.
    if child and not conn.execute(
        "SELECT 1 FROM task_exec_events WHERE event='lineage_extra_round_admitted' "
        "AND json_extract(fields, '$.review_task_id')=?", (task_id,),
    ).fetchone():
        return False
    # Only contemporaneous event evidence can establish a historical cap.
    # Neither the current configuration nor a mutable task marker is proof.
    evidence = conn.execute(
        "SELECT fields FROM task_exec_events WHERE task_id=? "
        "AND event='coordinator_notice' "
        "AND json_extract(fields, '$.kind')='lineage_end' AND at<?",
        (task_id, LEGACY_LINEAGE_END_CUTOFF),
    ).fetchall()
    for event in evidence:
        fields = json.loads(event["fields"])
        cap = fields.get("fix_round_cap")
        used = fields.get("fix_round")
        if (fields.get("terminal_reason") in _TERMINAL_PREFIXES
                and type(cap) is int and cap >= 0
                and type(used) is int and used >= cap):
            return True
    return False


def admit_lineage_extra_round(conn, *, project, pr_number, issue_number,
                             task_context, task_id, verified_owner=False,
                             parsed=None, record=True):
    """Check and record admission under the task writer's BEGIN IMMEDIATE.

    #1194: ``parsed`` is :func:`_project_rows` already read for ``project``.
    With ``record=False`` nothing is written: a refusal still raises, and an
    admitted extra round is returned for :func:`record_lineage_extra_round`,
    so the decision can be taken before the write lock and only its one row
    written under it.
    """
    if verified_owner:
        return
    issue = issue_number if type(issue_number) is int and issue_number > 0 else None
    pr = pr_number if type(pr_number) is int and pr_number > 0 else None
    context = task_context or {}
    incoming_links, link_error = _lineage_links(context)
    blocker = task_id or "unresolved_lineage"

    def deny(reason):
        raise LineageHumanGateError(blocker or task_id, reason)

    metadata_error = link_error
    root_keys = {"lineage_root_id", "lineage_root_task_id", "root_task_id"}
    fresh_root = (pr is None and not link_error
                  and all(key in root_keys and context[key] == task_id
                          for key in _LINK_KEYS if key in context))
    if (pr is None and issue is None and not incoming_links
            and "technical_extra_round" not in context):
        return None

    # Shared anchors retain issue-wide owner authority only. They are not
    # evidence that separate PRs share an extra-round budget or issue identity.
    if parsed is None:
        parsed = _project_rows(conn, project)
    candidates = sorted(parsed, key=lambda entry: _sqlite_desc_key(entry[0]),
                        reverse=True)
    prs, issues = {pr} - {None}, {issue} - {None}
    rows = []
    linked_ids = set(incoming_links)
    selected_ids = set()
    while True:
        added = False
        for row, ctx, links, _ in candidates:
            if row["task_id"] in selected_ids:
                continue
            row_issue = ctx.get("issue", ctx.get("issue_number"))
            row_pr = row["pr_number"]
            if (row_pr in prs or (type(row_issue) is int and row_issue in issues)
                    or row["task_id"] in linked_ids or links & linked_ids):
                rows.append((row, ctx))
                selected_ids.add(row["task_id"])
                linked_ids.update(links | {row["task_id"]})
                if type(row_pr) is int:
                    prs.add(row_pr)
                if type(row_issue) is int:
                    issues.add(row_issue)
                added = True
        if not added:
            break
    if ("issue" in context and "issue_number" in context
            and context["issue"] != context["issue_number"]):
        metadata_error = "conflicting_lineage_issue"
    authority_rows = rows
    # A self-root declaration is not a persisted edge, whether or not the
    # request carries a PR. Keep non-root self-links for cycle validation.
    seeds, _ = _lineage_links({
        key: value for key, value in context.items()
        if key not in root_keys or value != task_id
    })
    rows, chain_error = _resolved_chain(parsed, seeds)
    if chain_error == "cyclic_lineage":
        return deny(chain_error)
    # An absent direct reference is not evidence of an independent chain.
    # Preserve conservative legacy handling when nothing was resolved, but
    # never replace a real component merely because an older ancestor is absent.
    independent_pr = (pr is not None and not seeds and not metadata_error
                      and "technical_extra_round" not in context)
    if not fresh_root and not rows:
        # A no-parent/no-grant task on an existing PR is independent of
        # other PRs on the issue. Same-PR history still prevents budget resets.
        # Truly unresolved explicit references keep the conservative fallback.
        fallback_ids = {
            row["task_id"] for row, _ in authority_rows
            if not independent_pr or row["pr_number"] == pr
        }
        rows, fallback_error = _resolved_chain(
            parsed, fallback_ids, validate_cycles=False)
        chain_error = chain_error or fallback_error
    # Only persisted ancestry and the destination PR participate in conflicts
    # and finding uniqueness. Never expand through another PR's issue anchor.
    # Explicit ancestors remain included even after their PR closes: changing
    # issue/PR metadata cannot erase this lineage's budget.
    own_ids = {row["task_id"] for row, _ in rows}
    terminal_prs = {
        row["pr_number"] for row, ctx in authority_rows
        if ctx.get("pr_state") in ("merged", "closed")
        or ctx.get("lineage_terminal_reason") in (
            "successor_refused: pr_merged", "successor_refused: pr_closed")
    }
    shared_rows = [
        (row, ctx) for row, ctx in authority_rows
        if row["task_id"] in own_ids
        or (pr is not None and row["pr_number"] == pr and pr not in terminal_prs)
    ]
    selected_ids = own_ids | {row["task_id"] for row, _ in shared_rows}
    if any("issue" in ctx and "issue_number" in ctx
           and ctx["issue"] != ctx["issue_number"]
           for _, ctx in shared_rows + rows):
        metadata_error = "conflicting_lineage_issue"
    metadata_error = metadata_error or chain_error
    if any(context.get("repo") and ctx.get("repo")
           and context["repo"] != ctx["repo"] for _, ctx in rows):
        metadata_error = "conflicting_lineage_repo"
    # Exhaustion stays component-scoped, but shared exhaustion tells us when
    # isolation has made an ordinary request newly eligible. That path still
    # owes the shared owner/canary checks that guarded it before isolation.
    cap_rows = {row["task_id"]: (row, ctx) for row, ctx in authority_rows + rows}
    refused_ids = {
        node for node, (row, ctx) in cap_rows.items()
        if durable_cap_refusal(conn, node)
        or _legacy_lineage_end_refusal(conn, row, ctx)
        or (isinstance(ctx.get("lineage_terminal_reason"), str)
            and ctx["lineage_terminal_reason"].startswith(_TERMINAL_PREFIXES))
    }
    blocker = next((str(row["task_id"]) for row, _ in rows
                    if row["task_id"] in refused_ids), None)
    shared_exhausted = any(row["task_id"] in refused_ids for row, _ in authority_rows)

    def stored_pr(row, ctx):
        return row["pr_number"] or ctx.get("pr_number")

    # A real B component cannot be used to target an exhausted A PR. Changing
    # PRs remains possible unless the destination itself has exhausted history.
    if (pr is not None
            and any(row["task_id"] in refused_ids and stored_pr(row, ctx) == pr
                    for row, ctx in shared_rows)
            and not any(stored_pr(row, ctx) == pr for row, ctx in rows)):
        return deny("conflicting_lineage_pr")
    if (not fresh_root and not independent_pr and blocker is None and not shared_exhausted
            and "technical_extra_round" not in context):
        return None
    # Shared owner authority remains issue-wide, including fresh roots;
    # unrelated capability and legacy facts do not.
    # #1194: one batched probe per table, then the same per-row order of checks.
    # human_gate_state is TEXT NOT NULL with no JSON CHECK, so the batch must
    # not json_extract a row the ordered loop may never reach: classify each
    # receipt version here and let the loop raise the first refusal it meets.
    receipt_verdicts = {}
    for r in conn.execute(
        "SELECT receipt_id, json_valid(human_gate_state) AS gate_valid, "
        "decision='HUMAN_GATE' OR runtime_state IN ('HOLD', 'STOP', 'PARK') "
        "OR CASE WHEN json_valid(human_gate_state) "
        "THEN json_extract(human_gate_state, '$.state') IN ('PENDING', 'DENIED') END AS held "
        "FROM authorization_receipts WHERE receipt_id IN (SELECT value FROM json_each(?))",
        (json.dumps([row["receipt_id"] for row, _ in authority_rows
                     if row["receipt_id"] is not None]),),
    ):
        # Any held version holds the receipt, as the per-row EXISTS did.
        if r["held"]:
            receipt_verdicts[r["receipt_id"]] = "owner_gate:receipt"
        elif not r["gate_valid"]:
            receipt_verdicts.setdefault(r["receipt_id"], "owner_gate:receipt_corrupt")
    canary_held = {r["task_id"] for r in conn.execute(
        "SELECT task_id FROM tokenomics_shadow_receipts "
        "WHERE task_id IN (SELECT value FROM json_each(?)) "
        "AND canary_applied=1 AND canary_cea_receipt_id IS NOT NULL",
        (json.dumps([row["task_id"] for row, _ in authority_rows]),),
    )}
    for row, _ in authority_rows:
        verdict = (receipt_verdicts.get(str(row["receipt_id"]))
                   if row["receipt_id"] is not None else None)
        if verdict:
            return deny(verdict)
        if row["task_id"] in canary_held:
            return deny("owner_gate:canary_HELD")
    if blocker is None and "technical_extra_round" not in context:
        return None

    if metadata_error:
        return deny(metadata_error)
    grant = context.get("technical_extra_round")
    if grant is None:
        return deny("fix_budget_exhausted")
    repo = context.get("repo")
    expected = {
        "authority_version": "405-v1.1",
        "issue": f"{repo}#{issue}", "source": "owner:17253",
    }
    if not isinstance(grant, dict):
        return deny("invalid_technical_extra_round")
    # #1216 §5: a corrective round is the same grant under a stronger contract
    # (RCA finding, independent reviewer, per-task model), admitted past the
    # 405-v1.1 pair. It is recorded in the same history and resets nothing.
    corrective = grant.get("grant_kind") == "corrective_round"
    if not corrective and grant.get("grant_kind") != "technical_extra_round":
        return deny("invalid_technical_extra_round:grant_kind")
    for key, value in expected.items():
        if grant.get(key) != value:
            return deny(f"invalid_technical_extra_round:{key}")
    if (not isinstance(repo, str) or not re.fullmatch(r"[^/\s]+/[^/#\s]+", repo)
            or issue is None):
        return deny("invalid_technical_extra_round:issue")
    if grant.get("authorizer") not in ("coordinator", "alfred"):
        return deny("invalid_technical_extra_round:authorizer")
    finding = _finding_id(grant.get("finding"))
    if finding is None:
        return deny("invalid_technical_extra_round:finding")
    # Extra attempts must not be authorized solely because a reviewer found a
    # defect: carry the first-failure causal diagnosis into the authorized fix.
    # A missing diagnosis is a typed hold, never an implicit cap reset.
    rca_refusal = extra_round_rca_refusal(grant.get("failure_rca"), finding=finding)
    if rca_refusal:
        return deny(rca_refusal)
    escalation_refusal = model_escalation_refusal(context, grant["failure_rca"])
    if escalation_refusal:
        return deny(escalation_refusal)

    by_id = {row["task_id"]: (row, ctx) for row, ctx in rows}
    review_id = context.get("prev_task_id")
    predecessor = by_id.get(review_id)
    if predecessor is None or predecessor[0]["task_type"] != "review":
        return deny("durable_refusal_required")
    terminal = predecessor[1].get("lineage_terminal_reason")
    explicit_proof = terminal in _TERMINAL_PREFIXES and conn.execute(
        "SELECT 1 FROM task_exec_events WHERE task_id=? AND ("
        "(event='successor_refused' AND json_extract(fields, '$.terminal_reason')=?) "
        "OR (event='coordinator_notice' AND json_extract(fields, '$.kind')='successor_refused' "
        "AND at<?))",
        (review_id, terminal, LEGACY_REFUSAL_CUTOFF),
    ).fetchone()
    if not explicit_proof and not _legacy_lineage_end_refusal(conn, *predecessor):
        if predecessor[0]["created_at"] < LEGACY_LINEAGE_END_CUTOFF and conn.execute(
            "SELECT 1 FROM task_exec_events WHERE task_id=? "
            "AND event='coordinator_notice' "
            "AND json_extract(fields, '$.kind')='lineage_end' AND at<?",
            (review_id, LEGACY_LINEAGE_END_CUTOFF),
        ).fetchone():
            return deny("legacy_cap_provenance_required:explicit_owner_authorized_disposition")
        return deny("durable_refusal_required")

    # Derive the root from stored predecessor edges, never the incoming claim.
    root = review_id
    ancestors = set()
    while root in by_id:
        if root in ancestors:
            return deny("cyclic_lineage")
        ancestors.add(root)
        parent = by_id[root][1].get("prev_task_id")
        if not parent:
            break
        if parent not in by_id:
            return deny("unresolved_lineage_reference")
        root = parent

    admissions = []
    for event in conn.execute(
        "SELECT task_id, fields FROM task_exec_events "
        "WHERE event='lineage_extra_round_admitted' ORDER BY event_id"
    ):
        fields = json.loads(event["fields"])
        if event["task_id"] in selected_ids:
            if event["task_id"] == root:
                admissions.append(fields)
            survivor = fields.get("admitted_task_id")
            if fields.get("review_task_id") == review_id:
                raise LineageHumanGateError(review_id, "review_already_used", survivor)
            if _finding_id(fields.get("finding")) == finding:
                raise LineageHumanGateError(review_id, "extra_round_finding_reused", survivor)
    # Positive uniqueness guard, not a claim that child absence finishes a round.
    child = conn.execute(
        "SELECT task_id FROM tasks WHERE json_extract(context, '$.prev_task_id')=? "
        "ORDER BY created_at, task_id LIMIT 1", (review_id,),
    ).fetchone()
    if child:
        raise LineageHumanGateError(review_id, "review_already_used", child["task_id"])
    # #1216: a superseding root carries the history of the lineage it
    # replaced; its own admissions count on top of that, never from zero.
    inherited = by_id[root][1].get("cap_inherited_from") if root in by_id else None
    inherited_extra = (inherited["extra_rounds"]
                       if isinstance(inherited, dict)
                       and type(inherited.get("extra_rounds")) is int else 0)
    if corrective:
        if any(fields.get("grant_kind") == "corrective_round" for fields in admissions):
            return deny("corrective_rounds_exhausted")
        corrective_refusal = _corrective_round_refusal(context, grant["failure_rca"])
        if corrective_refusal:
            return deny(corrective_refusal)
    elif len(admissions) + inherited_extra >= 2:
        return deny("extra_rounds_exhausted")
    # The next refusal must descend from the last admitted round; an unrelated
    # old refusal sharing the issue cannot authorize concurrent work.
    if admissions and admissions[-1].get("admitted_task_id") not in ancestors:
        return deny("review_not_from_previous_round")

    for row, ctx in shared_rows:
        row_issue = ctx.get("issue", ctx.get("issue_number"))
        if row_issue is not None and row_issue != issue:
            return deny("conflicting_lineage_issue")
    for row, ctx in rows:
        if ctx.get("repo") != repo:
            return deny("unknown_capability:repo")
        row_issue = ctx.get("issue", ctx.get("issue_number"))
        if row_issue is not None and row_issue != issue:
            return deny("conflicting_lineage_issue")
        created = row["created_at"]
        if (not isinstance(created, (int, float)) or not math.isfinite(created)
                or created < _TECHNICAL_AUTHORITY_START):
            return deny("nonretroactive_lineage")
    for ctx in [context] + [ctx for _, ctx in rows]:
        reason = _technical_refusal(ctx)
        if reason:
            return deny(reason)
    admission = (root, {
        **grant, "finding": finding, "root_task_id": root,
        "review_task_id": review_id, "admitted_task_id": task_id,
        "project": project,
    })
    if not record:
        return admission
    record_lineage_extra_round(conn, admission)


def record_lineage_extra_round(conn, admission):
    """Write the admission event :func:`admit_lineage_extra_round` decided."""
    root, fields = admission
    conn.execute(
        "INSERT INTO task_exec_events (task_id, event, at, fields) VALUES (?, ?, ?, ?)",
        (root, "lineage_extra_round_admitted", time.time(), json.dumps(fields)),
    )


def _technical_refusal(context: dict) -> str | None:
    declaration = risk_declaration("", context)
    cascade = context.get("cea_cascade")
    if (context.get("risk_tier") == 3
            or declaration.get("human_gate_required") is True
            or context.get("human_gate_required") is True
            or context.get("requires_human_gate") is True
            or context.get("owner_conflict")
            or (isinstance(cascade, dict) and cascade.get("human_gate_required") is True)
            or any(context.get(key) in ("HOLD", "STOP", "PARK", "HUMAN_GATE", "HELD")
                   for key in ("owner_gate", "owner_status"))):
        return "owner_gate"
    if (declaration.get("safety_or_live_change") is True
            or context.get("external_impact") is True
            or context.get("irreversible") is True):
        return "excluded_capability"
    # Positive technical classification is required; absent/heuristic facts
    # cannot establish that the lineage is outside the owner-only classes.
    if (declaration.get("declaration_source") != "explicit"
            or declaration.get("safety_or_live_change") is not False
            or declaration.get("human_gate_required") is not False):
        return "unknown_capability"
    for key in ("capability_tags", "capabilities", "capability_class", "capability"):
        if key not in context:
            continue
        tags = context[key]
        tags = [tags] if isinstance(tags, str) else tags
        if not isinstance(tags, list):
            return "unknown_capability"
        for tag in tags:
            if tag not in ("technical", "code", "tests", "docs", "read_only", "reversible_runtime"):
                return f"excluded_or_unknown_capability:{tag}"
    return None
