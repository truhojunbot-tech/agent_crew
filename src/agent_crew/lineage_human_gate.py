"""#1081 c-r: admission authority is the cascade's durable cap refusal.

Owner 4085: "enforce existing STOP/HOLD/HUMAN_GATE/cap, no new policy".
405-v1.1: "up to 2 extra bounded rounds, one at a time, each naming its finding".
No status, outbox, or round-disposition inference belongs in this gate.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import re
import time

from agent_crew.risk_tier import risk_declaration


# Missing producer proof disqualifies extra-round authority, but ordinary
# manual/legacy fixes and retries do not claim that authority. In contrast,
# contradictions of an immutable producer edge must always fail closed.
_UNKNOWN_FIX_PRODUCER = "durable_refusal_required:unknown_fix_producer"


def _hard_producer_error(error):
    return bool(error and error != _UNKNOWN_FIX_PRODUCER
                and error.startswith("durable_refusal_required"))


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
    if parsed is None:
        parsed = _project_rows(conn, project)
    parsed = _producer_bound_rows(conn, parsed)
    by_id = {row["task_id"]: (row, context) for row, context, _, _ in parsed}
    errors = {row["task_id"]: error for row, _, _, error in parsed
              if error and error != _UNKNOWN_FIX_PRODUCER}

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
                if node in errors:
                    raise LineageHumanGateError(node, errors[node])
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
            if node in errors:
                raise LineageHumanGateError(node, errors[node])
            current = ancestor[1]

    incoming = identity(task_context)
    for row, context in sorted(by_id.values(), key=lambda pair: _sqlite_desc_key(pair[0])):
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


def _lineage_receipts(conn, parsed):
    """One batch supplies both first producer provenance and all owner states."""
    return conn.execute(
        "SELECT receipt_id, task_id, caller_provenance, "
        "json_valid(human_gate_state) AS gate_valid, "
        "decision='HUMAN_GATE' OR runtime_state IN ('HOLD', 'STOP', 'PARK') "
        "OR CASE WHEN json_valid(human_gate_state) "
        "THEN json_extract(human_gate_state, '$.state') IN ('PENDING', 'DENIED') END AS held "
        "FROM authorization_receipts WHERE receipt_id IN (SELECT value FROM json_each(?)) "
        "ORDER BY seq ASC",
        (json.dumps([row["receipt_id"] for row, *_ in parsed
                     if row["receipt_id"] is not None]),),
    ).fetchall()


def _producer_bound_rows(conn, parsed, receipt_rows=None):
    """Bind every persisted fix edge before component/sibling/root resolution.

    Keep errors on their rows so unrelated projects/components remain isolated.
    Canonical links retain the original producer's component even when a patch
    tries to detach it. No mutable context is repaired in storage.
    """
    if receipt_rows is None:
        receipt_rows = _lineage_receipts(conn, parsed)
    receipts = {}
    for receipt in receipt_rows:
        receipts.setdefault(receipt["task_id"], receipt["caller_provenance"])
    events = {}
    for event in conn.execute(
        "SELECT task_id, fields FROM task_exec_events "
        "WHERE event='lineage_extra_round_admitted' ORDER BY event_id"
    ):
        fields = json.loads(event["fields"])
        events.setdefault(fields.get("admitted_task_id"), []).append(
            (event["task_id"], fields))
    bound, roots = [], {}
    for row, ctx, links, error in parsed:
        node = row["task_id"]
        ctx, links = dict(ctx), set(links)
        if row["task_type"] == "implement":
            evidence = events.get(node, [])
            parent = None
            if evidence:
                event_root, fields = evidence[0]
                parent = fields.get("review_task_id")
                root = fields.get("root_task_id")
                if (len(evidence) != 1 or not isinstance(parent, str) or not parent
                        or not isinstance(root, str) or not root or root != event_root):
                    error = "durable_refusal_required:ambiguous_fix_producer"
                    parent = None
                else:
                    roots[node] = root
                    links.add(root)
            if receipts.get(node) == "cascade":
                match = re.fullmatch(r"fix-(.+)-r([1-9][0-9]*)", node)
                if match is None:
                    error = _UNKNOWN_FIX_PRODUCER
                else:
                    cascade_parent, round_text = match.groups()
                    if parent is not None and parent != cascade_parent:
                        error = "durable_refusal_required:ambiguous_fix_producer"
                    parent = cascade_parent
                    round_no = int(round_text)
                    if type(ctx.get("fix_round")) is not int or ctx["fix_round"] != round_no:
                        error = "durable_refusal_required:fix_round_mismatch"
                    ctx["fix_round"] = round_no
            if (not evidence and receipts.get(node) != "cascade"
                    and ctx.get("prev_task_id") and "fix_round" in ctx):
                error = _UNKNOWN_FIX_PRODUCER
            if parent:
                if ctx.get("prev_task_id") != parent:
                    error = "durable_refusal_required:fix_parent_mismatch"
                ctx["prev_task_id"] = parent
                links.add(parent)
        bound.append((row, ctx, links, error))
    by_id = {r["task_id"]: (r, ctx) for r, ctx, _, _ in bound}
    result = []
    for row, ctx, links, error in bound:
        node = row["task_id"]
        if node in roots or (row["task_type"] == "implement"
                             and receipts.get(node) == "cascade"):
            ancestor, seen = node, set()
            ancestor_error = None
            while ancestor in by_id and ancestor not in seen:
                seen.add(ancestor)
                ancestor_ctx = by_id[ancestor][1]
                _, ancestor_error = _lineage_links(ancestor_ctx)
                if ancestor_error:
                    break
                parent = ancestor_ctx.get("prev_task_id")
                if not parent:
                    break
                ancestor = parent
            if ancestor_error:
                # Keep producer edges and row-local errors for component
                # resolution; an invalid reference is never a root or a key.
                result.append((row, ctx, links, error or ancestor_error))
                continue
            missing_ancestor = ancestor not in by_id
            if missing_ancestor and not _hard_producer_error(error):
                # A legacy chain can predate retained task history. Absence
                # cannot prove a producer contradiction or extra-round authority.
                error = "unresolved_lineage_reference"
            if ((not missing_ancestor and parent)
                    or (node in roots and roots[node] != ancestor)):
                error = "durable_refusal_required:fix_root_mismatch"
            ancestry = seen | {ancestor}
            for key in _LINK_KEYS:
                if key in ctx and (not isinstance(ctx[key], str) or ctx[key] not in ancestry):
                    error = "durable_refusal_required:fix_root_mismatch"
            # Root aliases are consistency checks, never an alternate root walk.
            for key in ("lineage_root_id", "lineage_root_task_id", "root_task_id"):
                if key in ctx:
                    ctx[key] = ancestor
        result.append((row, ctx, links, error))
    return result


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
    # Missing proof is deferred for ordinary chains; never let it mask a
    # contradictory producer or malformed edge elsewhere in the component.
    error = next((errors[node] for node in sorted(selected)
                  if _hard_producer_error(errors[node])), None)
    if error is None:
        error = next((errors[node] for node in sorted(selected)
                      if errors[node] and errors[node] != _UNKNOWN_FIX_PRODUCER), None)
    if error is None and any(errors[node] == _UNKNOWN_FIX_PRODUCER for node in selected):
        error = _UNKNOWN_FIX_PRODUCER
    if missing and not _hard_producer_error(error):
        error = "unresolved_lineage_reference"
    return [pair for node, pair in rows.items() if node in selected], error


def _finding_id(value):
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"(?:c|issuecomment-)?([1-9][0-9]*)", value)
    return match[1] if match else None


def durable_cap_refusal(conn, task_id):
    """The first cascade cap refusal survives later terminal diagnostics."""
    row = conn.execute(
        "SELECT json_extract(fields, '$.terminal_reason') AS terminal "
        "FROM task_exec_events WHERE task_id=? AND event='successor_refused' "
        "AND json_extract(fields, '$.terminal_reason') IN (SELECT value FROM json_each(?)) "
        "ORDER BY event_id LIMIT 1", (task_id, json.dumps(_TERMINAL_PREFIXES)),
    ).fetchone()
    return row["terminal"] if row else None


# #1126: failure reasons that end a lineage without any judgement of the work:
# the provider would not run it, or our own dispatch infrastructure could not.
# Merit outcomes (agent_failed, provider_error, exit codes, timeouts,
# no_artifact) are deliberately absent. So are reasons whose producer does
# not prove the failure class or that the attempt ended: the dispatcher writes
# ``transient_max_retries`` for TIMEOUT as well as TRANSIENT, and
# ``dispatcher_exception`` is the catch-all for the whole spawned-worker path,
# before any wait/reap proof. Those fail closed. ``dispatch_exception`` stays:
# it is only written when no process was spawned.
_DURABLE_FAILURE_REASONS = frozenset({
    # provider limit
    "provider_limit", "quota_exhausted", "codex_quota_exhausted",
    # infrastructure
    "provider_capacity_requeue_failed",
    "codex_quota_park_failed", "worktree_prep_refused", "worktree_unhealthy",
    "prep_fetch_failed", "worktree_base_unresolved", "prepared_base_not_recorded",
    "no_worktree", "pane_target_unresolvable", "dispatch_exception",
    "ci_infra_unavailable",
})


def durable_failure_terminal(conn, row):
    """The failed implement row's own server-authored provider/infra end.

    Only the latest end event counts, and only one the server wrote
    (``dispatcher_failed``/``force_failed``): a worker's self-reported
    ``result`` is not evidence that the provider refused the work.
    """
    if row["task_type"] != "implement" or row["status"] != "failed":
        return None
    event = conn.execute(
        "SELECT event, fields FROM task_exec_events WHERE task_id=? "
        "AND event IN ('result', 'dispatcher_failed', 'force_failed') "
        "ORDER BY event_id DESC LIMIT 1", (row["task_id"],),
    ).fetchone()
    if event is None or event["event"] == "result":
        return None
    try:
        fields = json.loads(event["fields"])
    except (TypeError, ValueError):
        return None
    if not isinstance(fields, dict):
        return None
    if event["event"] == "dispatcher_failed":
        outcome = fields.get("outcome")
        if fields.get("status") != "failed" or not isinstance(outcome, str):
            return None
        reason = outcome.removeprefix("failed:") if outcome.startswith("failed:") else None
    else:
        reason = fields.get("reason")
    return reason if reason in _DURABLE_FAILURE_REASONS else None


def _fix_parent_outcome(row):
    """The stored outcome ``auto_enqueue_fix`` acts on: a request_changes review
    with findings, or a script test that failed as a test failure."""
    if row["task_type"] == "review":
        try:
            findings = json.loads(row["findings"] or "[]")
        except (TypeError, ValueError):
            return False
        return (row["status"] == "completed" and row["verdict"] == "request_changes"
                and isinstance(findings, list) and bool(findings))
    if row["task_type"] == "test" and row["status"] == "failed":
        try:
            info = json.loads(row["error_info"] or "{}")
        except (TypeError, ValueError):
            return False
        return isinstance(info, dict) and info.get("kind") == "test_failure"
    return False


def _cascade_admitted(conn, row, parent_task_id, fix_round):
    """Bind cascade provenance and the parent/round to the durable task ID.

    ``fix_round``/``prev_task_id`` are mutable context (``patch_context``) and
    survive ``_trusted_enqueue_context``, so they prove nothing on their own.
    The first seq of the append-only receipt is written in the admission
    transaction; HTTP/CLI ingresses stamp ``direct``/``manual`` there, and
    ``cascade.fix`` is the only cascade ingress that mints implement rows from a
    review/test. Its deterministic task ID binds the producer's parent/round:
    the verbatim parent and integer round have an unambiguous encoding. Require
    the mutable edge to reproduce that ID, so patching it cannot transfer the
    receipt to a different producer. Unknown identities and legacy rows fail
    closed. Import locally because pipeline also uses this admission module.
    """
    from agent_crew.pipeline import fix_task_id

    if row["task_id"] != fix_task_id(parent_task_id, fix_round):
        return False
    receipt_id = row["receipt_id"]
    if not receipt_id:
        return False
    first = conn.execute(
        "SELECT caller_provenance FROM authorization_receipts WHERE receipt_id=? "
        "AND task_id=? ORDER BY seq ASC LIMIT 1", (receipt_id, row["task_id"]),
    ).fetchone()
    return first is not None and first["caller_provenance"] == "cascade"


def _fix_lineage_row(conn, by_id, row, context):
    """An implement row is a fix only by stored evidence, never caller text.

    Either the cascade's own admission (receipt provenance ``cascade``, a
    positive ``fix_round``, and an edge bound by the deterministic producer ID
    to a review/test whose stored outcome commissions a fix) or a server-written
    extra-round admission naming it. A root implement is neither, and neither
    is a manual or legacy row that merely carries the fix labels.
    """
    fix_round = context.get("fix_round")
    fixed = by_id.get(context.get("prev_task_id"))
    if (isinstance(fix_round, int) and not isinstance(fix_round, bool) and fix_round >= 1
            and fixed is not None and _fix_parent_outcome(conn.execute(
                "SELECT task_type, status, verdict, findings, error_info FROM tasks "
                "WHERE task_id=?", (fixed[0]["task_id"],)).fetchone())
            and _cascade_admitted(conn, row, fixed[0]["task_id"], fix_round)):
        return True
    return conn.execute(
        "SELECT 1 FROM task_exec_events WHERE event='lineage_extra_round_admitted' "
        "AND json_extract(fields, '$.admitted_task_id')=? "
        "AND json_extract(fields, '$.review_task_id')=?",
        (row["task_id"], context.get("prev_task_id")),
    ).fetchone() is not None


def _legacy_lineage_end_refusal(conn, row, context, parsed):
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
    child = any(ctx.get("prev_task_id") == task_id for _, ctx, _, _ in parsed)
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
    receipt_rows = _lineage_receipts(conn, parsed)
    parsed = _producer_bound_rows(conn, parsed, receipt_rows)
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
    if _hard_producer_error(chain_error):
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
        # An unresolved seed cannot downgrade contradictory persisted proof.
        chain_error = (fallback_error if _hard_producer_error(fallback_error)
                       else chain_error or fallback_error)
    if _hard_producer_error(chain_error):
        return deny(chain_error)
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
        or _legacy_lineage_end_refusal(conn, row, ctx, parsed)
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
    authority_receipts = {row["receipt_id"] for row, _ in authority_rows}
    for r in receipt_rows:
        if r["receipt_id"] not in authority_receipts:
            continue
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
        "grant_kind": "technical_extra_round", "authority_version": "405-v1.1",
        "issue": f"{repo}#{issue}", "source": "owner:17253",
    }
    if not isinstance(grant, dict):
        return deny("invalid_technical_extra_round")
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

    reconciliation = grant.get("design_reconciliation")
    if "design_reconciliation" in grant:
        if grant["authorizer"] != "alfred":
            return deny("invalid_technical_extra_round:authorizer")
        if type(reconciliation) is not int or reconciliation <= 0:
            return deny("invalid_technical_extra_round:design_reconciliation")

    by_id = {row["task_id"]: (row, ctx) for row, ctx in rows}
    review_id = context.get("prev_task_id")
    predecessor = by_id.get(review_id)
    # #1126: any durable lineage terminal may precede an extra round, proven
    # on the predecessor's own row: a cascade refusal (review or script test)
    # or a server-authored provider/infra failure of an implement row.
    if (predecessor is None
            or predecessor[0]["task_type"] not in ("review", "test", "implement")):
        return deny("durable_refusal_required")
    kind = predecessor[0]["task_type"]
    if kind == "implement" and not (_fix_lineage_row(conn, by_id, *predecessor)
                                    and durable_failure_terminal(conn, predecessor[0])):
        return deny("durable_refusal_required")
    terminal = predecessor[1].get("lineage_terminal_reason")
    explicit_proof = kind == "implement" or (terminal in _TERMINAL_PREFIXES and conn.execute(
        "SELECT 1 FROM task_exec_events WHERE task_id=? AND ("
        "(event='successor_refused' AND json_extract(fields, '$.terminal_reason')=?) "
        "OR (event='coordinator_notice' AND json_extract(fields, '$.kind')='successor_refused' "
        "AND at<?))",
        (review_id, terminal, LEGACY_REFUSAL_CUTOFF),
    ).fetchone())
    if not explicit_proof and not _legacy_lineage_end_refusal(conn, *predecessor, parsed):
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

    decision_id = None
    if reconciliation is not None:
        if context.get("capability_id") != "lineage_design_round":
            return deny("design_authority:invalid_capability")
        parts = (repo, str(issue), root, review_id, finding, task_id, str(reconciliation))
        if any(not part or "|" in part for part in parts):
            return deny("design_authority:ambiguous_binding")
        digest = hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
        decision_id = f"D-17983-DR-{digest}"

    admissions = []
    for event in conn.execute(
        "SELECT task_id, fields FROM task_exec_events "
        "WHERE event='lineage_extra_round_admitted' ORDER BY event_id"
    ):
        fields = json.loads(event["fields"])
        if event["task_id"] in selected_ids:
            if fields.get("root_task_id") != event["task_id"]:
                return deny("durable_refusal_required:fix_root_mismatch")
            if event["task_id"] == root:
                admissions.append(fields)
            survivor = fields.get("admitted_task_id")
            if fields.get("review_task_id") == review_id:
                raise LineageHumanGateError(review_id, "review_already_used", survivor)
            if _finding_id(fields.get("finding")) == finding:
                raise LineageHumanGateError(review_id, "extra_round_finding_reused", survivor)
        if decision_id and fields.get("design_decision_id") == decision_id:
            raise LineageHumanGateError(review_id, "design_authority:decision_reused",
                                        fields.get("admitted_task_id"))
        if reconciliation is not None and fields.get("design_reconciliation") == reconciliation:
            raise LineageHumanGateError(review_id, "design_reconciliation_reused",
                                        fields.get("admitted_task_id"))
    # Positive uniqueness guard, not a claim that child absence finishes a round.
    children = [row for row, ctx, _, _ in parsed
                if ctx.get("prev_task_id") == review_id]
    if children:
        child = min(children, key=_sqlite_desc_key)
        raise LineageHumanGateError(review_id, "review_already_used", child["task_id"])
    # Only the third slot accepts a reconciliation, after two plain grants.
    if reconciliation is not None:
        if len(admissions) != 2 or any("design_reconciliation" in a for a in admissions):
            return deny("extra_rounds_exhausted")
    elif len(admissions) >= 2:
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
    # Only the derived identifier may enter the one-use ledger.
    grant = dict(grant)
    grant.pop("design_decision_id", None)
    if decision_id:
        grant["design_decision_id"] = decision_id
    admission = (root, {
        **grant, "finding": finding, "root_task_id": root,
        "review_task_id": review_id, "admitted_task_id": task_id,
        "project": project,
    })
    if not record:
        return admission
    record_lineage_extra_round(conn, admission)


def record_lineage_extra_round(conn, admission, *, verified_snapshot=None):
    """Write the admission event :func:`admit_lineage_extra_round` decided."""
    root, fields = admission
    if "design_reconciliation" in fields:
        decision_id = fields["design_decision_id"]

        def refuse(reason):
            raise LineageHumanGateError(fields["review_task_id"], f"design_authority:{reason}")

        if verified_snapshot is None:
            refuse("unverified")
        if any(decision_id in rev.supersedes for rev in verified_snapshot.decisions):
            refuse("superseded")
        matches = [rev for rev in verified_snapshot.in_scope if rev.decision_id == decision_id]
        if not matches and decision_id in verified_snapshot.expired_in_scope:
            refuse("expired")
        if len(matches) != 1:
            refuse("missing_or_ambiguous")
        decision = matches[0]
        if decision.expires_at is not None and decision.expires_at <= time.time():
            refuse("expired")
        if (decision.authority_kind != "technical_self_approval"
                or "lineage_design_round" not in decision.capabilities
                or decision.scope_capability_id not in (None, "lineage_design_round")
                or fields["project"] not in decision.projects
                or decision.project not in (None, fields["project"])
                or decision.expires_at is None):
            refuse("invalid_decision")
        fields = dict(fields, design_policy_hash=verified_snapshot.hash,
                      design_policy_generation=verified_snapshot.generation)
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
