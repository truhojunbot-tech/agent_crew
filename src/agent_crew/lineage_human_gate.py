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
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import time
from typing import Literal, NamedTuple

from agent_crew.protocol import RESULT_COMMIT_CONTEXT_KEY, normalize_pr_number
from agent_crew.risk_tier import risk_declaration
from agent_crew.role_mapping import PANE_PROVIDERS, provider_family
from agent_crew.task_state import TERMINAL_STATUSES

_CLEARED_HUMAN_GATE_STATES = frozenset({"NOT_REQUIRED", "APPROVED"})
_LIVE_HUMAN_GATE_STATES = frozenset({"PENDING", "DENIED"})
_LIVE_RUNTIME_STATES = frozenset({"HOLD", "STOP", "PARK"})
_CEA_GRANT_KEYS = frozenset({"state", "decision_id"})


class _DuplicateJSONKey(ValueError):
    pass


def _reject_duplicate_json_keys(pairs):
    """JSON ``object_pairs_hook`` that rejects duplicate object member names."""
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise _DuplicateJSONKey(f"duplicate JSON object key: {key!r}")
        obj[key] = value
    return obj


def _reject_nonstandard_json_constant(constant: str):
    raise ValueError(f"non-standard JSON constant: {constant!r}")


def _strict_json(raw_json: str):
    """Reject ambiguous keys and nonstandard constants in gate evidence."""
    return json.loads(
        raw_json,
        object_pairs_hook=_reject_duplicate_json_keys,
        parse_constant=_reject_nonstandard_json_constant,
    )


def _is_live_human_gate_state(parsed_gate) -> bool:
    """Return True when ``human_gate_state`` records a live PENDING/DENIED hold."""
    if isinstance(parsed_gate, str):
        return parsed_gate in _LIVE_HUMAN_GATE_STATES
    if isinstance(parsed_gate, dict):
        state = parsed_gate.get("state")
        return isinstance(state, str) and state in _LIVE_HUMAN_GATE_STATES
    return False


def _is_cleared_human_gate_state(parsed_gate) -> bool:
    """Return True iff a terminal ``HUMAN_GATE`` receipt's gate state is cleared.

    #1428 allows ``NOT_REQUIRED`` / ``APPROVED`` (string or object form).
    ``GRANTED`` clears only with the CEA §3 object shape
    ``{"state": "GRANTED", "decision_id": "<nonempty>"}`` (cea/receipt.py,
    cea/engine.py::_gate_json); scalar ``"GRANTED"`` or missing/null/empty/
    wrong-type/extra-key objects fail closed.
    """
    if isinstance(parsed_gate, str):
        return parsed_gate in _CLEARED_HUMAN_GATE_STATES
    if isinstance(parsed_gate, dict):
        state = parsed_gate.get("state")
        if not isinstance(state, str):
            return False
        if state in _CLEARED_HUMAN_GATE_STATES:
            return True
        if state == "GRANTED":
            decision_id = parsed_gate.get("decision_id")
            return (
                set(parsed_gate.keys()) == _CEA_GRANT_KEYS
                and isinstance(decision_id, str)
                and bool(decision_id.strip())
            )
    return False


_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_SUMMARY_COMMIT_RE = re.compile(r"\b[0-9a-fA-F]{7,64}\b")
_COMMIT_KEYS = ("commit", "commit_sha", RESULT_COMMIT_CONTEXT_KEY)
_PREDISPATCH_BLOCKING_EVENTS = frozenset({
    "dispatched", "pushed", "started", "heartbeat",
})
_RESULT_OR_COMMIT_EVENTS = frozenset({
    "result", "result_posted", "late_result", "commit", "commit_recorded",
})
_PREDISPATCH_TERMINAL_EVENTS = frozenset({
    "force_failed", "dispatcher_failed", "pre_dispatch_refused", "failed",
})
# Only these task transitions can prove an uninterrupted dispatcher history.
# A quota hold ends the attempt, and resumption requires a fresh claim.
_ROOT_EXECUTION_NEXT = {
    None: {"claimed"},
    "claimed": {"dispatched", "requeued", "dispatcher_failed"},
    "dispatched": {"codex_quota_parked", "requeued", "dispatcher_failed"},
    "codex_quota_parked": {"codex_quota_resumed"},
    "codex_quota_resumed": {"claimed"},
    "requeued": {"claimed"},
}
_NOTICE_EVENTS = frozenset({
    "coordinator_notice_pending", "coordinator_notice", "notice_wake_key",
    "coordinator_notice_failed", "coordinator_notice_ack_pending",
    "coordinator_notice_delivered", "coordinator_notice_unresolved", "coordinator_notice_gave_up",
})
_NAMED_REPLACEABLE_TIMEOUT_KINDS = frozenset({
    "timeout", "dispatcher_idle_timeout",
})
_NAMED_REPLACEABLE_FAILURE_KINDS = frozenset({
    "provider_limit", "quota_exceeded", "config_error",
    *_NAMED_REPLACEABLE_TIMEOUT_KINDS,
})


class LineageAuthorityError(Exception):
    """The governance files cannot identify one coordinator for this project."""


def lineage_authorizers(project: str) -> set[str]:
    """Resolve the single signer from the current governance files (Alfred #717)."""
    snapshot = os.getenv("AGENT_CREW_CEA_SNAPSHOT_PATH")
    if not snapshot:
        raise LineageAuthorityError("MAP_UNAVAILABLE")

    def name(value):
        return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*", value)

    def repo(value):
        return isinstance(value, str) and re.fullmatch(r"[\w.-]+/[\w.-]+", value, re.ASCII)

    try:
        directory = Path(snapshot).expanduser().parent
        bots = _strict_json((directory / "bot_inventory.json").read_text())["bots"]
        data = _strict_json((directory / "project_coordinators.json").read_text())
        overrides = data["coordinators"]
        if (type(data["version"]) is not int or data["version"] != 1
                or not isinstance(overrides, dict) or not isinstance(bots, list)):
            raise ValueError
        for row in bots:
            projects = row.get("projects", [])
            if (not name(row["name"]) or not isinstance(row.get("retained", True), bool)
                    or (row.get("repo") is not None and not repo(row["repo"]))
                    or not isinstance(projects, list) or not all(map(name, projects))
                    or (row.get("session") is not None and not isinstance(row["session"], str))):
                raise ValueError
        for key, row in overrides.items():
            if not repo(key) or (row is not None and not (name(row["bot"]) and name(row["project"]))):
                raise ValueError
    except _DuplicateJSONKey as exc:
        raise LineageAuthorityError("AMBIGUOUS") from exc
    except (OSError, ValueError, KeyError, AttributeError, TypeError, RuntimeError) as exc:
        raise LineageAuthorityError("MAP_UNAVAILABLE") from exc

    sessions, claims = {}, {}
    for row in bots:
        if not row.get("retained", True):
            continue
        bot = row["name"]
        if bot in sessions:
            raise LineageAuthorityError("AMBIGUOUS")
        sessions[bot] = row.get("session")
        if row.get("repo"):
            claims.setdefault(row["repo"], []).append(row)

    # Resolve per repo before inverting by project. Even a null override
    # replaces all inventory claims for that repo.
    matches = [(key, row["bot"]) for key, row in overrides.items()
               if row is not None and row["project"] == project]
    for key, rows in claims.items():
        if key in overrides or not any(project in r.get("projects", []) for r in rows):
            continue
        if len(rows) != 1:
            raise LineageAuthorityError("AMBIGUOUS")
        row = rows[0]
        if row["name"] != "alfred" and row["projects"] == [project]:
            matches.append((key, row["name"]))
    if not matches:
        raise LineageAuthorityError("NO_COORDINATOR")
    full, owner = matches[0]
    if len(matches) != 1 or sum(k.lower() == full.lower() for k in claims.keys() | overrides.keys()) != 1:
        raise LineageAuthorityError("AMBIGUOUS")
    if owner not in sessions:
        raise LineageAuthorityError("UNKNOWN_BOT")
    alfred_repo = full == "truhojunbot-tech/alfred"
    if (owner == "alfred") != alfred_repo or (project == "alfred") != alfred_repo:
        raise LineageAuthorityError("NOT_OWN_REPO")
    if sessions[owner] and list(sessions.values()).count(sessions[owner]) != 1:
        raise LineageAuthorityError("AMBIGUOUS")
    return {owner}


class LineageHumanGateError(Exception):
    code = "LINEAGE_HUMAN_GATE"

    def __init__(self, blocking_task_id, reason, admitted_task_id=None, next_admissible=None):
        self.blocking_task_id = blocking_task_id
        self.reason = reason
        self.admitted_task_id = admitted_task_id
        # Advisory repost fields for mechanical refusals (agent_crew.next_admissible).
        self.next_admissible = next_admissible
        super().__init__(f"{self.code}: {reason}; blocking_task_id={blocking_task_id}"
                         f"; admitted_task_id={admitted_task_id}")



class LineageSiblingActiveError(LineageHumanGateError):
    code = "LINEAGE_SIBLING_ACTIVE"

    def __init__(self, survivor):
        super().__init__(survivor, f"sibling_active:{survivor}", survivor)


_ADMISSION_CONTEXT = (
    "CASE WHEN json_valid(context) THEN json_remove(context, '$.script_test.head.node_outcomes') "
    "ELSE context END AS context"
)


def _admission_rows(cursor):
    """Finish the SQL read before parsing, then release each row in query order."""
    rows = cursor.fetchall()
    rows.reverse()
    while rows:
        row = dict(rows.pop())
        yield row, row.pop("context")


def _parse_context(text):
    try:
        context = json.loads(text)
    except (TypeError, ValueError):
        return {}
    return context if isinstance(context, dict) else {}


def active_implement_sibling(conn, *, project, pr_number, task_context, task_id,
                             parsed=None):
    """Identify siblings using explicit edges, never shared issue metadata.

    A PR match is independently sufficient;
    without it, both the root and the review/test finding must match.

    #1194: ``parsed`` is :func:`_project_rows` for the same project, already
    read; it is walked in the ``ORDER BY created_at, task_id`` this query used.
    """
    by_id = {}
    if parsed is not None:
        for row, context, _, _ in sorted(parsed, key=lambda entry: _sqlite_desc_key(entry[0])):
            by_id[row["task_id"]] = (row, context)
    else:
        cursor = conn.execute(
            f"SELECT task_id, task_type, status, pr_number, {_ADMISSION_CONTEXT} FROM tasks "
            "WHERE project=? ORDER BY created_at, task_id", (project,),
        )
        for row, text in _admission_rows(cursor):
            by_id[row["task_id"]] = (row, _parse_context(text))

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

# #1358: these are explicit producer refusals, not evidence of spending a
# fix round. Keep cap history and both legacy proof paths separate.
TEST_NOT_RUN_CODES = frozenset({
    "host_suite_contended", "rebase_disabled", "rebase_round_used",
    "rebase_head_unverified", "rebase_unsafe_lineage", "pr_base_unknown",
    "pr_not_open", "head_moved", "rebase_id_conflict", "rebase_enqueue_failed",
    "rebase_not_enqueued",
})


def has_not_run_refusal(conn, row, ctx):
    terminal = ctx.get("lineage_terminal_reason")
    prefix = "successor_refused: test_not_run:"
    if row["task_type"] != "test" or not isinstance(terminal, str) or not terminal.startswith(prefix):
        return False
    code = terminal[len(prefix):]
    return code in TEST_NOT_RUN_CODES and conn.execute(
        "SELECT 1 FROM task_exec_events WHERE task_id=? AND event='successor_refused' "
        "AND json_extract(fields, '$.terminal_reason')=? AND json_extract(fields, '$.reason_code')=?",
        (row["task_id"], terminal, code),
    ).fetchone() is not None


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

    #1404: admission also refreshes outside the write lock after a racing
    change to the projection. Compare digests to reuse unchanged contexts
    without retaining a second copy alongside the decoded dictionaries.
    """
    known = {entry[0]["task_id"]: entry for entry in previous or ()}
    parsed = []
    cursor = conn.execute(
        "SELECT task_id, task_type, status, verdict, created_at, pr_number, project, "
        "result_posted_at, status_changed_at, "
        f"receipt_id, {_ADMISSION_CONTEXT} FROM tasks WHERE project=?", (project,))
    for row, text in _admission_rows(cursor):
        digest = hashlib.sha256(text.encode() if isinstance(text, str) else text or b"").digest()
        row["context_digest"] = digest
        old = known.get(row["task_id"])
        if old is not None and old[0]["context_digest"] == digest:
            parsed.append((row, *old[1:]))
            continue
        ctx = _parse_context(text)
        links, error = _lineage_links(ctx)
        parsed.append((row, ctx, links, error or ("invalid_lineage_metadata" if not ctx else None)))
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


def _own_build_filter(rows, links, seeds, *, pr, branch, parent, refused_branches):
    """Predicate over ``rows``: does this review count against the request? (#1092)

    :func:`_resolved_chain` returns every build that shares an ancestor, so two
    builds of one approved design land in one chain. A build starts where an
    approval on another PR handed over to it: rows above that approval belong
    to the approved work, not to the build. A review counts when the request
    names its PR or branch, or the two builds share a stored row. It stops
    counting once a later approval of its PR is the request's own parent, or
    is what the request's separate build started from.

    Only a recorded PR separates builds; an unknown or conflicting one leaves
    the whole ancestry in place, so the review still counts. An approval needs
    a pinned head and a posted result; without them it proves nothing here.
    """
    by_id = {row["task_id"]: (row, ctx) for row, ctx in rows}
    edges = {node: (links[node] - {node}) & by_id.keys() for node in by_id}
    prs = {node: _checked_row_pr(row, ctx)[0] for node, (row, ctx) in by_id.items()}
    approvals = {node for node, (row, ctx) in by_id.items()
                 if row["task_type"] == "review" and row["status"] == "completed"
                 and row["verdict"] == "approve" and prs[node] is not None
                 and _checked_review_sha(ctx, expected_pr=prs[node]) is not None
                 and _terminal_result_at(row, require_posted=True) is not None}

    def gates(nodes, own_pr):
        return {node for node in nodes & approvals if prs[node] != own_pr}

    def build(nodes, own_pr):
        handed_over = gates(nodes, own_pr)
        above = _reachable_nodes(handed_over, edges)
        gate_prs = {prs[node] for node in handed_over}
        return {node for node in nodes if prs[node] == own_pr is not None
                or (node not in above and prs[node] not in gate_prs)}

    def later_approval(approval, review):
        (row, ctx), (refused, refused_ctx) = by_id[approval], by_id[review]
        repo = ctx.get("repo")
        if (not isinstance(repo, str) or not repo or repo != refused_ctx.get("repo")
                or prs[approval] != prs[review]):
            return False
        refused_at = _terminal_result_at(refused)
        if refused_at is None or _terminal_result_at(row, require_posted=True) <= refused_at:
            return False
        if review in _reachable_nodes({approval}, edges):
            return True
        # A parallel approval may be of the head the refused review rejected.
        created = row["created_at"]
        return isinstance(created, (int, float)) and created > refused_at

    parent = parent if isinstance(parent, str) else None
    ancestry = _reachable_nodes(set(seeds) & by_id.keys(), edges)
    own_pr = pr if pr is not None or parent in approvals else prs.get(parent)
    separable = own_pr is not None or parent in approvals
    own_gates = gates(ancestry, own_pr) if separable else set()
    own_build = build(ancestry, own_pr) if separable else ancestry

    def counts(review):
        if parent in approvals and later_approval(parent, review):
            return False
        review_pr = prs[review]
        row, ctx = by_id[review]
        if (own_pr is not None and own_pr in (review_pr, row["pr_number"], ctx.get("pr_number"))
                or branch and branch == refused_branches.get(review)):
            return True
        started_from = {node for node in own_gates if prs[node] == review_pr}
        if started_from:
            return not any(later_approval(node, review) for node in started_from)
        above = _reachable_nodes({review}, edges)
        return bool(ancestry & above if review_pr is None else own_build & build(above, review_pr))

    return counts


def _finding_id(value):
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"(?:c|issuecomment-)?([1-9][0-9]*)", value)
    return match[1] if match else None


def _reply_comment_id(value):
    return str(value) if type(value) is int and value > 0 else _finding_id(value)


def _db_project_dir(conn):
    row = next((f for _, n, f in conn.execute("PRAGMA database_list") if n == "main" and f), "")
    return os.path.dirname(os.path.abspath(row)) if row else ""


_RCA_CATEGORIES = frozenset({
    "DESIGN", "REQUIREMENT", "IMPLEMENTATION", "TEST_ENV",
    "INTEGRATION", "PROCESS", "RESOURCE", "UNKNOWN",
})
_RCA_TEXT_FIELDS = ("observed", "expected", "root_cause", "corrective_strategy",
                    "evidence_ref", "acceptance")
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
#: Heads a review / gate row records for the commit it judged.
_HEAD_KEYS = ("reviewed_sha", "expected_head_sha", "approved_sha",
              "result_commit", "head_sha")
#: GitHub comment ids / urls the review reconcilers persist on a review row
#: (chatgpt_review patches them after the reply is accepted; the canary records
#: the confirmed re-review comment). These are the only comment references an
#: RCA record can resolve against: there is no other store, and admission
#: makes no GitHub call under the writer lock (review c7650395450 of #1217).
_COMMENT_ID_KEYS = ("chatgpt_reply_comment_id", "chatgpt_request_comment_id",
                    "chatgpt_repost_comment_id")
_COMMENT_URL_KEYS = ("chatgpt_reply_url", "chatgpt_request_url",
                     "chatgpt_repost_url", "evidence_rereview_comment_url")
_FAILED_VERDICTS = frozenset({"request_changes", "fail", "failed"})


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
        if family not in PANE_PROVIDERS:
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


def _valid_cap_history(history):
    """Pre-#1391 stamps lack only the terminal counter."""
    return (isinstance(history, dict)
            and all(type(history.get(k)) is int and history[k] >= 0
                    for k in ("fix_rounds", "extra_rounds", "corrective_rounds"))
            and type(history.get("terminal_rounds", 0)) is int
            and history.get("terminal_rounds", 0) >= 0)


def _parsed_root(by_id, task_id, *, parsed_links=None):
    """Walk stored edges in the parsed rows to the lineage root.

    ``parsed_links`` holds the ``(links, error)`` already read for each row.
    """
    # Validate all explicit ancestry, not only the preferred root/prev edge.
    active, finished = set(), set()
    stack = [(task_id, False, 0)]
    while stack:
        current, leaving, depth = stack.pop()
        if leaving:
            active.remove(current)
            finished.add(current)
            continue
        if current in finished:
            continue
        if current in active or current not in by_id or depth >= 256:
            return None
        ctx = by_id[current][1]
        if not isinstance(ctx, dict) or not ctx:
            return None
        links, error = parsed_links[current] if parsed_links else _lineage_links(ctx)
        if error:
            return None
        if "cap_inherited_from" in ctx:
            inherited = ctx["cap_inherited_from"]
            if not _valid_cap_history(inherited):
                return None
        if any(ctx.get(k) == current for k in _LINK_KEYS
               if k not in ("lineage_root_id", "lineage_root_task_id", "root_task_id")):
            return None
        active.add(current)
        stack.append((current, True, depth))
        stack.extend((link, False, depth + 1) for link in links - {current})
    roots = {node for node in finished
             if not ((parsed_links[node] if parsed_links
                      else _lineage_links(by_id[node][1]))[0] - {node})}
    return next(iter(roots)) if len(roots) == 1 else None


def resolve_lineage_roots(parsed, by_id, pr_numbers, root_task_ids):
    """Lineage roots of the stored rows behind ``pr_numbers`` / ``root_task_ids``.

    Returns ``(roots, unresolved)``. A PR with no stored row in the project,
    or a root task id that does not exist, is reported typed (``pr:N`` /
    ``root:ID``) instead of resolving to an empty history: an absent
    predecessor is unknown history, not zero history (c7650395450).
    """
    unresolved = []
    roots = set()
    for root in sorted(root_task_ids):
        if root not in by_id:
            unresolved.append(f"root:{root}")
            continue
        resolved = _parsed_root(by_id, root)
        if resolved is None:
            unresolved.append(f"root:{root}:UNKNOWN_LINEAGE")
        else:
            roots.add(resolved)
    pr_roots = {}
    for row, ctx, *_ in parsed:
        row_pr = row["pr_number"] or ctx.get("pr_number")
        if type(row_pr) is int and row_pr in pr_numbers:
            pr_roots.setdefault(row_pr, set()).add(_parsed_root(by_id, row["task_id"]))
    for pr in sorted(pr_numbers):
        if pr not in pr_roots:
            unresolved.append(f"pr:{pr}")
        elif None in pr_roots[pr]:
            unresolved.append(f"pr:{pr}:UNKNOWN_LINEAGE")
        else:
            roots |= pr_roots[pr]
    if roots:
        _, chain_error = _resolved_chain(parsed, roots)
        if chain_error:
            unresolved.append("UNKNOWN_LINEAGE:" + chain_error)
    return roots, unresolved


def declared_supersession_roots(parsed, description, context):
    """Lineage roots a request *declares* it supersedes, as stored rows resolve them.

    Read from the declaration only (``supersedes``, the title/body markers,
    the RCA's own link); nothing about the RCA is judged here. That is
    :func:`admit_superseding_root`, which runs after the lineage gate so a
    dangling explicit edge is still refused as ``unresolved_lineage_reference``
    before the supersession record is (``test_successor_shortcut_needs_a_stored_predecessor``).
    :func:`_intent_lineage` uses these roots only to recognise that the request
    reaches the failed lineage it says it replaces; an unresolved declaration
    resolves to nothing and the superseding gate reports it afterwards.
    """
    context = context if isinstance(context, dict) else {}
    prs, roots, error = superseded_targets(description, context)
    if error:
        return set()
    rca = context.get("failure_rca")
    if isinstance(rca, dict):
        if type(rca.get("superseded_pr")) is int and rca["superseded_pr"] > 0:
            prs.add(rca["superseded_pr"])
        link = rca.get("lineage_root_task_id")
        if isinstance(link, str) and link.strip():
            roots.add(link.strip())
    if not prs and not roots:
        return set()
    by_id = {row["task_id"]: (row, ctx) for row, ctx, *_ in parsed}
    found, _ = resolve_lineage_roots(parsed, by_id, prs, roots)
    return found


def _unlaunched_argv_refused_tasks(conn, task_ids) -> set[str]:
    """Release only a proven first, unlaunched CLI reservation (#1282).

    A later E2BIG cannot undo an earlier dispatch on the same row. An unused
    nonce and a pending target are normal before the argv guard runs.
    """
    ids = list(task_ids)
    if not ids:
        return set()
    rows = conn.execute(
        "SELECT task_id, context, error_info, summary, dispatch_agent, dispatch_target, "
        "dispatched_at, result_posted_at FROM tasks "
        "WHERE task_id IN (SELECT value FROM json_each(?)) AND status='failed' "
        "AND dispatch_attempt=1 AND last_heartbeat_at IS NULL "
        "AND coalesce(push_at, 0)=0 AND coalesce(dispatch_pane_id, '')='' "
        "AND json_valid(error_info) "
        "AND json_extract(error_info, '$.reason')='prompt_too_large_for_argv' "
        "AND NOT EXISTS (SELECT 1 FROM dispatch_nonces WHERE receipt_id=tasks.receipt_id "
        "AND (used_at IS NOT NULL OR used_by IS NOT NULL))",
        (json.dumps(ids),),
    )
    return {row["task_id"] for row in rows if _proved_argv_refusal(conn, row)}


def _proved_argv_refusal(conn, row):
    ctx = _parse_context(row["context"])
    error = _parse_context(row["error_info"])
    agent = row["dispatch_agent"]
    delivery = ctx.get("memory_delivery", {})
    if (not isinstance(delivery, dict) or delivery.get("state") not in (None, "pending")
            or ctx.get("transient_retry_attempt")):
        return False
    if (not ctx or not agent or error.get("reason") != "prompt_too_large_for_argv"
            or error.get("provider") != agent
            or row["dispatch_target"] != f"{agent}:pending"
            or error.get("kind") != "config_error" or error.get("final") is not True
            or error.get("launch_state") != "not_launched"
            or error.get("provider_launched") is not False or error.get("not_run") is not True
            or any(ctx.get(k) or error.get(k) for k in _COMMIT_KEYS)):
        return False
    # The decimal byte count can itself look like a short commit SHA.
    expected = f"prompt_too_large_for_argv (size={error.get('size')}, limit={error.get('limit')})"
    if (type(error.get("size")) is not int or type(error.get("limit")) is not int
            or error["size"] < 0 or error["limit"] < 1):
        return False
    if row["summary"] != expected and _SUMMARY_COMMIT_RE.search(row["summary"] or ""):
        return False

    reserved = refused = False
    for event in conn.execute(
            "SELECT event, at, fields FROM task_exec_events WHERE task_id=? ORDER BY event_id",
            (row["task_id"],)):
        name = event["event"]
        try:
            fields = json.loads(event["fields"])
        except (TypeError, ValueError):
            return False
        if (not isinstance(fields, dict) or any(fields.get(k) for k in _COMMIT_KEYS)
                or name in _RESULT_OR_COMMIT_EVENTS
                or fields.get("provider_launched", False) is not False
                or fields.get("launch_state", "not_launched") != "not_launched"):
            return False
        if name == "dispatched":
            if (reserved or event["at"] != row["dispatched_at"]
                    or type(fields.get("attempt")) is not int or fields["attempt"] != 1
                    or fields.get("agent") != agent or fields.get("target") != row["dispatch_target"]):
                return False
            reserved = True
        elif name == "dispatcher_failed":
            if (not reserved or refused or event["at"] != row["result_posted_at"]
                    or fields.get("status") != "failed" or fields.get("outcome") != "not_run"
                    or type(fields.get("argv_refusal_attempt")) is not int
                    or fields["argv_refusal_attempt"] != 1):
                return False
            refused = True
        elif name in _PREDISPATCH_BLOCKING_EVENTS or name in _PREDISPATCH_TERMINAL_EVENTS:
            return False
        elif name == "requeued" and reserved:
            return False
    return refused


def superseded_cap_history(conn, parsed, by_id, roots, *, pr_numbers=()):
    """Cap history of the lineages under ``roots`` (#1216): ``(history, members)``.

    ``roots`` are lineage roots :func:`resolve_lineage_roots` found in the
    stored rows; nothing here is read from the request. ``fix_rounds`` sums,
    per lineage, the highest ``fix_round`` reached plus what that lineage had
    itself inherited; ``extra_rounds`` counts its ``lineage_extra_round_admitted``
    events the same way. Corrective and terminal counters retain the full
    history even when #1420 grants a replacement its own corrective round.
    ``exhausted`` is a durable cap refusal somewhere in the lineage.
    ``members`` are the lineages' stored rows, for evidence binding.
    """
    members = {}
    released_tasks = {f["admitted_task_id"] for f in released_admissions(conn).values()}
    for row, ctx, *_ in parsed:
        root = _parsed_root(by_id, row["task_id"])
        if root in roots:
            members.setdefault(root, []).append((row, ctx))
    unlaunched_refused = _unlaunched_argv_refused_tasks(
        conn, [r["task_id"] for rows in members.values() for r, _ in rows],
    )
    fix_rounds = 0
    extra_rounds = 0
    corrective_rounds = 0
    terminal_rounds = 0
    exhausted = False
    member_ids = []
    for root, rows in members.items():
        local = 0
        for row, ctx in rows:
            member_ids.append(row["task_id"])
            used = ctx.get("fix_round", 0)
            if type(used) is not int or used < 0:
                raise LineageHumanGateError(row["task_id"], "UNKNOWN_LINEAGE:fix_round")
            if row["task_id"] in released_tasks or row["task_id"] in unlaunched_refused:
                continue
            if used > local:
                local = used
            terminal = ctx.get("lineage_terminal_reason")
            if isinstance(terminal, str) and terminal.startswith(_TERMINAL_PREFIXES):
                exhausted = True
        inherited = by_id[root][1].get("cap_inherited_from") if root in by_id else None
        if inherited is not None and not _valid_cap_history(inherited):
            raise LineageHumanGateError(root, "UNKNOWN_LINEAGE:cap_history")
        if isinstance(inherited, dict):
            if type(inherited.get("fix_rounds")) is int:
                local += inherited["fix_rounds"]
            if type(inherited.get("extra_rounds")) is int:
                extra_rounds += inherited["extra_rounds"]
            if type(inherited.get("corrective_rounds")) is int:
                corrective_rounds += inherited["corrective_rounds"]
            terminal_rounds += inherited.get("terminal_rounds", 0)
            if inherited.get("exhausted") is True:
                exhausted = True
        fix_rounds += local
    member_rows = [pair for rows in members.values() for pair in rows]
    for fields in _lineage_admissions(conn, roots, members=member_rows):
        extra_rounds += 1
        if fields.get("grant_kind") == "corrective_round":
            corrective_rounds += 1
        if fields.get("grant_kind") == "terminal_cause_round":
            terminal_rounds += 1
    if member_ids and not exhausted:
        exhausted = conn.execute(
            "SELECT 1 FROM task_exec_events WHERE event='successor_refused' "
            "AND task_id IN (SELECT value FROM json_each(?)) "
            "AND json_extract(fields, '$.terminal_reason') IN (SELECT value FROM json_each(?)) "
            "LIMIT 1", (json.dumps(member_ids), json.dumps(_TERMINAL_PREFIXES)),
        ).fetchone() is not None
    history = {
        "pr_numbers": sorted(pr_numbers), "root_task_ids": sorted(roots),
        "fix_rounds": fix_rounds, "extra_rounds": extra_rounds,
        "corrective_rounds": corrective_rounds, "terminal_rounds": terminal_rounds,
        "exhausted": exhausted,
    }
    return history, member_rows


def _lineage_admissions(conn, roots, *, members=None):
    """Stored ``lineage_extra_round_admitted`` fields of the given roots."""
    if not roots:
        return []
    released = released_admissions(conn)
    rows = conn.execute(
        "SELECT event_id, task_id, fields FROM task_exec_events "
        "WHERE event='lineage_extra_round_admitted' "
        "AND task_id IN (SELECT value FROM json_each(?)) ORDER BY event_id",
        (json.dumps(sorted(roots)),),
    ).fetchall()
    parsed_rows = [(event["event_id"], event["task_id"], json.loads(event["fields"]))
                   for event in rows]
    if members is not None:
        _reconcile_design_history(conn, members, parsed_rows)
    void_replaced_ids = {
        fields.get("replaces_admission_event_id")
        for _, _, fields in parsed_rows
        if fields.get("replacement_kind") == "void_predispatch"
        and fields.get("replaces_admission_event_id") is not None
    }
    unlaunched_refused = _unlaunched_argv_refused_tasks(
        conn, [fields.get("admitted_task_id") for _, _, fields in parsed_rows],
    )
    return [
        fields for event_id, _, fields in parsed_rows
        if event_id not in released and event_id not in void_replaced_ids
        and fields.get("admitted_task_id") not in unlaunched_refused
    ]


def successor_pr_identity(pr_number, context):
    """Resolve both PR sources without allowing one to mask a bad value."""
    repo = context.get("repo")
    if not isinstance(repo, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        return None
    values = [v for v in (pr_number, context.get("pr_number")) if v is not None]
    if not values or any(type(v) not in (int, str) for v in values):
        return None
    numbers = {normalize_pr_number(v) for v in values}
    if None in numbers or len(numbers) != 1:
        return None
    return repo, numbers.pop()


def _norm_sha(value) -> str | None:
    if not isinstance(value, str):
        return None
    sha = value.strip().lower()
    return sha if _COMMIT_SHA_RE.fullmatch(sha) else None


def _replacement_head_refusal(ctx, current_pr_head, *, named=False, review_ctx=None):
    live = _norm_sha(current_pr_head)
    if not live:
        return "unknown_pr_head"
    anchors = [ctx.get("admission_head_sha")]
    if named:
        anchors.append(ctx.get("worktree_base_sha"))
        if not any(anchors):
            anchors = [review_ctx.get(k) for k in ("reviewed_sha", "expected_head_sha", "head_sha")]
    if not any(anchors) or any(_norm_sha(v) != live for v in anchors if v is not None):
        return "unknown_or_moved_pr_head"
    return None


def _replacement_refusal(conn, child, *, named, review_ctx, current_pr_head):
    """Check one identity-matched child against its durable execution evidence.

    A void restores the unspent slot. A signed exception spends another round
    and may also use the dispatch baseline on rows predating admission stamps.
    """
    row, ctx = child
    allowed_statuses = ("failed", "timed_out", "needs_human") if named else ("failed",)
    if row["status"] not in allowed_statuses:
        return "not_failed"
    reason = _replacement_head_refusal(ctx, current_pr_head, named=named, review_ctx=review_ctx)
    if reason:
        return reason
    if row["status"] == "needs_human":
        # A worker stop can legitimately carry a result and repeat the
        # admission head. It cannot use a review alone as its baseline.
        head = _norm_sha(ctx.get("admission_head_sha"))
        if not head:
            return "unknown_or_moved_pr_head"
        return _stopped_child_refusal(conn, row["task_id"], ctx, head)
    return _replacement_execution_refusal(conn, row, ctx, mode="named" if named else "void")


def _stopped_child_refusal(conn, task_id, ctx, head):
    """Allow result evidence only when every recorded commit is the admitted head."""
    def other_commit(fields, summary):
        if any(fields.get(key) not in (None, "") and _norm_sha(fields[key]) != head
               for key in _COMMIT_KEYS):
            return True
        return summary is not None and (
            not isinstance(summary, str)
            or any(not head.startswith(sha.lower()) for sha in _SUMMARY_COMMIT_RE.findall(summary)))

    # submit_result writes these together. The later context patch can be
    # missing, and the task's error details can change after submission.
    row = conn.execute(
        "SELECT t.summary, t.error_info, o.result_json FROM tasks t "
        "LEFT JOIN cascade_outbox o ON o.parent_task_id=t.task_id WHERE t.task_id=?",
        (task_id,)).fetchone()
    if row is None:
        return "unproved_failure"
    if other_commit(ctx, row["summary"]):
        return "commit_recorded"
    for column in ("error_info", "result_json"):
        if row[column] is None:
            continue
        try:
            fields = _strict_json(row[column])
        except (TypeError, ValueError, RecursionError):
            return f"invalid_{column}"
        if not isinstance(fields, dict):
            return f"invalid_{column}"
        if other_commit(fields, fields.get("summary")):
            return "commit_recorded"
        if column == "result_json" and fields.get("error_info") is not None:
            error = fields["error_info"]
            if not isinstance(error, dict):
                return "invalid_error_info"
            if other_commit(error, error.get("summary")):
                return "commit_recorded"
    for event in conn.execute("SELECT event, fields FROM task_exec_events WHERE task_id=?", (task_id,)):
        try:
            fields = _strict_json(event["fields"])
        except (TypeError, ValueError, RecursionError):
            return "invalid_event_fields"
        if not isinstance(fields, dict):
            return "invalid_event_fields"
        if event["event"] in ("commit", "commit_recorded"):
            if "sha" in fields and _norm_sha(fields["sha"]) != head:
                return "commit_recorded"
            if not any(fields.get(key) for key in (*_COMMIT_KEYS, "sha")):
                return "invalid_or_commit_event"
        if other_commit(fields, fields.get("summary")):
            return "commit_recorded"
    return None


def _root_snapshot_refusal(snapshot, claim, dispatch, windows, attempts, posted):
    """Refuse a task snapshot that its complete no-work history doesn't explain.

    Snapshot columns can commit after their event insert failed (#1489), so a
    history alone can't prove that nothing else happened. ``claim`` and
    ``dispatch`` are the last such events as (time, fields); ``windows`` holds
    the (start, end) of each dispatched attempt.
    """
    # The allowed history has no push. A recorded one is unexplained.
    if snapshot["push_at"] not in (None, 0) or snapshot["dispatch_pane_id"] not in (None, ""):
        return "unproved_push"
    claimed_at, claimed = claim
    if (snapshot["claimed_at"] != claimed_at or snapshot["last_activity_at"] != claimed_at
            or any(snapshot[column] != claimed.get(field) for column, field in (
                ("claimed_by_role", "role"), ("claimed_by_agent", "agent"),
                ("claimed_via", "via")))):
        return "unproved_claim"
    dispatched_at, dispatched = dispatch
    target = dispatched.get("target")
    # The dispatcher binds the subprocess pid after recording the dispatch.
    bound = (target == f"{dispatched.get('agent')}:pending"
             and isinstance(snapshot["dispatch_target"], str)
             and re.fullmatch(r"pid:[1-9][0-9]*", snapshot["dispatch_target"]))
    if (snapshot["dispatched_at"] != dispatched_at
            or snapshot["dispatch_attempt"] != (attempts or None)
            or snapshot["dispatch_channel"] != dispatched.get("channel")
            or snapshot["dispatch_agent"] != dispatched.get("agent")
            or (snapshot["dispatch_target"] != target and not bound)
            or (snapshot["nonce"] and not attempts)):
        return "unproved_dispatch"
    # Heartbeats have no event. Accept only the dispatcher's own observation
    # of the subprocess, made while one of the recorded attempts was running.
    heartbeat = snapshot["last_heartbeat_at"]
    if heartbeat is None:
        if snapshot["last_heartbeat_source"] is not None:
            return "unproved_heartbeat"
    elif (_valid_epoch(heartbeat) is None
          or snapshot["last_heartbeat_source"] not in ("output_progress", "process_alive")
          or not any(start <= heartbeat <= end for start, end in windows)):
        return "unproved_heartbeat"
    changed = _valid_epoch(snapshot["status_changed_at"])
    if (changed is None or not claimed_at <= changed <= posted
            or snapshot["lease_owner"] is not None or snapshot["lease_expires_at"] is not None):
        return "unproved_terminal"
    return None


def _replacement_execution_refusal(conn, row, ctx, *, mode: Literal["named", "void", "root"]):
    """Check for worker output before applying the grant-specific requirements."""
    if mode == "root" and (row["task_type"] != "implement" or row["status"] != "failed"
                           or row["pr_number"] is not None or ctx.get("pr_number") is not None):
        return "unproved_failure"
    evidence = conn.execute(
        "SELECT error_info, summary, dispatched_at, dispatch_channel, dispatch_agent, "
        "dispatch_target, dispatch_attempt, push_at, dispatch_pane_id, last_heartbeat_at, "
        "last_heartbeat_source, claimed_at, claimed_by_role, claimed_by_agent, claimed_via, "
        "last_activity_at, lease_owner, lease_expires_at, status_changed_at, "
        "EXISTS(SELECT 1 FROM dispatch_nonces WHERE receipt_id=tasks.receipt_id) AS nonce "
        "FROM tasks WHERE task_id=?", (row["task_id"],),
    ).fetchone()
    if evidence is None or not isinstance(evidence["summary"] or "", str):
        return "unproved_failure"
    try:
        error = json.loads(evidence["error_info"] or "{}")
    except (TypeError, ValueError, RecursionError):
        return "invalid_error_info"
    if not isinstance(error, dict):
        return "invalid_error_info"
    if row["status"] == "timed_out" and error.get("final") is not False:
        return "final_timeout"
    if (any(ctx.get(k) for k in _COMMIT_KEYS)
            or (mode == "root" and any(error.get(k) for k in _COMMIT_KEYS))
            or _SUMMARY_COMMIT_RE.search(evidence["summary"] or "")):
        return "commit_recorded"

    events = set()
    posted = row["result_posted_at"]
    dispatcher_failed = False
    previous = None
    claim = dispatch = (None, {})
    windows = []
    previous_at = attempts = 0
    timeout_result = None
    legacy_timeout_notice = False
    for event in conn.execute(
            "SELECT event, at, fields FROM task_exec_events WHERE task_id=? ORDER BY event_id",
            (row["task_id"],)):
        ev_name = event["event"]
        events.add(ev_name)
        try:
            fields = json.loads(event["fields"])
        except (TypeError, ValueError, RecursionError):
            return "invalid_event_fields"
        if not isinstance(fields, dict) or any(fields.get(k) for k in _COMMIT_KEYS):
            return "invalid_or_commit_event"
        if (mode == "named" and row["status"] == "timed_out" and ev_name == "result"
                and fields.get("outcome") == "timed_out"
                and fields.get("status") in (None, "timed_out")
                and posted is not None and event["at"] == posted
                and timeout_result is None):
            timeout_result = fields
            continue
        if ev_name in _RESULT_OR_COMMIT_EVENTS:
            return "worker_result_or_commit"
        if mode == "root":
            # A matching historic end is insufficient. Only notice bookkeeping
            # may follow it, and every earlier attempt must be accounted for.
            at = _valid_epoch(event["at"])
            if at is None or at < previous_at:
                return "invalid_event_time"
            previous_at = at
            if dispatcher_failed and ev_name in _NOTICE_EVENTS:
                continue
            if ev_name not in _ROOT_EXECUTION_NEXT.get(previous, ()):
                return "unproved_execution"
            if previous == "dispatched":
                windows.append((dispatch[0], at))
            previous = ev_name
            if ev_name == "claimed":
                claim = (event["at"], fields)
            if ev_name == "dispatched":
                attempts += 1
                if type(fields.get("attempt")) is not int or fields["attempt"] != attempts:
                    return "invalid_dispatch_attempt"
                dispatch = (event["at"], fields)
        # _record_end_on writes both timestamps from the exact same value.
        if (ev_name == "dispatcher_failed" and fields.get("status") == "failed"
                and event["at"] == posted):
            if mode == "root" and (
                    fields.get("result_origin", "dispatcher") != "dispatcher"
                    or fields.get("outcome", "failed") not in (
                        "failed", "not_run", f"failed:{error.get('reason')}")):
                return "invalid_dispatch_outcome"
            dispatcher_failed = True
            continue
        # Older dispatchers claimed this notice only after _fail_if_active
        # successfully ended the attempt. A worker POST didn't claim it.
        if (ev_name == "coordinator_notice" and timeout_result is not None
                and event["at"] >= posted
                and fields.get("kind") in ("dispatcher_idle_timeout", "dispatcher_timeout")
                and fields["kind"] == error.get("reason")
                and evidence["summary"] and fields.get("detail") == evidence["summary"]):
            legacy_timeout_notice = True
    if row["status"] == "timed_out":
        if timeout_result is None or not (
                timeout_result.get("result_origin") == "dispatcher"
                or ("result_origin" not in timeout_result and legacy_timeout_notice)):
            return "worker_result_or_commit"
    elif posted is not None and not dispatcher_failed:
        return "worker_result_or_commit"

    tags = {v.strip().lower() for v in (error.get("kind"), error.get("reason"))
            if isinstance(v, str) and v.strip()}
    if mode == "root":
        # A dispatch (even an earlier attempt) is not proof of worker output.
        # Require the dispatcher's matching end record and a readable failure.
        if not dispatcher_failed or not tags:
            return "unproved_failure"
        return _root_snapshot_refusal(evidence, claim, dispatch, windows, attempts, posted)

    if mode == "named":
        # Before #1403 the dispatcher left exhausted 429s typed as transient.
        legacy_exhausted_429 = (
            dispatcher_failed
            and error.get("kind") == "transient"
            and error.get("reason") == "transient_max_retries"
            and error.get("provider_code") == "http_429"
        )
        matched_kinds = tags & _NAMED_REPLACEABLE_FAILURE_KINDS
        if not legacy_exhausted_429 and not matched_kinds:
            return "non_replaceable_failure_kind"
        if (not legacy_exhausted_429
                and matched_kinds <= _NAMED_REPLACEABLE_TIMEOUT_KINDS
                and error.get("final") is not False):
            return "final_timeout"
        if "dispatched" not in events and evidence["dispatched_at"] is None:
            return "missing_dispatch"
    else:
        if (events & _PREDISPATCH_BLOCKING_EVENTS or evidence["dispatched_at"] is not None
                or evidence["last_heartbeat_at"] is not None
                or any(evidence[k] for k in ("dispatch_channel", "dispatch_agent", "dispatch_target",
                                             "dispatch_attempt", "push_at", "dispatch_pane_id", "nonce"))):
            return "dispatched_attempt"
        if not (error.get("kind") or error.get("reason") or events & _PREDISPATCH_TERMINAL_EVENTS):
            return "unproved_failure"
    return None


def released_admissions(conn):
    """Only exact, once-only cancellation receipts release an admission slot."""
    released = {}
    for event in conn.execute(
            "SELECT task_id, fields FROM task_exec_events "
            "WHERE event='lineage_extra_round_released' ORDER BY event_id"):
        fields = json.loads(event["fields"])
        admission_id = fields.get("admission_event_id")
        original = conn.execute(
            "SELECT task_id, fields FROM task_exec_events "
            "WHERE event_id=? AND event='lineage_extra_round_admitted'", (admission_id,)
        ).fetchone()
        if original is None:
            raise LineageHumanGateError(event["task_id"], "UNKNOWN_LINEAGE:release")
        admission = json.loads(original["fields"])
        row = conn.execute("SELECT status FROM tasks WHERE task_id=?",
                           (admission.get("admitted_task_id"),)).fetchone()
        if (admission_id in released or fields.get("admission") != admission
                or original["task_id"] != event["task_id"]
                or row is None or row["status"] != "cancelled"
                or fields.get("evidence_version") != 1):
            raise LineageHumanGateError(event["task_id"], "UNKNOWN_LINEAGE:release")
        released[admission_id] = admission
    return released


def _comment_id(value):
    """The comment id a reference or a persisted id names, else ``None``.

    A persisted id is an int; a reference is ``cN``, ``issuecomment-N`` or a
    URL ending in a GitHub comment anchor. Bare digits name nothing.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return str(value) if value > 0 else None
    if isinstance(value, str):
        match = _COMMENT_REF_RE.search(value.strip())
        return match[1] if match else None
    return None


def _is_failed_gate(row, ctx):
    """A review / test row that recorded a failure, or a cap-refused row."""
    terminal = ctx.get("lineage_terminal_reason")
    if isinstance(terminal, str) and terminal.startswith(_TERMINAL_PREFIXES):
        return True
    if row["task_type"] not in ("review", "test"):
        return False
    return row["verdict"] in _FAILED_VERDICTS or row["status"] == "failed"


def _evidence_ref_resolves(conn, members, roots, value, *, allowed_failed_child=None):
    """``evidence_ref`` must identify a failed review / gate of *this* lineage.

    Resolution is against stored rows and events only (c7650395450):

    - a task id: a member of the lineage that recorded the failure — a
      ``request_changes`` / failed review or test, or a cap-refused row;
    - a 40-hex head: the head one of those failed gates reviewed;
    - a comment reference: a comment id the reconcilers persisted on one of
      those failed gates, or the finding of an admission event recorded on
      the lineage root.

    A task, head or comment elsewhere in the project is not evidence for this
    lineage; a well-formed reference nothing recorded is not evidence at all.
    """
    ref = value.strip()
    by_id = {row["task_id"]: (row, ctx) for row, ctx in members}
    if ref in by_id:
        row, ctx = by_id[ref]
        if (allowed_failed_child is not None and ref == allowed_failed_child
                and row["status"] in ("failed", "timed_out", "needs_human")):
            return True
        return (_is_failed_gate(row, ctx) or durable_cap_refusal(conn, ref) is not None
                or has_not_run_refusal(conn, row, ctx))
    failed = [(row, ctx) for row, ctx in members
              if _is_failed_gate(row, ctx) or has_not_run_refusal(conn, row, ctx)]
    low = ref.lower()
    if _SHA_RE.fullmatch(low):
        return any(isinstance(ctx.get(key), str) and ctx[key].lower() == low
                   for _, ctx in failed for key in _HEAD_KEYS)
    comment = _comment_id(ref)
    if comment is None:
        return False
    if any(_comment_id(ctx.get(key)) == comment
           for _, ctx in failed for key in _COMMENT_ID_KEYS + _COMMENT_URL_KEYS):
        return True
    return any(_finding_id(fields.get("finding")) == comment
               for fields in _lineage_admissions(conn, roots))


def read_comment_design_records(context):
    """Fetch the artifact's own thread before entering queue transactions."""
    grant = context.get("technical_extra_round") or {}
    rca = (grant.get("failure_rca") or {}) if isinstance(grant, dict) else {}
    binding = rca.get("design_binding") if isinstance(rca, dict) else None
    if not isinstance(binding, dict) or binding.get("kind") != "comment":
        return None
    artifact_id = _comment_id(binding.get("comment_id"))
    repo = context.get("repo")
    if artifact_id is None or not isinstance(repo, str):
        return None
    from agent_crew.chatgpt_review import GhClient
    gh = GhClient()
    try:
        raw = gh._api([f"repos/{repo}/issues/comments/{artifact_id}"])
        artifact = json.loads(raw) if raw else {}
        if not isinstance(artifact, dict):
            return None
        match = re.fullmatch(r"https://api.github.com/repos/([^/]+/[^/]+)/issues/([1-9][0-9]*)",
                             artifact.get("issue_url", ""))
        if not match or match[1] != repo or str(artifact.get("id")) != artifact_id:
            return None
        return gh.comments(repo, int(match[2]))
    except (TypeError, ValueError):
        return None


#: Written by ``chatgpt_review._complete_with_reply`` once the result handler
#: accepted a reply: the dispatch snapshot that was equal at that boundary, the
#: reply and the verdict. Append-only (``task_exec_events``); a context patch
#: cannot produce it, so a design review grants only through it (c7666587583 #1).
REVIEW_REPLY_ACCEPTED_EVENT = "chatgpt_reply_accepted"
DESIGN_ARTIFACT_KIND = "design"

_REVIEW_HEADER_PREFIX = "[CHATGPT][INDEPENDENT-REVIEW]"
#: ``request/artifact=c<id>`` + optional sub-artifact selector (``#L1``, ``/L1``,
#: ``§2``...) + optional ``(<created_at>[, ...])`` revision stamp, as ChatGPT
#: writes it: ``request/artifact=c7663125740 (2026-12-13T00:50:24Z, unedited at read)``.
_ARTIFACT_BINDING_RE = re.compile(r"request/artifact=c?(\d+)([^\s;()]*)(?:\s*\(([^)]*)\))?", re.I)
_VERDICT_LINE_RE = re.compile(r"^\s*verdict\s*:(.*)$", re.I)
#: A producer's header-line disposition of an artifact it names on that same
#: line: ``[ALFRED] Withdrawn: the named exception c7654173347 / ...`` and
#: ``[ALFRED] Design revision 3 of c7655572285. ...`` are the real forms.
_HEADER_DISPOSITION_RE = re.compile(r"(?i)\b(withdraw(?:n|s|al)?|revision\s+\d+\s+of|supersedes)\b")


def _review_reply(body, artifact_id):
    """Parse one comment as a ``[CHATGPT][INDEPENDENT-REVIEW]`` reply.

    ``None`` when the comment is not such a reply or is not bound to
    ``artifact_id``; otherwise ``(whole, stamp, verdict)``: whether the binding
    names the whole artifact (no sub-artifact selector), the revision stamp the
    header quotes (``""`` when none), and the verdict line's value lower-cased
    (``None`` unless exactly one ``verdict:`` line follows the header).

    Only these two structured lines carry a disposition. Prose in the reply is
    the reviewer's commentary and is never parsed: the real rev3 approval
    c7663413239 says "partial approval cannot grant" in its text and is an
    unqualified approval of its whole artifact.
    """
    lines = str(body or "").strip().splitlines()
    first = lines[0].strip() if lines else ""
    if not first.startswith(_REVIEW_HEADER_PREFIX):
        return None
    bindings = _ARTIFACT_BINDING_RE.findall(first)
    if len(bindings) != 1 or bindings[0][0] != artifact_id:
        return None
    _, selector, stamp = bindings[0]
    verdicts = [match.group(1).strip().lower()
                for line in lines[1:] if (match := _VERDICT_LINE_RE.match(line))]
    return selector == "", (stamp.split(",")[0].strip() if stamp else ""), (
        verdicts[0] if len(verdicts) == 1 else None)


def _comment_design_state(ref, binding, *, repo, issue, comment_records=None):
    """Resolve an immutable comment artifact and its reply on the same thread.

    A comment's scope is its complete body, identified by its content digest.
    Neither an excerpt nor a caller's summary can stand in for that artifact.
    No login distinction is possible on the shared ChatGPT/bot account.

    Acceptance is decided from structured dispositions only (rev3 L2):

    - the reply's header binds exactly this artifact id, as a whole (a
      sub-artifact selector is a partial approval), and any revision stamp it
      quotes is the artifact's own ``created_at``;
    - its single ``verdict:`` line is exactly ``approve`` -- a qualified value
      (``approve (partial)``, ``approve L1 only``) authorizes nothing;
    - no later comment on the thread disposes of the request: a later
      ``[CHATGPT][INDEPENDENT-REVIEW]`` reply bound to the same artifact that is
      not itself a whole, exact approval, or a producer header line that
      withdraws, revises or supersedes the artifact it names there.

    A later comment that merely mentions the artifact id, or uses the word
    "supersede" in its body, is a reference, not a disposition.
    """
    import hashlib
    artifact_id = _comment_id(binding.get('comment_id'))
    reply_id = _comment_id(ref)
    if not artifact_id or not reply_id or not repo or type(issue) is not int:
        return None
    comments = comment_records
    if comments is None:
        return None
    by_id = {str(row.get('id')): row for row in comments if isinstance(row, dict)}
    artifact, reply = by_id.get(artifact_id), by_id.get(reply_id)
    if not artifact or not reply or int(reply_id) <= int(artifact_id):
        return None
    for row in (artifact, reply):
        if not row.get('created_at') or row.get('updated_at') != row['created_at']:
            return None
    body = artifact.get('body')
    if (not isinstance(body, str) or binding.get('scope') != body
            or binding.get('revision') != hashlib.sha256(body.encode()).hexdigest()
            or not re.search(r'(?i)(requesting|request).*ChatGPT.*review', body)):
        return None
    disposition = _review_reply(reply.get('body'), artifact_id)
    if disposition is None:
        return None
    whole, stamp, verdict = disposition
    if not whole or (stamp and stamp != artifact['created_at']) or verdict != 'approve':
        return None
    mention = re.compile(r'\bc?' + re.escape(artifact_id) + r'(?!\d)')
    for row in comments:
        if (not isinstance(row, dict) or not isinstance(row.get('id'), int)
                or row['id'] <= int(reply_id)):
            continue
        later = _review_reply(row.get('body'), artifact_id)
        if later is not None:
            whole, stamp, verdict = later
            if not whole or (stamp and stamp != artifact['created_at']) or verdict != 'approve':
                return None  # a later disposition of this request contradicts or narrows it
            continue
        header = str(row.get('body') or '').strip().split('\n')[0]
        if _HEADER_DISPOSITION_RE.search(header) and mention.search(header):
            return None  # the producer withdrew, revised or superseded the artifact
    return 'approve'


def _accepted_review_replies(conn, task_id):
    """The acceptance events a review row recorded, oldest first; ``[]`` without ``conn``."""
    if conn is None:
        return []
    out = []
    for event in conn.execute(
            "SELECT fields FROM task_exec_events WHERE task_id=? AND event=? ORDER BY event_id",
            (task_id, REVIEW_REPLY_ACCEPTED_EVENT)):
        try:
            fields = json.loads(event["fields"])
        except (TypeError, ValueError):
            continue
        if isinstance(fields, dict):
            out.append(fields)
    return out


def _review_state(parsed, ref, *, issue, repo, binding=None, comment_records=None, conn=None):
    """Verdict of the stored review ``ref`` names, or ``None`` when none does.

    The reference is a review task id, the head it reviewed, or a comment id
    persisted on it. A review of another issue or repo is not the same design:
    it resolves to nothing.

    A PR design review grants corrective authority only through the artifact
    it was dispatched with: the ``chatgpt_request_artifact`` snapshot taken at
    request dispatch must still be the artifact the reply was accepted for at
    the result boundary (:data:`REVIEW_REPLY_ACCEPTED_EVENT`), and that
    artifact must be the design ``binding`` names. A review with no snapshot,
    no acceptance event, or context patched afterwards grants nothing
    (c7666587583 #1): ``artifact_kind`` / ``reviewed_sha`` / ``design_binding``
    in a row's context are mutable metadata, not acceptance evidence.
    """
    if isinstance(binding, dict) and binding.get("kind") == "comment":
        return _comment_design_state(ref, binding, repo=repo, issue=issue,
                                     comment_records=comment_records)
    low = ref.lower()
    comment = _comment_id(ref)
    for row, ctx, *_ in parsed:
        if row["task_type"] != "review":
            continue
        matched = (
            row["task_id"] == ref
            or (_SHA_RE.fullmatch(low) is not None
                and any(isinstance(ctx.get(key), str) and ctx[key].lower() == low
                        for key in _HEAD_KEYS))
            or (comment is not None
                and any(_comment_id(ctx.get(key)) == comment
                        for key in _COMMENT_ID_KEYS + _COMMENT_URL_KEYS)))
        if not matched:
            continue
        row_issue = ctx.get("issue", ctx.get("issue_number"))
        if row_issue is not None and issue is not None and row_issue != issue:
            continue
        if repo and ctx.get("repo") and ctx["repo"] != repo:
            continue
        if row["verdict"] != "approve":
            return row["verdict"] or "pending"
        # Approval is of an exact artifact revision, never an implementation
        # review merely sharing an issue number. Comment amendments bind their
        # revision and scope explicitly instead of pretending to be a PR head.
        head = binding.get("head_sha") if isinstance(binding, dict) else None
        if (not isinstance(binding, dict) or binding.get("kind") != "pr"
                or type(binding.get("pr_number")) is not int
                or not isinstance(head, str) or not _SHA_RE.fullmatch(head)
                or not binding.get("artifact_path")
                or row["pr_number"] != binding["pr_number"]):
            return None
        dispatched = ctx.get("chatgpt_request_artifact")
        if not isinstance(dispatched, dict):
            return None  # never dispatched with an artifact: nothing to have accepted
        for fields in _accepted_review_replies(conn, row["task_id"]):
            artifact = fields.get("artifact")
            if (fields.get("verdict") != "approve" or not isinstance(artifact, dict)
                    or artifact != dispatched or artifact.get("kind") != DESIGN_ARTIFACT_KIND
                    or artifact.get("sha") != head
                    or artifact.get("pr_number") != binding["pr_number"]
                    or (comment is not None and str(fields.get("reply_comment_id")) != comment)):
                continue
            scope = artifact.get("scope") if isinstance(artifact.get("scope"), dict) else {}
            scope_issue = scope.get("issue")
            if scope_issue is None:
                scope_issue = scope.get("issue_number")  # snapshot keys exist with None
            if (scope.get("design_binding") != binding or scope.get("repo") != repo
                    or scope_issue != issue):
                continue
            return "approve"
        return None
    return None


def _reachable_nodes(seeds, edges):
    seen = set()
    pending = list(seeds)
    while pending:
        node = pending.pop()
        if node not in seen:
            seen.add(node)
            pending.extend(edges.get(node, ()))
    return seen


def _replacement_graph(by_id, declared, context):
    """``(reachable nodes, replacements, candidates)`` of the replacement graph.

    Walk the same stamped root_task_ids as the landing check in both directions.
    This includes forks off an older PR and links across issue renumbering.
    Keep even unspent stamps in the graph so they cannot disconnect history.
    A successor reusing an existing declaration receives no new stamp.
    """
    edges = {}
    replacements = set()
    candidates = set()

    def connect(a, b):
        edges.setdefault(a, set()).add(b)
        edges.setdefault(b, set()).add(a)

    def issue_key(ctx):
        repo, issue = ctx.get("repo"), ctx.get("issue", ctx.get("issue_number"))
        if isinstance(repo, str) and repo and type(issue) is int and issue > 0:
            return repo, issue

    for node, (row, ctx) in by_id.items():
        history = ctx.get("cap_inherited_from")
        if not isinstance(history, dict) or row["task_type"] != "implement":
            continue
        if history.get("pr_numbers"):
            replacements.add(node)
            if (row["status"] == "failed" and row["pr_number"] is None
                    and ctx.get("pr_number") is None):
                candidates.add(node)
        # A later declaration resolves the PR to its stored lineage root.
        # Keep a stamped node reachable even when it has another parent.
        resolved = _parsed_root(by_id, node)
        if resolved is not None and resolved != node:
            connect(node, resolved)
        priors = history.get("root_task_ids")
        if isinstance(priors, list):
            for prior in priors:
                if isinstance(prior, str) and prior in by_id:
                    connect(node, prior)

    # Connect both ends to their recorded issues, including the original
    # (unstamped) root. Separate PR chains on one issue share its limit.
    for node in edges.keys() | replacements | declared:
        if key := issue_key(by_id[node][1]):
            connect(node, key)
    seeds = set(declared)
    if key := issue_key(context):
        seeds.add(key)
    return _reachable_nodes(seeds, edges), replacements, candidates


def replacement_pr(pr_number, ctx, repo):
    """Only the stamped root's own PR can establish the #1510 exception."""
    stamp = ctx.get("cap_inherited_from")
    prior = stamp.get("pr_numbers") if isinstance(stamp, dict) else None
    if (not isinstance(prior, list) or not prior or ctx.get("repo") != repo
            or any(type(p) is not int or p <= 0 for p in prior)):
        return None
    key = successor_pr_identity(pr_number, ctx)
    return key if key and key[1] not in prior else None


def read_design_only_prs(parsed, context, declared, facts):
    """Prefetch reachable replacement PRs for a supersession (#1510)."""
    if not declared:
        return
    by_id = {row["task_id"]: (row, ctx) for row, ctx, *_ in parsed}
    nodes, replacements, _ = _replacement_graph(by_id, declared, context)
    for node in nodes & replacements:
        row, ctx = by_id[node]
        key = replacement_pr(row["pr_number"], ctx, context.get("repo"))
        if key:
            _design_diff(key, facts, lookup=True)


def _design_diff(key, facts, *, lookup):
    """Cache only the file fact. PR ownership can change on a snapshot retry."""
    from agent_crew.github import pr_changes_only_design

    if facts is None:
        return lookup and pr_changes_only_design(*key)
    if lookup and key not in facts:
        facts[key] = pr_changes_only_design(*key)
    return facts.get(key) is True


def design_only_root(row, ctx, repo, facts, *, parsed, request=None, own=None, lookup=False):
    """The entire stored lineage must own one new PR, including the proposed round."""
    key = replacement_pr(row["pr_number"], ctx, repo)
    if not key or (request is not None and successor_pr_identity(*request) != key):
        return False
    if not _design_diff(key, facts, lookup=lookup):
        return False
    root = row["task_id"]
    if own is None:
        members, error = _resolved_chain(parsed, {root})
        if error:
            return False
        own = {r["task_id"]: (r, c) for r, c in members}
    if any(successor_pr_identity(r["pr_number"], c) != key for r, c in own.values()):
        return False
    # A join to a second root cannot make its PR part of this root's allowance.
    return (all(_parsed_root(own, node) == root for node in own)
            and _fresh_replacement_cap(root, own, ctx["cap_inherited_from"], key[1], parsed))


def _slot_prs(ctx, repo):
    """The PRs a replacement root was admitted to replace, if all are readable.

    None without a repository: a lookup would guess one from the working directory.
    """
    numbers = ctx["cap_inherited_from"]["pr_numbers"]
    if (not isinstance(repo, str) or not repo or ctx.get("repo") != repo
            or not isinstance(numbers, list)
            or any(type(n) is not int or n <= 0 for n in numbers)):
        return ()
    return numbers


def _slot_landed(conn, parsed, ctx, context, pr_states):
    """Whether every PR a replacement root names has landed (#1543)."""
    if not pr_states or not _replaced_integration_lands_enabled():
        return False
    repo, branch = context.get("repo"), context.get("base_branch", "main")
    numbers = _slot_prs(ctx, repo)

    def landed(number):
        meta = pr_states.get((repo, number)) or {}
        return (meta.get("base_branch") == branch and _valid_epoch(meta.get("landed_at")) is not None
                or _replaced_integration_landed(conn, parsed, pr_states, repo, number, branch))

    return bool(numbers) and all(landed(number) for number in numbers)


def _replacement_root_count(conn, parsed, by_id, declared, context, *, design_prs=None,
                            pr_states=None):
    """Count admitted implement roots across the issue and its replacement graph.

    A root whose replaced PRs all landed gives its slot back (#1543), judged
    only on the facts :func:`read_landed_pr_states` left in ``pr_states``.
    """
    nodes, replacements, candidates = _replacement_graph(by_id, declared, context)
    # Keep the full graph for reachability and nested admission boundaries.
    reachable = {node for node in replacements & nodes
                 if not design_only_root(*by_id[node], context.get("repo"), design_prs,
                                         parsed=parsed)
                 and not _slot_landed(conn, parsed, by_id[node][1], context, pr_states)}
    candidates &= reachable
    if not candidates:
        return len(reachable)

    # A new stamp starts a separate admission. Unstamped successors share
    # their ancestor's slot, including retries that have yet to reach review.
    children = {}
    for row, _, links, _ in parsed:
        for parent in links:
            children.setdefault(parent, set()).add(row["task_id"])
    for node in candidates:
        members = _reachable_nodes({node}, children)
        # Descendants of a newer stamp can also carry the older root ID.
        # Exclude their entire branch, including those redundant links.
        nested = (members & replacements) - {node}
        members -= _reachable_nodes(nested, children)
        try:
            if node in members and all(
                    _parsed_root(by_id, member) is not None
                    and _replacement_execution_refusal(conn, *by_id[member], mode="root") is None
                    for member in members):
                reachable.remove(node)
        except sqlite3.Error:
            # Unreadable execution evidence cannot release a slot.
            continue
    return len(reachable)


DESIGN_REBUILD_ROUND = "design_rebuild_round"


def _is_design_rebuild(context):
    grant = context.get("technical_extra_round") if isinstance(context, dict) else None
    return isinstance(grant, dict) and grant.get("grant_kind") == DESIGN_REBUILD_ROUND


def design_rebuild_stamp(context):
    """The stamp of an admitted design rebuild row (#1515), else ``None``.

    ``cap_inherited_from`` is server-written, so its event id is proof that the
    row was admitted under the rule. The rounds after it are counted from here.
    """
    stamp = context.get("cap_inherited_from") if isinstance(context, dict) else None
    if isinstance(stamp, dict) and type(stamp.get("design_rebuild_event_id")) is int:
        return stamp
    return None


def design_rebuild_prior_prs(conn, *, project, task_id):
    """PRs the lineage already had before the rebuild row: none may be its result."""
    parsed = _project_rows(conn, project)
    stamp = next((design_rebuild_stamp(ctx) for row, ctx, *_ in parsed
                  if row["task_id"] == task_id), None)
    if stamp is None:
        return set()
    rows, _ = _resolved_chain(parsed, set(stamp["root_task_ids"]), validate_cycles=False)
    return {number for row, ctx in rows
            for number in (normalize_pr_number(row["pr_number"]),
                           normalize_pr_number(ctx.get("pr_number"))) if number}


def _design_rebuild_spent(conn, by_id, declared, context):
    """The task holding the one rebuild slot of this issue or these roots.

    The slot follows the replacement graph, so a renumbered issue that reuses
    the refused PR's roots finds it too. An admission released before it was
    ever dispatched holds nothing, as for every other round.
    """
    events = [(event["event_id"], json.loads(event["fields"])) for event in conn.execute(
        "SELECT event_id, fields FROM task_exec_events "
        "WHERE event='lineage_extra_round_admitted' "
        "AND json_extract(fields, '$.grant_kind')=? ORDER BY event_id",
        (DESIGN_REBUILD_ROUND,))]
    if not events:
        return None
    released = released_admissions(conn)
    unlaunched = _unlaunched_argv_refused_tasks(
        conn, {fields["admitted_task_id"] for _, fields in events})
    nodes, _, _ = _replacement_graph(by_id, declared, context)
    issues = {f"{node[0]}#{node[1]}" for node in nodes if isinstance(node, tuple)}
    for event_id, fields in events:
        holder = fields["admitted_task_id"]
        if event_id in released or holder in unlaunched:
            continue
        if (fields.get("issue") in issues or holder in nodes
                or nodes & set(fields["refused_root_task_ids"])):
            return holder
    return None


def _design_rebuild_subject(conn, parsed, context):
    """What a rebuild request is about, from stored rows only: ``(subject, reason)``.

    Read once before the lock to know which GitHub facts to fetch, and again
    by the gate, which refuses facts fetched for any other subject.
    """
    repo, issue = context.get("repo"), context.get("issue", context.get("issue_number"))
    review_id = context.get("prev_task_id")
    by_id = {row["task_id"]: (row, ctx) for row, ctx, *_ in parsed}
    if not isinstance(review_id, str) or review_id not in by_id:
        return None, "design_review_required"
    review, review_ctx = by_id[review_id]
    binding = review_ctx.get("design_binding")
    if (review["task_type"] != "review" or review["status"] != "completed"
            or not isinstance(binding, dict)
            or not isinstance(binding.get("artifact_path"), str)
            or _review_state(parsed, review_id, issue=issue, repo=repo,
                             binding=binding, conn=conn) != "approve"):
        return None, "design_not_approved"

    rca = task_failure_rca(context)
    reason = failure_rca_refusal(rca)
    if reason:
        return None, reason
    declared = context.get("failure_rca")
    if declared is not None and (not isinstance(declared, dict) or any(
            declared.get(key) != rca.get(key) for key in ("superseded_pr", "evidence_ref"))):
        return None, "failure_rca_mismatch"
    refused_pr = rca.get("superseded_pr")
    if type(refused_pr) is not int or refused_pr <= 0 or refused_pr == binding["pr_number"]:
        return None, "superseded_pr"

    chain, error = _resolved_chain(parsed, {review_id})
    if error:
        return None, error
    code_reviews = {}
    for row, ctx in chain:
        number, conflict = _checked_row_pr(row, ctx)
        # The dispatched artifact is frozen; a binding patched in later is not.
        artifact = ctx.get("chatgpt_request_artifact")
        design = isinstance(artifact, dict) and artifact.get("kind") == DESIGN_ARTIFACT_KIND
        if (row["task_type"] == "review" and not design
                and number != binding["pr_number"]):
            code_reviews[row["task_id"]] = None if conflict else number
    last = conn.execute(
        "SELECT task_id, at FROM task_exec_events WHERE event='successor_refused' "
        "AND task_id IN (SELECT value FROM json_each(?)) ORDER BY at DESC, event_id DESC LIMIT 1",
        (json.dumps(sorted(code_reviews)),)).fetchone()
    if last is None or code_reviews[last["task_id"]] != refused_pr:
        return None, "superseded_pr"
    refused_ctx = by_id[last["task_id"]][1]
    comment = _comment_id(rca["evidence_ref"])
    if rca["evidence_ref"] != last["task_id"] and (comment is None or comment not in {
            _comment_id(refused_ctx.get(key)) for key in _COMMENT_ID_KEYS + _COMMENT_URL_KEYS}):
        return None, "evidence_ref"
    # Any other refusal leaves the ordinary rounds of that PR open.
    if durable_cap_refusal(conn, last["task_id"]) is None:
        return None, "refused_build_not_exhausted"

    # Every dispatch and acceptance of the review must postdate the refusal: a
    # review read before it did not judge the design against that failure.
    times = {event: [r["at"] for r in conn.execute(
        "SELECT at FROM task_exec_events WHERE task_id=? AND event=?", (review_id, event))]
        for event in ("dispatched", REVIEW_REPLY_ACCEPTED_EVENT)}
    if not all(at and min(at) > last["at"] for at in times.values()):
        return None, "design_review_not_newer"

    return {"repo": repo, "design_pr": binding["pr_number"],
            "approved_head": binding["head_sha"], "artifact_path": binding["artifact_path"],
            "refused_pr": refused_pr, "refused_review": last["task_id"], "refused_at": last["at"],
            "base_branch": context.get("base_branch") or "main"}, None


def read_design_rebuild_facts(conn, *, project, context, branch):
    """Fetch a rebuild request's GitHub facts before the write lock (#1515).

    ``None`` for any other request, and for one whose stored rows already
    refuse it: the gate then reports that refusal without a GitHub read.
    """
    if not _is_design_rebuild(context):
        return None
    subject, reason = _design_rebuild_subject(conn, _project_rows(conn, project), context)
    if reason or not isinstance(branch, str) or not branch.strip():
        return None
    from agent_crew.github import design_rebuild_facts
    facts = design_rebuild_facts(
        subject["repo"], branch=branch.strip(),
        **{key: subject[key] for key in ("design_pr", "artifact_path", "refused_pr",
                                         "base_branch")})
    return {**facts, "subject": subject, "branch": branch.strip()}


def _rebuild_intent_holds_other_root(conn, context):
    """An admitted rebuild is persisted as its own root (queue.py), so every
    task already bound to the ``work_intents`` row its ``external_operation_id``
    names belongs to another root. Binding there would give the intent two
    roots and refuse every later round as ``UNKNOWN_LINEAGE`` (PR 1517 r3).
    A missing row (the request may create it) or an empty one binds normally;
    an unreadable binding is refused like a bound one."""
    op = context.get("external_operation_id")
    if not isinstance(op, str) or not op:
        return False
    row = conn.execute("SELECT task_ids FROM work_intents WHERE external_operation_id=?",
                       (op,)).fetchone()
    if row is None:
        return False
    try:
        ids = json.loads(row["task_ids"])
    except (TypeError, ValueError):
        return True
    return not isinstance(ids, list) or bool(ids)


def _design_rebuild_refusal(conn, parsed, context, *, pr, branch, facts):
    """Judge the owner's rule: ``(refused roots, reason)``, writing nothing."""
    grant = context["technical_extra_round"]
    if (any(key in owner for owner in (grant, context)
            for key in ("replaces_task_id", "design_reconciliation"))
            or context.get("capability_id") == "lineage_design_round"):
        return None, "grant_kind"
    by_id = {row["task_id"]: (row, ctx) for row, ctx, *_ in parsed}
    rca = task_failure_rca(context)
    refused_pr = rca.get("superseded_pr") if isinstance(rca, dict) else None
    if type(refused_pr) is not int:
        return None, "superseded_pr"
    roots, unresolved = resolve_lineage_roots(parsed, by_id, {refused_pr}, set())
    if unresolved or not roots:
        return None, "superseded_pr"
    if _design_rebuild_spent(conn, by_id, roots, context):
        return None, "slot_spent"
    if _rebuild_intent_holds_other_root(conn, context):
        return None, "work_intent_bound_to_other_root"
    subject, reason = _design_rebuild_subject(conn, parsed, context)
    if reason:
        return None, reason
    branch = branch.strip() if isinstance(branch, str) else ""
    if pr is not None or context.get("pr_number") is not None:
        return None, "pr_number_set"
    if not branch:
        return None, "branch_required"
    if (not isinstance(facts, dict) or facts.get("subject") != subject
            or facts.get("branch") != branch):
        return None, "github_facts_unavailable"
    if facts["design_state"] == "unknown":
        return None, "github_unreadable:design_pr"
    if facts["design_state"] != "merged":
        return None, "design_not_merged"
    if facts["design_head"] != subject["approved_head"]:
        return None, "merged_head_mismatch"
    if not facts["landed_at"]:
        return None, "design_not_on_base"
    if facts["landed_at"] <= subject["refused_at"]:
        return None, "design_merge_not_newer"
    if facts["text_changed"] is None:
        return None, "github_unreadable:design_files"
    if facts["text_changed"] is not True:
        return None, "design_text_unchanged"
    if not facts["refused_ref"]:
        return None, "github_unreadable:refused_pr"
    if facts["refused_ref"] == branch:
        return None, "refused_pr_branch"
    if facts["branch_has_pr"] is not False:
        return None, ("github_unreadable:branch" if facts["branch_has_pr"] is None
                      else "branch_has_pr")
    return sorted(roots), None


class _Supersession(NamedTuple):
    parsed: list
    by_id: dict
    prs: set
    declared: set
    named: set
    owner: str | None
    evidence: str


def _resolve_supersession(conn, *, project, description, context, task_id, parsed):
    """Resolve the declaration and RCA links for admission and stamped replay.

    On replay the caller supplies the stamped history and checks retirement
    against the full graph separately. Never spend or recompute a grant here.
    """
    def deny(reason):
        raise LineageHumanGateError(task_id, reason)

    prs, roots, error = superseded_targets(description, context)
    if error:
        return deny(error)
    rca = context.get("failure_rca")
    # _intent_lineage already follows an RCA's own link. A root naming a
    # stored PR there cannot evade the stamp by omitting the text marker.
    # An escalation with no stored target retains its #1216 model check.
    if not prs and not roots and isinstance(rca, dict):
        target = rca.get("superseded_pr")
        if type(target) is int and target > 0:
            if parsed is None:
                parsed = _project_rows(conn, project)
            if any(target in (row["pr_number"], ctx.get("pr_number")) for row, ctx, *_ in parsed):
                prs.add(target)
    if not prs and not roots:
        reason = model_escalation_refusal(context, task_failure_rca(context))
        if reason:
            return deny(reason)
        return None
    if parsed is None:
        parsed = _project_rows(conn, project)
    by_id = {row["task_id"]: (row, ctx) for row, ctx, *_ in parsed}
    declared, unresolved = resolve_lineage_roots(parsed, by_id, prs, roots)
    if project is not None:
        retired_records, corrupt_retired = _load_retired_lineages(conn, project=project)
        if any(r in retired_records or r in corrupt_retired for r in declared):
            return deny("UNKNOWN_LINEAGE:retired_lineage_superseded")
    prev_root = _parsed_root(by_id, context.get("prev_task_id"))
    if prev_root is not None and not unresolved:
        inherited = by_id[prev_root][1].get("cap_inherited_from")
        if (isinstance(inherited, dict)
                and declared <= set(inherited.get("root_task_ids", []))):
            return None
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
    # Every declared target and the RCA's own link must resolve to stored
    # rows, and the link must name one of the declared lineages: an RCA of
    # some other lineage does not record this one's failure.
    linked, link_unresolved = resolve_lineage_roots(
        parsed, by_id, {link_pr} if pr_ok else set(),
        {link_root.strip()} if root_ok else set())
    unresolved += link_unresolved
    if unresolved:
        return deny("invalid_failure_rca:lineage_unresolved:" + ",".join(unresolved))
    if not linked <= declared:
        return deny("invalid_failure_rca:lineage_mismatch")
    if pr_ok:
        prs.add(link_pr)
    named = {_parsed_root(by_id, node) for node in roots}
    owner = _parsed_root(by_id, link_root.strip()) if root_ok else None
    return _Supersession(parsed, by_id, prs, declared, named, owner, rca["evidence_ref"])


def admit_superseding_root(conn, *, project, description, task_context, task_id,
                           parsed=None, design_prs=None, pr_states=None):
    """#1216: a root that supersedes an exhausted lineage needs the same RCA.

    Returns ``None`` for an ordinary root, or the context fields the admitted
    superseding root is stamped with (``cap_inherited_from``). Ordinary fixes
    still inherit usage. #1420 bounds replacement roots separately from
    their local technical and corrective grants.
    Refusals raise :class:`LineageHumanGateError` with a typed reason.

    Stored predecessors still undergo supersession resolution. Only an exact
    target already inherited by the predecessor's stored root reuses that
    root's admission; unrelated stored predecessors confer no authority.
    """
    context = task_context or {}
    rebuild = _is_design_rebuild(context)
    if rebuild:
        # The lineage gate admitted this row; its RCA may be on the grant only.
        context = {**context, "failure_rca": task_failure_rca(context)}
    resolved = _resolve_supersession(conn, project=project, description=description,
                                     context=context, task_id=task_id, parsed=parsed)
    if resolved is None:
        if rebuild:
            raise LineageHumanGateError(task_id, "design_rebuild_round:superseded_pr")
        return None
    parsed, by_id, prs, declared = resolved.parsed, resolved.by_id, resolved.prs, resolved.declared
    history, members = superseded_cap_history(conn, parsed, by_id, declared, pr_numbers=prs)
    if not _evidence_ref_resolves(conn, members, declared, resolved.evidence):
        raise LineageHumanGateError(task_id, "invalid_failure_rca:evidence_ref_unresolved")
    reason = model_escalation_refusal(context, context["failure_rca"])
    if reason:
        raise LineageHumanGateError(task_id, reason)
    if rebuild:
        # Not a replacement root: it is counted by its own slot. No PR numbers,
        # so the count skips it; corrective and terminal are recorded as spent.
        return {"cap_inherited_from": {
            "fix_rounds": 0, "extra_rounds": 0, "corrective_rounds": 1, "terminal_rounds": 1,
            "root_task_ids": sorted(declared)}}
    if _design_rebuild_spent(conn, by_id, declared, context):
        raise LineageHumanGateError(task_id, "replacement_roots_exhausted:design_rebuild_spent")
    if prs and _replacement_root_count(
            conn, parsed, by_id, declared, context, design_prs=design_prs,
            pr_states=pr_states) >= 2:
        raise LineageHumanGateError(task_id, "replacement_roots_exhausted:design_round_required")
    return {"cap_inherited_from": history}


def _plain_admission(root, fields, ctx):
    """Whether a stored admission event is a plain 405-v1.1 grant (#1383).

    Any design, replacement or corrective field, or a review other than the
    row's own predecessor, makes it something else.
    """
    return (fields.get("root_task_id") == root
            and fields.get("grant_kind") == "technical_extra_round"
            and fields.get("review_task_id") == ctx.get("prev_task_id")
            and not any(key.startswith(("design_", "replace", "corrective_"))
                        for key in fields))


def _reconcile_design_history(conn, members, events):
    """Check raw grants before release filtering or inheriting a cap (#1339).

    A missing recorder event cannot turn an admitted design into a pair of
    plain rounds. Use only this component's task-bound receipts. The same
    capability also signs named post-spawn replacements, which are not by
    themselves design rounds. A retry inherits its original grant's slot.
    """
    tasks = {row["task_id"]: (row, ctx) for row, ctx in members
             if row["task_type"] == "implement"}
    if not tasks:
        return
    grants = {}
    for _, root, fields in events:
        child = fields.get("admitted_task_id")
        if isinstance(child, str):
            grants.setdefault(child, []).append((root, fields))

    def hold(task_id):
        raise LineageHumanGateError(task_id, "UNKNOWN_LINEAGE:cap_history")

    ids = json.dumps(list(tasks))
    designs = set()
    corrections = {r[0] for r in conn.execute(
        "SELECT task_id FROM design_corrective_admissions "
        "WHERE task_id IN (SELECT value FROM json_each(?))", (ids,))}
    for receipt in conn.execute(
            "SELECT task_id, receipt_id, note, provenance FROM authorization_receipts "
            "WHERE task_id IN (SELECT value FROM json_each(?)) "
            "AND (state IN ('ISSUED','QUEUED','CONSUMED') OR note=?)",
            (ids, DESIGN_CORRECTIVE_V1)):
        node = receipt["task_id"]
        if receipt["receipt_id"] != tasks[node][0]["receipt_id"]:
            continue
        provenance = _parse_context(receipt["provenance"])
        identity = provenance.get("intent_identity")
        if ((isinstance(identity, dict) and identity.get("capability_id") == "lineage_design_round")
                or "design_dispatch" in provenance or "design_result" in provenance):
            designs.add(node)
        if receipt["note"] == DESIGN_CORRECTIVE_V1:
            corrections.add(node)

    def marked(ctx):
        # A stored marker can flag missing proof, never supply authority.
        grant = ctx.get("technical_extra_round")
        return isinstance(grant, dict) and (
            "design_reconciliation" in grant or "replaces_task_id" in grant)

    # #1383: the admission event records what was admitted. A sole plain
    # grant counts as plain even under a design capability or receipt.
    # Decided before any check reads ``designs``; corrections never qualify.
    plain = {node for node, (_, ctx) in tasks.items()
             if node not in corrections and not marked(ctx)
             and len(grants.get(node, [])) == 1
             and _plain_admission(*grants[node][0], ctx)}
    designs -= plain

    if designs:
        # A spent child can disappear from the context graph along with
        # its event. Follow the immutable reverse edge too, starting at the
        # small admission index rather than scanning all lifecycle rows.
        for row in conn.execute(
                "SELECT r.task_id FROM design_corrective_admissions a "
                "CROSS JOIN authorization_receipts r ON r.receipt_id=a.receipt_id "
                "AND r.task_id=a.task_id WHERE r.note=? AND CASE WHEN json_valid(r.provenance) "
                "THEN json_extract(r.provenance,'$.design_corrective_v1.design_task_id') END "
                "IN (SELECT value FROM json_each(?))",
                (DESIGN_CORRECTIVE_V1, json.dumps(sorted(designs)))):
            if row["task_id"] not in tasks:
                binding = design_route_binding(conn, row["task_id"])
                if binding["grant_task_id"] not in tasks:
                    hold(row["task_id"])

    for node, (row, ctx) in tasks.items():
        records = grants.get(node, [])
        grant = ctx.get("technical_extra_round")
        if node not in plain and (
                node in designs or marked(ctx) or ctx.get("capability_id") == "lineage_design_round"
                or any("design_reconciliation" in f for _, f in records)):
            if len(records) != 1 or node not in designs:
                hold(node)
            root, fields = records[0]
            # The event stays spent across coordinator changes. Check the
            # recorded identity and row binding without resolving a signer.
            if (fields.get("root_task_id") != root or not fields.get("design_decision_id")
                    or fields.get("review_task_id") != ctx.get("prev_task_id")
                    or not isinstance(fields.get("authorizer"), str)
                    or not fields["authorizer"].strip()
                    or fields.get("project", row["project"]) != row["project"]
                    or (isinstance(grant, dict) and "design_reconciliation" in grant
                        and fields.get("design_reconciliation") != grant["design_reconciliation"])
                    or ("design_reconciliation" in fields
                        and fields.get("grant_kind") not in ("technical_extra_round", "terminal_cause_round"))
                    or ("design_reconciliation" not in fields
                        and fields.get("replacement_kind") != "named_post_spawn")):
                hold(node)
        if node in corrections or any("corrective_design_task_id" in f for _, f in records):
            binding = design_route_binding(conn, node)
            if not binding:
                hold(node)
            original = binding.get("grant_task_id")
            matches = grants.get(original, [])
            if len(matches) != 1:
                hold(node)
            root, fields = matches[0]
            if (fields.get("root_task_id") != root or fields.get("grant_kind") != "corrective_round"
                    or fields.get("review_task_id") != binding["failure_rca"].get("evidence_ref")
                    or binding["design_task_id"] not in designs
                    or fields.get("corrective_design_task_id") != binding["design_task_id"]
                    or fields.get("finding") != binding["finding"]
                    or fields.get("failure_rca") != binding["failure_rca"]
                    or fields.get("design_producer_family") != binding["design_producer_family"]):
                hold(node)


def _design_producer(conn, design_id, verify_execute_start):
    """Prove the completed dispatch independently of the optional G12 history."""
    rows = conn.execute(
        "SELECT t.dispatch_attempt, t.dispatch_agent, t.dispatched_at, t.claimed_by_agent, "
        "t.claimed_at, t.result_posted_at, r.receipt_json, r.attempt, r.receipt_id "
        "FROM tasks t JOIN authorization_receipts r ON r.receipt_id=t.receipt_id "
        "AND r.task_id=t.task_id WHERE t.task_id=? AND t.task_type='implement' "
        "AND t.status='completed' AND r.state='CONSUMED' LIMIT 2",
        (design_id,)).fetchall()
    if len(rows) != 1:
        return None
    row = rows[0]
    receipt = _parse_context(row["receipt_json"])
    if (receipt.get("task_id") != design_id or receipt.get("state") != "CONSUMED"
            or receipt.get("receipt_id") != row["receipt_id"] or receipt.get("attempt") != row["attempt"]):
        return None
    if (not row["dispatch_attempt"] or not row["dispatched_at"]
            or not row["result_posted_at"] or row["dispatched_at"] > row["result_posted_at"]
            or (row["claimed_at"] and row["claimed_at"] > row["dispatched_at"])):
        return None
    family = provider_family(row["dispatch_agent"])
    if family not in PANE_PROVIDERS or (
            row["claimed_by_agent"] and family != provider_family(row["claimed_by_agent"])):
        return None
    provenance = receipt.get("provenance") or {}
    if not isinstance(provenance, dict):
        return None
    dispatch = provenance.get("design_dispatch")
    result = provenance.get("design_result")
    if dispatch is None and result is None:
        # Before v1 no receipt identified the producing attempt after a
        # reassignment. Only a single claim/dispatch with a matching result
        # and spent execute-start nonce is unambiguous.
        if row["dispatch_attempt"] != 1 or not row["claimed_by_agent"]:
            return None
        posted = conn.execute(
            "SELECT result_json FROM cascade_outbox WHERE parent_task_id=? AND created_at=?",
            (design_id, row["result_posted_at"])).fetchone()
        legacy = _parse_context(posted["result_json"]) if posted else {}
        if legacy.get("task_id") != design_id or legacy.get("status") != "completed":
            return None
    elif (dispatch != {"agent": row["dispatch_agent"], "at": row["dispatched_at"],
                       "attempt": row["dispatch_attempt"], "receipt_attempt": row["attempt"]}
          or result != {"at": row["result_posted_at"], "receipt_attempt": row["attempt"]}):
        return None
    spent = conn.execute(
        "SELECT used_at, used_by FROM dispatch_nonces WHERE receipt_id=? AND attempt=?",
        (row["receipt_id"], row["attempt"])).fetchone()
    return family if spent and verify_execute_start(dict(spent)) else None


def _design_route_refusal(context, rca, agent):
    """The same family and per-model checks at admission, routing and dispatch."""
    override = context.get("agent_override")
    implementer = context.get("implementer_agent")
    if not override and not implementer:
        return "corrective_round:reviewer_independence_unknown"
    family = provider_family(override)
    if (family not in PANE_PROVIDERS or provider_family(agent) != family
            or (implementer is not None and provider_family(implementer) != family)):
        return "corrective_round:implementer_binding"
    triager = provider_family(rca.get("triager_family"))
    if triager not in (*PANE_PROVIDERS, "chatgpt"):
        return "corrective_round:triager_independence_unknown"
    if triager == family:
        return "corrective_round:triager_not_independent"
    reviewer = provider_family(context.get("reviewer_agent"))
    if reviewer not in (*PANE_PROVIDERS, "chatgpt"):
        return "corrective_round:reviewer_independence_unknown"
    if reviewer == family:
        return "corrective_round:reviewer_not_independent"
    escalation = context.get("model_escalation")
    if not isinstance(escalation, dict) or family not in escalation:
        return "corrective_round:model_escalation_required"
    return model_escalation_refusal(context, rca)


# Admission format cutoff: the first build after 27728bcb (#1339 design
# round). No backfill from context or G12. Pre-v1 #1216 grants have neither
# a v1 enqueue receipt nor an entry in the durable admission index.
DESIGN_CORRECTIVE_V1 = "design_corrective_v1"


def design_route_binding(conn, task_id):
    """Only the task's unique §3 enqueue revision authorizes corrective routes.

    The independent index remembers that a receipt is required even across
    loss/recreation of the store. Later lifecycle revisions are not grants.
    """
    missing = LineageHumanGateError(task_id, "corrective_round:binding_missing")
    try:
        index = conn.execute(
            "SELECT a.receipt_id, a.receipt_sha256, t.receipt_id AS current_id "
            "FROM design_corrective_admissions a LEFT JOIN tasks t USING(task_id) "
            "WHERE a.task_id=?", (task_id,)).fetchone()
    except sqlite3.Error as exc:
        raise missing from exc
    try:
        rows = conn.execute(
            "SELECT receipt_id, receipt_json, provenance FROM authorization_receipts "
            "WHERE task_id=? AND note=? LIMIT 2", (task_id, DESIGN_CORRECTIVE_V1)).fetchall()
    except sqlite3.Error as exc:
        if index:
            raise missing from exc
        return None
    if not index and not rows:
        return None
    if (not index or len(rows) != 1 or index["current_id"] != index["receipt_id"]
            or rows[0]["receipt_id"] != index["receipt_id"]):
        raise missing
    raw = rows[0]["receipt_json"]
    if not isinstance(raw, str) or hashlib.sha256(raw.encode()).hexdigest() != index["receipt_sha256"]:
        raise missing
    receipt = _parse_context(raw)
    provenance = _parse_context(rows[0]["provenance"])
    binding = provenance.get(DESIGN_CORRECTIVE_V1)
    if (receipt.get("task_id") != task_id or receipt.get("receipt_id") != index["receipt_id"]
            or receipt.get("provenance") != provenance or not isinstance(binding, dict)
            or binding.get("grant_kind") != "corrective_round"
            or not isinstance(binding.get("failure_rca"), dict)
            or binding.get("design_producer_family") not in PANE_PROVIDERS
            or binding.get("triager_family") != provider_family(binding["failure_rca"].get("triager_family"))
            or binding["triager_family"] == binding["design_producer_family"]):
        raise missing
    return binding


def check_tier3_round(task_id, context):
    """A tier decision accompanies the grant without changing its row identity."""
    grant = context.get("technical_extra_round")
    decision = context.get("tier3_decision_id")
    if (not isinstance(grant, dict)
            or grant.get("grant_kind") not in ("technical_extra_round", "corrective_round")
            or not isinstance(decision, str) or not decision or context.get("risk_tier") != 3):
        raise LineageHumanGateError(task_id, "tier3_authority:invalid_decision")
    design = "design_reconciliation" in grant or "replaces_task_id" in grant
    capability = "lineage_design_round" if design else "lineage_tier3_round"
    if context.get("capability_id") != capability:
        raise LineageHumanGateError(task_id, "tier3_authority:invalid_decision")


def _tier3_suffix(fields):
    """Named replacement is the fallback when no stronger grant is requested."""
    if "design_reconciliation" in fields:
        return ["design_round"]
    if fields["grant_kind"] == "corrective_round":
        return ["corrective_round"]
    if fields.get("replacement_kind") == "named_post_spawn":
        return ["named_replacement"]
    return []


def _check_tier3_route(conn, task_id, context):
    """Match the effective route to the spent decision without refreshing authority."""
    check_tier3_round(task_id, context)
    decision = context["tier3_decision_id"]
    parts = decision.split("|")
    invalid = LineageHumanGateError(task_id, "tier3_authority:invalid_decision")
    if len(parts) not in (8, 9):
        raise invalid
    # The signed root selects the same indexed history as the locked recheck.
    row = conn.execute(
        "SELECT fields FROM task_exec_events WHERE task_id=? AND event='lineage_extra_round_admitted' "
        "AND json_extract(fields, '$.admitted_task_id')=? AND json_extract(fields, '$.tier3_decision_id')=?",
        (parts[4], task_id, decision)).fetchone()
    fields = _parse_context(row["fields"]) if row else {}
    grant = context["technical_extra_round"]
    if (not fields.get("tier3_policy_hash") or fields.get("grant_kind") != grant["grant_kind"]
            or fields.get("design_reconciliation") != grant.get("design_reconciliation")):
        raise invalid
    design = context["capability_id"] == "lineage_design_round"
    if design != bool(fields.get("design_decision_id")):
        raise invalid
    if design and fields.get("design_policy_hash") != fields["tier3_policy_hash"]:
        raise invalid
    if parts[8:] != _tier3_suffix(fields):
        raise invalid
    # Admission stamps both replacement modes on the event. Only a named
    # replacement also carries the target inside the signed grant.
    kind = fields.get("replacement_kind")
    target = fields.get("replaces_task_id")
    if kind in ("named_post_spawn", "void_predispatch"):
        if not isinstance(target, str) or not target or context.get("replaces_task_id") != target:
            raise invalid
    elif kind is not None or "replaces_task_id" in fields or "replaces_task_id" in context:
        raise invalid
    if kind == "named_post_spawn":
        if grant.get("replaces_task_id") != target:
            raise invalid
    elif "replaces_task_id" in grant:
        raise invalid
    reason = _technical_refusal(context, tier3=True)
    if reason:
        raise LineageHumanGateError(task_id, reason)


def check_design_route(conn, task_id, context, agent):
    if "tier3_decision_id" in context:
        _check_tier3_route(conn, task_id, context)
    binding = design_route_binding(conn, task_id)
    if binding:
        reason = _design_route_refusal(context, binding["failure_rca"], agent)
        if reason:
            raise LineageHumanGateError(task_id, reason)
    return binding


def _corrective_round_refusal(context, rca, *, parsed, issue, repo, comment_records=None,
                              conn=None, terminal_design=False):
    """#1216 §5: what a corrective admission past an exhausted cap must carry.

    A DESIGN correction needs an *approved* design review before any code
    task: ``design_review_ref`` must resolve to a stored review of this issue
    whose verdict is ``approve``. A review that requested changes, or a
    reference nothing recorded, is refused (c7650395450).
    """
    implementer = context.get("agent_override") or context.get("implementer_agent")
    reviewer = context.get("reviewer_agent")
    if (not isinstance(implementer, str) or not implementer.strip()
            or not isinstance(reviewer, str) or not reviewer.strip()):
        return "corrective_round:reviewer_independence_unknown"
    if provider_family(implementer) == provider_family(reviewer):
        return "corrective_round:reviewer_not_independent"
    escalation = context.get("model_escalation")
    if not terminal_design and (
            not isinstance(escalation, dict) or provider_family(implementer) not in escalation):
        return "corrective_round:model_escalation_required"
    if terminal_design or rca.get("category") == "DESIGN":
        ref = rca.get("design_review_ref")
        if not isinstance(ref, str) or not ref.strip():
            return "corrective_round:design_review_required"
        state = _review_state(parsed, ref.strip(), issue=issue, repo=repo,
                              binding=rca.get("design_binding"), comment_records=comment_records,
                              conn=conn)
        if state is None:
            return "corrective_round:design_review_unresolved"
        if state != "approve":
            return "corrective_round:design_review_not_approved"
    return None


_TERMINAL_MODELS = {
    "codex": ["gpt-6.3-astra"],
    "claude": ["claude-fable-5-1"],
    "gemini": ["Gemini Neon (High)"],
}


#: agy stores this display form of a Claude model: "Claude Opus 5.5 (High)".
_CLAUDE_DISPLAY = re.compile(
    r"Claude ([A-Z][a-z]+) ([0-9]+)\.([0-9]+)(?: \((?:Low|Medium|High|XHigh)\))?")


def _ranked_model(name, order):
    """Return the model id of a Claude display name, or the name itself."""
    match = _CLAUDE_DISPLAY.fullmatch(name) if isinstance(name, str) and name not in order else None
    return f"claude-{match[1].lower()}-{match[2]}-{match[3]}" if match else name


def _terminal_model_refusal(family, model, used):
    """Alfred's strongest-first order is the only source of model ranks."""
    raw = os.getenv("AGENT_CREW_TERMINAL_ESCALATION_MODELS")
    try:
        policy = json.loads(raw) if raw is not None else _TERMINAL_MODELS
    except (ValueError, RecursionError):
        policy = None
    order = policy.get(family) if isinstance(policy, dict) else None
    if (not isinstance(order, list) or model not in order
            or not all(isinstance(m, str) and m and m == m.strip() for m in order)
            or len(set(order)) != len(order)):
        return "terminal_cause_round:model_not_allowed"
    # agy stores a display name: "Claude Opus 5.5 (High)" is claude-opus-5-5.
    used = {(agent, _ranked_model(previous, order)) for agent, previous in used}
    if any(previous == model for _, previous in used):
        return "terminal_cause_round:model_reused"
    weaker = set(order[order.index(model) + 1:])
    if any(agent == family and previous not in weaker for agent, previous in used):
        return "terminal_cause_round:model_not_stronger"
    return None


def _terminal_history_refusal(conn, parsed, root, context, rca, events, *, design):
    """Include the stored supersession edges, never unrelated same-issue rows."""
    def with_inheritance():
        for row, ctx, links, error in parsed:
            history = ctx.get("cap_inherited_from")
            if isinstance(history, dict):
                priors = history.get("root_task_ids", [])
                if isinstance(priors, list) and all(isinstance(p, str) for p in priors):
                    links = links.union(priors)
                else:
                    error = "UNKNOWN_LINEAGE:cap_history"
            yield row, ctx, links, error

    members, error = _resolved_chain(with_inheritance(), {root})
    if error:
        return error
    by_id = {row["task_id"]: (row, ctx) for row, ctx in members}
    # A superseding root can predate a spend on either side of the link.
    # Check those other roots' effective ledgers too, including releases.
    other_roots = {
        event_root for _, event_root, fields in events
        if event_root != root and event_root in by_id
        and fields.get("grant_kind") == "terminal_cause_round"
    }
    if any(a.get("grant_kind") == "terminal_cause_round"
           for a in _lineage_admissions(conn, other_roots)):
        return "terminal_rounds_exhausted"
    triager = provider_family(rca.get("triager_family"))
    if triager not in (*PANE_PROVIDERS, "chatgpt"):
        return "terminal_cause_round:triager_independence_unknown"
    used = set()
    attributions = {a["task_id"]: a for a in conn.execute(
            "SELECT task_id, agent, model FROM task_attribution "
            "WHERE task_id IN (SELECT value FROM json_each(?))", (json.dumps(list(by_id)),))}
    for row, _ in members:
        attribution = attributions.get(row["task_id"])
        if not attribution:
            if row["task_type"] == "implement" and row["status"] == "completed":
                return "terminal_cause_round:triager_independence_unknown"
            continue
        family = provider_family(attribution["agent"])
        if row["task_type"] == "implement":
            if family == triager:
                return "terminal_cause_round:triager_not_independent"
            if family not in PANE_PROVIDERS:
                return "terminal_cause_round:triager_independence_unknown"
        if attribution["model"]:
            used.add((family, attribution["model"]))
    if design:
        return None
    for _, event_root, fields in events:
        if event_root not in by_id:
            continue
        # Older admission events did not copy the pin from task context.
        child = by_id.get(fields.get("admitted_task_id"))
        pin = fields.get("model_escalation")
        if pin is None and child:
            pin = child[1].get("model_escalation")
        if isinstance(pin, dict):
            used.update((family, model) for family, model in pin.items() if isinstance(model, str))
    for family, model in context["model_escalation"].items():
        reason = _terminal_model_refusal(family, model, used)
        if reason:
            return reason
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


def durable_cap_refusals(conn, task_ids):
    """First matching refusal per task, in the same order as durable_cap_refusal."""
    ids = list(task_ids)
    if not ids:
        return {}
    refusals = {}
    for row in conn.execute(
        "SELECT task_id, json_extract(fields, '$.terminal_reason') AS terminal "
        "FROM task_exec_events WHERE task_id IN (SELECT value FROM json_each(?)) "
        "AND event='successor_refused' "
        "AND json_extract(fields, '$.terminal_reason') IN (SELECT value FROM json_each(?)) "
        "ORDER BY task_id, event_id", (json.dumps(ids), json.dumps(_TERMINAL_PREFIXES)),
    ):
        refusals.setdefault(row["task_id"], row["terminal"])
    return refusals


def _legacy_lineage_end_refusals(conn, rows):
    """Historical caps require contemporaneous evidence for each refused leaf."""
    candidates = [
        row["task_id"] for row in rows
        if row["task_type"] == "review" and row["status"] == "completed"
        and row["verdict"] == "request_changes" and row["created_at"] < LEGACY_LINEAGE_END_CUTOFF
    ]
    if not candidates:
        return set()
    proven = set()
    for event in conn.execute(
        "SELECT task_id, fields FROM task_exec_events "
        "WHERE task_id IN (SELECT value FROM json_each(?)) AND event='coordinator_notice' "
        "AND json_extract(fields, '$.kind')='lineage_end' AND at<?",
        (json.dumps(candidates), LEGACY_LINEAGE_END_CUTOFF),
    ):
        fields = json.loads(event["fields"])
        cap = fields.get("fix_round_cap")
        used = fields.get("fix_round")
        if (fields.get("terminal_reason") in _TERMINAL_PREFIXES
                and type(cap) is int and cap >= 0
                and type(used) is int and used >= cap):
            proven.add(event["task_id"])
    if not proven:
        return set()
    # Once admitted, the admission receipt preserves the fact that this was
    # a refused leaf. Creating its authorized child must not reset the budget.
    parents = {row["parent"] for row in conn.execute(
        "SELECT json_extract(context, '$.prev_task_id') AS parent FROM tasks "
        "WHERE json_extract(context, '$.prev_task_id') IN (SELECT value FROM json_each(?))",
        (json.dumps(list(proven)),),
    )}
    if not parents:
        return proven
    admitted = {row["review_id"] for row in conn.execute(
        "SELECT json_extract(fields, '$.review_task_id') AS review_id FROM task_exec_events "
        "WHERE event='lineage_extra_round_admitted' "
        "AND json_extract(fields, '$.review_task_id') IN (SELECT value FROM json_each(?))",
        (json.dumps(list(parents)),),
    )}
    return proven - (parents - admitted)


def _legacy_lineage_end_refusal(conn, row, context):
    return row["task_id"] in _legacy_lineage_end_refusals(conn, [row])


#: Anchors that name a revision or the row itself, not what the work touches:
#: ``commit:<sha>`` / ``config:fix_round.N`` distinguish review rounds of one
#: PR, ``task://<id>`` is the fallback for a task that declared no target at
#: all. None of them is evidence that two operations work on different things.
_NON_SCOPE_ANCHOR_PREFIXES = ("commit:", "config:", "task:")


def _receipt_scope(receipt, verify_receipt):
    """The target scope an admitted authority receipt records, or ``None``.

    The engine derives ``provenance.intent_identity.target`` from what the task
    declared (``scope_anchors``, declared paths, the PR) and canonicalises it
    before the receipt is issued; it is the admitted operation's recorded
    scope, not a label the caller chose at enqueue. ``matched_capability`` is
    *not* read: two valid capabilities for one correction are two authority
    labels, not two work scopes (c7666587583 #3).

    A signed receipt that does not verify is not the engine's record. An
    unsigned one (CEA off) is still the row's admitted receipt.
    """
    if not isinstance(receipt, dict) or receipt.get("decision") not in ("ALLOW", "REVIEW"):
        return None
    signature = receipt.get("signature") or {}
    if (signature.get("status") == "VERIFIED"
            and (verify_receipt is None or not verify_receipt(receipt))):
        return None
    identity = (receipt.get("provenance") or {}).get("intent_identity") or {}
    target = identity.get("target") if isinstance(identity, dict) else None
    if not isinstance(target, dict):
        return None
    anchors, repo = target.get("scope_anchors"), target.get("repo")
    if not isinstance(anchors, (list, tuple)) or not isinstance(repo, str) or not repo:
        return None
    scope = {(repo, anchor) for anchor in anchors
             if isinstance(anchor, str) and anchor
             and not anchor.lower().startswith(_NON_SCOPE_ANCHOR_PREFIXES)}
    # A receipt whose anchors name only a revision or the row itself records
    # no comparable scope at all: unknown, not "nothing" (rev3.1 D1).
    return scope or None


def _stored_receipt(conn, receipt_id):
    if receipt_id is None:
        return None
    row = conn.execute(
        "SELECT receipt_json FROM authorization_receipts WHERE receipt_id=? "
        "ORDER BY seq LIMIT 1", (receipt_id,)).fetchone()
    if row is None:
        return None
    try:
        return json.loads(row["receipt_json"])
    except (TypeError, ValueError):
        return None


_ACTIVE_TASK_STATUSES = frozenset({
    "pending", "queued", "waiting_pool", "in_progress", "claimed",
})
_ADVERSE_TASK_STATUSES = frozenset({
    "failed", "timed_out", "blocked", "needs_human",
})


def _checked_row_pr(row, ctx):
    """Return ``(pr_number, has_conflict)`` from ``row`` and ``ctx`` (#1092).

    Both ``row['pr_number']`` and ``ctx.get('pr_number')`` are validated when
    present; a malformed value or disagreement between them is a conflict.
    """
    col = row["pr_number"]
    if col is not None and not (type(col) is int and col > 0):
        return None, True
    cpr = ctx.get("pr_number")
    if cpr is not None and not (type(cpr) is int and cpr > 0):
        return None, True
    if col is not None and cpr is not None and col != cpr:
        return None, True
    return (col if col is not None else cpr), False


def _checked_review_sha(ctx, *, expected_pr=None):
    """Canonical 40-hex ``reviewed_sha`` pinned on a review row, else ``None``.

    Rejects missing, malformed, or conflicting head/artifact bindings. Does not
    treat ``approved_sha`` as conflicting because delta re-reviews record the
    previously approved commit there while pinning the new head in
    ``reviewed_sha``.
    """
    sha = ctx.get("reviewed_sha")
    if not isinstance(sha, str) or sha != sha.strip():
        return None
    low = sha.lower()
    if not _SHA_RE.fullmatch(low):
        return None
    for key in ("expected_head_sha", "head_sha"):
        other = ctx.get(key)
        if other in (None, ""):
            continue
        if not isinstance(other, str) or other != other.strip() or other.lower() != low:
            return None
    artifact = ctx.get("chatgpt_request_artifact")
    if artifact is not None:
        if not isinstance(artifact, dict):
            return None
        art_sha = artifact.get("sha")
        if art_sha not in (None, ""):
            if (not isinstance(art_sha, str) or art_sha != art_sha.strip()
                    or art_sha.lower() != low):
                return None
        art_pr = artifact.get("pr_number")
        if art_pr is not None and expected_pr is not None:
            if type(art_pr) is not int or art_pr != expected_pr:
                return None
    return low


def _checked_shas(values):
    """Return (sha_or_none, has_conflict) for optional, consistent SHA bindings."""
    found = set()
    for val in values:
        if val in (None, ""):
            continue
        if not isinstance(val, str) or val != val.strip():
            return None, True
        low = val.lower()
        if not _SHA_RE.fullmatch(low):
            return None, True
        found.add(low)
    if len(found) > 1:
        return None, True
    return (next(iter(found)) if found else None), False


def _checked_test_sha(ctx):
    return _checked_shas(ctx.get(k) for k in ("reviewed_sha", "expected_head_sha", "head_sha"))


def _terminal_result_at(row, *, require_posted=False):
    """Actual recorded result timestamp for a terminal row, else ``None``.

    Uses ``result_posted_at`` (set on real result submissions) and falls back to
    ``status_changed_at`` only when ``require_posted`` is False (e.g. a
    dispatcher force-fail where no result was posted). Never falls back to
    ``created_at`` or lexical ``task_id``.
    """
    posted = row.get("result_posted_at")
    if posted is not None:
        if (isinstance(posted, (int, float)) and not isinstance(posted, bool)
                and math.isfinite(posted) and posted > 0):
            return float(posted)
        return None
    if require_posted:
        return None
    changed = row.get("status_changed_at")
    if (isinstance(changed, (int, float)) and not isinstance(changed, bool)
            and math.isfinite(changed) and changed > 0):
        return float(changed)
    return None


def _normalize_pr_metadata(meta):
    """Validate a PR metadata dict from :func:`agent_crew.github.pr_landing_metadata`."""
    unknown = {"state": "unknown", "head_sha": "", "merged_at": None}
    if not isinstance(meta, dict):
        return unknown
    state = meta.get("state")
    if state not in ("open", "merged", "closed", "unknown"):
        return unknown
    raw_sha = meta.get("head_sha")
    head_sha = ""
    if isinstance(raw_sha, str) and raw_sha == raw_sha.strip():
        cand = raw_sha.lower()
        if _SHA_RE.fullmatch(cand):
            head_sha = cand
    raw_merged_at = meta.get("merged_at")
    merged_at = None
    if isinstance(raw_merged_at, (int, float)) and not isinstance(raw_merged_at, bool):
        if math.isfinite(raw_merged_at) and raw_merged_at > 0:
            merged_at = float(raw_merged_at)
    elif isinstance(raw_merged_at, str) and raw_merged_at.strip():
        from agent_crew.github import _parse_github_iso_timestamp
        merged_at = _parse_github_iso_timestamp(raw_merged_at)
    if state == "merged":
        if not head_sha or merged_at is None:
            return unknown
        return {"state": "merged", "head_sha": head_sha, "merged_at": merged_at}
    return {"state": state, "head_sha": head_sha, "merged_at": None}


def _lookup_pr_metadata(repo, pr_number):
    """Read PR merge metadata via :func:`agent_crew.github.pr_landing_metadata`, failing closed."""
    from agent_crew.github import pr_landing_metadata
    try:
        meta = pr_landing_metadata(int(pr_number), repo=repo, timeout=5.0)
    except TypeError:
        try:
            meta = pr_landing_metadata(int(pr_number), repo=repo)
        except Exception:
            return {"state": "unknown", "head_sha": "", "merged_at": None}
    except Exception:
        return {"state": "unknown", "head_sha": "", "merged_at": None}
    result = _normalize_pr_metadata(meta)
    if isinstance(meta, dict):
        result["pull"] = meta.get("pull")
    return result


#: Append-only authority event in ``task_exec_events`` retiring a failed
#: correction whose PRs are all verified closed unmerged (#1290).
LINEAGE_RETIRED_EVENT = "lineage_retired"

_SHA256_RE = re.compile(r"[0-9a-f]{64}")

#: Task lifecycle/refusal events in ``task_exec_events`` that indicate activity
#: on a lineage or its PRs and invalidate prior ``lineage_retired`` evidence.
_LINEAGE_ACTIVITY_EVENTS = (
    "claimed", "dispatched", "pushed", "requeued",
    "result", "dispatcher_failed", "force_failed", "cancelled",
    "completed", "failed", "timed_out",
    "successor_refused", "lineage_extra_round_admitted",
)


def _valid_epoch(value):
    """Return finite positive epoch float, else ``None``."""
    if (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0):
        return float(value)
    return None


def _parse_retirement_timestamp(value):
    """Validate a retirement ``closed_at`` timestamp (ISO-8601 UTC or epoch seconds).

    Returns ``(iso_utc, epoch_seconds)`` or ``(None, None)``.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(value) and value > 0:
            ts = float(value)
            iso = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            return iso, ts
        return None, None
    if isinstance(value, str) and value.strip():
        from agent_crew.github import _parse_github_iso_timestamp
        ts = _parse_github_iso_timestamp(value)
        if ts is not None:
            return value.strip(), ts
    return None, None


def _normalize_pr_closure_metadata(meta):
    """Validate a PR closure dict from :func:`agent_crew.github.pr_closure_metadata`."""
    unknown = {"state": "unknown", "merged": None, "closed_at": None}
    if not isinstance(meta, dict):
        return unknown
    state = meta.get("state")
    if state not in ("open", "merged", "closed", "unknown"):
        return unknown
    merged = meta.get("merged")
    if state == "closed":
        if merged is not False:
            return unknown
        iso, ts = _parse_retirement_timestamp(meta.get("closed_at"))
        if iso is None or ts is None:
            return unknown
        return {"state": "closed", "merged": False, "closed_at": iso}
    if state == "open":
        if merged not in (False, None):
            return unknown
        return {"state": "open", "merged": False, "closed_at": None}
    if state == "merged":
        if merged is not True:
            return unknown
        iso, _ = _parse_retirement_timestamp(meta.get("closed_at"))
        return {"state": "merged", "merged": True, "closed_at": iso}
    return unknown


def _lookup_pr_closure_metadata(repo, pr_number):
    """Read PR closure metadata via :func:`agent_crew.github.pr_closure_metadata`, failing closed."""
    from agent_crew.github import pr_closure_metadata
    try:
        meta = pr_closure_metadata(int(pr_number), repo=repo, timeout=5.0)
    except TypeError:
        try:
            meta = pr_closure_metadata(int(pr_number), repo=repo)
        except Exception:
            return {"state": "unknown", "merged": None, "closed_at": None}
    except Exception:
        return {"state": "unknown", "merged": None, "closed_at": None}
    return _normalize_pr_closure_metadata(meta)


def _parse_retirement_event(event_task_id, raw_fields, *, project=None):
    """Parse and validate one ``lineage_retired`` event row (#1290).

    Returns ``(status, record)`` where ``status`` is:
    - ``"skip"``: valid row belonging to another project;
    - ``"corrupt"``: malformed or contradictory row (fail closed for this root);
    - ``"ok"``: ``record`` is ``{"repo": str|None, "prs": {pr_num: closed_at_iso}, "fields": dict}``.
    """
    try:
        fields = json.loads(raw_fields)
    except (TypeError, ValueError):
        return "corrupt", None
    if not isinstance(fields, dict):
        return "corrupt", None
    if "root_task_id" in fields and fields["root_task_id"] != event_task_id:
        return "corrupt", None
    if "project" in fields:
        ev_project = fields["project"]
        if not isinstance(ev_project, str) or not ev_project.strip() or ev_project != ev_project.strip():
            return "corrupt", None
        if project is not None and ev_project != project:
            return "skip", None
    repo = fields.get("repo")
    if repo is not None:
        if not isinstance(repo, str) or not repo.strip() or repo != repo.strip():
            return "corrupt", None
    if "merged" in fields and fields["merged"] is not False:
        return "corrupt", None
    prs_map = {}
    raw_prs = fields.get("prs")
    if raw_prs is not None:
        if not isinstance(raw_prs, list) or not raw_prs:
            return "corrupt", None
        for item in raw_prs:
            if not isinstance(item, dict):
                return "corrupt", None
            pr_num = item.get("pr_number")
            if type(pr_num) is not int or pr_num <= 0 or pr_num in prs_map:
                return "corrupt", None
            if item.get("merged") is not False:
                return "corrupt", None
            iso, ts = _parse_retirement_timestamp(item.get("closed_at"))
            if iso is None or ts is None:
                return "corrupt", None
            prs_map[pr_num] = iso
        if "pr_number" in fields:
            top_pr = fields["pr_number"]
            if type(top_pr) is not int or top_pr not in prs_map:
                return "corrupt", None
            if "closed_at" in fields:
                top_iso, top_ts = _parse_retirement_timestamp(fields["closed_at"])
                _, mapped_ts = _parse_retirement_timestamp(prs_map[top_pr])
                if top_iso is None or top_ts != mapped_ts:
                    return "corrupt", None
    else:
        top_pr = fields.get("pr_number")
        if type(top_pr) is not int or top_pr <= 0:
            return "corrupt", None
        if fields.get("merged") is not False:
            return "corrupt", None
        iso, ts = _parse_retirement_timestamp(fields.get("closed_at"))
        if iso is None or ts is None:
            return "corrupt", None
        prs_map[top_pr] = iso
    covered_task_ids = None
    if "covered_task_ids" in fields:
        raw_covered = fields["covered_task_ids"]
        if (not isinstance(raw_covered, list) or not raw_covered
                or any(not isinstance(item, str) or not item.strip() or item != item.strip()
                       for item in raw_covered)):
            return "corrupt", None
        covered_set = frozenset(raw_covered)
        if len(covered_set) != len(raw_covered) or event_task_id not in covered_set:
            return "corrupt", None
        covered_task_ids = covered_set
    state_digest = None
    if "state_digest" in fields:
        raw_digest = fields["state_digest"]
        if not isinstance(raw_digest, str) or not _SHA256_RE.fullmatch(raw_digest):
            return "corrupt", None
        state_digest = raw_digest
    return "ok", {
        "repo": repo,
        "prs": prs_map,
        "covered_task_ids": covered_task_ids,
        "state_digest": state_digest,
        "fields": fields,
    }


def _load_retired_lineages(conn, *, project=None):
    """Load valid latest per-root ``lineage_retired`` records and corrupt roots (#1290).

    Events are replayed in ``event_id`` order. Any corrupt row, repo conflict,
    or backwards ``closed_at`` timestamp for the same PR disqualifies that root
    (fail closed) without affecting unrelated roots. A newer valid retirement
    event replaces the prior event's PR/activity snapshot rather than merging
    stale PR evidence from earlier events.
    """
    retired = {}
    corrupt = set()
    max_pr_closed = {}
    for event in conn.execute(
        "SELECT event_id, task_id, at, fields FROM task_exec_events "
        "WHERE event='lineage_retired' ORDER BY event_id"
    ):
        root = event["task_id"]
        event_id = event["event_id"]
        event_at = _valid_epoch(event["at"])
        status, rec = _parse_retirement_event(root, event["fields"], project=project)
        if status == "skip":
            continue
        if status == "corrupt" or not isinstance(event_id, int) or event_at is None:
            corrupt.add(root)
            retired.pop(root, None)
            continue
        if root in corrupt:
            continue
        existing = retired.get(root)
        if existing is not None:
            if (existing["repo"] is not None and rec["repo"] is not None
                    and existing["repo"] != rec["repo"]):
                corrupt.add(root)
                retired.pop(root, None)
                continue
        prior_closed = max_pr_closed.setdefault(root, {})
        backwards = False
        new_ts = {}
        for pr_num, iso in rec["prs"].items():
            _, ts_new = _parse_retirement_timestamp(iso)
            if ts_new is None:
                backwards = True
                break
            ts_old = prior_closed.get(pr_num)
            if ts_old is not None and ts_new < ts_old:
                backwards = True
                break
            new_ts[pr_num] = ts_new
        if backwards:
            corrupt.add(root)
            retired.pop(root, None)
            continue
        prior_closed.update(new_ts)
        effective_repo = rec["repo"] if rec["repo"] is not None else (
            existing["repo"] if existing is not None else None
        )
        retired[root] = {
            "event_id": event_id,
            "at": event_at,
            "repo": effective_repo,
            "prs": dict(rec["prs"]),
            "covered_task_ids": rec["covered_task_ids"],
            "state_digest": rec["state_digest"],
            "fields": rec["fields"],
        }
    return retired, corrupt


def _retired_lineage_records(conn, *, project=None):
    """Valid per-root ``lineage_retired`` records from ``task_exec_events`` (#1290)."""
    retired, _ = _load_retired_lineages(conn, project=project)
    return retired


def _root_retirement_index(parsed, roots_by_id, *, slugs=False):
    """Index per-root repos, active flags, member rows, and PR-indexed rows (#1290).

    ``slugs`` reads a stored GitHub remote (``git@github.com:o/n``) as ``o/n``;
    any other text is kept as it is and so still names another repo (#1414).
    """
    from agent_crew.github import _repo_slug

    root_repos = {}
    root_active = set()
    members_by_root = {}
    rows_by_pr = {}
    row_info = {}
    stamped_successors = {}
    for row, ctx, *_ in parsed:
        tid = row["task_id"]
        root = roots_by_id.get(tid)
        r_pr, pr_err = _checked_row_pr(row, ctx)
        raw_repo = ctx.get("repo")
        if raw_repo is None:
            r_repo, repo_err = None, False
        elif isinstance(raw_repo, str) and raw_repo.strip() and raw_repo == raw_repo.strip():
            r_repo, repo_err = (slugs and _repo_slug(raw_repo)) or raw_repo, False
        else:
            r_repo, repo_err = None, True
        row_info[tid] = (row, ctx, root, r_repo, repo_err, r_pr, pr_err)
        if r_pr is not None:
            rows_by_pr.setdefault(r_pr, []).append(tid)
        elif pr_err:
            for value in (row["pr_number"], ctx.get("pr_number")):
                if type(value) is int and value > 0:
                    rows_by_pr.setdefault(value, []).append(tid)
        if root is None:
            continue
        # Retirement and same-lineage exclusions must see the entire cap
        # history, even when a declaration cannot prove a landing edge.
        history = ctx.get("cap_inherited_from")
        if isinstance(history, dict) and isinstance(history.get("root_task_ids"), list):
            for prior in history["root_task_ids"]:
                if isinstance(prior, str) and prior in roots_by_id:
                    stamped_successors.setdefault(prior, set()).add(root)
        members_by_root.setdefault(root, []).append(tid)
        if row["status"] in _ACTIVE_TASK_STATUSES:
            root_active.add(root)
        if r_repo is not None:
            root_repos.setdefault(root, set()).add(r_repo)
    return {
        "root_repos": root_repos,
        "root_active": root_active,
        "members_by_root": members_by_root,
        "rows_by_pr": rows_by_pr,
        "row_info": row_info,
        "stamped_successors": stamped_successors,
    }


def _latest_activity_event(conn, task_ids):
    """Return ``(max_event_id, max_at)`` across lineage activity events for ``task_ids``."""
    if not task_ids:
        return None, None
    row = conn.execute(
        "SELECT MAX(event_id) AS max_id, MAX(at) AS max_at FROM task_exec_events "
        "WHERE task_id IN (SELECT value FROM json_each(?)) "
        "AND event IN (SELECT value FROM json_each(?))",
        (json.dumps(sorted(task_ids)), json.dumps(list(_LINEAGE_ACTIVITY_EVENTS))),
    ).fetchone()
    if row is None:
        return None, None
    max_id = row["max_id"] if isinstance(row["max_id"], int) else None
    max_at = _valid_epoch(row["max_at"])
    return max_id, max_at


def _root_activity_snapshot(conn, root, *, lineage_repo, prs, retire_index):
    """Snapshot all task/PR activity for ``root`` to detect post-retirement activity (#1290).

    Includes every member of ``root`` plus any external task on the same
    ``(lineage_repo, pr)`` for ``pr`` in ``prs`` so renewed activity on a
    reopened PR invalidates stale retirement evidence even if unlinked.
    """
    scope_ids = set(retire_index["members_by_root"].get(root, ()))
    has_active = root in retire_index["root_active"]
    has_broken = False
    row_info = retire_index["row_info"]
    root_repos = retire_index["root_repos"]
    rows_by_pr = retire_index["rows_by_pr"]
    for pr_num in prs:
        for tid in rows_by_pr.get(pr_num, ()):
            if tid in scope_ids:
                continue
            row, _ctx, ext_root, r_repo, repo_err, _r_pr, pr_err = row_info[tid]
            ext_repos = root_repos.get(ext_root, set()) if ext_root is not None else set()
            claim_repos = ext_repos or ({r_repo} if r_repo else set())
            if not repo_err and claim_repos and lineage_repo not in claim_repos:
                continue
            if row["status"] in _ACTIVE_TASK_STATUSES:
                has_active = True
            if ext_root is None or repo_err or pr_err:
                has_broken = True
            scope_ids.add(tid)
    latest_task_at = None
    has_untimestamped_task = False
    entries = []
    for tid in sorted(scope_ids):
        row, _ctx, _ext_root, _r_repo, _repo_err, r_pr, _pr_err = row_info[tid]
        created_at = _valid_epoch(row["created_at"])
        status_changed_at = _valid_epoch(row["status_changed_at"])
        result_posted_at = _valid_epoch(row["result_posted_at"])
        stamps = [ts for ts in (created_at, status_changed_at, result_posted_at) if ts is not None]
        if stamps:
            row_max = max(stamps)
            latest_task_at = row_max if latest_task_at is None else max(latest_task_at, row_max)
        else:
            has_untimestamped_task = True
        entries.append([
            tid,
            row["task_type"],
            row["status"],
            row["verdict"],
            r_pr,
            created_at,
            status_changed_at,
            result_posted_at,
        ])
    max_event_id, max_event_at = _latest_activity_event(conn, scope_ids)
    payload = {
        "tasks": entries,
        "max_activity_event_id": max_event_id,
    }
    state_digest = hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()
    return {
        "scope_ids": frozenset(scope_ids),
        "has_active": has_active,
        "has_broken": has_broken,
        "latest_task_at": latest_task_at,
        "has_untimestamped_task": has_untimestamped_task,
        "max_activity_event_id": max_event_id,
        "max_activity_event_at": max_event_at,
        "state_digest": state_digest,
    }


def _retired_reappeared_in_supersession(root, *, retired_records, superseded_by):
    """True iff a retired root appears in ``superseded_by`` on ``root``'s chain (#1290)."""
    if root is None or not retired_records or not superseded_by:
        return False
    if any(node in retired_records and node in superseded_by
           for node in _lineage_chain_roots(root, superseded_by=superseded_by)):
        return True
    reverse = {}
    for prior, children in superseded_by.items():
        for child in children:
            reverse.setdefault(child, set()).add(prior)
    seen, stack = set(), [root]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        if node != root and node in retired_records:
            return True
        stack.extend(reverse.get(node, ()))
    return False


def _is_retired_root(root, *, conn, retired_records, superseded_by, tainted_roots,
                     root_prs, retire_index, target_repo=None, snapshot=None):
    """True iff ``root`` has fresh closed-unmerged retirement evidence covering ALL its PRs and activity."""
    if root is None or root in tainted_roots or root in retire_index["root_active"]:
        return False
    if root in superseded_by:
        return False
    record = retired_records.get(root)
    if record is None:
        return False
    if _retired_reappeared_in_supersession(
        root, retired_records=retired_records, superseded_by=superseded_by,
    ):
        return False
    repos = retire_index["root_repos"].get(root, set())
    if len(repos) != 1:
        return False
    lineage_repo = next(iter(repos))
    if record["repo"] is not None and record["repo"] != lineage_repo:
        return False
    if target_repo and lineage_repo != target_repo:
        return False
    prs = root_prs.get(root, set())
    if not prs or not prs <= set(record["prs"]):
        return False
    snap = snapshot if snapshot is not None else _root_activity_snapshot(
        conn, root, lineage_repo=lineage_repo, prs=prs, retire_index=retire_index,
    )
    if snap["has_active"] or snap["has_broken"] or not snap["scope_ids"]:
        return False
    if record["covered_task_ids"] is not None and snap["scope_ids"] != record["covered_task_ids"]:
        return False
    if record["state_digest"] is not None and snap["state_digest"] != record["state_digest"]:
        return False
    if record["covered_task_ids"] is None and snap["has_untimestamped_task"]:
        return False
    if snap["latest_task_at"] is not None and snap["latest_task_at"] > record["at"]:
        return False
    if snap["max_activity_event_id"] is not None and snap["max_activity_event_id"] > record["event_id"]:
        return False
    if snap["max_activity_event_at"] is not None and snap["max_activity_event_at"] > record["at"]:
        return False
    return True


def _read_work_intents(conn, project):
    intents = [dict(row) for row in conn.execute(
        "SELECT * FROM work_intents WHERE project=?", (project,))]
    for intent in intents:
        try:
            ids = json.loads(intent["task_ids"])
        except (TypeError, ValueError) as exc:
            raise LineageHumanGateError(project, "UNKNOWN_LINEAGE:work_intent_binding") from exc
        if not isinstance(ids, list) or any(not isinstance(node, str) or not node for node in ids):
            raise LineageHumanGateError(project, "UNKNOWN_LINEAGE:work_intent_binding")
        intent["task_ids"] = ids
    return intents


def _retirement_target(conn, *, project, task_id):
    """Resolve and validate ``task_id``'s lineage root, PR set, and activity snapshot (#1290)."""
    parsed = _project_rows(conn, project)
    by_id = {row["task_id"]: (row, ctx) for row, ctx, *_ in parsed}
    if task_id not in by_id:
        raise LineageHumanGateError(task_id, "UNKNOWN_LINEAGE:retirement_root_unresolved")
    intents = _read_work_intents(conn, project)
    roots_by_id, _, superseded_by, tainted_roots, root_prs = _build_landed_index(
        by_id, parsed, intents=intents)
    root = roots_by_id.get(task_id)
    if root is None or root not in by_id:
        raise LineageHumanGateError(task_id, "UNKNOWN_LINEAGE:retirement_root_unresolved")
    if root in tainted_roots:
        raise LineageHumanGateError(root, "UNKNOWN_LINEAGE:retirement_root_tainted")
    if root in superseded_by:
        raise LineageHumanGateError(root, "UNKNOWN_LINEAGE:retired_lineage_superseded")
    retire_index = _root_retirement_index(parsed, roots_by_id)
    if root in retire_index["root_active"]:
        raise LineageHumanGateError(root, "retirement_lineage_active")
    repos = retire_index["root_repos"].get(root, set())
    if len(repos) != 1:
        raise LineageHumanGateError(root, "UNKNOWN_LINEAGE:retirement_repo_unresolved")
    repo = next(iter(repos))
    prs = sorted(root_prs.get(root, set()))
    if not prs:
        raise LineageHumanGateError(root, "UNKNOWN_LINEAGE:retirement_pr_unresolved")
    retired_records, corrupt_roots = _load_retired_lineages(conn, project=project)
    if root in corrupt_roots:
        raise LineageHumanGateError(root, "UNKNOWN_LINEAGE:retirement_evidence_corrupt")
    if _retired_reappeared_in_supersession(
        root, retired_records=retired_records, superseded_by=superseded_by,
    ):
        raise LineageHumanGateError(root, "UNKNOWN_LINEAGE:retired_lineage_superseded")
    snap = _root_activity_snapshot(
        conn, root, lineage_repo=repo, prs=set(prs), retire_index=retire_index,
    )
    if snap["has_active"]:
        raise LineageHumanGateError(root, "retirement_lineage_active")
    if snap["has_broken"] or not snap["scope_ids"]:
        raise LineageHumanGateError(root, "UNKNOWN_LINEAGE:retirement_root_tainted")
    already = _is_retired_root(
        root, conn=conn, retired_records=retired_records, superseded_by=superseded_by,
        tainted_roots=tainted_roots, root_prs=root_prs,
        retire_index=retire_index, target_repo=repo, snapshot=snap,
    )
    prior_prs = retired_records[root]["prs"] if root in retired_records else {}
    existing_fields = retired_records[root]["fields"] if already else None
    return root, repo, prs, existing_fields, snap, prior_prs


def prepare_lineage_retirement(conn, *, project, task_id, authority="coordinator",
                               reason="", pr_closure_lookup=None):
    """Validate and verify GitHub closed-unmerged PR states OUTSIDE any write lock (#1290)."""
    if not isinstance(authority, str) or not authority.strip() or authority != authority.strip():
        raise LineageHumanGateError(task_id, "invalid_retirement_authority")
    if reason is None:
        reason = ""
    if not isinstance(reason, str):
        raise LineageHumanGateError(task_id, "invalid_retirement_reason")
    root, repo, prs, existing_fields, snap, prior_prs = _retirement_target(
        conn, project=project, task_id=task_id)
    if existing_fields is not None:
        return root, existing_fields, True
    lookup = pr_closure_lookup or _lookup_pr_closure_metadata
    pr_evidence = []
    for pr_num in prs:
        try:
            raw_meta = lookup(repo, pr_num)
        except Exception as exc:
            raise LineageHumanGateError(root, f"retirement_pr_state_unverified:{pr_num}") from exc
        meta = _normalize_pr_closure_metadata(raw_meta)
        if meta["state"] == "open":
            raise LineageHumanGateError(root, f"retirement_pr_open:{pr_num}")
        if meta["state"] == "merged" or meta["merged"] is True:
            raise LineageHumanGateError(root, f"retirement_pr_merged:{pr_num}")
        if meta["state"] != "closed" or meta["merged"] is not False or not meta["closed_at"]:
            raise LineageHumanGateError(root, f"retirement_pr_state_unverified:{pr_num}")
        if pr_num in prior_prs:
            _, ts_old = _parse_retirement_timestamp(prior_prs[pr_num])
            _, ts_new = _parse_retirement_timestamp(meta["closed_at"])
            if ts_old is not None and (ts_new is None or ts_new < ts_old):
                raise LineageHumanGateError(root, f"retirement_pr_state_unverified:{pr_num}")
        pr_evidence.append({
            "pr_number": pr_num,
            "closed_at": meta["closed_at"],
            "merged": False,
        })
    fields = {
        "evidence_version": 1,
        "project": project,
        "repo": repo,
        "root_task_id": root,
        "pr_number": pr_evidence[-1]["pr_number"],
        "closed_at": pr_evidence[-1]["closed_at"],
        "merged": False,
        "prs": pr_evidence,
        "covered_task_ids": sorted(snap["scope_ids"]),
        "state_digest": snap["state_digest"],
        "authority": authority,
        **({"reason": reason.strip()} if reason.strip() else {}),
    }
    return root, fields, False


def record_lineage_retirement(conn, *, project, task_id, root, fields):
    """Re-verify under ``BEGIN IMMEDIATE`` and append ``lineage_retired`` idempotently (#1290).

    Must never perform network/GitHub calls.
    """
    current_root, repo, prs, existing_fields, snap, prior_prs = _retirement_target(
        conn, project=project, task_id=task_id)
    if current_root != root:
        raise LineageHumanGateError(task_id, "UNKNOWN_LINEAGE:retirement_root_changed")
    if existing_fields is not None:
        return current_root, existing_fields, False
    status, parsed_rec = _parse_retirement_event(root, json.dumps(fields), project=project)
    if status != "ok" or parsed_rec["repo"] != repo or not set(prs) <= set(parsed_rec["prs"]):
        raise LineageHumanGateError(root, "retirement_pr_set_changed")
    if (parsed_rec["covered_task_ids"] != snap["scope_ids"]
            or parsed_rec["state_digest"] != snap["state_digest"]):
        raise LineageHumanGateError(root, "retirement_lineage_changed")
    for pr_num, iso in parsed_rec["prs"].items():
        if pr_num in prior_prs:
            _, ts_old = _parse_retirement_timestamp(prior_prs[pr_num])
            _, ts_new = _parse_retirement_timestamp(iso)
            if ts_old is not None and (ts_new is None or ts_new < ts_old):
                raise LineageHumanGateError(root, f"retirement_pr_state_unverified:{pr_num}")
    recorded_at = max(
        time.time(),
        snap["latest_task_at"] or 0.0,
        snap["max_activity_event_at"] or 0.0,
    )
    conn.execute(
        "INSERT INTO task_exec_events (task_id, event, at, fields) VALUES (?, ?, ?, ?)",
        (root, LINEAGE_RETIRED_EVENT, recorded_at, json.dumps(fields)),
    )
    return root, fields, True


def retire_closed_lineage(conn, *, project, task_id, authority="coordinator",
                          reason="", pr_closure_lookup=None):
    """Verify closed-unmerged PRs outside the lock, then record ``lineage_retired`` (#1290)."""
    root, fields, already_retired = prepare_lineage_retirement(
        conn, project=project, task_id=task_id,
        authority=authority, reason=reason,
        pr_closure_lookup=pr_closure_lookup,
    )
    if already_retired:
        return {
            "root_task_id": root,
            "retired": False,
            "already_retired": True,
            **fields,
        }
    conn.execute("BEGIN IMMEDIATE")
    try:
        root, recorded, newly_recorded = record_lineage_retirement(
            conn, project=project, task_id=task_id, root=root, fields=fields,
        )
        if newly_recorded:
            conn.commit()
        else:
            conn.rollback()
    except BaseException:
        if conn.in_transaction:
            conn.rollback()
        raise
    return {
        "root_task_id": root,
        "retired": newly_recorded,
        "already_retired": not newly_recorded,
        **recorded,
    }


def _has_directed_cycle(nodes, adj):
    """True iff the directed graph ``(nodes, adj)`` contains a cycle."""
    active, finished = set(), set()
    for start in nodes:
        if start in finished:
            continue
        stack = [(start, False)]
        while stack:
            node, leaving = stack.pop()
            if leaving:
                active.remove(node)
                finished.add(node)
            elif node in active:
                return True
            elif node not in finished:
                active.add(node)
                stack.append((node, True))
                stack.extend((nxt, False) for nxt in adj.get(node, ()))
    return False


def _unreviewed_fix(members, pr_by_id, latest_pr, ancestors, external):
    """Latest uncontested implementation on the terminal PR and its optional SHA.

    Order all attempts, including failures and cancellations, before checking
    completion. A missing timestamp or tie cannot prove which attempt was last.
    """
    attempts = []
    for row, ctx in members:
        if row["task_type"] != "implement" or pr_by_id[row["task_id"]] != latest_pr:
            continue
        at = _terminal_result_at(row, require_posted=row["status"] == "completed")
        if at is None or row["status"] in _ACTIVE_TASK_STATUSES:
            return None
        attempts.append((at, row, ctx))
    if not attempts:
        return None
    at, row, ctx = max(attempts, key=lambda item: item[0])
    if row["status"] != "completed":
        return None
    fix_id = row["task_id"]
    if any(_contradicts_fix(other, at) for other in external):
        return None
    for other, _ in members:
        tid = other["task_id"]
        if tid == fix_id:
            continue
        # A descendant review cannot be resolved by its own parent, even
        # when a late result post reverses the timestamps.
        if _contradicts_fix(other, at, descendant=fix_id in ancestors[tid]):
            return None
        if (other["task_type"] == "implement" and other["status"] != "cancelled"
                and pr_by_id[tid] in (None, latest_pr) and tid not in ancestors[fix_id]):
            return None
    commits = [ctx.get(key) for key in _COMMIT_KEYS]
    artifact = ctx.get("result_artifact")
    if isinstance(artifact, dict):
        commits.append(artifact.get("commit"))
    sha, conflict = _checked_shas(commits)
    if conflict:
        return None
    return sha, at


def _contradicts_fix(row, fix_at, *, descendant=False):
    """Other attempts, non-cancelled reviews and failures must strictly precede the fix."""
    kind = row["task_type"]
    adverse = row["verdict"] in _FAILED_VERDICTS or row["status"] == "failed"
    if not (kind == "implement" or (kind == "review" and row["status"] != "cancelled")
            or (kind in ("review", "test") and adverse)):
        return False
    at = _terminal_result_at(row)
    return descendant or row["status"] in _ACTIVE_TASK_STATUSES or at is None or at >= fix_at


def _landing_declaration(conn, tid, ctx, description, priors, members_by_root, entries):
    """Replay admission over the stamped rows, binding evidence to the named owner.

    A PR stamp can include discussion rows and unrelated historical artifacts.
    Extra claimants outside the stamp are checked against the full index below.
    """
    if not isinstance(description, str):
        return None
    history = [entries[row["task_id"]] for p in priors for row, _ in members_by_root[p]]
    try:
        resolved = _resolve_supersession(conn, project=None, description=description,
                                         context=ctx, task_id=tid, parsed=history)
        if resolved is None or resolved.declared != priors:
            return None
        owner, named = resolved.owner, resolved.named
        if owner and named and owner not in named:
            return None
        if owner and not named:
            # An RCA link alone cannot pick between competing PR artifacts.
            if any(row["pr_number"] in resolved.prs for p in priors - {owner}
                   for row, _ in members_by_root[p]):
                return None
            named = {owner}
        evidence_roots = {owner} if owner else named or priors
        members = [pair for p in evidence_roots for pair in members_by_root[p]]
        if not _evidence_ref_resolves(conn, members, evidence_roots, resolved.evidence):
            return None
        return resolved.prs, named
    except (LineageHumanGateError, sqlite3.Error, TypeError, ValueError):
        return None


def _build_landed_index(by_id, parsed, intents=(), *, landing_conn=None, merge_scope=None):
    """Index resolved lineage roots, landing candidates, and superseding edges (#1092).

    A single lineage root qualifies as a landed candidate only when:
    - its full connected component is complete and acyclic (no unresolved,
      malformed, or broken member attached via links, supersession, PR, or
      work intent);
    - every member declaring ``repo`` agrees on one non-empty repo and no
      member has conflicting ``row.pr_number`` vs ``context.pr_number``;
    - the PR precedence DAG derived from resolved lineage ancestry is acyclic
      and has a single authoritative terminal PR (not whichever PR happened to
      receive the most recently enqueued task);
    - that PR has a pinned approval or a completed implementation followed
      only by cancelled reviews or no review. Actual result chronology and
      external rows on the same (repo, PR) must support that evidence.

    ``merge_scope`` (#1414) is an optional dict to fill with what
    :func:`_merged_chain` needs: ``tainted``, the roots tainted by anything
    other than an unproven supersession declaration, and ``claims``, every
    root such a declaration refers to mapped to the roots claiming it.
    """
    roots_by_id = {}
    members_by_root = {}
    edges = {}
    reverse = {}
    broken_nodes = set()
    row_meta = {}
    for row, ctx, links, error in parsed:
        tid = row["task_id"]
        root = _parsed_root(by_id, tid)
        roots_by_id[tid] = root
        if root is not None:
            members_by_root.setdefault(root, []).append((row, ctx))
        node_links = set(links)
        node_links.discard(tid)
        if any(ctx.get(key) == tid for key in _LINK_KEYS
               if key not in ("lineage_root_id", "lineage_root_task_id", "root_task_id")):
            node_links.add(tid)
        edges[tid] = node_links
        for link in node_links:
            if link in by_id:
                reverse.setdefault(link, set()).add(tid)
        node_error = error or ("invalid_lineage_metadata" if not ctx else None)
        if root is None or node_error or any(link not in by_id for link in node_links):
            broken_nodes.add(tid)
        r_pr, pr_err = _checked_row_pr(row, ctx)
        raw_repo = ctx.get("repo")
        if raw_repo is None:
            r_repo, repo_err = None, False
        elif isinstance(raw_repo, str) and raw_repo.strip() and raw_repo == raw_repo.strip():
            r_repo, repo_err = raw_repo, False
        else:
            r_repo, repo_err = None, True
        row_meta[tid] = (row, ctx, r_repo, repo_err, r_pr, pr_err)

    tainted_roots = set()
    # Any root whose connected component touches a broken/unresolved/malformed
    # member fails closed rather than dropping that member.
    seen_broken = set()
    stack = list(broken_nodes)
    while stack:
        node = stack.pop()
        if node in seen_broken:
            continue
        seen_broken.add(node)
        r = roots_by_id.get(node)
        if r is not None:
            tainted_roots.add(r)
        for nbr in edges.get(node, set()) | reverse.get(node, set()):
            if nbr not in seen_broken:
                stack.append(nbr)

    # Index roots by repo and PR for supersession and external-row validation.
    root_repos = {}
    root_prs = {}
    rows_by_pr = {}
    for tid, (row, ctx, r_repo, repo_err, r_pr, pr_err) in row_meta.items():
        if r_pr is not None:
            rows_by_pr.setdefault(r_pr, []).append(tid)
        elif pr_err:
            # A conflicting row is evidence against either claimed PR.
            for value in (row["pr_number"], ctx.get("pr_number")):
                if type(value) is int and value > 0:
                    rows_by_pr.setdefault(value, []).append(tid)
        root = roots_by_id.get(tid)
        if root is None:
            continue
        if repo_err or pr_err:
            tainted_roots.add(root)
        if r_repo is not None:
            root_repos.setdefault(root, set()).add(r_repo)
        if r_pr is not None:
            root_prs.setdefault(root, set()).add(r_pr)

    def _roots_owning_pr(pr_num, repo):
        """Keep unresolved claims visible even alongside a valid owner."""
        owners = set()
        unresolved = False
        for owner_id in rows_by_pr.get(pr_num, ()):
            _, _, row_repo, repo_err, _, pr_err = row_meta[owner_id]
            root = roots_by_id[owner_id]
            repos = root_repos.get(root, set())
            claim_repos = repos or ({row_repo} if row_repo else set())
            if repo and claim_repos and repo not in claim_repos:
                continue
            if root is not None:
                owners.add(root)
            if root is None or repo_err or pr_err or repos != {repo}:
                unresolved = True
        return owners, unresolved

    # Server-stamped supersession graph (cap_inherited_from) across ALL rows,
    # including malformed/unresolved rows so missing/broken successors taint
    # the roots they claim to supersede.
    superseded_by = {}
    pending_named = []
    # Fetch only stamped descriptions, including on a projection-cache hit.
    # The cached project projection does not track description edits.
    entries = {entry[0]["task_id"]: entry for entry in parsed}
    stamped = [tid for tid, (_, ctx) in by_id.items() if "cap_inherited_from" in ctx]
    hard_taint = set(tainted_roots)
    claims_on = {}
    descriptions = {}
    if landing_conn is not None and stamped:
        try:
            descriptions = dict(landing_conn.execute(
                "SELECT task_id, description FROM tasks WHERE task_id IN "
                "(SELECT value FROM json_each(?))", (json.dumps(stamped),)))
        except sqlite3.Error:
            pass  # Missing declarations taint all referenced roots below.
    for row, ctx, *_ in parsed:
        if "cap_inherited_from" not in ctx:
            continue
        tid = row["task_id"]
        my_root = roots_by_id.get(tid)
        inherited = ctx.get("cap_inherited_from")
        raw_priors = inherited.get("root_task_ids") if isinstance(inherited, dict) else None
        raw_prs = inherited.get("pr_numbers") if isinstance(inherited, dict) else None
        my_repos = root_repos.get(my_root, set()) if my_root is not None else set()
        my_repo = next(iter(my_repos)) if len(my_repos) == 1 else None

        def _taint_supersession_refs():
            refs = set()
            if isinstance(raw_priors, list):
                for item in raw_priors:
                    if isinstance(item, str):
                        if item in members_by_root:
                            refs.add(item)
                        resolved_item = roots_by_id.get(item)
                        if resolved_item is not None:
                            refs.add(resolved_item)
            if isinstance(raw_prs, list):
                for item in raw_prs:
                    if type(item) is int and item > 0:
                        owners, _ = _roots_owning_pr(item, my_repo)
                        refs.update(owners)
            own = {my_root} - {None}
            tainted_roots.update(refs | own)
            if my_root is None or not (_valid_cap_history(inherited) and isinstance(raw_priors, list)
                                       and isinstance(raw_prs, list)):
                hard_taint.update(refs | own)
            for ref in refs:
                claims_on.setdefault(ref, set()).update(own)

        valid = (
            my_root == tid and my_root not in tainted_roots and my_repo is not None
            and _valid_cap_history(inherited)
            and isinstance(raw_prs, list) and all(type(n) is int and n > 0 for n in raw_prs)
            and isinstance(raw_priors, list) and bool(raw_priors)
            and all(isinstance(p, str) and p != tid and roots_by_id.get(p) == p
                    and root_repos.get(p, set()) <= {my_repo} for p in raw_priors)
        )
        priors = set(raw_priors) if valid else set()
        named = set()
        declared = set()
        if valid and landing_conn is not None:
            declaration = _landing_declaration(
                landing_conn, tid, ctx, descriptions.get(tid), priors, members_by_root, entries)
            if declaration is None:
                valid = False
            else:
                declared, named = declaration
                valid = (len(priors) == len(raw_priors) and len(set(raw_prs)) == len(raw_prs)
                         and (not raw_prs or set(raw_prs) == declared))
        if valid:
            declared_owners = set()
            # A stamp may name roots without declaring any or all of their PRs.
            claimed_roots = set(named)
            for p_num in raw_prs or declared:
                owners, unresolved = _roots_owning_pr(p_num, my_repo)
                declared_owners.update(owners)
                if named:
                    # Legacy rows with no repo may be in cap history, but
                    # cannot supply a replacement edge or resolve a blocker.
                    claims = {roots_by_id[t] for t in rows_by_pr.get(p_num, ())
                              if row_meta[t][2] in (None, my_repo)}
                    if not claims <= priors or not claims & named:
                        valid = False
                        break
                    claimed_roots.update(claims)
                elif unresolved or len(owners) != 1 or not owners <= priors:
                    valid = False
                    break
            if landing_conn is not None and not named and priors != declared_owners:
                valid = False
            priors = named or priors
            valid = valid and all(root_repos.get(p) == {my_repo} for p in priors)
        if not valid:
            _taint_supersession_refs()
            continue
        if named:
            pending_named.append((my_root, named, claimed_roots))
            continue
        for prior in priors:
            superseded_by.setdefault(prior, set()).add(my_root)

    # Ambiguous work_intent membership (e.g. a resolved root grouped with an
    # unresolved task or an unrelated root) taints those roots.
    for intent in intents:
        intent_ids = intent.get("task_ids") if isinstance(intent, dict) else None
        if not isinstance(intent_ids, list) or not intent_ids:
            continue
        intent_roots = {roots_by_id.get(node) for node in intent_ids}
        if None in intent_roots:
            tainted_roots.update(r for r in intent_roots if r is not None)
            hard_taint.update(r for r in intent_roots if r is not None)
        elif len(intent_roots) > 1:
            tainted_roots.update(intent_roots)
            hard_taint.update(intent_roots)
    if merge_scope is not None:
        merge_scope.update(tainted=hard_taint, claims=claims_on)

    # A later stamp or ambiguous intent can taint an earlier claim. Withhold
    # all edges from that stamp without tainting the valid replacement (#1537).
    for successor, named, claimed_roots in pending_named:
        if claimed_roots.isdisjoint(tainted_roots):
            for prior in named:
                superseded_by.setdefault(prior, set()).add(successor)

    # Compute per-root landed candidates.
    candidates = {}
    for root, members in members_by_root.items():
        if root in tainted_roots:
            continue
        repos = root_repos.get(root, set())
        if len(repos) != 1:
            continue
        lineage_repo = next(iter(repos))
        member_ids = {r["task_id"] for r, _ in members}
        pr_by_id = {r["task_id"]: row_meta[r["task_id"]][4] for r, _ in members}
        distinct_prs = {p for p in pr_by_id.values() if p is not None}
        if not distinct_prs:
            continue

        # Build verified ancestor sets inside this root's DAG and condense to
        # the PR precedence graph to identify the unique authoritative PR.
        ancestors = {}

        def _get_ancestors(node_id):
            if node_id in ancestors:
                return ancestors[node_id]
            anc = set()
            for parent_id in edges.get(node_id, ()):
                if parent_id in member_ids:
                    anc.add(parent_id)
                    anc |= _get_ancestors(parent_id)
            ancestors[node_id] = anc
            return anc

        for tid in member_ids:
            _get_ancestors(tid)

        pr_edges = {}
        for tid, p_u in pr_by_id.items():
            if p_u is None:
                continue
            for anc_id in ancestors[tid]:
                p_a = pr_by_id.get(anc_id)
                if p_a is not None and p_a != p_u:
                    pr_edges.setdefault(p_a, set()).add(p_u)
        if _has_directed_cycle(distinct_prs, pr_edges):
            continue
        sink_prs = {p for p in distinct_prs if not pr_edges.get(p)}
        if len(sink_prs) != 1:
            continue
        latest_pr = next(iter(sink_prs))

        # Also check external rows outside this root sharing (lineage_repo, latest_pr).
        external = []
        disqualified = False
        for ext_id in rows_by_pr.get(latest_pr, ()):
            if ext_id in member_ids:
                continue
            ext_row, _, ext_repo, ext_repo_err, _, ext_pr_err = row_meta[ext_id]
            if ext_repo is not None and ext_repo != lineage_repo:
                continue
            if roots_by_id.get(ext_id) is None or ext_repo_err or ext_pr_err:
                disqualified = True
                break
            external.append(ext_row)
        if disqualified:
            continue

        fix = _unreviewed_fix(members, pr_by_id, latest_pr, ancestors, external)
        if fix is not None:
            # A superseding root needs its own approval to discharge prior work.
            if "cap_inherited_from" in by_id[root][1]:
                continue
            expected_sha, fix_at = fix
            candidates[root] = (lineage_repo, latest_pr, expected_sha, fix_at, False)
            continue

        # Collect pinned approve reviews explicitly bound to latest_pr.
        approves = []
        for r, c in members:
            if (r["task_type"] != "review" or r["status"] != "completed"
                    or r["verdict"] != "approve"):
                continue
            if pr_by_id[r["task_id"]] != latest_pr:
                continue
            sha = _checked_review_sha(c, expected_pr=latest_pr)
            approve_at = _terminal_result_at(r, require_posted=True)
            if sha is None or approve_at is None:
                continue
            approves.append((r, c, sha, approve_at))
        if not approves:
            continue

        approve_at = max(item[3] for item in approves)
        top_approves = [item for item in approves if item[3] == approve_at]
        top_shas = {item[2] for item in top_approves}
        if len(top_shas) != 1:
            continue
        approved_sha = next(iter(top_shas))
        top_approve_ids = {item[0]["task_id"] for item in top_approves}
        approved_ancestors = set()
        for item in top_approves:
            tid = item[0]["task_id"]
            approved_ancestors.add(tid)
            approved_ancestors |= ancestors[tid]

        disqualified = False
        for r, c in members:
            tid = r["task_id"]
            r_pr = pr_by_id[tid]
            ttype = r["task_type"]
            status = r["status"]
            if ttype == "review":
                if status in _ACTIVE_TASK_STATUSES and r_pr in (None, latest_pr):
                    disqualified = True
                    break
                if r["verdict"] in _FAILED_VERDICTS or status in _ADVERSE_TASK_STATUSES:
                    r_at = _terminal_result_at(r, require_posted=False)
                    if r_at is None or r_at >= approve_at:
                        disqualified = True
                        break
                elif status == "completed" and r_pr == latest_pr and tid not in top_approve_ids:
                    r_at = _terminal_result_at(r, require_posted=False)
                    if r_at is None or r_at >= approve_at:
                        disqualified = True
                        break
            elif ttype == "implement":
                if status in _ACTIVE_TASK_STATUSES:
                    disqualified = True
                    break
                if status != "cancelled" and tid not in approved_ancestors:
                    if r_pr in (None, latest_pr):
                        disqualified = True
                        break
                    r_at = _terminal_result_at(r, require_posted=False)
                    if r_at is None or r_at >= approve_at:
                        disqualified = True
                        break
            elif ttype == "test":
                if status == "failed" or r["verdict"] in _FAILED_VERDICTS:
                    t_at = _terminal_result_at(r, require_posted=False)
                    if t_at is None:
                        disqualified = True
                        break
                    if t_at >= approve_at:
                        # Failure-after-approval test exception applies ONLY to
                        # the approved PR and matching pinned head (if present).
                        if r_pr != latest_pr and not (r_pr is None and len(distinct_prs) == 1):
                            disqualified = True
                            break
                        t_sha, t_sha_err = _checked_test_sha(c)
                        if t_sha_err or (t_sha is not None and t_sha != approved_sha):
                            disqualified = True
                            break
        if disqualified:
            continue

        for ext_row in external:
            ext_type = ext_row["task_type"]
            ext_status = ext_row["status"]
            if ext_type in ("implement", "review") and ext_status in _ACTIVE_TASK_STATUSES:
                disqualified = True
                break
            if ext_type == "review" and (
                    ext_row["verdict"] in _FAILED_VERDICTS or ext_status in _ADVERSE_TASK_STATUSES):
                ext_at = _terminal_result_at(ext_row, require_posted=False)
                if ext_at is None or ext_at >= approve_at:
                    disqualified = True
                    break
            if ext_type == "implement" and ext_status == "completed":
                ext_at = _terminal_result_at(ext_row, require_posted=False)
                if ext_at is None or ext_at >= approve_at:
                    disqualified = True
                    break
        if disqualified:
            continue

        candidates[root] = (lineage_repo, latest_pr, approved_sha, approve_at, True)

    return roots_by_id, candidates, superseded_by, tainted_roots, root_prs


def _lineage_chain_roots(root, *, superseded_by):
    """``root`` plus all superseding descendant roots reachable from it."""
    return set() if root is None else _reachable_nodes({root}, superseded_by)


def _lineage_prs(root, *, superseded_by, root_prs):
    """All PR numbers across ``root`` and its superseding descendants."""
    prs = set()
    for node in _lineage_chain_roots(root, superseded_by=superseded_by):
        prs.update(root_prs.get(node, ()))
    return prs


# ``(_MERGED_CHAIN_FACTS, repo)`` keys the merge times read for ``repo`` inside
# the shared ``pr_states`` (#1414). Per-PR landing metadata is keyed by
# ``(repo, number)``, so it never collides.
_MERGED_CHAIN_FACTS = "merged_chain_facts"


def _merged_chain_ends_enabled():
    """Off switch of the merged-chain rule, read at each enqueue (#1414)."""
    return os.environ.get("AGENT_CREW_MERGED_CHAIN_ENDS", "1").strip() != "0"


def _is_new_root_request(context, *, seeds, bound, pr, parsed):
    """Only an unlinked root on no recorded PR may use the merged-chain rule."""
    return not (seeds or bound or context.get("technical_extra_round")
                or (pr is not None and any(
                    pr in (row["pr_number"], ctx.get("pr_number")) for row, ctx, *_ in parsed)))


def _failure_times(conn, rows):
    """When each failed correction in ``rows`` was recorded; ``None`` if unreadable."""
    failed = _failed_correction_ids(conn, rows)
    times = [_terminal_result_at(row) for row in rows if row["task_id"] in failed]
    # A cap refusal recorded after the result is part of the failed correction.
    times += [_valid_epoch(at) for at, in conn.execute(
        "SELECT at FROM task_exec_events WHERE event='successor_refused' "
        "AND json_extract(fields, '$.terminal_reason') IN (SELECT value FROM json_each(?)) "
        "AND task_id IN (SELECT value FROM json_each(?))",
        (json.dumps(_TERMINAL_PREFIXES), json.dumps(sorted(failed))))]
    return times


def _denial_root_created_at(context, *, seeds, parsed):
    """Cutoff for a linked request whose sole ancestor root was new (#1414)."""
    repo = context.get("repo")
    if not seeds or not repo or _lineage_links(context)[1]:
        return None
    # _parsed_root validates every parent edge, including cycles and self-links.
    by_id = {row["task_id"]: (row, ctx) for row, ctx, *_ in parsed
             if ctx.get("repo") == repo}
    parsed_links = {row["task_id"]: (links, error) for row, _, links, error in parsed}
    roots = {_parsed_root(by_id, node, parsed_links=parsed_links) for node in seeds}
    if None in roots or len(roots) != 1:
        return None
    root = roots.pop()
    row, ctx = by_id[root]
    created = _valid_epoch(row["created_at"])
    pr, conflict = _checked_row_pr(row, ctx)
    if (not created or conflict or row["task_type"] != "implement"
            or "technical_extra_round" in ctx):
        return None
    # The result can add a PR to the root. Only prior use precludes a new
    # root. Treat an unknown or tied creation time as possible prior use.
    prior = (entry for entry in parsed if entry[0]["task_id"] != root
             and (_valid_epoch(entry[0]["created_at"]) or 0) <= created)
    if _is_new_root_request(ctx, seeds=(), bound=(), pr=pr, parsed=prior):
        return created
    return None


def _merged_chain(root, *, conn, by_id, root_prs, retire_index, merge_scope, target_repo,
                  denied_at=()):
    """``(prs, last_failed_at)`` of ``root``'s chain if merges could end it (#1414).

    ``denied_at`` holds the times of a denied receipt the merge must also beat;
    with one, a chain without any failed correction can end too.

    ``None`` when the local rows already keep the chain counted: tainted,
    cyclic, active, another or unknown repo, no PR, or a failure without a
    usable time. The chain follows every claimed successor, proven or not, so
    an unproven declaration can only add PRs that must also be merged.
    """
    graph = dict(retire_index["stamped_successors"])
    for prior, claimants in merge_scope["claims"].items():
        graph[prior] = graph.get(prior, set()) | claimants
    if root is None or not _superseding_leaves(
            root, superseded_by=graph, tainted_roots=merge_scope["tainted"]):
        return None
    chain = _lineage_chain_roots(root, superseded_by=graph)
    if any(retire_index["root_repos"].get(node) != {target_repo} for node in chain):
        return None
    prs = _lineage_prs(root, superseded_by=graph, root_prs=root_prs)
    if not prs:
        return None
    scope = set()
    for node in chain:
        snap = _root_activity_snapshot(
            conn, node, lineage_repo=target_repo, prs=prs, retire_index=retire_index)
        if snap["has_active"] or snap["has_broken"]:
            return None
        scope |= snap["scope_ids"]
    times = _failure_times(conn, [by_id[node][0] for node in scope])
    times += denied_at
    if not times or None in times:
        return None
    return frozenset(prs), max(times)


def _ended_by_merge(chain, merged_at):
    """True iff every PR of ``chain`` merged, the last one after every failure."""
    if chain is None or not merged_at:
        return False
    prs, last_failed_at = chain
    merges = [merged_at.get(number) for number in prs]
    return None not in merges and max(merges) > last_failed_at


def _denials_ended_by_merge(conn, parsed, denied, *, project, target_repo, merged_at):
    """The ``denied`` task ids whose own chain merged after the denial (#1414)."""
    intents = [{**dict(row), 'task_ids': json.loads(row['task_ids'])} for row in conn.execute(
        'SELECT * FROM work_intents WHERE project=?', (project,))]
    by_id = {row['task_id']: (row, ctx) for row, ctx, *_ in parsed}
    merge_scope = {}
    roots_by_id, _, _, _, root_prs = _build_landed_index(
        by_id, parsed, intents=intents, landing_conn=conn, merge_scope=merge_scope)
    # Older rows store the repo as a git remote; it is the same repo.
    retire_index = _root_retirement_index(parsed, roots_by_id, slugs=True)
    return {node for node, times in denied.items() if _ended_by_merge(_merged_chain(
        roots_by_id.get(node), conn=conn, by_id=by_id, root_prs=root_prs,
        retire_index=retire_index, merge_scope=merge_scope, target_repo=target_repo,
        denied_at=times), merged_at)}


def _recovered_stash(db, repo, head, task, stash):
    """Prove a dispatcher stash was committed intact in the approved source.

    Match a single-parent commit on the same base by path, mode and blob IDs,
    including the stash's separate untracked tree. No checkout or index writes.
    """
    from agent_crew.github import get_repo

    def git(*args):
        return subprocess.check_output(
            ["git", "--no-replace-objects", *args], cwd=path,
            stderr=subprocess.DEVNULL, timeout=5, text=True)

    def changes(*refs):
        return set(git("diff-tree", "--no-commit-id", "--no-renames", "--no-abbrev",
                       "-r", "--root", *refs).splitlines())

    try:
        with open(os.path.join(os.path.dirname(db), "state.json")) as stream:
            state = json.load(stream)
        path = state["repo_path"]
        if not path or not db or not os.path.samefile(state["db"], db) or get_repo(path) != repo:
            return False
        parents, subject = git("show", "-s", "--format=%P%n%s", stash).splitlines()
        parents = parents.split()
        if len(parents) not in (2, 3) or not subject.endswith(": agent_crew wip " + task):
            return False
        base = parents[0]
        saved = changes(base, stash)
        if len(parents) == 3:
            saved.update(changes(parents[2]))
        history = git("rev-list", "--parents", "--ancestry-path", "--max-count=256",
                      base + ".." + head)
        children = [parts[0] for line in history.splitlines()
                    if (parts := line.split())[1:] == [base]]
        return bool(saved and len(children) == 1 and changes(base, children[0]) == saved)
    except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError):
        return False


def _saved_work(conn, failed, successor, by_id, roots_by_id):
    """Require affirmative work evidence for a failed leaf, never infer a retry."""
    row, ctx = by_id[failed]
    later, _ = by_id[successor]
    at = _terminal_result_at(row, require_posted=True)
    created = _valid_epoch(later["created_at"])
    if (not at or not created or at >= created or row["status"] != "failed"
            or row["task_type"] != "implement" or _checked_row_pr(row, ctx) != (None, False)
            or ctx.get("result_artifact") or any(ctx.get(k) for k in _COMMIT_KEYS)
            or any(root == failed and tid != failed for tid, root in roots_by_id.items())):
        return None
    record = conn.execute("SELECT error_info FROM tasks WHERE task_id=?", (failed,)).fetchone()
    info = _parse_context(record[0]) if record else {}
    if info.get("reason") == "wip_restore_conflict" and info.get("final") is True:
        return _norm_sha(info.get("wip_stash"))
    return None


class _LandingCheck(NamedTuple):
    repo: str
    pr: int
    expected_sha: str | None
    evidence_at: float
    row_at: float
    row_type: str
    blocking_sha: str
    saved_work: tuple

    def comparisons(self, head):
        """Prove both pins through the verified source, including a squash.

        A downstream merge of two unrelated branches cannot show that the
        reviewed disposition itself included the blocking commit.
        """
        disposition = self.expected_sha or head
        return {(ancestor, descendant) for ancestor, descendant in (
            (self.blocking_sha, disposition), (disposition, head), (self.blocking_sha, head)
        ) if ancestor != descendant}


def _landing_checks(root, row, *, superseded_by, tainted_roots, **index):
    """Alternative check lists, any one of which proves ``row``'s lineage landed.

    The superseding leaves stand in for a replaced root. A superseded root can
    also qualify by its own landing, which a later declaration cannot undo (#1495).
    A tainted, cyclic or too deep supersession graph is no evidence on any route.
    """
    if root is None or root in tainted_roots:
        return []
    leaves = _superseding_leaves(root, superseded_by=superseded_by, tainted_roots=tainted_roots)
    if not leaves:
        return []
    routes = [leaves]
    if root in superseded_by:
        routes.append({root})
    checks = (_leaf_checks(root, row, leaves, **index) for leaves in routes)
    return [found for found in checks if found]


def _superseding_leaves(root, *, superseded_by, tainted_roots):
    """Final replacements of ``root``; ``None`` if tainted, cyclic or too deep."""
    if root not in superseded_by:
        leaves = {root}
    else:
        active, finished, leaves = set(), {}, set()
        stack = [(root, False)]
        while stack:
            node, leaving = stack.pop()
            if leaving:
                active.remove(node)
                finished[node] = 1 + max((finished[c] for c in superseded_by.get(node, ())), default=0)
                if finished[node] > 256:
                    return None
                continue
            if node in active or node in tainted_roots or len(active) >= 256:
                return None
            if node in finished:
                continue
            active.add(node)
            stack.append((node, True))
            children = superseded_by.get(node)
            if children:
                stack.extend((child, False) for child in children)
            else:
                leaves.add(node)
    return leaves


def _leaf_checks(root, row, leaves, *, conn, by_id, roots_by_id, candidates, target_repo):
    """Checks required for ``leaves`` to prove ``row`` landed, else ``None``.

    Returns ``None`` for a missing result timestamp, no strictly later approval
    or completed fix on the authoritative PR, or a cross-repo mismatch.
    """
    row_at = _terminal_result_at(row, require_posted=False)
    if row_at is None:
        return None
    ctx = by_id[row["task_id"]][1]
    if row["task_type"] == "review":
        blocking_sha = _checked_review_sha(ctx, expected_pr=_checked_row_pr(row, ctx)[0])
    else:
        blocking_sha, _ = _checked_test_sha(ctx)
    if not blocking_sha:
        return None
    required = []
    saved_work = []
    proven = leaves & candidates.keys()
    for failed in sorted(leaves - proven):
        if len(proven) != 1 or failed == root:
            return None
        stash = _saved_work(conn, failed, next(iter(proven)), by_id, roots_by_id)
        if not stash:
            return None
        saved_work.append((failed, stash))
    for leaf in sorted(proven):
        cand = candidates[leaf]
        leaf_repo, leaf_pr, expected_sha, evidence_at, approved = cand
        if target_repo and leaf_repo != target_repo:
            return None
        if not approved or row["task_type"] != "test":
            if evidence_at <= row_at:
                return None
        elif row_at >= evidence_at and root != leaf:
            return None
        required.append(_LandingCheck(leaf_repo, leaf_pr, expected_sha, evidence_at,
                                      row_at, row["task_type"], blocking_sha, tuple(saved_work)))
    return required


def _is_landed_with_metadata(checks, pr_states, branch):
    """Recheck the exact evidence prefetched outside the write transaction."""
    if not checks or not pr_states:
        return False
    for check in checks:
        raw = pr_states.get((check.repo, check.pr))
        meta = _normalize_pr_metadata(raw)
        if meta["state"] not in ("merged", "closed") or raw.get("base_branch") != branch:
            return False
        if not meta["head_sha"] or (meta["state"] == "closed" and check.expected_sha != meta["head_sha"]):
            return False
        if check.row_at >= check.evidence_at and check.expected_sha != meta["head_sha"]:
            return False
        if not check.comparisons(meta["head_sha"]).issubset(raw.get("comparisons", ())):
            return False
        if not set(check.saved_work).issubset(raw.get("recovered", ())):
            return False
        merged_at = _valid_epoch(raw.get("landed_at"))
        if merged_at is None or merged_at <= check.evidence_at:
            return False
        if check.row_type == "test" and check.row_at >= check.evidence_at:
            if merged_at < check.row_at:
                return False
        elif merged_at <= check.row_at:
            return False
    return True


def _lineage_can_land(parsed, node):
    """Whether ``node``'s lineage, including roots superseding it, has landing evidence."""
    members, error = _resolved_chain(parsed, {node}, validate_cycles=False)
    if error:
        return True
    lineage = {row["task_id"] for row, _ in members}
    prs = {row["pr_number"] for row, _ in members} - {None}
    grown = True
    while grown:
        grown = False
        for row, ctx, *_ in parsed:
            inherited = ctx.get("cap_inherited_from")
            if row["task_id"] in lineage or not isinstance(inherited, dict):
                continue
            priors, prior_prs = inherited.get("root_task_ids"), inherited.get("pr_numbers")
            if ((isinstance(priors, list) and lineage & {p for p in priors if isinstance(p, str)})
                    or (isinstance(prior_prs, list)
                        and prs & {p for p in prior_prs if type(p) is int})):
                more, error = _resolved_chain(parsed, {row["task_id"]}, validate_cycles=False)
                if error:
                    return True
                lineage.update(r["task_id"] for r, _ in more)
                prs.update(r["pr_number"] for r, _ in more if r["pr_number"] is not None)
                grown = True
    return any(
        row["task_id"] in lineage and row["status"] == "completed" and (
            (row["task_type"] == "implement"
             and (row["pr_number"] is not None or ctx.get("pr_number") is not None))
            or (row["task_type"] == "review" and row["verdict"] == "approve"))
        for row, ctx, *_ in parsed)


def _failed_correction_ids(conn, rows):
    """Batch only the rows in scope. Legacy caps already require request_changes."""
    failed = set()
    remaining = []
    for row in rows:
        if (row["task_type"] in ("review", "test")
                and (row["verdict"] == "request_changes" or row["status"] == "failed")):
            failed.add(row["task_id"])
        else:
            remaining.append(row["task_id"])
    failed.update(durable_cap_refusals(conn, remaining))
    return failed


def _landed_prefetch_needed(conn, parsed, *, task_id, pr, seeds, bound, target, target_ids,
                            merged_chains=False, approved_prs=frozenset()):
    """Cheap superset of the rows the landed pre-fetch could act on (#1092, #1236).

    Building the landed index re-parses every lineage context, so it runs only
    when a failed, request_changes or cap-refused row outside the admitted
    request's own chain and PR shares its target directly or through a recorded
    intent, and that row's lineage holds a completed PR-bound implement or an approval.
    ``merged_chains`` drops that last condition: a merge can end any chain (#1414).
    So does a row on one of ``approved_prs``, whose approval may be another root (#1543).
    """
    if not all(target):
        return False
    resolved, error = _resolved_chain(parsed, seeds | bound)
    if error:
        return False
    own = {row["task_id"] for row, _ in resolved}
    target_members = set()
    if target_ids:
        members, _ = _resolved_chain(parsed, target_ids, validate_cycles=False)
        target_members = {row["task_id"] for row, _ in members}
    eligible = []
    for row, ctx, *_ in parsed:
        if row["task_id"] in own or row["task_id"] == task_id:
            continue
        if row["task_id"] not in target_members and target != (
                ctx.get("repo"), ctx.get("issue", ctx.get("issue_number"))):
            continue
        if pr is not None and (row["pr_number"] == pr or _checked_row_pr(row, ctx)[0] == pr):
            continue
        eligible.append((row, merged_chains or _checked_row_pr(row, ctx)[0] in approved_prs))
    failed = _failed_correction_ids(conn, (row for row, _ in eligible))
    return any(row["task_id"] in failed
               and (can_end or _lineage_can_land(parsed, row["task_id"]))
               for row, can_end in eligible)


#: Seconds within which one enqueue may start the extra reads of #1543.
_REPLACED_INTEGRATION_READ_S = 30.0


def _replaced_integration_lands_enabled():
    """Off switch of the replaced-integration rule, read at each enqueue (#1543)."""
    return os.environ.get("AGENT_CREW_REPLACED_INTEGRATION_LANDS", "1").strip() != "0"


def _final_approval(conn, parsed, repo, pr):
    """``(sha, at)`` of the approval that closes the crew record of ``pr``, or ``None``.

    Judged on every stored row of the PR, since each review of an integration
    is usually its own root. The last review must approve, later than every
    refusal and failed test, with no implement or review still active.
    """
    from agent_crew.github import _repo_slug

    slug = _repo_slug(repo)
    rows = []
    for row, ctx, *_ in parsed:
        if pr not in (row["pr_number"], ctx.get("pr_number")):
            continue
        stated = ctx.get("repo")
        other = _repo_slug(stated) if isinstance(stated, str) else None
        if other and other != slug:
            continue
        if _checked_row_pr(row, ctx)[1] or (
                row["task_type"] in ("implement", "review")
                and row["status"] in _ACTIVE_TASK_STATUSES):
            return None
        rows.append((row, ctx, other))
    reviews = [(_terminal_result_at(row), row, ctx, other) for row, ctx, other in rows
               if row["task_type"] == "review" and row["status"] != "cancelled"]
    if not slug or not reviews or any(at is None for at, *_ in reviews):
        return None
    last = max(at for at, *_ in reviews)
    shas = {_checked_review_sha(ctx, expected_pr=pr)
            if (other == slug and row["status"] == "completed" and row["verdict"] == "approve"
                and _terminal_result_at(row, require_posted=True) is not None) else None
            for at, row, ctx, other in reviews if at == last}
    if len(shas) != 1 or None in shas:
        return None
    failures = _failure_times(conn, [row for row, *_ in rows])
    if any(at is None or at >= last for at in failures):
        return None
    return shas.pop(), last


def _replaced_integration_landed(conn, parsed, pr_states, repo, pr, branch):
    """Whether a later integration landed the approved work of closed ``pr`` (#1543).

    Reads only the facts already in ``pr_states``; the rows are judged anew.
    """
    meta = pr_states.get((repo, pr)) or {}
    at = _valid_epoch(meta.get("replaced_at"))
    if at is None or meta.get("base_branch") != branch:
        return False
    approval = _final_approval(conn, parsed, repo, pr)
    return approval is not None and approval[0] == meta["head_sha"] and approval[1] < at


def _row_replaced(conn, parsed, pr_states, row, ctx, repo, branch):
    """Whether failed ``row`` belongs to a replaced integration that landed (#1543)."""
    if not pr_states or ctx.get("repo") != repo:
        return False
    pr = _checked_row_pr(row, ctx)[0]
    return pr is not None and _replaced_integration_landed(
        conn, parsed, pr_states, repo, pr, branch)


def _read_replacement_slots(conn, parsed, context, declared, pr_states, *, tips, deadline):
    """Prefetch the landing of the PRs that the counted replacement roots name (#1543)."""
    if not declared:
        return
    repo, branch = context.get("repo"), context.get("base_branch", "main")
    by_id = {row["task_id"]: (row, ctx) for row, ctx, *_ in parsed}
    nodes, replacements, _ = _replacement_graph(by_id, declared, context)
    numbers = {n for node in nodes & replacements for n in _slot_prs(by_id[node][1], repo)}
    for number in sorted(numbers):
        if time.monotonic() >= deadline:
            return
        approved = _final_approval(conn, parsed, repo, number)
        _landing_metadata(pr_states, repo, number, branch, tips=tips,
                          deadline=deadline if approved else None)


def _landing_metadata(pr_states, repo, pr, branch, *, tips, deadline=None):
    """Share verified PR facts across landing checks. With no tips, read only the cache.

    With a ``deadline``, also read whether a closed integration was replaced (#1543).
    """
    from agent_crew.github import (
        landing_base_tip, replaced_integration_at, verified_landing_at,
    )

    key = (repo, pr)
    meta = pr_states.get(key)
    if meta is not None and meta.get("base_branch") == branch:
        return meta
    if tips is None:
        return {}
    meta = pr_states[key] = _lookup_pr_metadata(repo, pr)
    meta["base_branch"] = branch
    if meta["head_sha"] and meta["state"] in ("merged", "closed"):
        if repo not in tips:
            tips[repo] = landing_base_tip(repo, branch)
        meta["landed_at"] = verified_landing_at(repo, pr, meta, branch, tips[repo])
        if deadline is not None and not meta["landed_at"]:
            meta["replaced_at"] = replaced_integration_at(
                repo, pr, meta, branch, tips[repo], deadline=deadline)
    meta.pop("pull", None)
    return meta


def read_landed_pr_states(conn, parsed, *, project, context, task_id, pr,
                          work_intent=None, inherited_roots=(), pr_states=None,
                          receipt_reads=None):
    """Fetch PR merge metadata for candidate landed lineages before entering the write lock.

    Populates ``pr_states[(repo, pr_number)]`` using
    :func:`agent_crew.github.pr_landing_metadata`. Must never be called inside a
    write lock. Unknown/failed lookups stay ``state="unknown"`` so
    :func:`_intent_lineage` fails closed.
    """
    if pr_states is None:
        pr_states = {}
    branch = context.get("base_branch", "main")
    tips = {}
    approved_prs = set()
    if parsed and _replaced_integration_lands_enabled():
        deadline = time.monotonic() + _REPLACED_INTEGRATION_READ_S
        approved_prs = {_checked_row_pr(row, ctx)[0] for row, ctx, *_ in parsed
                        if row["task_type"] == "review" and row["status"] == "completed"
                        and row["verdict"] == "approve"} - {None}
        _read_replacement_slots(conn, parsed, context, inherited_roots, pr_states,
                                tips=tips, deadline=deadline)
    merged_chains = _merged_chain_ends_enabled()
    if not parsed or not merged_chains and not any(
        row["status"] == "completed" and (
            row["task_type"] == "implement"
            or (row["task_type"] == "review" and row["verdict"] == "approve"))
        for row, *_ in parsed
    ):
        return pr_states
    intents = []
    for row in conn.execute('SELECT * FROM work_intents WHERE project=?', (project,)):
        intent = dict(row)
        try:
            ids = json.loads(intent['task_ids'])
        except (TypeError, ValueError):
            return pr_states
        if not isinstance(ids, list) or any(not isinstance(node, str) or not node for node in ids):
            return pr_states
        intent['task_ids'] = ids
        intents.append(intent)
    op = context.get('external_operation_id')
    admitted = next((item for item in intents if item['external_operation_id'] == op), None)
    if work_intent is not None:
        admitted = {**work_intent, 'task_ids': []}
    linked, _ = _lineage_links(context)
    if admitted is None and linked:
        matches = [item for item in intents if set(item['task_ids']) & linked]
        if len(matches) == 1:
            admitted = matches[0]
    bound = set(admitted['task_ids']) if admitted else set()
    target = ((admitted.get('target_repo') or admitted.get('repo'),
               admitted.get('target_issue') or admitted.get('issue')) if admitted else
              (context.get('repo'), context.get('issue', context.get('issue_number'))))
    target_ids = set()
    for intent in intents:
        recorded_target = (intent.get('target_repo') or intent.get('repo'),
                           intent.get('target_issue') or intent.get('issue'))
        if recorded_target == target:
            target_ids.update(intent['task_ids'])
    parents = linked - {task_id}
    seeds = parents | set(inherited_roots)
    # Linked requests can use merge facts only for receipts. Their failed
    # corrections still go through the usual work-intent landing checks.
    cutoff = (_denial_root_created_at(context, seeds=parents, parsed=parsed)
              if merged_chains else None)
    merged_chains = merged_chains and _is_new_root_request(
        context, seeds=parents, bound=bound, pr=pr, parsed=parsed)
    denied = {}
    if (merged_chains or cutoff) and target[0]:
        issue = context.get('issue', context.get('issue_number'))
        *_, denied = _receipt_verdicts(conn, _authority_rows(
            parsed, pr=pr, issue=issue if type(issue) is int and issue > 0 else None,
            links=linked), receipt_reads)
        if cutoff:
            # No lookup for a receipt first denied after the root. Admission
            # checks every version against the last merge, even on a retry.
            denied = {node: times for node, times in denied.items()
                      if any(at is not None and at < cutoff for at in times)}
    if not denied and not _landed_prefetch_needed(
            conn, parsed, task_id=task_id, pr=pr, seeds=seeds, bound=bound, target=target,
            target_ids=target_ids, merged_chains=merged_chains, approved_prs=approved_prs):
        return pr_states
    by_id = {row['task_id']: (row, ctx) for row, ctx, *_ in parsed}
    merge_scope = {}
    roots_by_id, candidates, superseded_by, tainted_roots, root_prs = _build_landed_index(
        by_id, parsed, intents=intents, landing_conn=conn, merge_scope=merge_scope)
    if not candidates and not merged_chains and not approved_prs and not denied:
        return pr_states
    bound_roots = {roots_by_id.get(node) for node in bound}
    if bound and (None in bound_roots or len(bound_roots) != 1):
        return pr_states
    target_roots = {roots_by_id.get(node) for node in target_ids} - {None}
    resolved, error = _resolved_chain(parsed, seeds | bound_roots)
    if error:
        return pr_states
    resolved_ids = {row['task_id'] for row, _ in resolved}
    resolved_roots = {roots_by_id.get(node) for node in resolved_ids} - {None}
    retired_records = None
    retire_index = _root_retirement_index(parsed, roots_by_id)
    stamped = retire_index["stamped_successors"]
    retired_check_cache = {}
    blocking = []
    eligible = []
    for row, ctx, *_ in parsed:
        same_target = bool(target[0] and target[1] and target == (
            ctx.get('repo'), ctx.get('issue', ctx.get('issue_number'))))
        same_pr = pr is not None and row['pr_number'] == pr
        row_root = roots_by_id.get(row['task_id'])
        in_target_roots = row_root in target_roots
        in_bound = row['task_id'] in bound
        if not (same_target or same_pr or in_target_roots or in_bound):
            continue
        row_pr, _ = _checked_row_pr(row, ctx)
        chain_roots = _lineage_chain_roots(row_root, superseded_by=stamped)
        bound_by_pr = pr is not None and (
            same_pr or row_pr == pr
            or pr in _lineage_prs(row_root, superseded_by=stamped, root_prs=root_prs))
        if (bound_by_pr or in_bound or bool(chain_roots & bound_roots)
                or row['task_id'] in resolved_ids or bool(chain_roots & resolved_roots)):
            continue
        eligible.append(row)
    failed = _failed_correction_ids(conn, eligible)
    for row in eligible:
        if row['task_id'] not in failed:
            continue
        row_root = roots_by_id.get(row['task_id'])
        if retired_records is None:
            retired_records = _retired_lineage_records(conn, project=project)
        if retired_records:
            if row_root not in retired_check_cache:
                retired_check_cache[row_root] = _is_retired_root(
                    row_root, conn=conn, retired_records=retired_records,
                    superseded_by=stamped, tainted_roots=tainted_roots,
                    root_prs=root_prs, retire_index=retire_index,
                    target_repo=target[0],
                )
            if retired_check_cache[row_root]:
                continue
        blocking.append((row_root, row))

    from agent_crew.github import commit_contains, merged_pr_times
    if merged_chains or denied:
        denial_index = denied and _root_retirement_index(parsed, roots_by_id, slugs=True)

        def chain_of(root, denied_at=()):
            return _merged_chain(
                root, conn=conn, by_id=by_id, root_prs=root_prs,
                retire_index=denial_index if denied_at else retire_index,
                merge_scope=merge_scope, target_repo=target[0], denied_at=denied_at)

        chains = {root: chain_of(root) for root, _ in blocking} if merged_chains else {}
        ended = [*chains.values(), *(chain_of(roots_by_id.get(node), times)
                                     for node, times in denied.items())]
        numbers = {number for chain in ended if chain for number in chain[0]}
        # Read once per enqueue: a later attempt never waits on GitHub again,
        # and a PR that only it needs stays unread, so its chain is counted.
        facts = (_MERGED_CHAIN_FACTS, target[0])
        if numbers and facts not in pr_states:
            pr_states[facts] = merged_pr_times(target[0], numbers)
        if merged_chains:
            merged_at = pr_states.get(facts)
            blocking = [(root, row) for root, row in blocking
                        if not _ended_by_merge(chains[root], merged_at)]
    routes = [_landing_checks(
        root, row, conn=conn, by_id=by_id, roots_by_id=roots_by_id, candidates=candidates,
        superseded_by=superseded_by, tainted_roots=tainted_roots,
        target_repo=target[0]) for root, row in blocking]
    if approved_prs:
        row_prs = [_checked_row_pr(*by_id[row["task_id"]])[0] for _, row in blocking]
        approved = {number for number in approved_prs.intersection(row_prs)
                    if _final_approval(conn, parsed, target[0], number)}
        # Nothing read here can clear a root with a failure that is sure to block.
        stuck = {root for (root, _), number, options in zip(blocking, row_prs, routes)
                 if not options and number not in approved}
        for number in sorted({number for (root, _), number in zip(blocking, row_prs)
                              if number in approved and root not in stuck}):
            if time.monotonic() >= deadline:
                break
            _landing_metadata(pr_states, target[0], number, branch, tips=tips, deadline=deadline)
        routes = [options for (_, row), options in zip(blocking, routes) if not _row_replaced(
            conn, parsed, pr_states, *by_id[row["task_id"]], target[0], branch)]
    # A row's next route is read only when its earlier one did not prove landing.
    while routes:
        needed = {}
        for options in routes:
            for check in options[0] if options else ():
                needed.setdefault((check.repo, check.pr), []).append(check)
        for (repo, pr_num), checks in sorted(needed.items()):
            meta = _landing_metadata(pr_states, repo, pr_num, branch, tips=tips)
            if not meta.get("landed_at"):
                continue
            head = meta["head_sha"]
            # Another route may need more evidence from a PR that was already read.
            tried = meta.setdefault("tried", set())
            work = {item for check in checks for item in check.saved_work} - tried
            if work:
                db = conn.execute("PRAGMA database_list").fetchone()[2]
                meta.setdefault("recovered", set()).update(
                    item for item in work if _recovered_stash(db, repo, head, *item))
            pairs = {pair for check in checks for pair in check.comparisons(head)} - tried
            meta.setdefault("comparisons", set()).update(
                (a, b) for a, b in pairs if commit_contains(repo, b, a))
            tried |= work | pairs
        routes = [options[1:] for options in routes if len(options) > 1
                  and not _is_landed_with_metadata(options[0], pr_states, branch)]
    return pr_states


def _intent_lineage(conn, parsed, *, project, context, task_id, pr, work_intent=None,
                    admitted_receipt=None, verify_receipt=None, inherited_roots=(),
                    pr_states=None):
    """Resolve the admitted operation's lineage before the cap gate runs (rev3 L1).

    Independence from a failed or exhausted correction is resolved from the
    admitted authority -- the ``work_intents`` row the request is bound to and
    the target scope its receipts record -- never from the ids the caller
    carries (``prev_task_id``, ``pr_number``, branch):

    - bound to the same intent as a failed correction (also through
      ``_bind_work_intent_on`` with every optional link omitted): the existing
      lineage, its cap history applies -- (a), (b);
    - a different intent whose recorded scope is disjoint from the failed
      correction's recorded scope: an independent root -- (c);
    - an intent that cannot establish both, no intent where the failed
      correction has one, or no admitted intent on either side:
      ``UNKNOWN_LINEAGE`` -- (d). Never silently a root (rev3.1 D1,
      c7668082644 / c7668691181): with nothing admitted to compare,
      independence is unproven, and unproven independence must not open the
      cap-bypass path a fresh root would be.

    Only stored edges that actually resolve into the failed chain (the
    positive resolved-chain branch above) admit an unbound request, and an
    unbound request on the PR of the one failed correction is bound to that
    lineage for the cap gate (a binding, never a root). Distinct scope means
    a COMPLETE, nonempty, comparable recorded scope for the candidate and for
    every member of every relevant failed root, under distinct resolved intent
    ids: a member whose receipt records no comparable scope is unknown, and
    unknown is never erased by another member's known keys. A subset or any
    overlap is the same lineage.

    #1092: a same-target failure resolved by a later pinned approval or
    uncontested fix and verified merge does not block an unbound new root.
    ``pr_states`` is pre-fetched outside the write lock via
    :func:`read_landed_pr_states`; unknown, unmerged, mismatched, or
    ambiguous state fails closed (stays counted as failed).

    #1543: a failure on a closed integration whose approved work landed in a
    later one does not block either.

    #1414: a new root also skips a failure whose whole chain ended in merged
    PRs, the last merge being later than every failure of that chain. The
    receipt probe of :func:`admit_lineage_extra_round` ends an owner denial on
    a finished row of such a chain the same way.
    """
    by_id = {row['task_id']: (row, ctx) for row, ctx, *_ in parsed}
    intents = [dict(row) for row in conn.execute(
        'SELECT * FROM work_intents WHERE project=?', (project,))]
    for intent in intents:
        try:
            ids = json.loads(intent['task_ids'])
        except (TypeError, ValueError) as exc:
            raise LineageHumanGateError(task_id, 'UNKNOWN_LINEAGE:work_intent_binding') from exc
        if not isinstance(ids, list) or any(not isinstance(node, str) or not node for node in ids):
            raise LineageHumanGateError(task_id, 'UNKNOWN_LINEAGE:work_intent_binding')
        intent['task_ids'] = ids
    op = context.get('external_operation_id')
    admitted = next((item for item in intents if item['external_operation_id'] == op), None)
    if work_intent is not None:
        admitted = {**work_intent, 'task_ids': []}
    linked, _ = _lineage_links(context)
    if admitted is None and linked:
        matches = [item for item in intents if set(item['task_ids']) & linked]
        if len(matches) == 1:
            admitted = matches[0]
    bound = set(admitted['task_ids']) if admitted else set()
    roots = {_parsed_root(by_id, node) for node in bound}
    if bound and (None in roots or len(roots) != 1):
        raise LineageHumanGateError(task_id, 'UNKNOWN_LINEAGE:work_intent_binding')
    if roots:
        root = next(iter(roots))
        explicit = {_parsed_root(by_id, node) for node in linked if node != task_id}
        if explicit - {root}:
            raise LineageHumanGateError(task_id, 'UNKNOWN_LINEAGE:conflicting_work_intent')
        context = {**context, 'lineage_root_task_id': root}

    target = ((admitted.get('target_repo') or admitted.get('repo'),
               admitted.get('target_issue') or admitted.get('issue')) if admitted else
              (context.get('repo'), context.get('issue', context.get('issue_number'))))
    target_roots = set()
    if all(target):
        for intent in intents:
            recorded_target = (intent.get('target_repo') or intent.get('repo'),
                               intent.get('target_issue') or intent.get('issue'))
            if recorded_target == target:
                target_roots.update(_parsed_root(by_id, node) for node in intent['task_ids'])
        target_roots.discard(None)
    # Root self-markers are declarations, not stored edges (as in
    # _resolved_chain): a candidate naming itself as root resolves nothing.
    seeds = {node for node in _lineage_links(context)[0] if node != task_id}
    resolved, error = _resolved_chain(parsed, seeds | set(inherited_roots))
    resolved_ids = {row['task_id'] for row, _ in resolved}
    retired_records = None
    landed_index = None
    resolved_roots = None
    retire_index = None
    retired_check_cache = {}
    merge_scope = {}
    merged_cache = {}
    replaced_lands = _replaced_integration_lands_enabled()
    merged_at = ((pr_states or {}).get((_MERGED_CHAIN_FACTS, target[0]))
                 if _is_new_root_request(context, seeds=seeds, bound=bound, pr=pr, parsed=parsed)
                 else None)
    failed = []
    eligible = []
    for row, ctx, *_ in parsed:
        same_target = target[0] and target[1] and target == (
            ctx.get('repo'), ctx.get('issue', ctx.get('issue_number')))
        same_pr = pr is not None and row['pr_number'] == pr
        in_bound = row['task_id'] in bound
        if not (same_target or same_pr
                or _parsed_root(by_id, row['task_id']) in target_roots
                or in_bound):
            continue
        eligible.append((row, ctx, same_pr, in_bound))
    failed_ids = _failed_correction_ids(conn, (row for row, *_ in eligible))
    for row, ctx, same_pr, in_bound in eligible:
        if row['task_id'] in failed_ids:
            if retired_records is None:
                retired_records = _retired_lineage_records(conn, project=project)
            can_skip_landed = bool(pr_states)
            can_skip_retired = bool(retired_records)
            if (can_skip_landed or can_skip_retired) and not error and not same_pr and not in_bound:
                if landed_index is None:
                    landed_index = _build_landed_index(
                        by_id, parsed, intents=intents, landing_conn=conn, merge_scope=merge_scope)
                    resolved_roots = {landed_index[0].get(node) for node in resolved_ids} - {None}
                    retire_index = _root_retirement_index(parsed, landed_index[0])
                    stamped = retire_index["stamped_successors"]
                roots_by_id, candidates, superseded_by, tainted_roots, root_prs = landed_index
                row_root = roots_by_id.get(row['task_id'])
                row_pr, _ = _checked_row_pr(row, ctx)
                chain_roots = _lineage_chain_roots(row_root, superseded_by=stamped)
                bound_by_pr = pr is not None and (
                    row_pr == pr
                    or pr in _lineage_prs(row_root, superseded_by=stamped, root_prs=root_prs))
                if (not bound_by_pr and not (chain_roots & roots)
                        and row['task_id'] not in resolved_ids
                        and not (chain_roots & resolved_roots)):
                    if can_skip_retired and _retired_reappeared_in_supersession(
                        row_root, retired_records=retired_records,
                        superseded_by=stamped,
                    ):
                        raise LineageHumanGateError(
                            row['task_id'], 'UNKNOWN_LINEAGE:retired_lineage_superseded')
                    if can_skip_retired:
                        if row_root not in retired_check_cache:
                            retired_check_cache[row_root] = _is_retired_root(
                                row_root, conn=conn,
                                retired_records=retired_records,
                                superseded_by=stamped,
                                tainted_roots=tainted_roots,
                                root_prs=root_prs,
                                retire_index=retire_index,
                                target_repo=target[0],
                            )
                        if retired_check_cache[row_root]:
                            continue
                    if merged_at:
                        if row_root not in merged_cache:
                            merged_cache[row_root] = _ended_by_merge(_merged_chain(
                                row_root, conn=conn, by_id=by_id, root_prs=root_prs,
                                retire_index=retire_index, merge_scope=merge_scope,
                                target_repo=target[0]), merged_at)
                        if merged_cache[row_root]:
                            continue
                    if can_skip_landed:
                        if replaced_lands and _row_replaced(
                                conn, parsed, pr_states, row, ctx, target[0],
                                context.get("base_branch", "main")):
                            continue
                        options = _landing_checks(
                            row_root, row, conn=conn, by_id=by_id, roots_by_id=roots_by_id, candidates=candidates,
                            superseded_by=superseded_by, tainted_roots=tainted_roots,
                            target_repo=target[0])
                        if any(_is_landed_with_metadata(checks, pr_states, context.get("base_branch", "main"))
                               for checks in options):
                            continue
            failed.append(row['task_id'])
    if not failed:
        return context
    if not error and resolved_ids.intersection(failed):
        return context

    # From here the request claims to be independent of a failed correction.
    failed_roots = {}
    for node in failed:
        failed_roots.setdefault(_parsed_root(by_id, node) or node, []).append(node)

    def members_of(root, nodes):
        members = {node for node in by_id if (_parsed_root(by_id, node) or node) == root}
        return members | set(nodes)

    members = {root: members_of(root, nodes) for root, nodes in failed_roots.items()}
    holders = {root: [item for item in intents if set(item['task_ids']) & members[root]]
               for root in failed_roots}
    for root in failed_roots:
        for item in holders[root]:
            members[root] |= set(item['task_ids'])
    if admitted is None:
        if error:
            # A stored edge that does not resolve (dangling reference, cycle,
            # unreadable metadata) is refused as exactly that, never read as
            # independence from the failed correction.
            raise LineageHumanGateError(next(iter(failed)), error)
        on_own_pr = {root for root, nodes in failed_roots.items()
                     if pr is not None and any(
                         node in by_id and by_id[node][0]['pr_number'] == pr for node in nodes)}
        if len(on_own_pr) == 1 and on_own_pr == set(failed_roots):
            # Every failed correction here is the one on the request's own PR:
            # the cap gate binds the request to that lineage and applies its
            # history (same-PR history never resets, #1081cr). A binding to
            # the failed lineage, not a root.
            return context
        # No admitted intent to compare against -- on this side or on both,
        # or several failed roots to choose among. Nothing here can prove
        # independence, so nothing here admits a root (rev3.1 D1-a, the
        # counterexample of c7668038759).
        raise LineageHumanGateError(next(iter(failed)), 'UNKNOWN_LINEAGE:work_intent_unresolved')

    def lineage_scope(task_ids):
        """Union of every member's recorded scope, or ``None`` when any member
        records none: a missing scope is not erased by a known one (D1)."""
        scope = set()
        for node in sorted(task_ids):
            record = by_id.get(node)
            found = _receipt_scope(
                _stored_receipt(conn, record[0]['receipt_id'] if record else None), verify_receipt)
            if found is None:
                return None
            scope |= found
        return scope

    own_scope = _receipt_scope(admitted_receipt, verify_receipt)
    bound_scope = lineage_scope(bound)
    if own_scope is None or bound_scope is None:
        raise LineageHumanGateError(next(iter(failed)), 'UNKNOWN_LINEAGE:admitted_authority_scope')
    own_scope = own_scope | bound_scope
    for root, nodes in failed_roots.items():
        if not holders[root]:
            # The failed correction has no resolved intent identity of its
            # own: "distinct intent IDs" cannot be established against it.
            raise LineageHumanGateError(nodes[0], 'UNKNOWN_LINEAGE:correction_intent_unresolved')
        if any(item['external_operation_id'] == admitted['external_operation_id']
               for item in holders[root]):
            raise LineageHumanGateError(nodes[0], 'UNKNOWN_LINEAGE:independence_unproven')
        other_scope = lineage_scope(members[root])
        if not other_scope:
            raise LineageHumanGateError(nodes[0], 'UNKNOWN_LINEAGE:correction_scope_unrecorded')
        if own_scope & other_scope:
            raise LineageHumanGateError(nodes[0], 'UNKNOWN_LINEAGE:independence_unproven')
    return context


def _has_replacement_rca(row, ctx, inherited):
    """Bind the replacement to its admission stamp, independent of the grant's PR."""
    rca = ctx.get("failure_rca")
    if row["task_type"] != "implement" or not inherited or failure_rca_refusal(rca):
        return False
    replaced = rca.get("superseded_pr")
    prior_prs = inherited.get("pr_numbers")
    return (type(replaced) is int and replaced > 0
            and isinstance(prior_prs, list) and replaced in prior_prs)


def _fresh_replacement_cap(root, by_id, inherited, pr, parsed):
    """Only an independent root on new PRs may disregard inherited usage."""
    # Grant attribution follows prev_task_id. Validate all other links too.
    if _parsed_root(by_id, root) != root:
        return False
    # The refused review or test may be the first row to record the PR.
    targets = {pr} - {None}
    for row, ctx in by_id.values():
        stored, conflict = _checked_row_pr(row, ctx)
        if conflict:
            return False
        if stored is not None:
            targets.add(stored)
    if not targets or any(p in inherited["pr_numbers"] for p in targets):
        return False
    repo = by_id[root][1].get("repo")
    # Either PR claim on an external row can establish prior use (#1081cr).
    return not any(
        other["task_id"] not in by_id and other_ctx.get("repo") == repo
        and any(type(p) is int and p in targets
                for p in (other["pr_number"], other_ctx.get("pr_number")))
        for other, other_ctx, *_ in parsed)


def _authority_rows(parsed, *, pr, issue, links):
    """Every ``(row, ctx)`` reached from the request's PR, issue and links."""
    candidates = sorted(parsed, key=lambda entry: _sqlite_desc_key(entry[0]),
                        reverse=True)
    prs, issues = {pr} - {None}, {issue} - {None}
    rows = []
    linked_ids = set(links)
    selected_ids = set()
    while True:
        added = False
        for row, ctx, row_links, _ in candidates:
            if row["task_id"] in selected_ids:
                continue
            row_issue = ctx.get("issue", ctx.get("issue_number"))
            row_pr = row["pr_number"]
            if (row_pr in prs or (type(row_issue) is int and row_issue in issues)
                    or row["task_id"] in linked_ids or row_links & linked_ids):
                rows.append((row, ctx))
                selected_ids.add(row["task_id"])
                linked_ids.update(row_links | {row["task_id"]})
                if type(row_pr) is int:
                    prs.add(row_pr)
                if type(row_issue) is int:
                    issues.add(row_issue)
                added = True
        if not added:
            break
    return rows


def _names_no_decision(authority_source):
    """True iff a receipt's ``authority_source`` is readable and names no decision."""
    try:
        source = _strict_json(authority_source)
    except (ValueError, TypeError, RecursionError):
        return False
    return isinstance(source, dict) and source.get("decision_ids") == []


def _receipt_rows(conn, ids, reads):
    """Every version of the receipts ``ids``, in one query for those not in ``reads``.

    ``reads`` lives for one admission snapshot: the merge prefetch and the gate
    ask for the same receipts, and a commit in between voids the snapshot.
    """
    reads = {} if reads is None else reads
    missing = [rid for rid in dict.fromkeys(ids) if rid not in reads]
    if missing:
        reads.update((rid, []) for rid in missing)
        for r in conn.execute(
            "SELECT receipt_id, decision, runtime_state, issued_at, authority_source, "
            "json_valid(human_gate_state) AS gate_valid, "
            "CASE WHEN json_valid(human_gate_state) THEN human_gate_state END AS gate_json "
            "FROM authorization_receipts WHERE receipt_id IN (SELECT value FROM json_each(?))",
            (json.dumps(missing),),
        ):
            reads[r["receipt_id"]].append(r)
    return [r for rid in dict.fromkeys(ids) for r in reads[rid]]


def _receipt_verdicts(conn, rows, reads=None):
    """``(open, terminal, denied)`` verdicts of the receipts of ``rows``.

    The first two map a receipt id to its refusal, for an open and for a
    finished row. ``denied`` maps each finished task held by nothing but
    denials that name no decision to the times of those denials (``None`` when
    unreadable); a later merge of its chain can end them (#1414).
    """
    from agent_crew.github import _parse_github_iso_timestamp

    # human_gate_state is TEXT NOT NULL with no JSON CHECK, so the batch must
    # not json_extract a row the ordered loop may never reach: classify each
    # receipt version here and let the caller's loop raise the first refusal it meets.
    # #1428: a receipt holds only while its owner gate is still live:
    # human_gate_state PENDING/DENIED (JSON string or object), runtime_state
    # HOLD/STOP/PARK, or decision='HUMAN_GATE' on a non-terminal row. A
    # terminal row's HUMAN_GATE receipt clears only for unique-key
    # NOT_REQUIRED/APPROVED or a unique-key CEA GRANTED object with a valid
    # nonempty string decision_id; duplicate JSON object keys (including
    # escaped names decoding to the same key) are rejected as corrupt/held and
    # every other shape fails closed.
    open_receipt_verdicts = {}
    terminal_receipt_verdicts = {}
    denials, held = {}, set()
    ids = [str(row["receipt_id"]) for row, _ in rows if row["receipt_id"] is not None]
    for r in _receipt_rows(conn, ids, reads):
        rid = r["receipt_id"]
        gate_valid = bool(r["gate_valid"])
        parsed_gate = None
        if gate_valid:
            try:
                parsed_gate = _strict_json(r["gate_json"])
            except (ValueError, TypeError, RecursionError):
                gate_valid = False
        live_hold = (
            r["runtime_state"] in _LIVE_RUNTIME_STATES
            or (gate_valid and _is_live_human_gate_state(parsed_gate))
        )
        human_gate = r["decision"] == "HUMAN_GATE"
        # Any held version holds the receipt, as the per-row EXISTS did.
        if live_hold or human_gate:
            open_receipt_verdicts[rid] = "owner_gate:receipt"
        elif not gate_valid:
            open_receipt_verdicts.setdefault(rid, "owner_gate:receipt_corrupt")

        if live_hold:
            terminal_receipt_verdicts[rid] = "owner_gate:receipt"
        elif not gate_valid:
            terminal_receipt_verdicts.setdefault(rid, "owner_gate:receipt_corrupt")
        elif human_gate and not _is_cleared_human_gate_state(parsed_gate):
            terminal_receipt_verdicts[rid] = "owner_gate:receipt"
        # Only a plain denial can end; any other reason in any version holds.
        denial = gate_valid and parsed_gate in ("DENIED", {"state": "DENIED"})
        if denial:
            denials.setdefault(rid, []).append(_parse_github_iso_timestamp(r["issued_at"]))
        if (r["runtime_state"] in _LIVE_RUNTIME_STATES or not gate_valid
                or (not denial and _is_live_human_gate_state(parsed_gate))
                or (human_gate and not _is_cleared_human_gate_state(parsed_gate))
                or not _names_no_decision(r["authority_source"])):
            held.add(rid)
    denied = {row["task_id"]: denials[str(row["receipt_id"])] for row, _ in rows
              if row["status"] in TERMINAL_STATUSES and row["receipt_id"] is not None
              and str(row["receipt_id"]) in denials.keys() - held}
    return open_receipt_verdicts, terminal_receipt_verdicts, denied


def admit_lineage_extra_round(conn, *, project, pr_number, issue_number,
                             task_context, task_id, verified_owner=False,
                             parsed=None, record=True, comment_records=None,
                             current_pr_head=None, verify_execute_start=None,
                             admitted_receipt=None, branch=None, rebuild_facts=None,
                             pr_states=None, allow_pr_state_lookup=False, verified_snapshot=None,
                             design_prs=None, receipt_reads=None):
    """Check and record admission under the task writer's BEGIN IMMEDIATE.

    #1194: ``parsed`` is :func:`_project_rows` already read for ``project``.
    With ``record=False`` nothing is written: a refusal still raises, and an
    admitted extra round is returned for :func:`record_lineage_extra_round`,
    so the decision can be taken before the write lock and only its one row
    written under it. Only a read-only precheck may enable PR lookups.
    """
    context = task_context or {}
    grant = context.get("technical_extra_round")
    terminal_round = isinstance(grant, dict) and grant.get("grant_kind") == "terminal_cause_round"
    rebuild_round = _is_design_rebuild(context)
    tier3 = "tier3_decision_id" in context
    if (verified_owner and "replaces_task_id" not in context
            and not terminal_round and not rebuild_round and not tier3):
        return
    issue = issue_number if type(issue_number) is int and issue_number > 0 else None
    pr = pr_number if type(pr_number) is int and pr_number > 0 else None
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
    authority_rows = _authority_rows(parsed, pr=pr, issue=issue, links=incoming_links)
    if ("issue" in context and "issue_number" in context
            and context["issue"] != context["issue_number"]):
        metadata_error = "conflicting_lineage_issue"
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
    own_seeds = seeds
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
        own_seeds = fallback_ids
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
    refused_ids = set(durable_cap_refusals(conn, cap_rows))
    refused_ids.update(_legacy_lineage_end_refusals(
        conn, (row for node, (row, _) in cap_rows.items() if node not in refused_ids)))
    refused_ids.update(
        node for node, (_, ctx) in cap_rows.items()
        if isinstance(ctx.get("lineage_terminal_reason"), str)
        and ctx["lineage_terminal_reason"].startswith(_TERMINAL_PREFIXES)
    )
    # The chain joins every build of one approved design. A refused review, and
    # the extra rounds spent on it, count only against its own build (#1092).
    own_review = _own_build_filter(
        rows, {row["task_id"]: links for row, _, links, _ in parsed}, own_seeds,
        pr=pr, branch=branch, parent=context.get("prev_task_id"),
        refused_branches={r["task_id"]: r["branch"] for r in conn.execute(
            "SELECT task_id, branch FROM tasks WHERE task_id IN (SELECT value FROM json_each(?))",
            (json.dumps([row["task_id"] for row, _ in rows]),))})
    blocker = next((str(row["task_id"]) for row, _ in rows
                    if row["task_id"] in refused_ids and own_review(row["task_id"])), None)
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
    # #1194: one batched probe per table, then the same per-row order of checks:
    # the loop raises the first refusal it meets.
    open_receipt_verdicts, terminal_receipt_verdicts, denied = _receipt_verdicts(
        conn, authority_rows, receipt_reads)
    merged_at = (pr_states or {}).get((_MERGED_CHAIN_FACTS, context.get("repo")))
    ended_denials = set()
    if denied and merged_at and not _is_new_root_request(
            context, seeds=seeds, bound=(), pr=pr, parsed=parsed):
        # Recompute from this snapshot. A later or absent merge leaves a
        # missing PR, so _ended_by_merge keeps the entire denial in force.
        cutoff = _denial_root_created_at(context, seeds=seeds, parsed=parsed)
        merged_at = {number: at for number, at in merged_at.items()
                     if cutoff and _valid_epoch(at) and at < cutoff}
    if denied and merged_at:
        ended_denials = _denials_ended_by_merge(
            conn, parsed, denied, project=project, target_repo=context["repo"],
            merged_at=merged_at)
    canary_held = {r["task_id"] for r in conn.execute(
        "SELECT task_id FROM tokenomics_shadow_receipts "
        "WHERE task_id IN (SELECT value FROM json_each(?)) "
        "AND canary_applied=1 AND canary_cea_receipt_id IS NOT NULL",
        (json.dumps([row["task_id"] for row, _ in authority_rows]),),
    )}
    for row, _ in authority_rows:
        if row["receipt_id"] is not None:
            verdicts = (terminal_receipt_verdicts
                        if row["status"] in TERMINAL_STATUSES
                        else open_receipt_verdicts)
            verdict = verdicts.get(str(row["receipt_id"]))
            if verdict and row["task_id"] not in ended_denials:
                return deny(verdict)
        if row["task_id"] in canary_held:
            return deny("owner_gate:canary_HELD")
    if blocker is None and "technical_extra_round" not in context:
        return None

    if metadata_error:
        return deny(metadata_error)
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
    # (RCA finding, independent reviewer, per-task model), including after
    # the single technical grant on a #1420 replacement.
    corrective = grant.get("grant_kind") == "corrective_round"
    if (not corrective and not terminal_round and not rebuild_round
            and grant.get("grant_kind") != "technical_extra_round"):
        return deny("invalid_technical_extra_round:grant_kind")
    crew_issued = "issued_by" in grant
    if crew_issued and (
            grant.get("issued_by") != "crew" or grant.get("grant_kind") != "technical_extra_round"
            or rebuild_round or tier3 or "replaces_task_id" in grant or "replaces_task_id" in context
            or "design_reconciliation" in grant or context.get("capability_id") == "lineage_design_round"):
        return deny("invalid_technical_extra_round:issued_by")
    if tier3:
        check_tier3_round(task_id, context)
        tier3_id = context["tier3_decision_id"]
    for key, value in expected.items():
        if grant.get(key) != value:
            return deny(f"invalid_technical_extra_round:{key}")
    if (not isinstance(repo, str) or not re.fullmatch(r"[^/\s]+/[^/#\s]+", repo)
            or issue is None):
        return deny("invalid_technical_extra_round:issue")
    by_id = {row["task_id"]: (row, ctx) for row, ctx in rows}
    review_id = context.get("prev_task_id")
    predecessor = by_id.get(review_id)
    if predecessor is None:
        return deny("durable_refusal_required")
    lineage_project = predecessor[0]["project"]
    try:
        signer, = lineage_authorizers(lineage_project)
    except LineageAuthorityError as exc:
        return deny(f"invalid_technical_extra_round:authorizer:{exc}")
    if grant.get("authorizer") != signer:
        return deny("invalid_technical_extra_round:authorizer")
    if crew_issued:
        from agent_crew.limits import get_string_limit
        if get_string_limit(_db_project_dir(conn), "auto_first_extra_round") != signer:
            return deny("invalid_technical_extra_round:authorizer")

    # The landed index for independent roots deliberately excludes our own
    # chain and considers only its terminal PR. Age needs earlier PRs in that
    # chain, using the same verified facts and cache before the write lock.
    if pr_states is None:
        pr_states = {}
    tips = {} if allow_pr_state_lookup and not record else None

    def landed_other_pr(number, created):
        if not rebuild_round and (number == pr or successor_pr_identity(pr, context) != (repo, pr)):
            return False
        if rebuild_round and number == rebuild_facts["subject"]["design_pr"]:
            # A validated rebuild starts a new branch without a PR. Its
            # design landing was already verified against this base.
            facts = rebuild_facts
        else:
            facts = _landing_metadata(
                pr_states, repo, number, context.get("base_branch", "main"), tips=tips)
        landed_at = _valid_epoch(facts.get("landed_at"))
        return landed_at is not None and created <= landed_at

    if rebuild_round:
        refused_roots, reason = _design_rebuild_refusal(
            conn, parsed, context, pr=pr, branch=branch, facts=rebuild_facts)
        reason = f"{DESIGN_REBUILD_ROUND}:{reason}" if reason else _lineage_rows_refusal(
            context, shared_rows, by_id, repo=repo, issue=issue, pr=pr,
            seeds=own_seeds, landed_other_pr=landed_other_pr)
        if reason:
            return deny(reason)
        fields = {key: grant[key] for key in (*expected, "grant_kind", "authorizer")}
        admission = (refused_roots[0], {
            **fields, "failure_rca": task_failure_rca(context),
            "root_task_id": refused_roots[0], "refused_root_task_ids": refused_roots,
            "review_task_id": review_id, "admitted_task_id": task_id,
            "project": lineage_project, "design_rebuild_facts": rebuild_facts})
        if not record:
            return admission
        record_lineage_extra_round(conn, admission)
        return None
    finding = _finding_id(grant.get("finding"))
    if finding is None:
        return deny("invalid_technical_extra_round:finding")
    if crew_issued:
        reply_id = _reply_comment_id(predecessor[1].get("chatgpt_reply_comment_id"))
        if predecessor[0]["task_type"] != "review" or reply_id is None or finding != reply_id:
            return deny("invalid_technical_extra_round:finding")
        decision, reply_url = grant.get("decision"), predecessor[1].get("chatgpt_reply_url")
        if (not isinstance(decision, str) or not decision.strip() or decision != decision.strip()
                or not isinstance(reply_url, str) or decision != reply_url.strip()
                or not decision.endswith(f"issuecomment-{reply_id}") or _comment_id(decision) != reply_id):
            return deny("invalid_technical_extra_round:decision")
    # Extra attempts must not be authorized solely because a reviewer found a
    # defect: carry the first-failure causal diagnosis into the authorized fix.
    # A missing diagnosis is a typed hold, never an implicit cap reset.
    rca = grant.get("failure_rca")
    if terminal_round and isinstance(rca, dict):
        category = rca.get("category")
        if not isinstance(category, str) or category not in _RCA_CATEGORIES or category == "UNKNOWN":
            return deny("invalid_failure_rca:next_proof")
    rca_refusal = extra_round_rca_refusal(rca, finding=finding)
    if rca_refusal:
        return deny(rca_refusal)
    escalation_refusal = model_escalation_refusal(context, rca)
    if escalation_refusal:
        return deny(escalation_refusal)

    reconciliation = grant.get("design_reconciliation")
    if "design_reconciliation" in grant:
        if corrective:
            return deny("invalid_technical_extra_round:grant_kind")
        if type(reconciliation) is not int or reconciliation <= 0:
            return deny("invalid_technical_extra_round:design_reconciliation")

    if predecessor[0]["task_type"] not in ("review", "test"):
        return deny("durable_refusal_required")
    terminal = predecessor[1].get("lineage_terminal_reason")
    explicit_proof = terminal in _TERMINAL_PREFIXES and conn.execute(
        "SELECT 1 FROM task_exec_events WHERE task_id=? AND ("
        "(event='successor_refused' AND json_extract(fields, '$.terminal_reason')=?) "
        "OR (event='coordinator_notice' AND json_extract(fields, '$.kind')='successor_refused' "
        "AND at<?))",
        (review_id, terminal, LEGACY_REFUSAL_CUTOFF),
    ).fetchone()
    if not explicit_proof:
        explicit_proof = has_not_run_refusal(conn, *predecessor)
    if not explicit_proof and not _legacy_lineage_end_refusal(conn, *predecessor):
        if predecessor[0]["created_at"] < LEGACY_LINEAGE_END_CUTOFF and conn.execute(
            "SELECT 1 FROM task_exec_events WHERE task_id=? "
            "AND event='coordinator_notice' "
            "AND json_extract(fields, '$.kind')='lineage_end' AND at<?",
            (review_id, LEGACY_LINEAGE_END_CUTOFF),
        ).fetchone():
            return deny("legacy_cap_provenance_required:explicit_owner_authorized_disposition")
        if (predecessor[0]["task_type"] == "test"
                and predecessor[0]["status"] == "failed"):
            return deny("REFUSAL_RECEIPT_MISSING")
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
    has_grant_replaces = "replaces_task_id" in grant
    has_ctx_replaces = "replaces_task_id" in context
    grant_replaces = grant.get("replaces_task_id") if has_grant_replaces else None
    ctx_replaces = context.get("replaces_task_id") if has_ctx_replaces else None
    if has_grant_replaces:
        if (not isinstance(grant_replaces, str) or not grant_replaces.strip()
                or grant_replaces != grant_replaces.strip()):
            return deny("invalid_replaces_task_id")
        if ctx_replaces != grant_replaces:
            return deny("replaces_task_id_mismatch")
        if grant_replaces == task_id:
            return deny("invalid_replaces_task_id")
    elif has_ctx_replaces:
        if (not isinstance(ctx_replaces, str) or not ctx_replaces.strip()
                or ctx_replaces != ctx_replaces.strip() or ctx_replaces == task_id):
            return deny("invalid_replaces_task_id")

    # A malformed context could hide a child. Preserve the #1194 SQLite
    # error so the uniqueness check cannot admit a second successor.
    review_children = [
        child["task_id"] for child in conn.execute(
            "SELECT task_id FROM tasks "
            "WHERE json_extract(context, '$.prev_task_id')=? "
            "ORDER BY created_at, task_id", (review_id,),
        )
    ]
    # The diagnosis must be of a failure this lineage recorded, not a
    # well-formed pointer at something else (c7650395450).
    allowed_evidence_child = (
        grant_replaces if (has_grant_replaces and grant_replaces in selected_ids
                           and grant_replaces in review_children) else None
    )
    if not _evidence_ref_resolves(conn, rows, {root}, grant["failure_rca"]["evidence_ref"],
                                  allowed_failed_child=allowed_evidence_child):
        return deny("invalid_failure_rca:evidence_ref_unresolved")

    # #1383: the row's capability, the receipt's intent and the grant must
    # name the same kind of round, or the receipt says design while the
    # ledger records a plain grant (or the reverse).
    design_capability = context.get("capability_id") == "lineage_design_round"
    says_design = [design_capability]
    identity = ((admitted_receipt or {}).get("provenance") or {}).get("intent_identity")
    if isinstance(identity, dict):
        says_design.append(identity.get("capability_id") == "lineage_design_round")
    design_grant = reconciliation is not None or has_grant_replaces
    # #1391: a terminal round's RCA category already chose the route. A
    # DESIGN/REQUIREMENT round on the design capability that lacks its
    # reconciliation is missing the reconciliation, not mismatched.
    if terminal_round and (category in ("DESIGN", "REQUIREMENT")) != (reconciliation is not None):
        return deny("invalid_technical_extra_round:design_reconciliation")
    if ((any(says_design) and not design_grant)
            or (design_grant and not all(says_design)
                and (reconciliation is not None or design_capability))):
        return deny("invalid_technical_extra_round:design_capability_mismatch")
    decision_id = None
    if reconciliation is not None or has_grant_replaces:
        if not design_capability:
            return deny("design_authority:invalid_capability")
        parts = (repo, str(issue), root, review_id, finding, task_id, str(reconciliation))
        # A distinct, longer tuple cannot collide with a design-only binding.
        if has_grant_replaces:
            parts = ("replace", repo, str(issue), root, review_id, finding, grant_replaces, task_id)
            if reconciliation is not None:
                parts += (str(reconciliation),)
        if any(not part or "|" in part for part in parts):
            return deny("design_authority:ambiguous_binding")
        digest = hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
        decision_id = f"D-17983-DR-{digest}"

    released = released_admissions(conn)
    unlaunched_refused = _unlaunched_argv_refused_tasks(conn, selected_ids | set(review_children))
    released_tasks = ({fields["admitted_task_id"] for fields in released.values()}
                      | unlaunched_refused)
    all_admitted_events = [
        (event["event_id"], event["task_id"], json.loads(event["fields"]))
        for event in conn.execute(
            "SELECT event_id, task_id, fields FROM task_exec_events "
            "WHERE event='lineage_extra_round_admitted' ORDER BY event_id"
        )
    ]
    if tier3 and any(fields.get("tier3_decision_id") == tier3_id
                     for _, _, fields in all_admitted_events):
        return deny("tier3_authority:already_used")
    _reconcile_design_history(conn, rows, (e for e in all_admitted_events if e[1] == root))
    # A released (cancelled, never-dispatched) replacement did not use its
    # target (#1365). Its signed decision stays spent through decision_id.
    used_replacements = {
        fields["replaces_task_id"]
        for ev_id, _, fields in all_admitted_events
        if isinstance(fields.get("replaces_task_id"), str) and fields["replaces_task_id"]
        and ev_id not in released
    }
    durably_void_replaced_event_ids = {
        fields["replaces_admission_event_id"]
        for _, _, fields in all_admitted_events
        if fields.get("replacement_kind") == "void_predispatch"
        and fields.get("replaces_admission_event_id") is not None
    }
    durably_void_replaced_tasks = {
        fields["replaces_task_id"]
        for _, _, fields in all_admitted_events
        if fields.get("replacement_kind") == "void_predispatch"
        and isinstance(fields.get("replaces_task_id"), str)
    }
    admitted_replacement_tasks = {
        fields["admitted_task_id"]
        for _, _, fields in all_admitted_events
        if (fields.get("replaces_task_id") is not None
            or fields.get("replaces_admission_event_id") is not None)
        and isinstance(fields.get("admitted_task_id"), str)
    }

    requested_target = grant_replaces if has_grant_replaces else ctx_replaces
    if requested_target is not None and requested_target in used_replacements:
        return deny("replaces_task_id_already_used")

    def same_child_pr(child_id):
        child = by_id.get(child_id)
        return (child is not None and child[0]["task_type"] == "implement"
                and pr is not None
                and successor_pr_identity(child[0]["pr_number"], child[1]) == (repo, pr))

    named_replacement_target = None
    predispatch_replacement_target = None
    if requested_target is not None:
        if (requested_target not in review_children or requested_target in released_tasks
                or not same_child_pr(requested_target)):
            return deny("invalid_replaces_task_id")
        reason = _replacement_refusal(
            conn, by_id[requested_target], named=has_grant_replaces,
            review_ctx=predecessor[1], current_pr_head=current_pr_head)
        if has_grant_replaces:
            if reason:
                return deny(f"invalid_replacement_target:{reason}")
            named_replacement_target = requested_target
        elif not reason and requested_target not in admitted_replacement_tasks:
            predispatch_replacement_target = requested_target

    admissions = []
    replacement = None
    for ev_id, ev_task_id, fields in all_admitted_events:
        spent_on = fields.get("review_task_id")
        # Only the spent-round tally is per build (#1092). Findings, reviews and
        # replacement targets stay single-use across the whole chain.
        own_round = ev_task_id == root and (spent_on not in by_id or own_review(spent_on))
        if ev_task_id in selected_ids:
            survivor = fields.get("admitted_task_id")
            if ev_id in released or survivor in unlaunched_refused:
                if fields.get("review_task_id") == review_id:
                    if _finding_id(fields.get("finding")) != finding:
                        return deny("released_admission_finding_mismatch")
                    if not same_child_pr(survivor):
                        return deny("invalid_replaces_task_id")
                    if survivor in unlaunched_refused and survivor not in review_children:
                        return deny("invalid_replaces_task_id")
                    replacement = ev_id
            elif ev_id in durably_void_replaced_event_ids:
                pass  # Slot restored, but signed decision and reconciliation stay spent.
            elif (predispatch_replacement_target is not None
                  and survivor == predispatch_replacement_target):
                if fields.get("review_task_id") != review_id:
                    return deny("invalid_replaces_task_id")
                if _finding_id(fields.get("finding")) != finding:
                    return deny("released_admission_finding_mismatch")
                replacement = ev_id
            elif own_round and fields.get("grant_kind") == "terminal_cause_round":
                # An effective local terminal admission closes every grant
                # kind, including a replacement's unused corrective slot.
                return deny("auto_extra_round_not_first" if crew_issued
                            else "terminal_rounds_exhausted")
            elif (named_replacement_target is not None
                  and survivor == named_replacement_target):
                if fields.get("review_task_id") != review_id:
                    return deny("invalid_replaces_task_id")
                if _finding_id(fields.get("finding")) != finding:
                    return deny("replacement_finding_mismatch")
                if own_round:
                    admissions.append(fields)
            else:
                if own_round:
                    admissions.append(fields)
                if fields.get("review_task_id") == review_id:
                    raise LineageHumanGateError(review_id, "review_already_used", survivor)
                if _finding_id(fields.get("finding")) == finding:
                    raise LineageHumanGateError(review_id, "extra_round_finding_reused", survivor)
        # Release restores the slot, but signed decisions and reconciliation
        # IDs remain single-use even for a never-dispatched attempt.
        if decision_id and fields.get("design_decision_id") == decision_id:
            raise LineageHumanGateError(review_id, "design_authority:decision_reused",
                                        fields.get("admitted_task_id"))
        if reconciliation is not None and fields.get("design_reconciliation") == reconciliation:
            raise LineageHumanGateError(review_id, "design_reconciliation_reused",
                                        fields.get("admitted_task_id"))
    # Positive uniqueness guard, not a claim that child absence finishes a round.
    for child_id in review_children:
        # A no-work refusal doesn't spend a round. Even without a named
        # target, transfer to a new child requires the same PR and head.
        if child_id in unlaunched_refused:
            if not same_child_pr(child_id):
                return deny("invalid_replaces_task_id")
            reason = _replacement_head_refusal(by_id[child_id][1], current_pr_head)
            if reason:
                return deny(f"invalid_replacement_target:{reason}")
            continue
        if child_id in released_tasks or child_id in durably_void_replaced_tasks:
            continue
        if child_id in (predispatch_replacement_target, named_replacement_target):
            continue
        raise LineageHumanGateError(review_id, "review_already_used", child_id)
    if has_ctx_replaces and predispatch_replacement_target is None and named_replacement_target is None:
        return deny("invalid_replaces_task_id")
    if task_id in released_tasks:
        return deny("released_task_id_requires_distinct_attempt")
    # #1216 keeps the full history. #1420 gives a replacement one local
    # technical slot and one corrective slot, with the same release rules.
    root_row, root_ctx = by_id[root]
    inherited = root_ctx.get("cap_inherited_from")
    if "cap_inherited_from" in root_ctx and not _valid_cap_history(inherited):
        return deny("UNKNOWN_LINEAGE:cap_history")
    if crew_issued and (admissions or any((inherited or {}).get(k, 0)
            for k in ("extra_rounds", "corrective_rounds", "terminal_rounds"))):
        return deny("auto_extra_round_not_first")
    # Ignore usage only for this root's local ladder. superseded_cap_history
    # still carries the original stamp forward once to a later code root.
    if design_only_root(root_row, root_ctx, repo, design_prs, parsed=parsed, own=by_id,
                        request=(pr, context),
                        lookup=allow_pr_state_lookup and not record and not conn.in_transaction):
        inherited = {}
    inherited = inherited or {}

    def inherited_builds_landed():
        """#1571: the rebuild itself and every other prior build must have landed."""
        latest = {}
        for row, ctx in by_id.values():
            if row["task_type"] != "implement":
                continue
            number, _ = _checked_row_pr(row, ctx)
            if number is None:
                return False
            if number != pr:
                created = _valid_epoch(row["created_at"])
                if created is None:
                    return False
                latest[number] = max(latest.get(number, 0), created)
        # Require the root among the other builds before adding stamp-only PRs.
        root_pr, _ = _checked_row_pr(root_row, root_ctx)
        if root_pr not in latest:
            return False
        numbers = inherited.get("pr_numbers", [])
        if not isinstance(numbers, list):
            return False
        for number in numbers:
            if type(number) is not int or number <= 0:
                return False
            latest.setdefault(number, 0)
        return all(landed_other_pr(number, created) for number, created in latest.items())

    if ((inherited.get("corrective_rounds", 0) or inherited.get("terminal_rounds", 0))
            and inherited_builds_landed()):
        inherited = {**inherited, "corrective_rounds": 0, "terminal_rounds": 0}
    replacement_root = _has_replacement_rca(root_row, root_ctx, inherited)
    fresh = replacement_root and _fresh_replacement_cap(root, by_id, inherited, pr, parsed)
    usage = {} if fresh and not terminal_round else inherited
    inherited_extra = usage.get("extra_rounds", 0)
    # #1240: inherited extra_rounds already includes corrective and design
    # admissions. Only two local plain grants can precede a signed design.
    total = inherited_extra + len(admissions)
    has_design = any("design_reconciliation" in a for a in admissions)
    # #1391 still sees the full corrective ladder and terminal spend.
    has_corrective = usage.get("corrective_rounds", 0) > 0 or any(
        a.get("grant_kind") == "corrective_round" for a in admissions)
    if corrective and has_corrective:
        return deny("corrective_rounds_exhausted")
    if terminal_round:
        if inherited.get("terminal_rounds", 0):
            return deny("terminal_rounds_exhausted")
        if not has_corrective:
            return deny("terminal_cause_round:ladder_not_exhausted")
        if rca["evidence_ref"] != review_id:
            return deny("invalid_failure_rca:evidence_ref")
        if not isinstance(grant.get("reason"), str) or not grant["reason"].strip():
            return deny("terminal_cause_round:reason_required")
        terminal_design = category in ("DESIGN", "REQUIREMENT")
        if terminal_design != (reconciliation is not None):
            return deny("invalid_technical_extra_round:design_reconciliation")
        reason = _corrective_round_refusal(
            context, rca, parsed=parsed, issue=issue, repo=repo,
            comment_records=comment_records, conn=conn, terminal_design=terminal_design)
        if reason:
            return deny(reason)
        reason = _terminal_history_refusal(
            conn, parsed, root, context, rca, all_admitted_events, design=terminal_design)
        if reason:
            return deny(reason)
    elif reconciliation is not None:
        if (inherited_extra or total != 2 or has_design or has_corrective
                or any(a.get("grant_kind") != "technical_extra_round" for a in admissions)):
            return deny("extra_rounds_exhausted")
    elif corrective:
        if has_design:
            # #1339: only the signed design's own refused review can open
            # this slot. Use the effective ledger after releases, and the PR
            # the design actually produced (which may differ from root's).
            design = admissions[-1]
            if total != 3 or "design_reconciliation" not in design:
                return deny("extra_rounds_exhausted")
            if grant.get("task_id") != task_id:
                return deny("invalid_technical_extra_round:task_id")
            design_id = design["admitted_task_id"]
            if (predecessor[0]["task_type"] != "review"
                    or predecessor[1].get("prev_task_id") != design_id
                    or rca["evidence_ref"] != review_id):
                return deny("invalid_failure_rca:evidence_ref")
            if (not same_child_pr(design_id)
                    or successor_pr_identity(predecessor[0]["pr_number"], predecessor[1]) != (repo, pr)
                    or successor_pr_identity(pr, context) != (repo, pr)):
                return deny("conflicting_lineage_pr")
            producer = (_design_producer(conn, design_id, verify_execute_start)
                        if verify_execute_start is not None else None)
            if not producer:
                return deny("corrective_round:design_producer_unknown")
            if producer == provider_family(rca.get("triager_family")):
                return deny("corrective_round:triager_not_independent")
            reason = _design_route_refusal(context, rca, context.get("agent_override"))
            if reason:
                return deny(reason)
        elif total >= 3:
            return deny("extra_rounds_exhausted")
        corrective_refusal = _corrective_round_refusal(
            context, grant["failure_rca"], parsed=parsed, issue=issue, repo=repo,
            comment_records=comment_records, conn=conn)
        if corrective_refusal:
            return deny(corrective_refusal)
    # A changed or conflicting PR can disqualify a fresh allowance, but
    # cannot turn a replacement's spent x1 into a second technical slot.
    elif total >= 2 or (replacement_root and admissions):
        return deny("extra_rounds_exhausted")
    # The next refusal must descend from the last admitted round; an unrelated
    # old refusal sharing the issue cannot authorize concurrent work.
    if admissions and admissions[-1].get("admitted_task_id") not in ancestors:
        if terminal_round or not (named_replacement_target is not None
                and admissions[-1].get("admitted_task_id") == named_replacement_target
                and admissions[-1].get("review_task_id") == review_id):
            return deny("review_not_from_previous_round")

    if tier3:
        if predecessor[0]["task_type"] != "review":
            return deny("tier3_authority:invalid_decision")
        if admitted_receipt is not None and (
                not isinstance(identity, dict) or identity.get("capability_id") != context["capability_id"]):
            return deny("tier3_authority:invalid_decision")
        if (pr is None or successor_pr_identity(pr, context) != (repo, pr)
                or _checked_row_pr(*predecessor) != (pr, False)):
            return deny("tier3_authority:binding_mismatch:pr_number")
        if any(context.get(key, root) != root for key in root_keys):
            return deny("tier3_authority:binding_mismatch:root_task_id")
        if grant.get("task_id", task_id) != task_id:
            return deny("tier3_authority:binding_mismatch:admitted_task_id")
        head = _checked_review_sha(predecessor[1], expected_pr=pr)
        requested, conflict = _checked_test_sha(context)
        if (not head or conflict or (requested and requested != head)
                or (current_pr_head and _norm_sha(current_pr_head) != head)):
            return deny("tier3_authority:binding_mismatch:reviewed_sha")

    reason = _lineage_rows_refusal(
        context, shared_rows, by_id, repo=repo, issue=issue, pr=pr,
        seeds=own_seeds, landed_other_pr=landed_other_pr, tier3=tier3)
    if reason:
        return deny(reason)
    # A nested caller field cannot stamp an unverified decision in the ledger.
    grant = dict(grant)
    for key in ("design_decision_id", "replacement_kind", "replaces_admission_event_id",
                "design_policy_hash", "design_policy_generation", "tier3_decision_id",
                "tier3_policy_hash", "tier3_policy_generation", "tier3_binding"):
        grant.pop(key, None)
    grant.pop("corrective_design_task_id", None)
    grant.pop("design_producer_family", None)
    grant.pop("model_escalation", None)
    if "model_escalation" in context:
        grant["model_escalation"] = context["model_escalation"]
    if terminal_round:
        grant["category"] = category
        grant["route"] = "design" if terminal_design else "escalation"
    if corrective and has_design:
        grant["corrective_design_task_id"] = design_id
        grant["design_producer_family"] = producer
    if decision_id:
        grant["design_decision_id"] = decision_id
    extra_replacement_fields = {}
    if replacement is not None:
        extra_replacement_fields["replaces_admission_event_id"] = replacement
    if predispatch_replacement_target is not None:
        extra_replacement_fields["replaces_task_id"] = predispatch_replacement_target
        extra_replacement_fields["replacement_kind"] = "void_predispatch"
    elif named_replacement_target is not None:
        extra_replacement_fields["replaces_task_id"] = named_replacement_target
        extra_replacement_fields["replacement_kind"] = "named_post_spawn"
    if tier3:
        grant["tier3_decision_id"] = tier3_id
        grant["tier3_binding"] = {
            "repo": repo, "issue": issue, "pr_number": pr, "root_task_id": root,
            "review_task_id": review_id, "reviewed_sha": head, "admitted_task_id": task_id,
        }
    admission = (root, {
        **grant, "finding": finding, "root_task_id": root,
        "review_task_id": review_id, "admitted_task_id": task_id,
        "project": lineage_project,
        **extra_replacement_fields,
    })
    if not record:
        if tier3:
            _signed_round_decision(admission[1], verified_snapshot, "tier3")
            if decision_id:
                _signed_round_decision(admission[1], verified_snapshot, "design")
        return admission
    record_lineage_extra_round(conn, admission, verified_snapshot=verified_snapshot)


_ROOT_KEYS = {"lineage_root_id", "lineage_root_task_id", "root_task_id"}


def _lineage_rows_refusal(context, shared_rows, by_id, *, repo, issue, pr, seeds, landed_other_pr,
                          tier3=False):
    """The per-row issue, repo, age and technical checks every grant passes."""
    for row, ctx in shared_rows:
        row_issue = ctx.get("issue", ctx.get("issue_number"))
        if row["task_id"] not in by_id and row_issue is not None and row_issue != issue:
            return "conflicting_lineage_issue"
    old = set()
    foreign = set()
    for node, (row, ctx) in by_id.items():
        if ctx.get("repo") != repo:
            return "unknown_capability:repo"
        row_issue = ctx.get("issue", ctx.get("issue_number"))
        if row_issue is not None and row_issue != issue:
            foreign.add(node)
        created = row["created_at"]
        if not isinstance(created, (int, float)) or not math.isfinite(created):
            return "nonretroactive_lineage"
        if created < _TECHNICAL_AUTHORITY_START:
            # Returning to the same PR through a landed intermediate PR
            # cannot erase its own history, even with conflicting PR sources.
            if pr is not None and pr in (row["pr_number"], ctx.get("pr_number")):
                return "nonretroactive_lineage"
            old.add(node)
    # A landed row's stored root may name another chain than its own parent does.
    # The parent is the fact: behind a landed other PR, the root of a row
    # that no longer runs joins nothing. Rows on the request's own PR count whatever links them.
    if foreign:
        near = {node: set() for node in by_id}
        for node, (row, ctx) in by_id.items():
            links = _lineage_links(ctx)[0]
            parents = _lineage_links({k: v for k, v in ctx.items() if k not in _ROOT_KEYS})[0]
            number, _ = _checked_row_pr(row, ctx)
            if (parents and links != parents and number is not None
                    and row["status"] not in _ACTIVE_TASK_STATUSES
                    and landed_other_pr(number, row["created_at"])):
                links = parents
            for link in links & by_id.keys():
                near[node].add(link)
                near[link].add(node)
        own = {node for node, (row, ctx) in by_id.items()
               if pr is not None and pr in (row["pr_number"], ctx.get("pr_number"))}
        if foreign & _reachable_nodes(own.union(seeds), near):
            return "conflicting_lineage_issue"
    # _resolved_chain also contains siblings and descendants. Only walk
    # parent links from the request. A landing cuts just that path, so a
    # shared ancestor reached on an uncovered path still needs checking.
    if old:
        pending = list(seeds)
        seen = set()
        while pending:
            node = pending.pop()
            if node in seen or node not in by_id:
                continue
            seen.add(node)
            row, ctx = by_id[node]
            number, _ = _checked_row_pr(row, ctx)
            if number is not None and landed_other_pr(number, row["created_at"]):
                continue
            if node in old:
                return "nonretroactive_lineage"
            pending.extend(_lineage_links(ctx)[0])
    for ctx in [context] + [ctx for _, ctx in by_id.values()]:
        reason = _technical_refusal(ctx, tier3=tier3)
        if reason:
            return reason
    return None


def _signed_round_decision(fields, snapshot, kind):
    """Validate producer authority both for tier-3 previews and at the point of use."""
    decision_id = fields[f"{kind}_decision_id"]
    capability = f"lineage_{kind}_round"

    def refuse(reason):
        raise LineageHumanGateError(fields["review_task_id"], f"{kind}_authority:{reason}")

    if (snapshot is None or not snapshot.available or snapshot.rollback_status
            or not snapshot.signature_valid):
        refuse("unverified")
    if any(decision_id in rev.supersedes for rev in snapshot.decisions):
        refuse("superseded")
    matches = [rev for rev in snapshot.in_scope if rev.decision_id == decision_id]
    if not matches and decision_id in snapshot.expired_in_scope:
        refuse("expired")
    if len(matches) != 1:
        refuse("missing_or_ambiguous")
    decision = matches[0]
    now = time.time()
    if decision.expires_at is not None and decision.expires_at <= now:
        refuse("expired")
    try:
        signer, = lineage_authorizers(fields["project"])
    except LineageAuthorityError as exc:
        refuse(str(exc))
    if decision.principals != (signer,) or fields.get("authorizer") != signer:
        refuse("invalid_principal")
    if (decision.authority_kind != "technical_self_approval"
            or capability not in decision.capabilities
            or decision.scope_capability_id not in (None, capability)
            or decision.projects != (fields["project"],)
            or decision.project not in (None, fields["project"])
            or decision.expires_at is None):
        refuse("invalid_decision")
    if kind == "tier3":
        # effective_at belongs to the signed record. Refreshing the snapshot
        # must never restart the 48-hour window.
        if (decision.effective_at is None or decision.effective_at > now
                or decision.expires_at - decision.effective_at > 48 * 3600):
            refuse("invalid_decision")
        # The existing producer signs the ID verbatim. Keep the seven parts
        # distinct so refusals identify the mismatched field.
        parts = decision_id.split("|")
        binding = fields["tier3_binding"]
        if (len(parts) not in (8, 9) or parts[0] != "D-17983-T3"
                or fields.get("grant_kind") not in ("technical_extra_round", "corrective_round")):
            refuse("invalid_decision")
        if parts[8:] != _tier3_suffix(fields):
            refuse("binding_mismatch:grant_kind")
        for key, part in zip(("repo", "issue", "pr_number", "root_task_id", "review_task_id",
                              "reviewed_sha", "admitted_task_id"), parts[1:]):
            if not part or part != str(binding[key]):
                refuse(f"binding_mismatch:{key}")


def record_lineage_extra_round(conn, admission, *, verified_snapshot=None):
    """Write the admission event :func:`admit_lineage_extra_round` decided; return its id."""
    root, fields = admission
    if "design_reconciliation" in fields or fields.get("replacement_kind") == "named_post_spawn":
        _signed_round_decision(fields, verified_snapshot, "design")
        fields = dict(fields, design_policy_hash=verified_snapshot.hash,
                      design_policy_generation=verified_snapshot.generation)
    if "tier3_decision_id" in fields:
        _signed_round_decision(fields, verified_snapshot, "tier3")
        # The precheck scanned all admissions. The verified ID pins this
        # root, so the locked recheck can use the task_id index.
        if conn.execute(
            "SELECT 1 FROM task_exec_events WHERE task_id=? AND event='lineage_extra_round_admitted' "
            "AND json_extract(fields, '$.tier3_decision_id')=? LIMIT 1",
            (root, fields["tier3_decision_id"]),
        ).fetchone():
            raise LineageHumanGateError(fields["review_task_id"], "tier3_authority:already_used")
        fields = dict(fields, tier3_policy_hash=verified_snapshot.hash,
                      tier3_policy_generation=verified_snapshot.generation)
    return conn.execute(
        "INSERT INTO task_exec_events (task_id, event, at, fields) VALUES (?, ?, ?, ?)",
        (root, "lineage_extra_round_admitted", time.time(), json.dumps(fields)),
    ).lastrowid


def _technical_refusal(context: dict, *, tier3=False) -> str | None:
    declaration = risk_declaration("", context)
    cascade = context.get("cea_cascade")
    if (context.get("owner_conflict")
            or (isinstance(cascade, dict) and cascade.get("human_gate_required") is True)
            or any(context.get(key) in ("HOLD", "STOP", "PARK", "HUMAN_GATE", "HELD")
                   for key in ("owner_gate", "owner_status"))):
        return "owner_gate"
    if not tier3 and (context.get("risk_tier") == 3
                      or declaration.get("human_gate_required") is True
                      or context.get("human_gate_required") is True
                      or context.get("requires_human_gate") is True):
        return "owner_gate"
    if (context.get("external_impact") is True or context.get("irreversible") is True
            or (not tier3 and declaration.get("safety_or_live_change") is True)):
        return "excluded_capability"
    # risk_declaration can infer explicit facts from a tier alone. A signed
    # exception requires the actual declaration on every row.
    if tier3:
        raw = context.get("risk_declaration")
        if (not isinstance(raw, dict) or raw.get("declaration_source") != "explicit"
                or type(raw.get("safety_or_live_change")) is not bool
                or type(raw.get("human_gate_required", raw.get("requires_human_gate"))) is not bool):
            return "unknown_capability"
    elif (declaration.get("declaration_source") != "explicit"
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
