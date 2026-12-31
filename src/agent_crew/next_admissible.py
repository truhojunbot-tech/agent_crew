"""Machine-readable next step for a mechanical lineage-gate refusal.

A coordinator whose enqueue is refused with ``LINEAGE_HUMAN_GATE`` used to ask
Alfred which shape the gate would take. When the answer follows from the
stored lineage alone, the refusal now carries it as ``next_admissible``.

This module grants nothing and predicts nothing. It builds candidate reposts
from the stored lineage and returns the first one the gate's own read-only
admission sequence admits (``dry_run``: lineage gate, superseding-root gate,
active sibling; nothing recorded). No dry run, no admission, or a step that
depends on evidence not yet recorded (a future review or test): no hint.
Judgement codes (owner gates, terminal rounds, corrective model, conflicting
PRs, receipts) get no hint.
"""
from __future__ import annotations

import copy
import json
from typing import Callable, Optional

from agent_crew.lineage_human_gate import (
    LineageAuthorityError, LineageHumanGateError, design_only_root, durable_cap_refusals,
    lineage_authorizers, released_admissions,
)

LADDER_AUTHORITY_REF = "truhojunbot-tech/alfred#405 c8094649816"

#: Reasons this module may answer. Every other reason stays a judgement call.
MECHANICAL_REASONS = frozenset({
    "review_already_used",
    "durable_refusal_required",
    "fix_budget_exhausted",
    "extra_rounds_exhausted",
    "design_authority:invalid_capability",
    "invalid_technical_extra_round:design_capability_mismatch",
})

DryRun = Callable[[dict], Optional[str]]



def _ctx(text):
    if isinstance(text, dict):
        return text
    try:
        value = json.loads(text) if text else {}
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


class _Rows:
    """The project's rows by id, and children by ``prev_task_id``."""

    def __init__(self, conn, project, parsed=None):
        self.parsed = parsed
        self.by_id, self.children = {}, {}
        if parsed is not None:
            entries = ((dict(row), ctx) for row, ctx, *_ in parsed)
        else:
            entries = ((dict(row), _ctx(row["context"])) for row in conn.execute(
                "SELECT task_id, task_type, status, created_at, pr_number, context "
                "FROM tasks WHERE project=?", (project,)))
        for row, ctx in entries:
            self.by_id[row["task_id"]] = (row, ctx)
            parent = ctx.get("prev_task_id")
            if isinstance(parent, str):
                self.children.setdefault(parent, []).append(row["task_id"])

    def root(self, task_id):
        seen, node = set(), task_id
        while node in self.by_id and node not in seen:
            seen.add(node)
            parent = self.by_id[node][1].get("prev_task_id")
            if not isinstance(parent, str) or parent not in self.by_id:
                return node
            node = parent
        return node

    def lineage(self, root):
        out, stack = [], [root]
        while stack:
            node = stack.pop()
            if node in self.by_id:
                out.append(node)
            stack.extend(self.children.get(node, ()))
        return out

    def live_children(self, task_id):
        return [c for c in self.children.get(task_id, ())
                if self.by_id[c][0]["status"] != "cancelled"]


def ladder_state(conn, rows: _Rows, root, *, repo=None, design_prs=None, request=None):
    """Effective admissions on ``root`` after releases, plus inherited usage."""
    released = set(released_admissions(conn))
    admissions = [
        json.loads(event["fields"]) for event in conn.execute(
            "SELECT event_id, fields FROM task_exec_events "
            "WHERE task_id=? AND event='lineage_extra_round_admitted' ORDER BY event_id", (root,))
        if event["event_id"] not in released
    ]
    row, ctx = rows.by_id.get(root, ({}, {}))
    inherited = ctx.get("cap_inherited_from")
    if not isinstance(inherited, dict) or (rows.parsed is not None and design_only_root(
            row, ctx, repo, design_prs, parsed=rows.parsed, request=request)):
        inherited = {}
    extra = inherited.get("extra_rounds", 0)
    total = (extra if type(extra) is int else 0) + len(admissions)
    return {
        "root": root,
        "total": total,
        "inherited_extra": extra if type(extra) is int else 0,
        "designs": sum("design_reconciliation" in a for a in admissions),
        "has_corrective": bool(inherited.get("corrective_rounds")) or any(
            a.get("grant_kind") == "corrective_round" for a in admissions),
        "has_terminal": bool(inherited.get("terminal_rounds")) or any(
            a.get("grant_kind") == "terminal_cause_round" for a in admissions),
    }


def _refused_unused(conn, rows: _Rows, root):
    """Review/test rows of this lineage that recorded a cap refusal and have no live child."""
    leaves = [rows.by_id[node][0] for node in rows.lineage(root)
              if rows.by_id[node][0]["task_type"] in ("review", "test")
              and not rows.live_children(node)]
    refused = durable_cap_refusals(conn, [r["task_id"] for r in leaves])
    found = [r for r in leaves if r["task_id"] in refused]
    found.sort(key=lambda r: (r["created_at"] or 0, r["task_id"]), reverse=True)
    return [r["task_id"] for r in found]


def _rung_patch(project, rung, state, review_id):
    try:
        signer, = lineage_authorizers(project)
    except LineageAuthorityError as exc:
        # A blocked rung is diagnostic only. Never dry-run an unsigned repost.
        return {"rung": rung, "reason": str(exc)}
    grant = {"grant_kind": "technical_extra_round", "authorizer": signer}
    patch = {"context.prev_task_id": review_id}
    if rung == "design_round":
        grant["design_reconciliation"] = state["designs"] + 1
        patch["context.capability_id"] = "lineage_design_round"
    for key, value in grant.items():
        patch[f"context.technical_extra_round.{key}"] = value
    return patch


def _apply(context, patch, drop=()):
    out = copy.deepcopy(context)
    for path, value in patch.items():
        keys = path.split(".")[1:]
        node = out
        for key in keys[:-1]:
            if not isinstance(node.get(key), dict):
                node[key] = {}
            node = node[key]
        node[keys[-1]] = value
    for path in drop:
        keys = path.split(".")[1:]
        node = out
        for key in keys[:-1]:
            node = node.get(key) if isinstance(node.get(key), dict) else {}
        node.pop(keys[-1], None)
    return out


def _repost(patch, drop=(), *, context, dry_run, requires=(), rung=None):
    """A repost hint only when the gate's full read-only admission admits it.

    A hint the gate would refuse is worse than none: the coordinator reposts
    it and spends a refusal.
    """
    if dry_run(_apply(context, patch, drop)):
        return None
    hint = {"action": "repost", "set": patch, "drop": list(drop),
            "authority": LADDER_AUTHORITY_REF, "gate_dry_run": "admitted"}
    if rung:
        hint["rung"] = rung
    if requires:
        hint["requires"] = list(requires)
    return hint


def next_admissible_for_refusal(conn, *, project, reason, task_id, context,
                                blocking_task_id=None, parsed=None, design_prs=None,
                                dry_run: Optional[DryRun] = None):
    """The exact fields to repost after a mechanical refusal, else ``None``."""
    if dry_run is None or reason not in MECHANICAL_REASONS or not isinstance(context, dict):
        return None
    rows = _Rows(conn, project, parsed)
    prev = context.get("prev_task_id")
    grant = context.get("technical_extra_round")
    grant = grant if isinstance(grant, dict) else {}
    if not isinstance(prev, str) or prev not in rows.by_id:
        return None
    root = rows.root(prev)
    state = ladder_state(conn, rows, root, repo=context.get("repo"), design_prs=design_prs,
                         request=(None, context))

    if reason in ("review_already_used", "durable_refusal_required", "fix_budget_exhausted"):
        # Only a drafted grant whose predecessor moves to an already-refused,
        # unused review/test. A step that needs a future test or review to
        # record its refusal first is not a hint (the gate cannot judge it yet).
        # Only a plain technical round: a design round's signed decision binds
        # its predecessor, and a corrective round needs a judged model, so the
        # gate's read-only path cannot vouch for either (PR 1452 r3).
        if (not grant or grant.get("grant_kind") != "technical_extra_round"
                or "design_reconciliation" in grant
                or context.get("capability_id") == "lineage_design_round"):
            return None
        drop = (["context.replaces_task_id"] if "replaces_task_id" in context else []) + (
            ["context.technical_extra_round.replaces_task_id"]
            if "replaces_task_id" in grant else [])
        # Newest few only: each candidate costs one full admission evaluation.
        for candidate in [c for c in _refused_unused(conn, rows, root) if c != prev][:3]:
            if candidate == prev:
                continue
            hint = _repost({"context.prev_task_id": candidate}, drop,
                           context=context, dry_run=dry_run)
            if hint is not None:
                return hint
        return None

    if reason == "extra_rounds_exhausted":
        # Only the technical round; the gate decides whether one is open
        # (replacement allowances, voided admissions). Design rounds need a
        # signed decision the read-only path does not verify; corrective
        # rounds need a judged model. Neither is proposed.
        patch = _rung_patch(project, "technical_extra_round", state, prev)
        if "reason" in patch:
            return patch
        return _repost(patch, context=context, dry_run=dry_run, rung="technical_extra_round")
    return None


def attach(exc: LineageHumanGateError, conn, **kwargs):
    """Best effort: a hint must never turn a refusal into a different error."""
    if getattr(exc, "next_admissible", None) is not None:
        return exc
    try:
        hint = next_admissible_for_refusal(
            conn, reason=exc.reason, blocking_task_id=exc.blocking_task_id, **kwargs)
        if hint is not None:
            # The 409 body is serialized as UTF-8 JSON outside this guard; a
            # stored value that cannot be encoded must drop the hint, not the 409.
            json.dumps(hint, ensure_ascii=False, allow_nan=False).encode("utf-8")
        exc.next_admissible = hint
    except Exception:  # noqa: BLE001 - advisory only
        exc.next_admissible = None
    return exc
