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
    LineageHumanGateError, durable_cap_refusal, lineage_authorizers, released_admissions,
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


def ladder_state(conn, rows: _Rows, root):
    """Effective admissions on ``root`` after releases, plus inherited usage."""
    released = set(released_admissions(conn))
    admissions = [
        json.loads(event["fields"]) for event in conn.execute(
            "SELECT event_id, fields FROM task_exec_events "
            "WHERE task_id=? AND event='lineage_extra_round_admitted' ORDER BY event_id", (root,))
        if event["event_id"] not in released
    ]
    inherited = rows.by_id.get(root, ({}, {}))[1].get("cap_inherited_from") or {}
    if not isinstance(inherited, dict):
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
    found = []
    for node in rows.lineage(root):
        row, _ = rows.by_id[node]
        if row["task_type"] not in ("review", "test") or rows.live_children(node):
            continue
        if durable_cap_refusal(conn, node):
            found.append(row)
    found.sort(key=lambda r: (r["created_at"] or 0, r["task_id"]), reverse=True)
    return [r["task_id"] for r in found]


def _rung_patch(project, rung, state, review_id):
    grant = {}
    patch = {"context.prev_task_id": review_id}
    if rung == "technical_extra_round":
        grant["grant_kind"] = "technical_extra_round"
        authorizers = sorted(lineage_authorizers(project) - {"alfred"}) or ["alfred"]
        grant["authorizer"] = authorizers[0]
    elif rung == "design_round":
        grant.update(grant_kind="technical_extra_round",
                     design_reconciliation=state["designs"] + 1, authorizer="alfred")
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


_DESIGN_REQUIRES = ["design_decision_id signed in the policy snapshot "
                    "(python -m agent_crew.design_decision_id)"]


def next_admissible_for_refusal(conn, *, project, reason, task_id, context,
                                blocking_task_id=None, parsed=None,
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
    state = ladder_state(conn, rows, root)

    if reason in ("design_authority:invalid_capability",
                  "invalid_technical_extra_round:design_capability_mismatch"):
        if "design_reconciliation" not in grant:
            return None
        patch = {"context.capability_id": "lineage_design_round",
                 "context.technical_extra_round.design_reconciliation": state["designs"] + 1,
                 "context.technical_extra_round.authorizer": "alfred"}
        return _repost(patch, context=context, dry_run=dry_run, requires=_DESIGN_REQUIRES)

    if reason in ("review_already_used", "durable_refusal_required", "fix_budget_exhausted"):
        # Only a drafted grant whose predecessor moves to an already-refused,
        # unused review/test. A step that needs a future test or review to
        # record its refusal first is not a hint (the gate cannot judge it yet).
        if not grant:
            return None
        drop = (["context.replaces_task_id"] if "replaces_task_id" in context else []) + (
            ["context.technical_extra_round.replaces_task_id"]
            if "replaces_task_id" in grant else [])
        for candidate in _refused_unused(conn, rows, root):
            if candidate == prev:
                continue
            hint = _repost({"context.prev_task_id": candidate}, drop,
                           context=context, dry_run=dry_run)
            if hint is not None:
                return hint
        return None

    if reason == "extra_rounds_exhausted":
        # Try the mechanical rungs in ladder order; the gate decides which (if
        # any) is open, including replacement allowances and voided admissions.
        # The corrective round needs a judged model and is never proposed.
        for rung, requires in (("technical_extra_round", ()),
                               ("design_round", _DESIGN_REQUIRES)):
            hint = _repost(_rung_patch(project, rung, state, prev), context=context,
                           dry_run=dry_run, requires=requires, rung=rung)
            if hint is not None:
                return hint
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
