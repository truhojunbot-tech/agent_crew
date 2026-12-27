"""Machine-readable next step for a mechanical lineage-gate refusal.

A coordinator whose enqueue is refused with ``LINEAGE_HUMAN_GATE`` used to ask
Alfred which shape the gate would take. When the answer follows from the
stored lineage alone, the refusal now carries it as ``next_admissible``.

This module grants nothing. It reads the same rows the gate reads, proposes
the rung the existing ladder already allows (pre-authorized by
``LADDER_AUTHORITY_REF``), and, when a ``dry_run`` callback is supplied,
checks the proposal against the gate itself (``record=False``). Judgement
codes (owner gates, terminal rounds, conflicting PRs, receipts) get no hint.
"""
from __future__ import annotations

import copy
import json
import re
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
    "invalid_replacement_target:not_failed",
})

DryRun = Callable[[dict], Optional[str]]

#: Rungs whose exact fields depend on judgement (corrective model) or on
#: project-wide state the hint does not read (design reconciliation ids are
#: unique across all admissions). Without a gate dry run they are named only.
_UNVERIFIED_RUNGS = frozenset({"design_round", "corrective_round"})
_SHA_RE = re.compile(r"[0-9a-f]{7,40}")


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


def next_rung(state):
    """The rung the gate's counters allow next, or ``None`` for judgement.

    x1/x2 technical, then the design round, then the corrective round. A
    terminal-cause round needs a judged cause and stays with a human.
    """
    if state["has_terminal"]:
        return None
    if state["total"] < 2 and not state["designs"]:
        return "technical_extra_round"
    if (state["total"] == 2 and not state["inherited_extra"] and not state["designs"]
            and not state["has_corrective"]):
        return "design_round"
    if not state["has_corrective"] and (state["total"] < 3 or state["designs"]):
        return "corrective_round"
    return None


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


def _latest_review(rows: _Rows, root):
    reviews = [rows.by_id[n][0] for n in rows.lineage(root)
               if rows.by_id[n][0]["task_type"] == "review"]
    reviews.sort(key=lambda r: (r["created_at"] or 0, r["task_id"]), reverse=True)
    return reviews[0]["task_id"] if reviews else None


def _rung_patch(project, rung, state, review_id):
    grant = {}
    patch = {"context.prev_task_id": review_id}
    if rung == "technical_extra_round":
        grant["grant_kind"] = "technical_extra_round"
    elif rung == "design_round":
        grant.update(grant_kind="technical_extra_round",
                     design_reconciliation=state["designs"] + 1, authorizer="alfred")
        patch["context.capability_id"] = "lineage_design_round"
    elif rung == "corrective_round":
        grant["grant_kind"] = "corrective_round"
    if rung != "design_round":
        authorizers = sorted(lineage_authorizers(project) - {"alfred"}) or ["alfred"]
        grant["authorizer"] = authorizers[0]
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


def _repost(patch, drop=(), *, context=None, dry_run=None, requires=()):
    """A repost hint only when the gate itself admits it (record=False).

    A hint the gate would refuse is worse than none: the coordinator reposts
    it and spends a refusal. Without a dry run there is no hint.
    """
    if dry_run is None or context is None:
        return None
    if dry_run(_apply(context, patch, drop)):
        return None
    hint = {"action": "repost", "set": patch, "drop": list(drop),
            "authority": LADDER_AUTHORITY_REF, "gate_dry_run": "admitted"}
    if requires:
        hint["requires"] = list(requires)
    return hint


def _named_rung(rung):
    """Unverified rungs: the name and what it needs, never guessed fields."""
    hint = {"rung": rung, "verify": "repost and read the 409 next_admissible"}
    if rung == "design_round":
        hint["requires"] = ["design_decision_id signed in the policy snapshot "
                            "(python -m agent_crew.design_decision_id)"]
    elif rung == "corrective_round":
        hint["requires"] = ["approved design review", "model_escalation naming the "
                            "implementer family and the model in corrective_strategy"]
    return hint


def next_admissible_for_refusal(conn, *, project, reason, task_id, context,
                                blocking_task_id=None, parsed=None,
                                dry_run: Optional[DryRun] = None):
    """The exact fields to repost after a mechanical refusal, else ``None``."""
    if reason not in MECHANICAL_REASONS or not isinstance(context, dict):
        return None
    rows = _Rows(conn, project, parsed)
    prev = context.get("prev_task_id")
    grant = context.get("technical_extra_round")
    grant = grant if isinstance(grant, dict) else {}

    if reason in ("design_authority:invalid_capability",
                  "invalid_technical_extra_round:design_capability_mismatch"):
        if "design_reconciliation" not in grant:
            return None
        root = rows.root(prev) if isinstance(prev, str) else None
        state = ladder_state(conn, rows, root) if root else {"designs": 0}
        patch = {"context.capability_id": "lineage_design_round",
                 "context.technical_extra_round.design_reconciliation": state["designs"] + 1,
                 "context.technical_extra_round.authorizer": "alfred"}
        return _repost(patch, context=context, dry_run=dry_run,
                       requires=["design_decision_id signed in the policy snapshot "
                                 "(python -m agent_crew.design_decision_id)"])

    if reason == "invalid_replacement_target:not_failed":
        target = context.get("replaces_task_id") or grant.get("replaces_task_id")
        entry = rows.by_id.get(target)
        if entry is None:
            return None
        head = entry[1].get("result_commit")
        if not isinstance(head, str) or not _SHA_RE.fullmatch(head):
            return None
        return {"action": "review_then_corrective", "authority": LADDER_AUTHORITY_REF,
                "steps": [
                    {"task_type": "review", "prev_task_id": target, "reviewed_sha": head,
                     "pr_number": entry[0]["pr_number"] or entry[1].get("pr_number")},
                    {"task_type": "implement", "set": {"context.prev_task_id": "$steps[0].task_id"},
                     "drop": ["context.replaces_task_id",
                              "context.technical_extra_round.replaces_task_id"]},
                ]}

    if not isinstance(prev, str) or prev not in rows.by_id:
        return None
    root = rows.root(prev)
    state = ladder_state(conn, rows, root)

    if reason in ("review_already_used", "durable_refusal_required", "fix_budget_exhausted"):
        if grant:
            for candidate in _refused_unused(conn, rows, root):
                if candidate == prev:
                    continue
                drop = (["context.replaces_task_id"] if "replaces_task_id" in context else []) + (
                    ["context.technical_extra_round.replaces_task_id"]
                    if "replaces_task_id" in grant else [])
                return _repost({"context.prev_task_id": candidate}, drop,
                               context=context, dry_run=dry_run)
        review = _latest_review(rows, root)
        if review is None:
            return None
        # A drafted grant is kept as drafted; only its predecessor moves.
        rung = grant.get("grant_kind") if grant else next_rung(state)
        if rung is None:
            return None
        if grant:
            then = {"set": {"context.prev_task_id": "$steps[0].task_id"}}
        elif rung in _UNVERIFIED_RUNGS:
            then = _named_rung(rung)
        else:
            then = {"set": _rung_patch(project, rung, state, "$steps[0].task_id")}
        return {"action": "test_then_round", "authority": LADDER_AUTHORITY_REF,
                "rung": rung,
                "steps": [
                    {"task_type": "test", "prev_task_id": review,
                     "why": "the crew records successor_refused on a failing test"},
                    {"task_type": "implement", **then,
                     "only_if": "the test row fails with successor_refused"},
                ]}

    if reason == "extra_rounds_exhausted":
        rung = next_rung(state)
        if rung is None:
            return None
        # The corrective model is judgement; the other rungs are only proposed
        # once the gate's own dry run admits them (the design id included).
        if rung == "corrective_round" or dry_run is None:
            return {"action": "repost", "authority": LADDER_AUTHORITY_REF,
                    "set": {"context.prev_task_id": prev}, **_named_rung(rung)}
        requires = (["design_decision_id signed in the policy snapshot "
                     "(python -m agent_crew.design_decision_id)"] if rung == "design_round" else [])
        hint = _repost(_rung_patch(project, rung, state, prev), context=context,
                       dry_run=dry_run, requires=requires)
        if hint is not None:
            hint["rung"] = rung
        return hint
    return None


def next_admissible_for_review(conn, *, project, review_task_id, parsed=None):
    """The next rung for a review/test whose successor was cap-refused (notice use)."""
    rows = _Rows(conn, project, parsed)
    if review_task_id not in rows.by_id:
        return None
    root = rows.root(review_task_id)
    state = ladder_state(conn, rows, root)
    rung = next_rung(state)
    if rung is None:
        return None
    if rung in _UNVERIFIED_RUNGS:
        return {"action": "enqueue", "root": root, "authority": LADDER_AUTHORITY_REF,
                **_named_rung(rung)}
    patch = _rung_patch(project, rung, state, review_task_id)
    return {"action": "enqueue", "rung": rung, "root": root, "set": patch,
            "authority": LADDER_AUTHORITY_REF}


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
