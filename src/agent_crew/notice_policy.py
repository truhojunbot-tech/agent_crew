"""Decide in code whether a coordinator notice needs a coordinator wake.

Owner 20988/20996: each coordinator wake costs ~0.8M tokens, and in the 24h
audit (12-25 22Z..12-26 22Z) most notices described a state the crew could
check itself: a lineage_end for a PR that was already merged/closed, a row
superseded by a newer live row on the same PR or branch, an informational
ChatGPT repost, or the n-th copy of the same pool hold or refusal.

The decision is pure (``decide``) over the typed notice fields plus three
facts read at notice time (``gather_facts``): the PR landing state, the
newest live row on the same PR/branch, and an earlier wake for the same
(item, reason) key. The emitter appends ``wake=none why=<reason>`` or
``wake=coordinator ev=<evidence>`` to the body; the blackboard sink stores a
``wake=none`` notice without waking anybody (it still clears
CREW_TERMINAL_UNSEEN because the notice is stored).

Nothing here changes admission, refusal or ladder logic.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Callable, Optional

logger = logging.getLogger(__name__)

#: Rows on the same PR/branch in these states mean the lineage moved on.
_LIVE_STATUSES = ("pending", "in_progress", "blocked", "completed")
#: One wake per (item, reason) within this window.
DEFAULT_DEDUPE_TTL_S = 86400.0
WAKE_KEY_EVENT = "notice_wake_key"

_FIELD_RE = re.compile(r"(?<![\w/])([a-z_]+)=(\S*)")
_URL_RE = re.compile(r"https?://\S+")
_NUM_RE = re.compile(r"\d+(?:[.:\-T]\d+)*Z?")


@dataclass(frozen=True)
class NoticeFacts:
    pr_state: str = "unknown"          # merged | closed | open | unknown
    pr_head: str = ""
    superseded_by: str = ""            # newer live task id on same PR/branch
    duplicate_of: str = ""             # earlier woken task for the same key


@dataclass(frozen=True)
class Decision:
    wake: bool
    why: str
    key: str = ""
    evidence: str = ""

    def tag(self) -> str:
        if not self.wake:
            return f" wake=none why={self.why}"
        return f" wake=coordinator why={self.why}" + (f" ev={self.evidence}" if self.evidence else "")


def parse_fields(message: str) -> dict:
    fields: dict = {}
    for name, value in _FIELD_RE.findall(message or ""):
        fields.setdefault(name, value)
    return fields


def reason_class(detail: str) -> str:
    """Stable reason text: URLs and numbers removed, so repeats collapse."""
    text = _URL_RE.sub("<url>", detail or "")
    text = _NUM_RE.sub("#", text)
    return " ".join(text.split())[:120]


def item_of(fields: dict, task_id: str) -> str:
    repo = fields.get("repo") or ""
    pr = fields.get("pr_number") or fields.get("pr") or ""
    if pr:
        return f"{repo}#pr{pr}"
    branch = fields.get("branch") or ""
    if branch:
        return f"{repo}@{branch}"
    return f"{repo}:{fields.get('lineage_head') or fields.get('lineage_root') or task_id}"


def wake_key(kind: str, fields: dict, task_id: str, detail: str) -> str:
    if kind == "pool_hold_parked":
        # One hold decision parks many rows; the item is the hold itself.
        return f"pool_hold_parked|{reason_class(fields.get('reason', '') + ' ' + detail)}"
    if kind == "lineage_end":
        reason = f"{fields.get('task_type', '')}:{fields.get('status', '')}:{fields.get('reason_code', '')}"
        return f"lineage_end|{item_of(fields, task_id)}|{reason}"
    return f"{kind}|{item_of(fields, task_id)}|{reason_class(detail)}"


def decide(kind: str, fields: dict, facts: NoticeFacts, *, task_id: str = "",
           detail: str = "") -> Decision:
    """Pure wake decision for one coordinator notice."""
    key = wake_key(kind, fields, task_id, detail)
    evidence = (f"pr:{facts.pr_state}{'@' + facts.pr_head[:8] if facts.pr_head else ''}"
                f",live:{facts.superseded_by or 'none'}")
    if kind in ("malformed_stored_row",):
        return Decision(True, "malformed_row", key, evidence)
    if kind.startswith("cascade_enqueue_locked_"):
        if "outbox_reopened=1" in detail:
            return Decision(False, "auto_replay_outbox", key)
        return Decision(True, "cascade_lock_no_replay", key, evidence)
    if kind == "lineage_end" and fields.get("status") in ("completed", "cancelled"):
        # A finished lineage is a record. Approved-unmerged PRs are owned by
        # the merge driver (alfred#768) and pr inventory, not by a wake.
        return Decision(False, f"terminal_{fields.get('status')}", key)
    if kind == "chatgpt_review_reposted":
        # The crew already reposted; the timeout notice is the action point.
        return Decision(False, "crew_reposted", key)
    if facts.pr_state == "merged":
        return Decision(False, "pr_merged", key)
    if facts.pr_state == "closed":
        return Decision(False, "pr_closed", key)
    if facts.superseded_by:
        return Decision(False, f"superseded_by={facts.superseded_by}", key)
    if facts.duplicate_of:
        return Decision(False, f"dup_of={facts.duplicate_of}", key)
    return Decision(True, "first", key, evidence)


# ── facts read at notice time ────────────────────────────────────────────

def _pr_number(fields: dict, task) -> Optional[int]:
    raw = fields.get("pr_number") or (getattr(task, "pr_number", None) if task else None)
    if raw in (None, "") and task is not None and isinstance(task.context, dict):
        raw = task.context.get("pr_number")
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def superseding_row(queue, task, pr_number: Optional[int]) -> str:
    """Newest live row on the same PR or branch created after ``task``."""
    if task is None:
        return ""
    conn = queue._connect()
    try:
        params: list = [task.task_id, task.task_id]
        clauses = []
        if pr_number:
            clauses.append("pr_number=?")
            params.append(pr_number)
        if task.branch:
            clauses.append("branch=?")
            params.append(task.branch)
        if not clauses:
            return ""
        marks = ",".join("?" for _ in _LIVE_STATUSES)
        row = conn.execute(
            f"SELECT task_id FROM tasks WHERE task_id<>? "
            f"AND created_at>(SELECT created_at FROM tasks WHERE task_id=?) AND ({' OR '.join(clauses)}) "
            f"AND status IN ({marks}) ORDER BY created_at DESC LIMIT 1",
            (*params, *_LIVE_STATUSES)).fetchone()
        return str(row[0]) if row else ""
    finally:
        conn.close()


def earlier_wake(queue, key: str, *, now: float, ttl: float) -> str:
    conn = queue._connect()
    try:
        row = conn.execute(
            "SELECT task_id FROM task_exec_events WHERE event=? AND at>=? "
            "AND json_extract(fields, '$.key')=? ORDER BY event_id ASC LIMIT 1",
            (WAKE_KEY_EVENT, now - ttl, key)).fetchone()
        return str(row[0]) if row else ""
    finally:
        conn.close()


def _default_pr_lookup(pr_number: int, repo: str) -> dict:
    from agent_crew.github import pr_landing_metadata
    return pr_landing_metadata(pr_number, repo=repo or None, timeout=5.0)


def settled_without_facts(kind: str, fields: dict, detail: str) -> bool:
    """True when ``decide`` does not depend on any looked-up fact."""
    blank = decide(kind, fields, NoticeFacts(), detail=detail)
    return not blank.wake or blank.why == "malformed_row" or kind.startswith(
        "cascade_enqueue_locked_")


def pr_lookup_enabled() -> bool:
    return os.getenv("AGENT_CREW_NOTICE_PR_LOOKUP", "1").strip().lower() not in (
        "0", "false", "off", "no")


def gather_facts(queue, task, kind: str, fields: dict, task_id: str, detail: str, *,
                 pr_lookup: Optional[Callable[[int, str], dict]] = None,
                 now: Optional[float] = None) -> NoticeFacts:
    now = time.time() if now is None else now
    if settled_without_facts(kind, fields, detail):
        return NoticeFacts()
    pr_number = _pr_number(fields, task)
    state, head = "unknown", ""
    if pr_number and (pr_lookup is not None or pr_lookup_enabled()):
        try:
            meta = (pr_lookup or _default_pr_lookup)(pr_number, fields.get("repo") or "")
            state = str(meta.get("state") or "unknown")
            head = str(meta.get("head_sha") or "")
        except Exception:
            logger.exception("notice policy: PR lookup failed pr=%s", pr_number)
    try:
        newer = superseding_row(queue, task, pr_number)
    except Exception:
        logger.exception("notice policy: superseding lookup failed task=%s", task_id)
        newer = ""
    try:
        dup = earlier_wake(queue, wake_key(kind, fields, task_id, detail), now=now,
                           ttl=float(os.getenv("AGENT_CREW_NOTICE_DEDUPE_TTL_S",
                                               DEFAULT_DEDUPE_TTL_S)))
    except Exception:
        logger.exception("notice policy: dedupe lookup failed task=%s", task_id)
        dup = ""
    return NoticeFacts(pr_state=state, pr_head=head, superseded_by=newer,
                       duplicate_of=dup if dup != task_id else "")


def policy_enabled() -> bool:
    return os.getenv("AGENT_CREW_NOTICE_WAKE_POLICY", "1").strip().lower() not in (
        "0", "false", "off", "no")


def annotate(queue, task, task_id: str, kind: str, message: str, detail: str, *,
             pr_lookup=None, limit: int = 1000) -> tuple[str, Optional[Decision]]:
    """Return the message with its wake tag. Fails open: on any error the
    original message goes out unchanged (it wakes as before)."""
    if not policy_enabled():
        return message, None
    try:
        fields = parse_fields(message)
        facts = gather_facts(queue, task, kind, fields, task_id, detail, pr_lookup=pr_lookup)
        decision = decide(kind, fields, facts, task_id=task_id, detail=detail)
        tag = decision.tag()
        body = message[: max(0, limit - len(tag))]
        return body + tag, decision
    except Exception:
        logger.exception("notice policy failed task=%s kind=%s", task_id, kind)
        return message, None


def record_wake(queue, task_id: str, decision: Optional[Decision]) -> None:
    """Remember a delivered wake so the next copy of its key stays quiet."""
    if decision is None or not decision.wake or not decision.key:
        return
    try:
        queue.record_exec_event(task_id, WAKE_KEY_EVENT, key=decision.key)
    except Exception:
        logger.exception("notice policy: wake key record failed task=%s", task_id)


def as_json(decision: Decision) -> str:
    return json.dumps({"wake": decision.wake, "why": decision.why, "key": decision.key})
