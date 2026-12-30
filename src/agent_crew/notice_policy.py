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

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Callable, Optional

logger = logging.getLogger(__name__)

#: Rows on the same PR/branch in these states mean the lineage moved on. A
#: completed row is not one: a finished review/test under a merge-path notice
#: is exactly the state the notice reports.
_LIVE_STATUSES = ("pending", "in_progress", "blocked")
#: Merge-path notices report work the crew could not finish itself; a newer
#: row on the same PR never answers them. Every ``merge_*`` kind counts too
#: (bookkeeping, replay, gate refusals).
MERGE_PATH_KINDS = frozenset({
    "merge_left_to_coordinator", "merge_test_pass_missing", "same_base_publication_blocked",
    "merge_bookkeeping_failed", "merge_replay_refused",
})
#: Identity fields that come from the stored row when there is one. Text in a
#: task id or detail must never override them (``task=x pr_number=1``).
_IDENTITY_FIELDS = ("pr_number", "pr", "repo", "branch", "lineage_head", "lineage_root",
                    "_review_unpublished", "_merge_failed")
#: Branch names that many unrelated rows share; never a supersession key.
_SHARED_BRANCHES = frozenset({"", "main", "master", "HEAD"})
_TAG_ID_RE = re.compile(r"[^A-Za-z0-9_.:\-]")
#: One wake per (item, reason) within this window.
DEFAULT_DEDUPE_TTL_S = 86400.0
WAKE_KEY_EVENT = "notice_wake_key"
MERGE_RECHECK_FAILED = "merge_ci_recheck_failed"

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


def _id_digest(value: str) -> str:
    """Whole stored id in the dedupe key; _safe_id truncates (Codex PR 1452 r4 P1-2)."""
    import hashlib
    return hashlib.sha256(str(value or "").encode("utf-8", "surrogatepass")).hexdigest()[:24]


def _safe_id(value: str) -> str:
    """Stored ids go into the tag after the body sanitizer; they must not
    carry spaces or ``=`` that would read as another field."""
    return _TAG_ID_RE.sub("_", str(value or ""))[:120]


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


def is_merge_path(kind: str) -> bool:
    return kind in MERGE_PATH_KINDS or kind.startswith("merge_")


def item_of(fields: dict, task_id: str) -> str:
    """The item a notice is about: PR or branch, always with its lineage, so
    two independent roots on one PR never share a key. ``annotate`` fills
    ``_project``/``_pr``/``_lineage`` from the stored row."""
    repo = fields.get("repo") or fields.get("_project") or ""
    lineage = (fields.get("lineage_head") or fields.get("lineage_root")
               or fields.get("_lineage") or task_id)
    pr = fields.get("pr_number") or fields.get("pr") or fields.get("_pr") or ""
    if pr:
        return f"{repo}#pr{pr}:{lineage}"
    branch = fields.get("branch") or ""
    if branch and branch not in _SHARED_BRANCHES:
        return f"{repo}@{branch}:{lineage}"
    return f"{repo}:{lineage}"


def wake_key(kind: str, fields: dict, task_id: str, detail: str) -> str:
    if kind == "pool_hold_parked":
        # One hold decision parks many rows; the item is the hold itself.
        return f"pool_hold_parked|{reason_class(fields.get('reason', '') + ' ' + detail)}"
    if kind == "lineage_end" or kind.startswith("lineage_end:"):
        reason = f"{fields.get('task_type', '')}:{fields.get('status', '')}:{fields.get('reason_code', '')}"
        return (f"lineage_end|{item_of(fields, task_id)}|{_id_digest(task_id)}|{reason}"
                f"|{reason_class(detail)}")
    # The raw row id is part of the key: dedupe is one row repeating one
    # notice, never two rows whose ids differ only in numbers (PR 1452 r3).
    return f"{kind}|{item_of(fields, task_id)}|{_id_digest(task_id)}|{reason_class(detail)}"


def explicit_lineage_wake(kind: str, fields: dict) -> Optional[str]:
    """These unresolved decisions take precedence over state-only filtering."""
    if kind.startswith("lineage_end:"):
        # lineage_end:<failure> (e.g. cascade_enqueue_failed) is a broken
        # cascade, never a finished record.
        return "lineage_end_failure"
    if kind == "lineage_end" and fields.get("_review_unpublished"):
        # A verdict withheld from the PR leaves nothing published and no
        # follow-up row: the coordinator must decide (Codex PR 1452 crew P1).
        return "review_unpublished"
    if (kind == "lineage_end" and fields.get("_merge_failed")
            and fields.get("status") == "completed"):
        # Immediate merge failures can rely on the completed test's notice.
        return "merge_failed"
    return None


def decide(kind: str, fields: dict, facts: NoticeFacts, *, task_id: str = "",
           detail: str = "") -> Decision:
    """Pure wake decision for one coordinator notice."""
    key = wake_key(kind, fields, task_id, detail)
    newer, dup = _safe_id(facts.superseded_by), _safe_id(facts.duplicate_of)
    head = _safe_id(facts.pr_head[:8])
    evidence = (f"pr:{_safe_id(facts.pr_state)}{'@' + head if head else ''}"
                f",live:{newer or 'none'}")
    if kind in ("malformed_stored_row",):
        return Decision(True, "malformed_row", key, evidence)
    if kind.startswith("cascade_enqueue_locked_"):
        return Decision(True, "cascade_lock_no_replay", key, evidence)
    reason = explicit_lineage_wake(kind, fields)
    if reason:
        return Decision(True, reason, key, evidence)
    if kind == "lineage_end" and fields.get("status") in ("completed", "cancelled"):
        # A finished lineage is a record. Approved-unmerged PRs are owned by
        # the merge driver (alfred#768) and pr inventory, not by a wake.
        return Decision(False, f"terminal_{fields.get('status')}", key)
    if kind == "chatgpt_review_reposted":
        # The crew already reposted; the timeout notice is the action point.
        return Decision(False, "crew_reposted", key)
    if is_merge_path(kind):
        # A remote merge does not settle failed local bookkeeping, and a newer
        # row does not either: merge-path failures always wake.
        return Decision(True, "merge_path", key, evidence)
    if facts.pr_state == "merged":
        return Decision(False, "pr_merged", key)
    if facts.pr_state == "closed":
        return Decision(False, "pr_closed", key)
    if facts.superseded_by:
        return Decision(False, f"superseded_by={newer}", key)
    if facts.duplicate_of:
        return Decision(False, f"dup_of={dup}", key)
    return Decision(True, "first", key, evidence)


# ── facts read at notice time ────────────────────────────────────────────

def _pr_number(fields: dict, task) -> Optional[int]:
    raw = fields.get("pr_number") or (getattr(task, "pr_number", None) if task else None)
    if raw in (None, "") and task is not None and isinstance(task.context, dict):
        raw = task.context.get("pr_number")
    from agent_crew.protocol import normalize_pr_number
    value = normalize_pr_number(raw)
    return value if value and value > 0 else None


def lineage_root_of(task) -> str:
    ctx = task.context if task is not None and isinstance(task.context, dict) else {}
    root = ctx.get("lineage_root_task_id")
    return root if isinstance(root, str) and root else (task.task_id if task else "")


def superseding_row(queue, task, pr_number: Optional[int]) -> str:
    """Newest live row of the same project and lineage, on the same PR or
    (non-shared) branch, created after ``task``."""
    if task is None:
        return ""
    # A known PR binds: a row on another PR never supersedes this one, even
    # on the same branch (Codex PR 1452 r4 P1-5).
    if pr_number:
        clauses, params = ["pr_number=?"], [pr_number]
    elif task.branch and task.branch not in _SHARED_BRANCHES:
        clauses, params = ["branch=?"], [task.branch]
    else:
        return ""
    conn = queue._connect()
    try:
        marks = ",".join("?" for _ in _LIVE_STATUSES)
        rows = conn.execute(
            f"SELECT task_id, context FROM tasks WHERE task_id<>? AND project=? "
            f"AND created_at>(SELECT created_at FROM tasks WHERE task_id=?) AND ({' OR '.join(clauses)}) "
            f"AND status IN ({marks}) ORDER BY created_at DESC LIMIT 50",
            (task.task_id, getattr(task, "project", "") or "", task.task_id,
             *params, *_LIVE_STATUSES)).fetchall()
    finally:
        conn.close()
    for task_id, raw in rows:
        try:
            ctx = json.loads(raw) if raw else {}
        except (TypeError, ValueError):
            continue
        ctx = ctx if isinstance(ctx, dict) else {}
        # Only a row that continues or replaces this one: sharing a root is
        # not evidence the newer row covers this row's decision.
        if task.task_id in (ctx.get("prev_task_id"), ctx.get("replaces_task_id")):
            return str(task_id)
    return ""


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
    return pr_landing_metadata(pr_number, repo=repo, timeout=5.0)


def _on_event_loop() -> bool:
    """Notices are also emitted from async dispatcher paths; a blocking
    GitHub call there would stall the loop, so the lookup is skipped."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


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
    # Only one suppression is applied: the same row repeating the same
    # notice. PR state and newer rows are not read: five review rounds on
    # PR 1452 showed each can hide an unresolved decision (wrong PR, unrelated
    # sibling, unrecovered artifact), so neither may silence a notice.
    newer, state, head = "", "unknown", ""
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


def merge_recheck_kind(pr: int, attempt: int, error: str) -> str:
    """Scope the review's delivery lease to this merge attempt and head."""
    return f"{MERGE_RECHECK_FAILED}:{pr}:{attempt}:{_id_digest(error)}"


def _merge_op_failed(queue, pr: int, review_id: str | None) -> bool:
    """Does this failure still need a wake from the completed test?"""
    op = queue.external_op_get(f"merge:pr:{pr}") if queue is not None else None
    if not isinstance(op, dict):
        return False
    state = op.get("state")
    error = op.get("last_error") or ""
    if state != "failed" and not (state == "skipped" and "CI pending timed out" in error):
        return False
    # A late or retried lineage_end must not wake again for a recheck
    # whose notice was committed with this exact failure.
    kind = merge_recheck_kind(pr, op["attempt"], error)
    return not review_id or queue.coordinator_notice_detail(review_id, kind) is None


def lineage_wake_fields(queue, task, kind: str) -> dict:
    """Stored evidence shared by suppression, recovery and wake annotation."""
    if kind != "lineage_end":
        return {}
    ctx = task.context if isinstance(task.context, dict) else {}
    if ctx.get("review_publication"):
        return {"_review_unpublished": "1"}
    if getattr(task, "task_type", None) == "test":
        pr = _pr_number({}, task)
        if pr and _merge_op_failed(queue, pr, ctx.get("prev_task_id")):
            return {"_merge_failed": "1"}
    return {}


def requires_lineage_wake(queue, task, kind: str) -> bool:
    # A #268 hold is a pending decision even if another row continues work.
    if task.status == "needs_human":
        from agent_crew.pipeline import pr_number_mismatch
        if pr_number_mismatch(task.pr_number, task.context.get("pr_number")):
            return True
    fields = lineage_wake_fields(queue, task, kind)
    fields["status"] = task.status
    return explicit_lineage_wake(kind, fields) is not None


def annotate(queue, task, task_id: str, kind: str, message: str, detail: str, *,
             pr_lookup=None, limit: int = 1000,
             repo: Optional[str] = None) -> tuple[str, Optional[Decision]]:
    """Return the message with its wake tag. Fails open: on any error the
    original message goes out unchanged (it wakes as before)."""
    if not policy_enabled():
        return message, None
    try:
        fields = parse_fields(message)
        # Identity only from stored rows: parsed body text never names the PR,
        # repo, branch or lineage (work-intent notices have no row, so they
        # carry no PR identity and get no PR lookup).
        for name in _IDENTITY_FIELDS:
            fields.pop(name, None)
        if task is not None:
            ctx = task.context if isinstance(task.context, dict) else {}
            fields["_project"] = getattr(task, "project", "") or ""
            stored_repo = repo if repo is not None else ctx.get("repo")
            if isinstance(stored_repo, str) and stored_repo:
                fields["repo"] = stored_repo
            pr = _pr_number({}, task)
            if pr:
                fields["pr_number"] = str(pr)
            if getattr(task, "branch", None):
                fields["branch"] = task.branch
            fields["_lineage"] = lineage_root_of(task)
            fields.update(lineage_wake_fields(queue, task, kind))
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
