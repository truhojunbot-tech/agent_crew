import json
import contextlib
import contextvars
import copy
import fcntl
import hashlib
import logging
import math
import os
import re
import shlex
import stat
import sqlite3
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field as dataclass_field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator, List, Mapping, Optional, Sequence, TypeVar

from agent_crew.anomaly import _extract_repo_from_url, auto_detect_expected_repos
from agent_crew.cea import adapters as _cea_adapters
from agent_crew.cea import callsites as _cea_callsites
from agent_crew.cea import cascade_contract as _cea_cascade
from agent_crew.cea import store as _cea_store
from agent_crew.cea import signed_receipt as _signed_receipt
from agent_crew.cea import shadow_decision_log as _shadow_decision_log
from agent_crew.cea import validator as _cea_validator
from agent_crew.cea.auth import in_process_caller as _cea_in_process_caller
from agent_crew.cea.engine import EngineConfig as _CeaEngineConfig, get_engine as _cea_get_engine
from agent_crew import task_state as _task_state
from agent_crew.cea.intent import (
    CallerProvenance as _CeaProvenance, Intent as _CeaIntent,
    IntentIdentity as _CeaIdentity, InvalidScopeAnchor as _CeaInvalidScopeAnchor,
    Target as _CeaTarget, WorkClass as _CeaWorkClass,
    canonical_anchors as _cea_canonical_anchors,
    canonical_scope_anchor as _cea_canonical_scope_anchor)
from agent_crew.cea.schema import canonical_json as _cea_canonical_json
from agent_crew.cea.store import ensure_schema as _cea_ensure_schema
from agent_crew.cea.validator import ValidationOutcome as _CeaOutcome
from agent_crew import notice_policy, pool_signal, lineage_shadow
from agent_crew.lineage_human_gate import (
    DESIGN_CORRECTIVE_V1, TEST_NOT_RUN_CODES, LineageHumanGateError, check_design_route,
    check_tier3_round, design_route_binding, model_escalation_refusal, task_failure_rca,
    _LINK_KEYS as _LINEAGE_LINK_KEYS,
)
from agent_crew.context_identity import CONTEXT_SCHEMA_VERSION
from agent_crew.protocol import (
    DefaultPriority, GateRequest, TaskRequest, TaskResult, RESULT_BRANCH_CONTEXT_KEY,
    RESULT_COMMIT_CONTEXT_KEY, normalize_pr_number as _normalize_pr_number,
    validate_review_result,
)
from agent_crew.role_mapping import (
    GEMINI_ATHENA_ONLY, ROLE_BOUND_PROVIDERS, TASK_TYPE_TO_ROLE, RoleResolutionError,
    effective_role_mapping, enforce_agy_claude_role, is_agy_claude,
    gemini_athena_only_refusal, gemini_context_refusal, is_gemini_family, provider_family,
    provider_pin_refusal, provider_task_types,
    refuse_gemini_implementer_unbound, refuse_gemini_outside_athena, role_policy_refusal,
)
from agent_crew.telemetry import TaskTelemetry, TaskTelemetryAdapter, default_telemetry_adapter
from agent_crew.tokenomics_canary import SUPPRESSED_REASON as _CANARY_SUPPRESSED_REASON
from agent_crew.tokenomics_shadow import shadow_recommendation, shadow_recommendation_for_task_id
from agent_crew.risk_tier import (InvalidRiskTierError, RISK_DECLARATION_FIELDS,
                                  risk_declaration)


@dataclass
class RequestSqliteTiming:
    """Mutable timing shared with FastAPI's copied threadpool context."""

    lock_wait_seconds: float = 0.0
    lock_hold_seconds: float = 0.0
    lock_hold_max_seconds: float = 0.0
    lock_txn_count: int = 0
    _lock: threading.Lock = dataclass_field(default_factory=threading.Lock, repr=False)

    def add(self, *, wait: float = 0.0, hold: float = 0.0,
            txn_started: bool = False) -> None:
        with self._lock:
            self.lock_wait_seconds += wait
            self.lock_hold_seconds += hold
            self.lock_hold_max_seconds = max(self.lock_hold_max_seconds, hold)
            self.lock_txn_count += int(txn_started)


request_sqlite_timing: contextvars.ContextVar[RequestSqliteTiming | None] = (
    contextvars.ContextVar("request_sqlite_timing", default=None)
)


class _TimedConnection(sqlite3.Connection):
    """Time the queue's existing BEGIN IMMEDIATE transactions, without changing them."""

    def _finish_write_lock(self) -> None:
        started = getattr(self, "_write_lock_started", None)
        if started is not None:
            self._write_lock_timing.add(hold=time.perf_counter() - started)
            self._write_lock_started = None

    def execute(self, sql, parameters=(), /):
        statement = sql.lstrip().upper()
        if statement.startswith("BEGIN IMMEDIATE"):
            timing = request_sqlite_timing.get()
            if timing is not None:
                started = time.perf_counter()
                try:
                    result = super().execute(sql, parameters)
                finally:
                    timing.add(wait=time.perf_counter() - started)
                # Failed BEGINs still contribute wait, but never start a new hold.
                self._write_lock_timing = timing
                self._write_lock_started = time.perf_counter()
                timing.add(txn_started=True)
                return result
        result = super().execute(sql, parameters)
        if statement in ("COMMIT", "ROLLBACK"):
            self._finish_write_lock()
        return result

    def commit(self):
        result = super().commit()
        self._finish_write_lock()
        return result

    def rollback(self):
        result = super().rollback()
        self._finish_write_lock()
        return result

    def close(self):
        self._finish_write_lock()
        return super().close()


def merge_receipt_stop(op, head_sha: str, cap: int) -> str:
    """Existing receipt protections apply both before reset and before rearming."""
    if not op:
        return ""
    if op["state"] == "done":
        return "merged"
    error = op["last_error"] or ""
    if op["state"] == "skipped" and error.startswith(f"head={head_sha} CI pending timed out"):
        return "ci_timeout"
    if op["state"] != "failed" or (head_sha and not error.startswith(f"head={head_sha} ")):
        return ""
    if error.startswith(f"head={head_sha} CI red:"):
        return "ci_red"
    return "merge_attempt_cap" if op["attempt"] >= cap else ""


def is_sqlite_locked_error(exc: BaseException) -> bool:
    """True when ``exc`` is SQLite lock contention (database/table locked)."""
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    code = getattr(exc, "sqlite_errorcode", 0)
    if code and (code & 0xff) in (5, 6):  # SQLITE_BUSY / SQLITE_LOCKED, including extended codes
        return True
    msg = str(exc).lower()
    return "database is locked" in msg or "database table is locked" in msg


def retry_on_sqlite_lock(
    fn: Callable, *args, attempts: int = 3, base_delay_s: float = 0.05, **kwargs
):
    """Run ``fn(*args, **kwargs)`` with bounded backoff on SQLite lock contention."""
    max_attempts = max(1, int(attempts))
    for attempt in range(max_attempts):
        try:
            return fn(*args, **kwargs)
        except sqlite3.OperationalError as exc:
            if not is_sqlite_locked_error(exc) or attempt == max_attempts - 1:
                raise
            time.sleep(base_delay_s * (2 ** attempt))


#: Why a task was cancelled, as written into the ``task_exec`` end event and the
#: receipt's REVOKED note. One vocabulary for both, so the history and the
#: receipt agree on the cause.
CANCEL_REASON_ATTEMPT = "cancelled_attempt"
#: An expiry: the lease went idle past its bound. Still a cancel, still through
#: :meth:`TaskQueue.cancel` — the reason is what differs, not the mechanism.
CANCEL_REASON_STALE_LEASE = "STALE_LEASE"

#: Statuses a task can no longer be cancelled *out of*. A row here has already
#: been decided: the attempt posted a result, expired, or was revoked. Cancelling
#: one retroactively would revoke a completed attempt's authorization and orphan
#: the successors it legitimately spawned, so :meth:`TaskQueue.cancel` refuses.
#: ⛔Not an allowlist of the opposite: ``orphaned``, ``blocked`` and ``needs_human`` rows are
#:   still live work an operator must be able to cancel (see :meth:`cancel`).
TERMINAL_TASK_STATUSES = frozenset(
    {"completed", "failed", "cancelled", "timed_out"})


class PausedError(Exception):
    """#314 P0-1: runtime STOP 활성 시 실행생성 mutation(enqueue)이 원자적으로 거부됐음을 알림.
    호출측(result cascade 등)은 이를 잡아 successor 생성 대신 suppression으로 처리한다."""
    pass

class AdmissionRefused(Exception):
    """ADR P2: a call site's receipt check refused, and the runtime is enforcing.

    Carries the validator's own answer rather than a re-phrasing of it, so the
    adapter that catches this reports what the contract said and not what the
    adapter guessed it meant.
    """

    def __init__(self, gate):
        self.gate = gate
        self.point = gate.point.value
        self.outcome = gate.outcome.value
        self.receipt_id = gate.receipt_id
        super().__init__(f"{gate.point.value} refused: {gate.reason}")


class LateResultRejected(RuntimeError):
    """Retain a late payload as evidence without reopening a decided lineage."""
    code = "LATE_RESULT_REJECTED"

    def __init__(self, status: str, fallback_task_id: Optional[str] = None):
        self.status = status
        self.fallback_task_id = fallback_task_id
        super().__init__(f"LATE_RESULT_REJECTED: task already {status}")


class ParkedResultRejected(RuntimeError):
    """A result for a row that never ran is refused with no write (#1050).

    A ``waiting_pool`` row has not been dispatched, so nothing can have
    finished or timed out. At the worker-facing entry points neither can any
    row without dispatch provenance (see ``_refuse_undispatched_result_on``).
    """
    code = "PARKED_RESULT_REJECTED"

    def __init__(self, status: str):
        self.status = status
        super().__init__(f"PARKED_RESULT_REJECTED: task is {status} and was never "
                         "dispatched; result refused")


class CompletedReviewRejected(RuntimeError):
    """A published review verdict cannot be replaced after its cascade ran."""

    def __init__(self):
        super().__init__("review already completed; submit a new review task instead")


class DuplicateReviewResult(RuntimeError):
    """An identical completed review was already stored and cascaded."""


class InvalidReviewResult(ValueError):
    """A worker's review is incomplete and must stay active."""


ResultBeforeCommit = Callable[[sqlite3.Connection, object, float], None]


#: queue ``task_type`` → P4 ``work_class``. ⛔Unknown types map to ``implement``,
#: the strictest row of ``REVIEW_FLOOR`` — a work class nobody declared must not
#: be the one that needs neither reviewer nor tester. §7 (step 2b) replaces this
#: guess with the adapter declaring its own work class.
_TASK_TYPE_WORK_CLASS = {
    "implement": _CeaWorkClass.IMPLEMENT,
    "fix": _CeaWorkClass.FIX,
    "review": _CeaWorkClass.REVIEW,
    "test": _CeaWorkClass.TEST,
    "merge": _CeaWorkClass.MERGE,
    "discuss": _CeaWorkClass.OPS,
    "ops": _CeaWorkClass.OPS,
}


def _index_design_binding(conn, task_id, admitted, binding):
    """Require the exact enqueue receipt before its enclosing transaction commits."""
    missing = LineageHumanGateError(task_id, "corrective_round:binding_missing")
    if not conn.in_transaction or not admitted or admitted.get("task_id") != task_id:
        raise missing
    try:
        conn.execute(
            "INSERT INTO design_corrective_admissions(task_id, receipt_id, receipt_sha256) "
            "VALUES (?, ?, ?)", (task_id, admitted["receipt_id"],
                                 hashlib.sha256(_cea_canonical_json(admitted).encode()).hexdigest()))
    except sqlite3.OperationalError:
        raise
    except sqlite3.Error as exc:
        raise missing from exc
    if design_route_binding(conn, task_id) != binding:
        raise missing


def _cea_str_tuple(value) -> tuple:
    """A tuple of non-empty strings, or ``()``. Anything else was not a list of anchors."""
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(str(v) for v in value if isinstance(v, str) and v.strip())


#: Context keys a caller already uses to declare the paths a task touches.
#: The same keys the deterministic risk classifier reads
#: (:func:`agent_crew.risk_tier.classify_task`), plus ``artifacts`` — one list of
#: declared paths per task, read by both, so a task cannot be "about src/x.py"
#: for tiering and about nothing for identity.
_CEA_DECLARED_PATH_KEYS = ("artifacts", "changed_paths", "paths", "files", "touches")

# Caller-provided identity input is bounded before it reaches an admission
# receipt: retain at most 16 canonical anchors, each at most 256 characters.
# Unsupported anchors are dropped; malformed explicit anchors reach the engine
# for an audited refusal. Queue and non-HTTP callers share the same rule.
_CEA_CALLER_SCOPE_ANCHOR_LIMIT = 16
_CEA_CALLER_SCOPE_ANCHOR_MAX_LENGTH = 256
# These additional namespaces occur in the L3 incident index. Dropping them
# makes a recorded BLOCK/REUSE unreachable by its own declared anchor.
_CEA_CALLER_SCOPE_ANCHOR_SCHEMES = frozenset({
    "task", "pr", "config", "module", "urn", "cap", "cmd", "commit", "op",
    "port", "route", "ssot",
})
_CEA_SCOPE_ANCHOR_SCHEME_RE = re.compile(r"^([A-Za-z][A-Za-z0-9+.\-]*):")
_CEA_COMMIT_RE = re.compile(r"\A[0-9a-fA-F]{40}(?:[0-9a-fA-F]{24})?\Z")


def _cea_declared_paths(ctx: dict) -> tuple[str, ...]:
    """The paths the task itself declares, in key order. ``()`` when it declares none."""
    values: list[str] = []
    for key in _CEA_DECLARED_PATH_KEYS:
        value = ctx.get(key)
        if isinstance(value, str):
            values.append(value)
        elif isinstance(value, (list, tuple)):
            values.extend(v for v in value if isinstance(v, str))
    return tuple(v for v in values if v.strip())


def _cea_canonical_or_none(anchors) -> Optional[tuple[str, ...]]:
    """:func:`canonical_anchors`, or ``None`` when some anchor has no canonical form.

    ⛔Never raises. :func:`intent_for_task` runs *before* admission, so an
      anchor nobody can spell must still reach the engine and be refused with a
      receipt (P7) — raising here would turn a BLOCK into a 500 and lose the
      audit row, which is the one thing P2 says must exist either way.
    """
    try:
        return _cea_canonical_anchors(anchors)
    except _CeaInvalidScopeAnchor:
        return None


def _cea_first_invalid_scope_anchor(anchors) -> Optional[str]:
    """Find a malformed explicit anchor for the engine to refuse with a receipt."""
    for anchor in anchors:
        try:
            _cea_canonical_scope_anchor(anchor)
        except _CeaInvalidScopeAnchor:
            # Refusal still goes through the engine, but never carry an
            # overlong caller value into its receipt.
            return (anchor if len(anchor) <= _CEA_CALLER_SCOPE_ANCHOR_MAX_LENGTH
                    else "../invalid-scope-anchor")
    return None


def _cea_sanitise_caller_scope_anchors(anchors, task_id: str) -> tuple[str, ...]:
    """Return bounded, portable caller anchors after canonicalisation."""
    own_task_anchor = _cea_canonical_scope_anchor(f"task://{task_id}")
    kept = set()
    for anchor in anchors:
        try:
            canonical = _cea_canonical_scope_anchor(anchor)
        except _CeaInvalidScopeAnchor:
            continue
        scheme = _CEA_SCOPE_ANCHOR_SCHEME_RE.match(canonical)
        if (len(canonical) > _CEA_CALLER_SCOPE_ANCHOR_MAX_LENGTH
                or (scheme and scheme.group(1).lower() not in _CEA_CALLER_SCOPE_ANCHOR_SCHEMES)
                or (canonical.startswith("task://") and canonical != own_task_anchor)
                or (canonical.startswith("task:") and not canonical.startswith("task://"))):
            continue
        kept.add(canonical)
    return tuple(sorted(kept)[:_CEA_CALLER_SCOPE_ANCHOR_LIMIT])


def _cea_repo(task: TaskRequest, ctx: dict, queue_identity: Optional[str]) -> str:
    """``target.repo``, from what is already known — never from a git call.

    In order: the context's own ``repo``; else ``task.project``, which
    :class:`~agent_crew.protocol.TaskRequest` documents as the ``owner/name``
    form; else the queue's own identity (``state.json``'s project / the state
    directory) that the caller's adapter had no transport to send.

    ⛔Deliberately no ``git remote`` read. Admission is on the enqueue path and
      a subprocess per task would put the queue's latency and failure modes at
      the mercy of a git invocation; every value here is already in hand.
    """
    return str(ctx.get("repo") or task.project or queue_identity or "").strip()


# ── successor lineage (P4: a retry is not new work) ────────────────────────
#
# Keys a successor carries naming the task it *continues*. ⛔``previous_task_id``
# is deliberately absent: that is session continuity — the task this provider
# ran *before* — not the same work. Folding it in would give every task in one
# session the first task's anchor, which is the collapse #51 exists to stop.
_CEA_LINEAGE_PARENT_KEYS = (
    "retry_of",                 # the lifecycle field, where a caller sets it
    "fallback_of",
    "fallback_from_task_id",    # what pipeline.auto_fallback actually writes
    "original_task_id",         # what server._auto_retry_failed_task writes
)
# This capability is deliberately an object identity, rather than context data:
# JSON clients can name any context key but cannot manufacture this value.  The
# two successor constructors below the server boundary pass it explicitly.
_CEA_SYSTEM_SUCCESSOR_PROVENANCE = object()
_CEA_LINEAGE_MAX_DEPTH = 16


def _cea_lineage_parent_from_ctx(ctx: dict) -> str:
    """The parent this task *declares*, from lineage keys the system writes.

    This is the only admissible proof that a task is a successor. Its absence
    is decisive: no parent key, no lineage — see :func:`_cea_lineage_root_task_id`.
    """
    for key in _CEA_LINEAGE_PARENT_KEYS:
        candidate = str(ctx.get(key) or "").strip()
        if candidate:
            return candidate
    return ""


def _cea_lineage_root_task_id(task_id: str, ctx: dict) -> str:
    """The id of the task a successor chain *originated* from, or ``task_id``.

    A retry, a provider fallback and a requeue are the **same work** as their
    parent (P4). Before this, each minted a fresh ``task_id`` and step 4 of
    :func:`_cea_scope_anchors` anchored on it, so the successor's
    ``intent_hash`` differed from the parent's and the engine saw new work every
    time a task was retried — the exact inverse of the #51 failure and just as
    wrong (codex REQUEST_CHANGES on 413f13b).

    A chain exists only if the context *declares* it
    (:func:`_cea_lineage_parent_from_ctx`). Without such a key this returns
    ``task_id`` unchanged, whatever the id looks like.

    Creators carry the root explicitly. An untrusted caller cannot gain
    successor status by choosing a suggestive identifier.
    """
    if not task_id:
        return task_id
    # ⛔The first hop must come from lineage metadata the *system* wrote, never
    #   from the shape of the id. The id grammar is a naming convention, not
    #   evidence: any caller may POST ``task_id="retry-impl-1-a1"`` for work
    #   that has nothing to do with ``impl-1``, and unwrapping it would anchor
    #   that task on ``task://impl-1`` — letting an unrelated task reuse or
    #   supersede a live lineage it never belonged to (codex REQUEST_CHANGES on
    #   725c6c3). A task that declares no parent keeps its own anchor, however
    #   much its id looks like a successor's.
    parent = _cea_lineage_parent_from_ctx(ctx)
    if not parent:
        return task_id
    root = str(ctx.get("lineage_root_task_id") or ctx.get("provider_capacity_root") or parent).strip()
    return root if root and root != task_id else parent


def _cea_is_lineage_successor(task: TaskRequest, ctx: dict) -> bool:
    """Is this task a retry/fallback of another — i.e. a P4 *re-admission*?

    Once a successor anchors on its lineage root it hashes equal to the parent,
    so plain admission would meet the parent's live lineage and refuse it
    ``DUPLICATE_INTENT``. P4 already has the right answer for that case and the
    engine already implements it (``Engine._existing_lineage(..., retry=True)``):
    reuse the parent receipt with ``attempt + 1`` while B is unchanged and the
    budget holds, otherwise supersede and admit afresh. So the successor takes
    the ADR path rather than being handed a fresh anchor to dodge the check.

    ⛔Being a successor is a claim the *context* makes, never one the ``task_id``
      makes: ``retry=True`` grants the ADR path into another lineage's receipt,
      so an unrelated task whose id merely reads like a successor's must not
      reach it (codex REQUEST_CHANGES on 725c6c3).
    """
    task_id = str(getattr(task, "task_id", "") or "")
    return bool(task_id) and _cea_lineage_root_task_id(task_id, ctx) != task_id


def _is_root_task(task: TaskRequest, ctx: dict, *,
                  successor_provenance: object | None = None) -> bool:
    """A new intent needs root risk metadata validation, whatever its task type.

    Parent keys prove succession only when the in-process constructor supplied
    the private provenance token. In particular, HTTP callers may supply
    ``prev_task_id`` as ordinary context and must still be checked as roots.
    """
    trusted_successor = (successor_provenance is _CEA_SYSTEM_SUCCESSOR_PROVENANCE)
    return not (trusted_successor
                and (ctx.get("prev_task_id") or _cea_lineage_parent_from_ctx(ctx)))


def _cea_scope_anchors(task: TaskRequest, ctx: dict, repo: str) -> tuple[str, ...]:
    """``target.scope_anchors`` — derived, in this order, from what the task carries.

    Empty anchors are not a neutral default: with none of these derivations,
    every organic task on one branch had ``scope_anchors=()`` **and**
    ``repo=""``, so two unrelated tasks hashed to one ``intent_hash`` and the
    second was refused ``DUPLICATE_INTENT`` / ``ALREADY_COMPLETED`` (observed in
    the :8105 shadow records, owner P1 alfred#51).

    1. ``context.scope_anchors`` — an explicit declaration always wins.
    2. the declared artefact/target paths (:data:`_CEA_DECLARED_PATH_KEYS`).
    3. ``context.pr_number`` (or ``task.pr_number``) as ``pr://<repo>/<n>``, so
       two tasks about one PR *do* stay one intent. Needs a ``repo``: a bare PR
       number names no PR, and ``pr://5`` would alias PR 5 of every repo.
    4. the task's own id as ``task://<task_id>`` — **only when the task declared
       nothing at all about its target**. Two organic tasks then never collapse,
       while re-submitting one ``task_id`` still replays (P4). For a retry /
       fallback / requeue successor the id used is the **lineage root's**
       (:func:`_cea_lineage_root_task_id`), because retrying work does not make
       it different work.

    ⛔Step 4 is gated on "declared nothing" on purpose. ``task_id`` is *not* a
      P4 identity member (P4, E10 4c), and permanent fixture CX-4c is the
      incident's own record of why: a task re-sent under a new id and new
      wording for work it declared identically **must** still be refused as a
      duplicate. So when a caller declared a target (a repo, a PR, paths) its
      declaration decides sameness and two ids collapse, exactly as before;
      the id is used only where there is no declaration to compare and the
      engine would otherwise be asserting two tasks are the same work on the
      evidence of two empty fields.
    """
    explicit = _cea_str_tuple(ctx.get("scope_anchors"))
    declared_paths = _cea_declared_paths(ctx)
    selected = explicit or declared_paths
    if selected:
        # Explicit malformed scope is an admission error, not an absent target.
        # Preserve it only for the engine's INVALID_SCOPE_ANCHOR refusal.
        if explicit:
            invalid = _cea_first_invalid_scope_anchor(explicit)
            if invalid is not None:
                return (invalid,)
        # The system successor capability above is the sole exception: its
        # retained parent anchor is lineage, not caller-provided identity.
        if _cea_is_lineage_successor(task, ctx):
            return _cea_canonical_or_none(selected) or selected
        kept = _cea_sanitise_caller_scope_anchors(selected, task.task_id)
        if kept:
            return kept
    pr = _normalize_pr_number(ctx.get("pr_number"))
    if pr is None:
        pr = _normalize_pr_number(getattr(task, "pr_number", None))
    if pr is not None and repo:
        return _cea_canonical_or_none((f"pr://{repo}/{pr}",)) or ()
    # Reaching here means any declared paths were absent or had no canonical
    # form — an unusable declaration is not a declaration, and gating on it
    # would put two tasks back on one empty identity.
    if ctx.get("repo") or pr is not None:
        return ()          # the caller declared a target; its declaration decides sameness
    if not task.task_id:
        return ()
    # Not ``task.task_id``: a retry/fallback/requeue successor is the same work
    # as the task it continues, so it anchors on that lineage's root id and
    # hashes equal to it (P4). See :func:`_cea_lineage_root_task_id`.
    root = _cea_lineage_root_task_id(task.task_id, ctx)
    return _cea_canonical_or_none((f"task://{root}",)) or ()


def _cea_artifact_anchors(task: TaskRequest, ctx: dict,
                          anchors: tuple[str, ...]) -> tuple[str, ...]:
    """Add the immutable artifact to review/test work without changing other work.

    A PR anchor identifies the subject, but not the revision. A review of a
    repaired head must be new work under P4; replaying the same head must still
    find its completed lineage. Prefer the dispatch/review pin, then the head
    expected by the stale-review guard. An automated fix round distinguishes
    unpinned review successors until a commit is available.
    """
    if (task.task_type or "").strip().lower() not in ("review", "test"):
        return anchors
    for key in ("reviewed_sha", "expected_head_sha"):
        sha = ctx.get(key)
        if isinstance(sha, str) and _CEA_COMMIT_RE.fullmatch(sha.strip()):
            return anchors + (f"commit:{sha.strip().lower()}",)
    round_number = ctx.get("fix_round")
    if isinstance(round_number, int) and not isinstance(round_number, bool) and round_number > 0:
        return anchors + (f"config:fix_round.{round_number}",)
    return anchors


def _with_project(task: TaskRequest, project: str) -> TaskRequest:
    """A copy of ``task`` naming ``project``, without re-running ``__init__``.

    ⛔Deliberately not :func:`dataclasses.replace`. That reconstructs the
      dataclass, so ``TaskRequest.__post_init__`` re-validates — and a caller
      that reached the queue with a field the constructor would have rejected
      (a library call using ``object.__setattr__``, which is exactly what
      ``tests/unit/test_issue_273_duplicate_task_id.py`` builds) would start
      failing with a ``ValueError`` from admission instead of the integrity
      error the write actually produces. Filling in a project must not change
      what any other malformed field does.
    """
    clone = copy.copy(task)
    clone.project = project
    return clone


def intent_for_task(task: TaskRequest, *, context: Optional[dict] = None,
                    queue_identity: Optional[str] = None) -> "_CeaIntent":
    """The P4 intent a queue task represents (§7.1 step 2, temporary form).

    ⛔Everything here is read from what the task already carries; nothing is
      invented. In particular ``authority_decision_ids`` stays empty unless the
      context names decisions, because a decision id this function made up would
      be free text with a ticket-shaped name (§1.4) — and J2 refuses ids the
      signed snapshot does not carry, which is the behaviour we want to see in
      the shadow measurement rather than paper over.

    ``target`` is *derived* rather than copied: see :func:`_cea_repo` and
    :func:`_cea_scope_anchors` for the order and for why an empty anchor list
    was never a neutral default. ``queue_identity`` is the queue's own project —
    the callers inside :class:`TaskQueue` pass it, a library caller need not.
    Neither the hash formula (:func:`agent_crew.cea.engine.intent_hash`) nor the
    receipt schema changes here; only what this function puts into the fields
    they already hash.
    """
    ctx = dict(context if context is not None else (task.context or {}))
    work_class = _TASK_TYPE_WORK_CLASS.get((task.task_type or "").strip().lower(),
                                           _CeaWorkClass.IMPLEMENT)
    repo = _cea_repo(task, ctx, queue_identity)
    identity = _CeaIdentity(
        project=task.project or "",
        work_class=work_class,
        target=_CeaTarget(repo=repo,
                          base_ref=str(task.branch or ""),
                          scope_anchors=_cea_artifact_anchors(
                              task, ctx, _cea_scope_anchors(task, ctx, repo))),
        capability_id=(str(ctx["capability_id"]) if ctx.get("capability_id") else None),
        authority_decision_ids=_cea_str_tuple(ctx.get("authority_decision_ids")))
    return _CeaIntent(
        identity=identity, task_id=task.task_id, task_type=task.task_type or "",
        description=task.description or "",
        coordinator_id=(str(ctx["coordinator_id"]) if ctx.get("coordinator_id") else None),
        idempotency_key=(str(ctx["idempotency_key"]) if ctx.get("idempotency_key") else None),
        parent_receipt_id=(str(ctx["parent_receipt_id"]) if ctx.get("parent_receipt_id") else None),
        extra={"dispatch_context": ctx})


logger = logging.getLogger(__name__)

#: #986: typed terminal reason for a review no independent provider can take.
INDEPENDENT_REVIEW_UNAVAILABLE = "INDEPENDENT_REVIEW_UNAVAILABLE"
INDEPENDENT_REVIEW_OWNER = "agent_crew dispatcher (crew operator)"

#: #581 waste reason for a provider capacity refusal (codex "Selected model is
#: at capacity"). Infra waste, not a task outcome.
PROVIDER_CAPACITY = "provider_capacity"

#: #896 deferral reason for a worktree prep that hit a transient git failure.
#: Like provider capacity, its ``push_not_before`` binds every claimant.
PREP_TRANSIENT = "prep_transient"
_CLAIMANT_DEFERRALS = ("codex_capacity", PREP_TRANSIENT, "integration_review")


def _chatgpt_review_preference(dispatchable: Sequence[str]) -> tuple[bool, str]:
    """Return (prefer Codex, hold reason) outside the claim write lock (#1371)."""
    if os.getenv("AGENT_CREW_REVIEWER_AVOID_CHATGPT") == "0":
        return False, ""
    try:
        signal = pool_signal.read_pool_signal(pool=pool_signal.CODEX_POOL)
        # The legacy file's ungated OPEN has no Codex admission reading.
        if signal["rule"] == pool_signal.OPEN and signal.get("effective"):
            return "codex" in dispatchable, ""
        return False, signal.get("reason") or "missing Codex admission"
    except Exception as exc:
        return False, f"unreadable Codex admission: {exc}"


def _unknown_risk_declaration() -> dict:
    return {
        **{field: None for field in RISK_DECLARATION_FIELDS},
        "declaration_source": "unknown",
        "confidence": None,
    }


def _normalize_risk_declaration(value: object) -> dict:
    """Keep the serialized #342(C) declaration typed and nullable."""
    if not isinstance(value, dict):
        return _unknown_risk_declaration()
    normalized = {
        field: value.get(field) if isinstance(value.get(field), bool) else None
        for field in RISK_DECLARATION_FIELDS
    }
    source = value.get("declaration_source")
    confidence = value.get("confidence")
    normalized["declaration_source"] = (
        source if source in {"explicit", "heuristic", "unknown"} else "unknown"
    )
    normalized["confidence"] = confidence if confidence in {"high", "medium", "low"} else None
    inherited_from = value.get("inherited_from")
    if isinstance(inherited_from, str) and inherited_from:
        normalized["inherited_from"] = inherited_from
    if value.get("escalated_by") == "classifier_tier3":
        normalized["escalated_by"] = "classifier_tier3"
    return normalized


def _quality_evidence_envelope(quality_evidence: dict, risk: dict) -> dict:
    """Preserve #342(A)'s flat evidence contract with additive provenance.

    Existing consumers read the quota-core quality-evidence fields directly
    from ``evidence_json``.  Risk provenance is an additive key, not an
    envelope that relocates those deployed fields.
    """
    return {
        **quality_evidence,
        "risk_declaration": _normalize_risk_declaration(risk),
    }


class _TaskProviderSessionId(str):
    """Keep the adapter API stable while carrying a task-local boundary."""

    def __new__(cls, value: str, claude_transcript_start=None):
        result = super().__new__(cls, value)
        result.claude_transcript_start = claude_transcript_start
        return result

_ROLE_TO_TYPE = {
    "coder": "implement",
    "implementer": "implement",
    "reviewer": "review",
    "tester": "test",
    "panel": "discuss",
}

# Reverse map (canonical role name per task_type). Used by the server to
# pick which pane to push a new task to.
_TYPE_TO_ROLE = {
    "implement": "implementer",
    "review": "reviewer",
    "test": "tester",
    "discuss": "panel",
}

# Bump when tasks.db DDL or CLI write semantics change. The CLI and server
# compare this protocol version before the CLI opens a served DB for writing.
QUEUE_SCHEMA_VERSION = 16

_DDL_GATES = """
CREATE TABLE IF NOT EXISTS gates (
    id         TEXT PRIMARY KEY,
    type       TEXT NOT NULL,
    message    TEXT NOT NULL,
    kind       TEXT NOT NULL DEFAULT '',
    target_task_id TEXT NOT NULL DEFAULT '',
    status     TEXT NOT NULL DEFAULT 'pending',
    created_at REAL NOT NULL
)
"""

_DDL_TASK_METADATA_MIGRATIONS = """
CREATE TABLE IF NOT EXISTS task_metadata_migrations (
    name TEXT PRIMARY KEY
)
"""

_DDL_TOKENOMICS_SHADOW = """
CREATE TABLE IF NOT EXISTS tokenomics_shadow_receipts (
    task_id TEXT PRIMARY KEY, decision_source TEXT NOT NULL,
    policy_version TEXT, recommendation_json TEXT, actual_execution_json TEXT NOT NULL,
    economics_json TEXT, outcome TEXT,
    shadow_decision_source TEXT, shadow_policy_version TEXT,
    shadow_recommendation_json TEXT, shadow_contract_sha TEXT,
    shadow_resolved_at REAL, shadow_reason TEXT, evidence_json TEXT,
    evidence_updated_at REAL,
    created_at REAL NOT NULL, updated_at REAL NOT NULL
)
"""

# #342 E3: a quota-core task decision can appear after admission.
TOKENOMICS_SHADOW_SETTLE_SECONDS = 6 * 3600
TOKENOMICS_SHADOW_SWEEP_LIMIT = 64

_DDL_MIGRATE_SHADOW_COLUMNS = (
    "ALTER TABLE tokenomics_shadow_receipts ADD COLUMN shadow_decision_source TEXT",
    "ALTER TABLE tokenomics_shadow_receipts ADD COLUMN shadow_policy_version TEXT",
    "ALTER TABLE tokenomics_shadow_receipts ADD COLUMN shadow_recommendation_json TEXT",
    "ALTER TABLE tokenomics_shadow_receipts ADD COLUMN shadow_contract_sha TEXT",
    "ALTER TABLE tokenomics_shadow_receipts ADD COLUMN shadow_resolved_at REAL",
    "ALTER TABLE tokenomics_shadow_receipts ADD COLUMN shadow_reason TEXT",
    "ALTER TABLE tokenomics_shadow_receipts ADD COLUMN evidence_json TEXT",
    "ALTER TABLE tokenomics_shadow_receipts ADD COLUMN quality_evidence_state TEXT",
    "ALTER TABLE tokenomics_shadow_receipts ADD COLUMN quality_veto_reason TEXT",
    "ALTER TABLE tokenomics_shadow_receipts ADD COLUMN quality_recommendation_json TEXT",
    "ALTER TABLE tokenomics_shadow_receipts ADD COLUMN quality_actual_action TEXT",
)

# Version 7 adds the timestamp used to revisit verdict-updated receipts.
# Keep it separate from the pre-existing shadow migrations (schema version 6).
_DDL_MIGRATE_SHADOW_EVIDENCE_UPDATED_AT = (
    "ALTER TABLE tokenomics_shadow_receipts ADD COLUMN evidence_updated_at REAL",
)

#: SEV-0 §11 ONE-TASK tokenomics canary (issue #51).
#:
#: ⛔Its own columns, NOT the ``shadow_*`` set. `_refresh_shadow_after_commit`
#:   rewrites every ``shadow_*`` column when a task completes, and a suppressed
#:   review completes immediately — writing the canary record there would erase
#:   it microseconds later, leaving the one measurement the canary exists to
#:   produce permanently unreadable.
_DDL_MIGRATE_CANARY_COLUMNS = (
    "ALTER TABLE tokenomics_shadow_receipts ADD COLUMN canary_decision_source TEXT",
    "ALTER TABLE tokenomics_shadow_receipts ADD COLUMN canary_recommendation_json TEXT",
    "ALTER TABLE tokenomics_shadow_receipts ADD COLUMN canary_applied INTEGER",
    "ALTER TABLE tokenomics_shadow_receipts ADD COLUMN canary_counterfactual TEXT",
    "ALTER TABLE tokenomics_shadow_receipts ADD COLUMN canary_reason TEXT",
    "ALTER TABLE tokenomics_shadow_receipts ADD COLUMN canary_cea_receipt_id TEXT",
    "ALTER TABLE tokenomics_shadow_receipts ADD COLUMN canary_resolved_at REAL",
)

_DDL = """
CREATE TABLE IF NOT EXISTS tasks (
    task_id          TEXT PRIMARY KEY,
    task_type        TEXT NOT NULL,
    description      TEXT NOT NULL,
    branch           TEXT NOT NULL DEFAULT '',
    priority         INTEGER NOT NULL DEFAULT 3,
    context          TEXT NOT NULL DEFAULT '{}',
    status           TEXT NOT NULL DEFAULT 'pending',
    created_at       REAL NOT NULL,
    project          TEXT NOT NULL DEFAULT '',
    summary          TEXT,
    verdict          TEXT,
    findings         TEXT,
    pr_number        INTEGER,
    last_activity_at REAL NOT NULL DEFAULT 0,
    claim_source    TEXT NOT NULL DEFAULT ''
)
"""

_DDL_MIGRATE_PROJECT = "ALTER TABLE tasks ADD COLUMN project TEXT NOT NULL DEFAULT ''"
_DDL_MIGRATE_LAST_ACTIVITY = (
    "ALTER TABLE tasks ADD COLUMN last_activity_at REAL NOT NULL DEFAULT 0"
)
_DDL_MIGRATE_PUSH_AT = "ALTER TABLE tasks ADD COLUMN push_at REAL NOT NULL DEFAULT 0"
_DDL_MIGRATE_DISPATCH_PANE = "ALTER TABLE tasks ADD COLUMN dispatch_pane_id TEXT NOT NULL DEFAULT ''"
_DDL_MIGRATE_ERROR_INFO = "ALTER TABLE tasks ADD COLUMN error_info TEXT DEFAULT NULL"
_DDL_MIGRATE_QUARANTINE = "ALTER TABLE tasks ADD COLUMN quarantine_field TEXT NOT NULL DEFAULT ''"
_DDL_MIGRATE_CLAIM_SOURCE = "ALTER TABLE tasks ADD COLUMN claim_source TEXT NOT NULL DEFAULT ''"

# G12 / D6: execution state per task (alfred#51 c5777790815 §2). The tasks
# table could not say who claimed a task, where it was sent, whether it was
# still alive or what build handed it out: `push_at` was 0 on 6801/6806
# preserved rows, because only the tmux path ever wrote it.
#
# ⛔Every column defaults to NULL, as #278 does: a row written before this
#   migration has no claim record, and 0 / '' would read as a claim nobody
#   made. NULL is the only value that says "not recorded".
#
# These columns are the latest snapshot. The history — every claim, dispatch,
# requeue and end, in order — is `task_exec_events`, which is append-only.
_EXEC_STATE_COLUMN_TYPES = (
    ("claimed_at", "REAL"),
    ("claimed_by_role", "TEXT"),
    ("claimed_by_agent", "TEXT"),
    ("claimed_via", "TEXT"),
    ("claim_build_commit", "TEXT"),
    ("claim_code_fingerprint", "TEXT"),
    ("dispatched_at", "REAL"),
    ("dispatch_channel", "TEXT"),
    ("dispatch_agent", "TEXT"),
    ("dispatch_target", "TEXT"),
    ("dispatch_attempt", "INTEGER"),
    ("lease_owner", "TEXT"),
    ("lease_expires_at", "REAL"),
    ("last_heartbeat_at", "REAL"),
    ("last_heartbeat_source", "TEXT"),
    ("result_posted_at", "REAL"),
)
_DDL_MIGRATE_EXEC_STATE_COLUMNS = tuple(
    f"ALTER TABLE tasks ADD COLUMN {name} {sql_type} DEFAULT NULL"
    for name, sql_type in _EXEC_STATE_COLUMN_TYPES)

#: What GET /tasks/{id} reports under `execution`, in this order.
EXEC_STATE_COLUMNS = ("push_at",) + tuple(name for name, _ in _EXEC_STATE_COLUMN_TYPES)

_DDL_TASK_EXEC_EVENTS = """
CREATE TABLE IF NOT EXISTS task_exec_events (
    event_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id   TEXT NOT NULL,
    event     TEXT NOT NULL,
    at        REAL NOT NULL,
    fields    TEXT NOT NULL DEFAULT '{}'
)
"""

_COORDINATOR_NOTICE_MAX_ATTEMPTS = 3
_COORDINATOR_NOTICE_LEASE_S = 30
CONFLICT_REBASE_NOTICE_PREFIX = "successor_refused:conflict_rebase:"


#: Lease for a claim no dispatcher subprocess owns — MCP, HTTP poll, tmux pane
#: (#887). Without one the orphan sweep never looks at the row, and a pane the
#: watchdog cannot resolve left it in_progress forever, holding an implement
#: slot. A heartbeat after expiry still keeps the task alive.
DEFAULT_CLAIM_LEASE_S = 3600.0


def claim_lease_seconds() -> float:
    """``AGENT_CREW_CLAIM_LEASE_S``, read per call; invalid values use the default."""
    raw = os.getenv("AGENT_CREW_CLAIM_LEASE_S", "")
    try:
        value = float(raw) if raw.strip() else DEFAULT_CLAIM_LEASE_S
        if not math.isfinite(value) or value <= 0:
            raise ValueError(raw)
        return value
    except ValueError:
        logger.warning("invalid AGENT_CREW_CLAIM_LEASE_S=%r; using %.0fs",
                       raw, DEFAULT_CLAIM_LEASE_S)
        return DEFAULT_CLAIM_LEASE_S
def _claim_build() -> tuple:
    """The build of the process making the claim, as `/health` reports it.

    `provenance.build()` is frozen at first call — the server makes that call
    at startup — so this is the code that is running, not what is on disk
    (RECONCILIATION F5: disk HEAD and running code differed by 6 commits).
    Unknown is (None, None), never a guess.
    """
    try:
        from agent_crew import provenance
        b = provenance.build()
        return (b.get("commit") or None), (b.get("code_fingerprint") or None)
    except Exception:
        return None, None


_DDL_TASK_EXEC_EVENTS_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_task_exec_events_task ON task_exec_events(task_id, event_id)"
)

_DDL_ATTRIBUTION = """
CREATE TABLE IF NOT EXISTS task_attribution (
    task_id          TEXT PRIMARY KEY,
    project          TEXT NOT NULL DEFAULT '',
    agent            TEXT NOT NULL DEFAULT '',
    role             TEXT NOT NULL DEFAULT '',
    task_type        TEXT NOT NULL DEFAULT '',
    worktree_path    TEXT NOT NULL DEFAULT '',
    codex_logs_path  TEXT NOT NULL DEFAULT '',
    repo_url         TEXT NOT NULL DEFAULT '',
    git_branch       TEXT NOT NULL DEFAULT '',
    created_at       REAL NOT NULL,
    updated_at       REAL NOT NULL,
    status           TEXT NOT NULL DEFAULT 'pending'
)
"""

# Durable context identity (#202) — one row per (project, agent,
# worktree_path). NOT keyed by role: agent_override can route a task from
# one role into another agent's worktree, and doing so genuinely resumes
# that agent's ongoing provider conversation regardless of which role
# nominally owns the task (Agent ≠ Role ≠ Context).
_DDL_CONTEXT_STATE = """
CREATE TABLE IF NOT EXISTS context_state (
    context_key          TEXT PRIMARY KEY,
    project              TEXT NOT NULL DEFAULT '',
    role                 TEXT NOT NULL DEFAULT '',
    agent                TEXT NOT NULL DEFAULT '',
    worktree_path        TEXT NOT NULL DEFAULT '',
    context_id           TEXT NOT NULL,
    context_generation   INTEGER NOT NULL DEFAULT 1,
    session_task_index   INTEGER NOT NULL DEFAULT 0,
    provider_session_id  TEXT,
    last_task_id         TEXT,
    created_at           REAL NOT NULL,
    updated_at           REAL NOT NULL
)
"""

_DDL_COORDINATOR_STATE = """
CREATE TABLE IF NOT EXISTS coordinator_state (
    id INTEGER PRIMARY KEY CHECK (id = 1), project TEXT NOT NULL DEFAULT '',
    coordinator_id TEXT NOT NULL DEFAULT 'unknown',
    coordinator_generation INTEGER NOT NULL DEFAULT 0,
    provider TEXT NOT NULL DEFAULT 'unknown', model TEXT NOT NULL DEFAULT 'unknown',
    provider_session_id TEXT NOT NULL DEFAULT 'unknown', checkpoint_ref TEXT NOT NULL DEFAULT '',
    previous_receipt_hash TEXT NOT NULL DEFAULT '', handoff_reason TEXT NOT NULL DEFAULT '',
    updated_at REAL NOT NULL DEFAULT 0
)
"""

_DDL_COORDINATOR_RECEIPTS = """
CREATE TABLE IF NOT EXISTS coordinator_receipts (
    receipt_hash TEXT PRIMARY KEY, event TEXT NOT NULL, project TEXT NOT NULL DEFAULT '',
    coordinator_id TEXT NOT NULL DEFAULT 'unknown', coordinator_generation INTEGER NOT NULL DEFAULT 0,
    provider TEXT NOT NULL DEFAULT 'unknown', model TEXT NOT NULL DEFAULT 'unknown',
    provider_session_id TEXT NOT NULL DEFAULT 'unknown', checkpoint_ref TEXT NOT NULL DEFAULT '',
    previous_receipt_hash TEXT NOT NULL DEFAULT '', handoff_reason TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
)
"""

# task_attribution migrations (#202) — durable context identity + lineage
# fields, added via the same defensive ALTER-TABLE pattern as the existing
# tasks-table migrations below. All nullable/defaulted so existing rows
# (written before this migration) remain valid.
_DDL_MIGRATE_ATTR_SCHEMA_VERSION = (
    "ALTER TABLE task_attribution ADD COLUMN schema_version INTEGER NOT NULL DEFAULT 1"
)
_DDL_MIGRATE_ATTR_MODEL = "ALTER TABLE task_attribution ADD COLUMN model TEXT DEFAULT ''"
_DDL_MIGRATE_ATTR_CONTEXT_ID = "ALTER TABLE task_attribution ADD COLUMN context_id TEXT DEFAULT ''"
_DDL_MIGRATE_ATTR_PROVIDER_SESSION_ID = (
    "ALTER TABLE task_attribution ADD COLUMN provider_session_id TEXT DEFAULT ''"
)
_DDL_MIGRATE_ATTR_CONTEXT_POLICY = (
    "ALTER TABLE task_attribution ADD COLUMN context_policy TEXT DEFAULT ''"
)
_DDL_MIGRATE_ATTR_CONTEXT_GENERATION = (
    "ALTER TABLE task_attribution ADD COLUMN context_generation INTEGER DEFAULT 0"
)
_DDL_MIGRATE_ATTR_SESSION_TASK_INDEX = (
    "ALTER TABLE task_attribution ADD COLUMN session_task_index INTEGER DEFAULT 0"
)
_DDL_MIGRATE_ATTR_PREVIOUS_TASK_ID = (
    "ALTER TABLE task_attribution ADD COLUMN previous_task_id TEXT DEFAULT ''"
)
_DDL_MIGRATE_ATTR_RETRY_OF = "ALTER TABLE task_attribution ADD COLUMN retry_of TEXT DEFAULT ''"
_DDL_MIGRATE_ATTR_FALLBACK_OF = "ALTER TABLE task_attribution ADD COLUMN fallback_of TEXT DEFAULT ''"
_DDL_MIGRATE_ATTR_STARTED_AT = "ALTER TABLE task_attribution ADD COLUMN started_at REAL DEFAULT 0"
_DDL_MIGRATE_ATTR_COMPLETED_AT = "ALTER TABLE task_attribution ADD COLUMN completed_at REAL DEFAULT 0"
_DDL_MIGRATE_ATTR_OUTCOME = "ALTER TABLE task_attribution ADD COLUMN outcome TEXT DEFAULT ''"
# #278: tester economics. ⛔All five default to NULL, not '' / 0, which departs
#   from this table's convention on purpose. A historical row has no treatment,
#   and `effective_test_scope=''` or `lock_wait_seconds=0` would both read as
#   claims nobody made — "targeted" is not the default and "no lock wait" is
#   not the same as "never measured". NULL is the only value that says unknown.
_DDL_MIGRATE_ATTR_TEST_SCOPE = (
    "ALTER TABLE task_attribution ADD COLUMN effective_test_scope TEXT DEFAULT NULL")
_DDL_MIGRATE_ATTR_TEST_SCOPE_SOURCE = (
    "ALTER TABLE task_attribution ADD COLUMN test_scope_source TEXT DEFAULT NULL")
_DDL_MIGRATE_ATTR_TEST_SCOPE_HASH = (
    "ALTER TABLE task_attribution ADD COLUMN test_scope_hash TEXT DEFAULT NULL")
_DDL_MIGRATE_ATTR_SELECTED_TEST_FILES = (
    "ALTER TABLE task_attribution ADD COLUMN selected_test_files TEXT DEFAULT NULL")
_DDL_MIGRATE_ATTR_SCOPE_FALLBACK = (
    "ALTER TABLE task_attribution ADD COLUMN scope_fallback TEXT DEFAULT NULL")
_DDL_MIGRATE_ATTR_SELECTION_HASH = (
    "ALTER TABLE task_attribution ADD COLUMN selection_hash TEXT DEFAULT NULL")
_DDL_MIGRATE_ATTR_LOCK_WAIT = (
    "ALTER TABLE task_attribution ADD COLUMN lock_wait_seconds REAL DEFAULT NULL")
_DDL_MIGRATE_ATTR_LOCK_DEFERS = (
    "ALTER TABLE task_attribution ADD COLUMN lock_defer_count INTEGER DEFAULT NULL")
_DDL_MIGRATE_ATTR_COORDINATOR_ID = "ALTER TABLE task_attribution ADD COLUMN coordinator_id TEXT NOT NULL DEFAULT 'unknown'"
_DDL_MIGRATE_ATTR_COORDINATOR_GENERATION = "ALTER TABLE task_attribution ADD COLUMN coordinator_generation INTEGER NOT NULL DEFAULT 0"
_DDL_MIGRATE_ATTR_COORDINATOR_PROVIDER = "ALTER TABLE task_attribution ADD COLUMN coordinator_provider TEXT NOT NULL DEFAULT 'unknown'"
_DDL_MIGRATE_ATTR_COORDINATOR_MODEL = "ALTER TABLE task_attribution ADD COLUMN coordinator_model TEXT NOT NULL DEFAULT 'unknown'"
_DDL_MIGRATE_ATTR_COORDINATOR_SESSION = "ALTER TABLE task_attribution ADD COLUMN coordinator_provider_session_id TEXT NOT NULL DEFAULT 'unknown'"
_DDL_MIGRATE_ATTR_COORDINATOR_CHECKPOINT = "ALTER TABLE task_attribution ADD COLUMN coordinator_checkpoint_ref TEXT NOT NULL DEFAULT ''"
_DDL_MIGRATE_ATTR_UNCACHED_INPUT = "ALTER TABLE task_attribution ADD COLUMN uncached_input_tokens INTEGER DEFAULT NULL"
_DDL_MIGRATE_ATTR_CACHE_WRITE = "ALTER TABLE task_attribution ADD COLUMN cache_write_tokens INTEGER DEFAULT NULL"
_DDL_MIGRATE_ATTR_CACHE_READ = "ALTER TABLE task_attribution ADD COLUMN cache_read_tokens INTEGER DEFAULT NULL"
_DDL_MIGRATE_ATTR_OUTPUT = "ALTER TABLE task_attribution ADD COLUMN output_tokens INTEGER DEFAULT NULL"
_DDL_MIGRATE_ATTR_REASONING = "ALTER TABLE task_attribution ADD COLUMN reasoning_tokens INTEGER DEFAULT NULL"
_DDL_MIGRATE_ATTR_CONTEXT_WINDOW = "ALTER TABLE task_attribution ADD COLUMN context_window_tokens INTEGER DEFAULT NULL"
_DDL_MIGRATE_ATTR_CODEX_CUMULATIVE = "ALTER TABLE task_attribution ADD COLUMN codex_thread_cumulative TEXT DEFAULT NULL"
_DDL_MIGRATE_ATTR_STABLE_PREFIX_HASH = "ALTER TABLE task_attribution ADD COLUMN stable_prefix_hash TEXT DEFAULT NULL"
_DDL_MIGRATE_ATTR_CONTEXT_PACK_HASH = "ALTER TABLE task_attribution ADD COLUMN context_pack_hash TEXT DEFAULT NULL"
_DDL_MIGRATE_ATTR_REQUIRED_CONTEXT_RECALLED = (
    "ALTER TABLE task_attribution ADD COLUMN required_context_recalled INTEGER DEFAULT NULL")
_DDL_MIGRATE_ATTR_RECALL_NOT_APPLICABLE = (
    "ALTER TABLE task_attribution ADD COLUMN recall_not_applicable INTEGER DEFAULT NULL")
_DDL_MIGRATE_ATTR_SAFETY_OR_LIVE_CHANGE = (
    "ALTER TABLE task_attribution ADD COLUMN safety_or_live_change INTEGER DEFAULT NULL")
_DDL_MIGRATE_ATTR_BROAD_ARCHITECTURE_CHANGE = (
    "ALTER TABLE task_attribution ADD COLUMN broad_architecture_change INTEGER DEFAULT NULL")
_DDL_MIGRATE_ATTR_BOUNDED_ROUTINE_FIX = (
    "ALTER TABLE task_attribution ADD COLUMN bounded_routine_fix INTEGER DEFAULT NULL")
_DDL_MIGRATE_ATTR_HUMAN_GATE_REQUIRED = (
    "ALTER TABLE task_attribution ADD COLUMN human_gate_required INTEGER DEFAULT NULL")
_DDL_MIGRATE_ATTR_RISK_DECLARATION_SOURCE = (
    "ALTER TABLE task_attribution ADD COLUMN risk_declaration_source TEXT DEFAULT NULL")
_DDL_MIGRATE_ATTR_RISK_DECLARATION_CONFIDENCE = (
    "ALTER TABLE task_attribution ADD COLUMN risk_declaration_confidence TEXT DEFAULT NULL")
_DDL_MIGRATE_ATTR_CLOUD_CREDIT_BEFORE = (
    "ALTER TABLE task_attribution ADD COLUMN cloud_credit_used_before REAL DEFAULT NULL")
_DDL_MIGRATE_ATTR_CLOUD_CREDIT_AFTER = (
    "ALTER TABLE task_attribution ADD COLUMN cloud_credit_used_after REAL DEFAULT NULL")
_DDL_MIGRATE_ATTR_CLOUD_USD = (
    "ALTER TABLE task_attribution ADD COLUMN cloud_usd REAL DEFAULT NULL")
_DDL_MIGRATE_ATTR_CLOUD_COST_STATUS = (
    "ALTER TABLE task_attribution ADD COLUMN cloud_cost_status TEXT DEFAULT NULL")
_DDL_MIGRATE_ATTR_CLOUD_COST_OVERLAPS = (
    "ALTER TABLE task_attribution ADD COLUMN cloud_cost_overlaps TEXT DEFAULT NULL")

_DDL_MIGRATE_ATTRIBUTION_COLUMNS = (
    _DDL_MIGRATE_ATTR_SCHEMA_VERSION,
    _DDL_MIGRATE_ATTR_MODEL,
    _DDL_MIGRATE_ATTR_CONTEXT_ID,
    _DDL_MIGRATE_ATTR_PROVIDER_SESSION_ID,
    _DDL_MIGRATE_ATTR_CONTEXT_POLICY,
    _DDL_MIGRATE_ATTR_CONTEXT_GENERATION,
    _DDL_MIGRATE_ATTR_SESSION_TASK_INDEX,
    _DDL_MIGRATE_ATTR_PREVIOUS_TASK_ID,
    _DDL_MIGRATE_ATTR_RETRY_OF,
    _DDL_MIGRATE_ATTR_FALLBACK_OF,
    _DDL_MIGRATE_ATTR_STARTED_AT,
    _DDL_MIGRATE_ATTR_COMPLETED_AT,
    _DDL_MIGRATE_ATTR_OUTCOME,
    _DDL_MIGRATE_ATTR_TEST_SCOPE,
    _DDL_MIGRATE_ATTR_TEST_SCOPE_SOURCE,
    _DDL_MIGRATE_ATTR_TEST_SCOPE_HASH,
    _DDL_MIGRATE_ATTR_SELECTED_TEST_FILES,
    _DDL_MIGRATE_ATTR_SELECTION_HASH,
    _DDL_MIGRATE_ATTR_SCOPE_FALLBACK,
    _DDL_MIGRATE_ATTR_LOCK_WAIT,
    _DDL_MIGRATE_ATTR_LOCK_DEFERS,
    _DDL_MIGRATE_ATTR_COORDINATOR_ID,
    _DDL_MIGRATE_ATTR_COORDINATOR_GENERATION,
    _DDL_MIGRATE_ATTR_COORDINATOR_PROVIDER,
    _DDL_MIGRATE_ATTR_COORDINATOR_MODEL,
    _DDL_MIGRATE_ATTR_COORDINATOR_SESSION,
    _DDL_MIGRATE_ATTR_COORDINATOR_CHECKPOINT,
    _DDL_MIGRATE_ATTR_UNCACHED_INPUT,
    _DDL_MIGRATE_ATTR_CACHE_WRITE,
    _DDL_MIGRATE_ATTR_CACHE_READ,
    _DDL_MIGRATE_ATTR_OUTPUT,
    _DDL_MIGRATE_ATTR_REASONING,
    _DDL_MIGRATE_ATTR_CONTEXT_WINDOW,
    _DDL_MIGRATE_ATTR_CODEX_CUMULATIVE,
    _DDL_MIGRATE_ATTR_STABLE_PREFIX_HASH,
    _DDL_MIGRATE_ATTR_CONTEXT_PACK_HASH,
    _DDL_MIGRATE_ATTR_REQUIRED_CONTEXT_RECALLED,
    _DDL_MIGRATE_ATTR_RECALL_NOT_APPLICABLE,
    _DDL_MIGRATE_ATTR_SAFETY_OR_LIVE_CHANGE,
    _DDL_MIGRATE_ATTR_BROAD_ARCHITECTURE_CHANGE,
    _DDL_MIGRATE_ATTR_BOUNDED_ROUTINE_FIX,
    _DDL_MIGRATE_ATTR_HUMAN_GATE_REQUIRED,
    _DDL_MIGRATE_ATTR_RISK_DECLARATION_SOURCE,
    _DDL_MIGRATE_ATTR_RISK_DECLARATION_CONFIDENCE,
    _DDL_MIGRATE_ATTR_CLOUD_CREDIT_BEFORE,
    _DDL_MIGRATE_ATTR_CLOUD_CREDIT_AFTER,
    _DDL_MIGRATE_ATTR_CLOUD_USD,
    _DDL_MIGRATE_ATTR_CLOUD_COST_STATUS,
    _DDL_MIGRATE_ATTR_CLOUD_COST_OVERLAPS,
)

_DDL_CHECKPOINTS = """
CREATE TABLE IF NOT EXISTS checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    task_id       TEXT NOT NULL,
    checkpoint_num INTEGER NOT NULL,
    timestamp     REAL NOT NULL,
    state_snapshot TEXT NOT NULL,
    created_at    REAL NOT NULL,
    FOREIGN KEY (task_id) REFERENCES tasks(task_id) ON DELETE CASCADE,
    UNIQUE(task_id, checkpoint_num)
)
"""

_DDL_MIGRATE_STATUS_CHANGED_AT = (
    "ALTER TABLE tasks ADD COLUMN status_changed_at REAL DEFAULT 0"
)

_DDL_PR_ANNOUNCEMENTS = """
CREATE TABLE IF NOT EXISTS pr_announcements (
    pr_number  INTEGER NOT NULL,
    kind       TEXT NOT NULL,
    claimed_at REAL NOT NULL,
    claimed_by TEXT NOT NULL DEFAULT '',
    claim_token TEXT NOT NULL DEFAULT '',
    posted_at  REAL,
    PRIMARY KEY (pr_number, kind)
)
"""

# #314 §1: DB-backed STOP epoch. 원자적 STOP 판단의 최종 authority는 이 단일행이다.
# pause.json은 부팅/외부 제어 신호(미러)일 뿐, claim/enqueue 원자결정의 단독 근거가 될 수 없다.
# epoch는 monotonic — pause/resume 전이마다 +1. STOP의 유일한 linearization point = 이 행의 commit.
_DDL_RUNTIME_STOP = """
CREATE TABLE IF NOT EXISTS runtime_stop (
    id         INTEGER PRIMARY KEY CHECK (id = 1),
    epoch      INTEGER NOT NULL DEFAULT 0,
    paused     INTEGER NOT NULL DEFAULT 0,
    incident   TEXT,
    note       TEXT,
    updated_at REAL NOT NULL DEFAULT 0
)
"""

# ── P6 (ADR E11 @6cbce565): the #314 row generalised, not duplicated ────────
# "The existing #314 runtime_stop single row ... is generalised, not duplicated:
#  paused: bool → state ∈ {ACTIVE, DRAINING, QUARANTINED, STOPPED} + epoch +
#  reason + decision_id."
# `paused` stays and stays true exactly when state == STOPPED, so every caller
# written against #314 keeps its meaning (STOPPED == paused) while the gates
# gain the two intermediate states. The backfill below is what makes that true
# on a DB that predates the columns.
_DDL_MIGRATE_RUNTIME_STOP_P6 = (
    "ALTER TABLE runtime_stop ADD COLUMN state TEXT NOT NULL DEFAULT 'ACTIVE'",
    "ALTER TABLE runtime_stop ADD COLUMN reason TEXT",
    "ALTER TABLE runtime_stop ADD COLUMN decision_id TEXT",
)
_DDL_BACKFILL_RUNTIME_STOP_STATE = (
    "UPDATE runtime_stop SET state = 'STOPPED' WHERE paused = 1 AND state = 'ACTIVE'"
)

# P6: "Transitions go to an append-only runtime_state_events table."
_DDL_RUNTIME_STATE_EVENTS = """
CREATE TABLE IF NOT EXISTS runtime_state_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    epoch       INTEGER NOT NULL,
    from_state  TEXT NOT NULL,
    to_state    TEXT NOT NULL,
    direction   TEXT NOT NULL,
    who         TEXT NOT NULL,
    reason      TEXT,
    trigger_kind TEXT,
    decision_id TEXT,
    incident    TEXT,
    note        TEXT,
    evidence    TEXT,
    created_at  REAL NOT NULL
)
"""
_DDL_RUNTIME_STATE_EVENTS_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_runtime_state_events_epoch ON runtime_state_events(epoch)"
)
_DDL_RUNTIME_STATE_EVENTS_TRIGGERS = (
    "CREATE TRIGGER IF NOT EXISTS trg_runtime_state_events_no_update\n"
    "BEFORE UPDATE ON runtime_state_events BEGIN\n"
    "    SELECT RAISE(ABORT, 'runtime_state_events is append-only (ADR P6)');\n"
    "END",
    "CREATE TRIGGER IF NOT EXISTS trg_runtime_state_events_no_delete\n"
    "BEFORE DELETE ON runtime_state_events BEGIN\n"
    "    SELECT RAISE(ABORT, 'runtime_state_events is append-only (ADR P6)');\n"
    "END",
)

RUNTIME_STATES = ("ACTIVE", "DRAINING", "QUARANTINED", "STOPPED")
_RUNTIME_TIGHTNESS = {"ACTIVE": 0, "DRAINING": 1, "QUARANTINED": 2, "STOPPED": 3}


class RuntimeTransitionRefused(Exception):
    """A loosening transition was attempted without the authority P6 requires.

    Tightening is never refused — "A tightening can never be blocked by an
    unavailable input" (P6) — so this is only ever raised on the way out of a
    more restrictive state.
    """


# ── P6 loosening authority ────────────────────────────────────────────────────
#
# ⛔A string the caller chose is not authority.
#
#   `_is_owner()` matched the prefix `owner:`, and `_transition_refusal()` asked
#   only that `decision_id` be non-empty. So this, from a STOPPED runtime:
#
#       set_stop_epoch(False, who="owner:attacker", decision_id="not-a-t0-record")
#
#   returned ACTIVE. Both fields came from the requester; neither was checked
#   against anything. The requester was attesting to its own authority, which is
#   the one thing P6 says it may not do (codex re-review of the s1-fix, P1 #1).
#
# Authority is now an *answer from a verifier*: the decision id must name a record
# in the current **signed** policy snapshot, that record must name the requesting
# principal, must cover this runtime, and must name the build commit the runtime
# is running (the containment-build check). Anything less — including a snapshot
# we cannot read or verify — is a refusal, because an authority we cannot verify
# is not one (P7: unavailable inputs fail closed, and loosening is where that bites).


_DEFAULT_RUNTIME_AUTHORITY = None
"""Process-wide P6 loosening verifier, or ``None`` ⇒ :class:`RefuseAllLoosening`.

Set once at startup by whoever *has* a verified snapshot reader (the server), so
that every :class:`TaskQueue` opened in the process asks the same verifier. The
initial value is the fail-closed one: a process that never wires a verifier
refuses every loosening instead of falling back to trusting the requester."""


def set_default_runtime_authority(authority) -> None:
    """Wire the process-wide P6 loosening verifier. ``None`` restores fail-closed."""
    global _DEFAULT_RUNTIME_AUTHORITY
    _DEFAULT_RUNTIME_AUTHORITY = authority


@dataclass(frozen=True)
class LooseningVerdict:
    """Why a loosening was granted or refused. ``reason`` is written to the event."""
    granted: bool
    reason: str


class RefuseAllLoosening:
    """The default authority: no verifier configured ⇒ nothing may loosen.

    This is the fail-closed direction and it is deliberate. A runtime that cannot
    check a decision record cannot tell an owner's resume from an attacker's, so
    it refuses both and says so. Tightening is unaffected — it never asks.
    """

    def verify(self, *, frm: str, to: str, who: str,
               decision_id: Optional[str]) -> LooseningVerdict:
        return LooseningVerdict(
            False,
            f"{frm} → {to} needs a verified T0 decision record and this runtime has no "
            f"authority verifier configured; a caller-supplied principal ({who!r}) and "
            f"decision_id ({decision_id!r}) are claims, not authority (P6, P7)")


class SnapshotLooseningAuthority:
    """Verify a loosening against the current signed policy snapshot (P6, §5.3).

    ``snapshots`` is a :class:`~agent_crew.cea.providers.PolicySnapshotProvider`;
    ``build_commit`` is the commit this process is running (defaults to the frozen
    build provenance, which is captured at startup and never recomputed).

    All four conditions must hold, and each one exists because dropping it lets a
    caller's own string back in as authority:

    1. the snapshot is available and its signature **VALID** — an unverified
       snapshot is an unavailable input, not a lenient one;
    2. ``decision_id`` names a record in it, in scope for this runtime (T0 record
       present) — not merely a non-empty string;
    3. that record names ``who`` in ``principals`` — the requester does not
       self-attest;
    4. that record names the running build in ``build_commits`` — the containment
       check. A decision to lift containment is a decision about the build that
       was contained; a later build was never reviewed under it.
    """

    def __init__(self, snapshots, *, build_commit: Optional[str] = None, runtime: str = "",
                 project: Optional[str] = None):
        self._snapshots = snapshots
        self._build_commit = build_commit
        self._runtime = runtime
        self._project = project or None

    def _build(self) -> Optional[str]:
        if self._build_commit is not None:
            return self._build_commit
        try:
            from agent_crew import provenance
            return provenance.build().get("commit") or None
        except Exception:
            return None            # unknown build ⇒ condition 4 cannot hold ⇒ refuse

    def verify(self, *, frm: str, to: str, who: str,
               decision_id: Optional[str]) -> LooseningVerdict:
        from agent_crew.cea.providers import SignatureStatus

        did = (decision_id or "").strip()
        if not did:
            return LooseningVerdict(False, f"{frm} → {to} requires a T0 decision_id (P6); none was given")
        try:
            snap = self._snapshots.current()
        except Exception as exc:
            return LooseningVerdict(False, f"policy snapshot unreadable ({exc!r}); loosening refused (P7)")
        if snap is None or not getattr(snap, "available", False):
            return LooseningVerdict(False, "policy snapshot unavailable; loosening refused (P7)")
        if getattr(snap, "signature", None) is not SignatureStatus.VALID:
            return LooseningVerdict(
                False, f"policy snapshot signature is {getattr(snap, 'signature', None)}, not VALID; "
                       f"an unverified snapshot is an unavailable input (P7)")

        records = tuple(snap.in_scope or ()) or tuple(snap.decisions or ())
        # #463 item 4: two projects may reuse one decision_id, so the id alone does
        # not name a record. Resolve by (project, decision_id): another project's
        # record is never a candidate. The producer may expand one decision into
        # per-capability records; those are one authority only when every field
        # relevant to loosening agrees (#494).
        matches = [r for r in records if r.decision_id == did
                   and (self._project is None or r.project in (None, self._project))]
        if not matches:
            where = f" for project {self._project!r}" if self._project else ""
            return LooseningVerdict(
                False, f"decision_id {did!r} names no record in the signed snapshot{where} "
                       f"(generation {snap.generation}); a caller-supplied id is a nonce, not an "
                       f"authorisation (P6)")
        authorities = {(r.project, r.body_hash, r.principals, r.build_commits,
                        r.runtimes, r.supersedes, r.expires_at) for r in matches}
        if len(authorities) > 1:
            return LooseningVerdict(
                False, f"decision_id {did!r} names {len(matches)} records in the signed snapshot "
                       f"(projects {[r.project for r in matches]}); an ambiguous id is not an "
                       f"authorisation (P6)")
        rec = matches[0]
        if who not in (rec.principals or ()):
            return LooseningVerdict(
                False, f"decision {did!r} does not authorise principal {who!r} "
                       f"(it names {list(rec.principals or ())}); the requester does not self-attest (P6)")
        if self._runtime and self._runtime not in (rec.runtimes or ()):
            return LooseningVerdict(
                False, f"decision {did!r} does not cover runtime {self._runtime!r} "
                       f"(it names {list(rec.runtimes or ())})")
        build = self._build()
        if build is None:
            return LooseningVerdict(
                False, f"the running build commit is unknown, so the containment-build check on "
                       f"decision {did!r} cannot be made; loosening refused (P7)")
        if build not in (rec.build_commits or ()):
            return LooseningVerdict(
                False, f"decision {did!r} is about build(s) {list(rec.build_commits or ())}, not the "
                       f"running build {build}; containment is lifted for the build it was decided "
                       f"about, never for a later one (P6)")
        return LooseningVerdict(
            True, f"decision {did!r} in signed snapshot generation {snap.generation} authorises "
                  f"{who!r} to move {frm} → {to} on build {build}")


# #314 §3/§4: cascade outbox. result 저장과 **항상 같은 txn**에 기록되는 durable continuation
# 레코드(result_json 전체). pause 여부와 무관하게 submit_result가 원자적으로 넣는다 → result 저장과
# suppression 기록 사이 crash로 continuation을 잃는 B3-b를 제거. §4: pause-aware executor가 lease
# (attempt_id/lease_owner/lease_expires_at)로 claim해 successor를 stable transition key로 생성하고
# state를 pending→replaying→applied로 CAS 전이한다(crash-safe at-most-once).
_DDL_CASCADE_OUTBOX = """
CREATE TABLE IF NOT EXISTS cascade_outbox (
    parent_task_id   TEXT PRIMARY KEY,
    task_type        TEXT NOT NULL DEFAULT '',
    result_json      TEXT NOT NULL,
    stop_epoch       INTEGER NOT NULL DEFAULT 0,
    state            TEXT NOT NULL DEFAULT 'pending',
    attempt_id       TEXT,
    lease_owner      TEXT,
    lease_expires_at REAL,
    created_at       REAL NOT NULL DEFAULT 0,
    updated_at       REAL NOT NULL DEFAULT 0
)
"""

# #314 §5: 외부 mutation(merge 등) idempotency receipt. DB txn을 외부 gh 호출과 공유할 수 없으므로
# exactly-once는 불가 — 대신 reservation(의도 기록) + 실제 GitHub 상태 재확인 + idempotent
# reconciliation으로 at-most-one-effect를 보장한다. crash(merge 후 done 기록 전)는 재기동 시
# op_key의 reserved를 보고 pr_state를 재확인해 이미-merged면 done만 기록(재merge 없음).
_DDL_EXTERNAL_OP = """
CREATE TABLE IF NOT EXISTS external_op (
    op_key        TEXT PRIMARY KEY,
    state         TEXT NOT NULL DEFAULT 'reserved',
    pr_number     INTEGER,
    attempt       INTEGER NOT NULL DEFAULT 0,
    last_error    TEXT,
    admitted_epoch INTEGER,
    reserved_at   REAL NOT NULL DEFAULT 0,
    done_at       REAL,
    merge_repo    TEXT
)
"""
_DDL_WORK_INTENTS = """
CREATE TABLE IF NOT EXISTS work_intents (
    external_operation_id TEXT PRIMARY KEY,
    project TEXT NOT NULL,
    repo TEXT NOT NULL,
    issue INTEGER,
    target_repo TEXT,
    target_issue INTEGER,
    received_at REAL NOT NULL,
    admitted_at REAL NOT NULL,
    task_ids TEXT NOT NULL DEFAULT '[]',
    coordinator_identity TEXT NOT NULL,
    coordinator_session TEXT NOT NULL,
    priority INTEGER NOT NULL,
    risk_tier INTEGER NOT NULL,
    state TEXT NOT NULL,
    blocker TEXT,
    decision_reason TEXT,
    decision_authority TEXT,
    last_progress_at REAL NOT NULL,
    execution_slo_s REAL NOT NULL,
    next_check_at REAL,
    escalated_at REAL
)
"""
_DDL_MIGRATE_EXTERNAL_OP_ADMITTED = "ALTER TABLE external_op ADD COLUMN admitted_epoch INTEGER"
_DDL_MIGRATE_WORK_INTENT_TARGET = (
    "ALTER TABLE work_intents ADD COLUMN target_repo TEXT",
    "ALTER TABLE work_intents ADD COLUMN target_issue INTEGER",
)

# #1476: keep the exact LIKE prefilters in partial indexes. SQLite updates
# membership on every write, including legacy writers and malformed JSON.
# Scanning the cloud index backwards preserves idx_tasks_priority's rowid
# order for ties while also sorting created_at ascending.
# Index only eligible reasons and states: after ANALYZE, their low cardinality
# otherwise makes SQLite prefer a table scan on the dispatcher database.
_DDL_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);
CREATE INDEX IF NOT EXISTS idx_tasks_type_status ON tasks(task_type, status);
CREATE INDEX IF NOT EXISTS idx_completed_review_parent ON tasks(CASE WHEN json_valid(context) THEN json_extract(context, '$.prev_task_id') END, created_at DESC, task_id DESC) WHERE task_type='review' AND status='completed';
CREATE INDEX IF NOT EXISTS idx_tasks_priority ON tasks(priority DESC, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_tasks_codex_quota_hold ON tasks(created_at, task_id) WHERE error_info LIKE '%"codex_quota_hold"%';
CREATE INDEX IF NOT EXISTS idx_tasks_cloud_context ON tasks(priority DESC, created_at DESC) WHERE quarantine_field='' AND context LIKE '%"cloud\\_%' ESCAPE '\\';
CREATE INDEX IF NOT EXISTS idx_shadow_canary_reason ON tokenomics_shadow_receipts(canary_applied) WHERE canary_reason IN ('switch_off:pending_reresolve', 'switch_on:pending_reresolve', 'switch_on:fresh_reresolved', 'contract_wait_timeout');
CREATE INDEX IF NOT EXISTS idx_outbox_state ON cascade_outbox(created_at) WHERE state IN ('pending','replaying');
CREATE INDEX IF NOT EXISTS idx_tasks_project_pr_context_valid ON tasks(project, COALESCE(pr_number, CASE WHEN json_valid(context) THEN json_extract(context,'$.pr_number') END));
CREATE INDEX IF NOT EXISTS idx_checkpoints_task_num ON checkpoints(task_id, checkpoint_num DESC);
CREATE INDEX IF NOT EXISTS idx_gates_status ON gates(status);
"""


def _result_to_json(result) -> str:
    """TaskResult를 replay 재현 가능한 JSON 문자열로. pydantic model_dump 우선, 실패 시 __dict__.
    ⛔절대 'unknown' placeholder 금지 — cascade_outbox의 result_json은 executor가 원 제출 result를
      그대로 재실행하는 근거이므로 손실 없이 보존해야 한다(§3)."""
    data = result.model_dump() if callable(getattr(result, "model_dump", None)) else vars(result)
    return json.dumps(data, ensure_ascii=False, allow_nan=False)


class MalformedStoredRow(ValueError):
    """Stored task data is invalid; callers must stop rather than infer defaults."""


def _stored_context(raw, task_id: str) -> dict:
    try:
        value = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise MalformedStoredRow(f"malformed context for task {task_id}") from exc
    if not isinstance(value, dict):
        raise MalformedStoredRow(f"malformed context for task {task_id}")
    round_no = value.get("fix_round")
    if "fix_round" in value and (type(round_no) is not int or round_no < 0):
        raise MalformedStoredRow(f"malformed fix_round for task {task_id}")
    return value


def _stored_findings(raw, task_id: str) -> list:
    if raw is None:
        return []  # A task without a submitted result has SQL NULL findings.
    try:
        value = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise MalformedStoredRow(f"malformed findings for task {task_id}") from exc
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise MalformedStoredRow(f"malformed findings for task {task_id}")
    return value


def _is_duplicate_task_id(error: Exception) -> bool:
    """Is this IntegrityError the `tasks.task_id` primary-key conflict?

    Matches the constraint KIND and the COLUMN, not the whole message. Exact
    string equality would break on any SQLite wording change; matching only
    "unique constraint failed" would misreport a UNIQUE violation on some
    future column as a duplicate task — which is the same shape of mistake as
    catching every IntegrityError, one column later.
    """
    message = str(error).lower()
    return "unique constraint failed" in message and "tasks.task_id" in message


class TaskAlreadyExistsError(Exception):
    """Raised by :meth:`TaskQueue.enqueue` when ``task_id`` already exists.

    Carries the existing row's status so a caller (e.g. the ``/tasks`` HTTP
    handler) can report a 409 with enough detail to react, instead of the
    duplicate insert surfacing as a bare 500 (#273).
    """

    def __init__(self, task_id: str, status: str):
        self.task_id = task_id
        self.status = status
        super().__init__(f"task_id {task_id!r} already exists with status={status!r}")


class DuplicateReviewError(Exception):
    """A review or test already reserves this target or has judged its head."""

    code = "DUPLICATE_REVIEW"

    def __init__(self, existing_task_id: str):
        self.existing_task_id = existing_task_id
        super().__init__(f"DUPLICATE_REVIEW: existing task {existing_task_id}")


class WorkIntentTargetConflict(ValueError):
    """A replay tried to replace a work intent's already recorded target."""


class WorkIntentBindingError(ValueError):
    """A task named a work intent it may not be bound to."""

    def __init__(self, reason: str, message: str, op_id: str = ""):
        self.reason = reason
        self.op_id = op_id
        super().__init__(message)


def validate_http_root_risk(context: dict | None) -> None:
    """Require a declared tier before any task is admitted."""
    context = context if isinstance(context, dict) else {}
    if "risk_tier" in context and (
            isinstance(context["risk_tier"], bool)
            or not isinstance(context["risk_tier"], int)
            or not 0 <= context["risk_tier"] <= 3):
        raise InvalidRiskTierError("context.risk_tier must be an integer 0-3")
    if "risk_tier" not in context:
        raise InvalidRiskTierError("context.risk_tier must be an integer 0-3")


def validate_local_inputs(context: dict | None) -> None:
    """Cloud input declarations have one transport-independent shape."""
    context = context if isinstance(context, dict) else {}
    value = context.get("local_inputs", [])
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError("context.local_inputs must be a list of strings")


def _is_issue_number(value) -> bool:
    """Is this a usable issue number?

    ⛔`bool` is a subclass of `int`, so a bare `isinstance(x, int)` accepts
      `True` and treats it as issue #1 — a real issue, which every
      `WHERE issue = ?` path then joins this task to. #270 lost a round to this
      once, and PR #295's own review found it a second time: the resolver
      rejected bools while `enqueue`'s gate did not, so a task the advisory
      resolved to #294 was persisted as `issue: true`. One predicate, so the
      two sites cannot answer differently again.
    """
    return isinstance(value, int) and not isinstance(value, bool)


def task_issue_number(task) -> Optional[int]:
    """Return the declared issue number; descriptions never provide identity."""
    context = task.context if isinstance(getattr(task, "context", None), dict) else {}
    number = context.get("issue")
    if _is_issue_number(number):
        return number
    number = context.get("issue_number")
    if _is_issue_number(number):
        return number
    return None


#: #1410: crew DBs run in WAL so a reader's open snapshot never blocks a
#: writer (rollback-journal SHARED locks stalled POST /tasks for 836 s on
#: 12-25). journal_mode is persistent in the file header; synchronous and
#: journal_size_limit are per connection. Checkpointing stays on SQLite's
#: default wal_autocheckpoint (1000 pages, PASSIVE, run by the committing
#: connection); journal_size_limit truncates the -wal back after a checkpoint
#: so one long reader cannot leave a permanently oversized file. The PRAGMA
#: inlines this value as a literal (#1081 guard); a test keeps the two equal.
_WAL_JOURNAL_SIZE_LIMIT = 64 * 1024 * 1024


def _wal_sidecars_shareable(db_path: str) -> bool:
    """Whether -wal/-shm files SQLite creates would grant what the DB grants.

    SQLite gives each sidecar the DB's mode bits and the creating UID; it does
    not copy a POSIX ACL. A DB shared with another UID through a named-user ACL
    (owner_root_enforce_setup.sh: alfred/tasks.db and crew-authz) would get
    sidecars that UID cannot write, and its broker fails "readonly database".
    Such a DB is safe only once access also flows through a setgid directory
    group with group rw on the DB, which sidecars do inherit.
    """
    try:
        os.getxattr(db_path, "system.posix_acl_access")
    except (OSError, AttributeError):
        return True  # no extended ACL: sidecars carry the same access
    try:
        db_st = os.stat(db_path)
        dir_st = os.stat(os.path.dirname(os.path.abspath(db_path)))
    except OSError:
        return False
    return bool(dir_st.st_mode & stat.S_ISGID and dir_st.st_gid == db_st.st_gid
                and db_st.st_mode & 0o060 == 0o060)


def _apply_wal_connection_pragmas(conn: sqlite3.Connection) -> None:
    """Per-connection WAL settings; neither PRAGMA touches the database file."""
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA journal_size_limit=67108864")


def _enable_wal(conn: sqlite3.Connection, db_path: str) -> str:
    """Switch ``conn``'s database to WAL once; a no-op when it already is."""
    mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
    if mode == "wal" or mode == "memory":
        return mode
    if not _wal_sidecars_shareable(db_path):
        logger.warning("tasks.db %s is shared through an ACL that -wal/-shm would not carry; "
                       "staying in journal_mode=%s until it is shared through the setgid "
                       "crew-authz-clients group: run owner_root_enforce_setup.sh --apply "
                       "(on an already-installed host it applies only that step) (#1410)", db_path, mode)
        return mode
    mode = str(conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]).lower()
    if mode != "wal":
        # SQLite answers with the mode it kept (e.g. a filesystem without
        # shared memory). Keep serving rather than refuse to start.
        logger.warning("tasks.db %s stayed in journal_mode=%s; WAL unavailable", db_path, mode)
    return mode


def _schema_lock_error(exc: BaseException) -> bool:
    return isinstance(exc, sqlite3.OperationalError) and (
        "locked" in str(exc).lower() or "busy" in str(exc).lower())


#: #1194: how many times admission re-reads outside the write lock when a
#: commit lands between its snapshot and ``BEGIN IMMEDIATE``.
_ADMISSION_SNAPSHOT_ATTEMPTS = 3


@dataclass
class _AdmissionSnapshot:
    """#1194: what admission read before the write lock, and when.

    ``data_version`` changes on a connection when any *other* connection
    commits. It is read before the first read and checked after the last, so
    the reads are one consistent state without a transaction held across
    them; an unchanged value again under ``BEGIN IMMEDIATE`` proves the locked
    reads would return exactly these rows. ``None`` marks a snapshot some
    other connection committed into while it was being read.
    """

    data_version: Optional[int] = None
    parsed: Optional[list] = None
    projection_version: Optional[int] = None
    grant: Optional[tuple] = None
    survivor: Optional[str] = None
    #: #1216: the cap history a superseding root inherits, stamped on admit.
    inherit: Optional[dict] = None
    review_rows: Optional[list] = None
    review_contexts: dict = dataclass_field(default_factory=dict)

    def consistent(self, conn, started: int) -> bool:
        """Whether no other connection committed since ``started``."""
        return conn.execute("PRAGMA data_version").fetchone()[0] == started

    def taken(self, conn, started: int) -> "_AdmissionSnapshot":
        self.data_version = started if self.consistent(conn, started) else None
        return self

    def unchanged(self, conn) -> bool:
        return (self.data_version is not None
                and conn.execute("PRAGMA data_version").fetchone()[0] == self.data_version)


@dataclass(frozen=True)
class PreparedAdmission:
    """Immutable admission facts prepared outside the SQLite write lock (#1381)."""
    task: TaskRequest
    receipt: dict
    context: dict
    scope: Optional[str]
    engine: object
    gate: object
    owner_conflict: bool
    verified_owner: bool
    signed_round: bool
    missing_root_risk: bool
    missing_root_issue: bool
    receipt_id: Optional[str]
    resolved_review_sha: str
    unknown_review_head: bool
    resolved_implement_head: str
    comment_records: object
    rebuild_facts: object
    capacity_predecessor: str = ""
    work_intent: Optional[dict] = None
    intent_from: str = ""


@dataclass(frozen=True)
class AdmittedTask:
    task_id: str
    context: dict
    parked: bool
    admitted_receipt: Optional[dict] = None


@dataclass(frozen=True)
class AdmissionRefusal:
    code: str
    event: str
    existing_task_id: str
    exception: Exception


_TaskView = TypeVar('_TaskView')


@dataclass(frozen=True)
class PoolRoute:
    implementer: str
    reviewer: str
    pool_reading: dict


class TaskQueue:
    @property
    def db_path(self) -> str:
        """Path for post-commit observers shared by HTTP and MCP transports."""
        return self._db_path

    def __init__(self, db_path: str, *, telemetry_adapter: Optional[TaskTelemetryAdapter] = None,
                 read_only: bool = False, runtime_authority=None,
                 cea_config=None, cea_providers=None):
        self._db_path = db_path
        # Watchdog attempts are separate from accepted shadow decisions. A
        # restart may retry pending evidence once, without altering citations.
        self._shadow_sweep_attempts: dict[str, tuple] = {}
        self._shadow_task_version: Optional[int] = None
        self._shadow_task_inputs: dict[str, Optional[sqlite3.Row]] = {}
        # Only the serving dispatcher knows the live provider checkouts.
        self.pool_route: Optional[Callable[[TaskRequest, str], Optional[PoolRoute]]] = None
        self.review_providers: Optional[Callable[[], Sequence[str]]] = None
        self._telemetry_adapter = telemetry_adapter or default_telemetry_adapter()
        # ADR P1/P7: the T1 engine and its input providers. ``None`` means "read
        # the environment" and "no providers wired", and no-providers is not a
        # silent pass — every input reports unavailable and admission BLOCKs with
        # a receipt naming what was missing. Tests and a future `crew-authz`
        # deployment inject; nothing here guesses.
        self._cea_config_override = cea_config
        self._cea_config_by_project: dict = {}
        self._cea_providers = dict(cea_providers or {})
        self._cea_engine_cache: dict = {}
        self._declared_project: Optional[str] = None
        # #403: repository identity is stable for this queue instance. Resolve
        # the state-backed worktree origins once, outside the enqueue path;
        # admission must never spawn git for each task.
        state_path = os.path.join(os.path.dirname(os.path.abspath(db_path)), "state.json")
        self._project_repos = auto_detect_expected_repos(state_path)
        # P6: who may loosen this runtime. Fail-closed by default — a runtime with
        # no verifier refuses every loosening rather than trusting the requester's
        # own account of its authority. Wire a :class:`SnapshotLooseningAuthority`
        # to grant them against the signed snapshot.
        self._runtime_authority = (runtime_authority or _DEFAULT_RUNTIME_AUTHORITY
                                   or RefuseAllLoosening())
        # #1410: decided once below, inside the startup retry loop. _connect()
        # only reads this flag: a journal_mode PRAGMA there would take a SHARED
        # lock outside the busy_timeout=3000 + backoff that bounds startup.
        self._wal_enabled = False
        # Enforce read-only access on every reconnect, including lineage reads.
        # Skipping schema initialization alone still lets SQLite create a file.
        self._read_only_uri = Path(db_path).resolve().as_uri() + "?mode=ro" if read_only else None
        if read_only:
            conn = self._connect()
            # Status/reporting must not acquire schema/STOP authority.
            conn.close()
            return
        for attempt in range(5):
            conn = self._connect()
            try:
                # A short busy timeout plus backoff bounds startup lock waits.
                conn.execute("PRAGMA busy_timeout=3000")
                # Outside any transaction: journal_mode cannot change inside one.
                self._wal_enabled = _enable_wal(conn, db_path) == "wal"
                if self._wal_enabled:
                    # This connection was opened before the switch.
                    _apply_wal_connection_pragmas(conn)
                self._initialize_schema(conn)
                conn.commit()
                break
            except sqlite3.OperationalError as exc:
                conn.rollback()
                if not _schema_lock_error(exc) or attempt == 4:
                    raise
                delay = (0.5, 1, 2, 4)[attempt]
                logger.warning("schema init locked (attempt %s/5): %s; retrying in %ss",
                               attempt + 1, exc, delay)
                time.sleep(delay)
            finally:
                conn.close()
        # #314 §1: boot reconciliation. pause.json(외부/부팅 신호)과 runtime_stop(DB 권위)을
        # 화해시킨다 — 더 높은 epoch가 승자, 같은 epoch인데 상태 불일치면 fail-closed(paused 유지).
        # restart-while-paused(기존 armed pause.json)가 새 코드에서 첫 요청부터 DB 게이트로 이어진다.
        self._reconcile_stop_on_boot()
        lineage_shadow.recover(self.db_path)

    def _initialize_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute(_DDL)
        lineage_shadow.schema(conn)
        conn.execute(_DDL_GATES)
        conn.execute(_DDL_TASK_METADATA_MIGRATIONS)
        gate_columns = {row[1] for row in conn.execute("PRAGMA table_info(gates)")}
        if "kind" not in gate_columns:
            conn.execute("ALTER TABLE gates ADD COLUMN kind TEXT NOT NULL DEFAULT ''")
        if "target_task_id" not in gate_columns:
            conn.execute("ALTER TABLE gates ADD COLUMN target_task_id TEXT NOT NULL DEFAULT ''")
        self._backfill_legacy_task_metadata(conn)
        conn.execute(_DDL_TOKENOMICS_SHADOW)
        for _stmt in (_DDL_MIGRATE_SHADOW_COLUMNS + _DDL_MIGRATE_CANARY_COLUMNS
                      + _DDL_MIGRATE_SHADOW_EVIDENCE_UPDATED_AT):
            try:
                conn.execute(_stmt)
            except Exception as exc:
                if _schema_lock_error(exc):
                    raise
                pass  # column already exists
        conn.execute(_DDL_ATTRIBUTION)
        conn.execute(_DDL_CHECKPOINTS)
        conn.execute(_DDL_CONTEXT_STATE)
        conn.execute(_DDL_COORDINATOR_STATE)
        conn.execute(_DDL_COORDINATOR_RECEIPTS)
        conn.execute(_DDL_PR_ANNOUNCEMENTS)
        conn.execute(_DDL_RUNTIME_STOP)
        # P6: generalise the #314 row in place. Additive + idempotent: the ALTERs
        # fail once the columns exist, and the backfill only fires on the run that
        # added them, so an existing live DB converges without a rewrite.
        for _stmt in _DDL_MIGRATE_RUNTIME_STOP_P6:
            try:
                conn.execute(_stmt)
            except Exception as exc:
                if _schema_lock_error(exc):
                    raise
                pass  # column already exists
        try:
            conn.execute(_DDL_BACKFILL_RUNTIME_STOP_STATE)
        except Exception as exc:
            if _schema_lock_error(exc):
                raise
            pass
        conn.execute(_DDL_RUNTIME_STATE_EVENTS)
        if "trigger_kind" not in {row[1] for row in conn.execute(
                "PRAGMA table_info(runtime_state_events)")}:
            conn.execute("ALTER TABLE runtime_state_events ADD COLUMN trigger_kind TEXT")
        conn.execute(_DDL_RUNTIME_STATE_EVENTS_INDEX)
        for _stmt in _DDL_RUNTIME_STATE_EVENTS_TRIGGERS:
            conn.execute(_stmt)
        # §3 receipt store: authorization_receipts (append-only) + dispatch_nonces
        # + the nullable tasks.receipt_id column. Nothing reads them yet — step 2
        # wires the five validator call sites (ADR P2).
        _cea_ensure_schema(conn)
        # #1339 v1 admission index survives loss of the receipt store itself.
        # No foreign key cascade, no retrofit of legacy #1216 rows.
        conn.execute(
            "CREATE TABLE IF NOT EXISTS design_corrective_admissions ("
            "task_id TEXT PRIMARY KEY, receipt_id TEXT NOT NULL UNIQUE, receipt_sha256 TEXT NOT NULL)")
        conn.execute(
            "CREATE TRIGGER IF NOT EXISTS design_corrective_no_update "
            "BEFORE UPDATE ON design_corrective_admissions BEGIN "
            "SELECT RAISE(ABORT, 'design corrective admissions are append-only'); END")
        conn.execute(
            "CREATE TRIGGER IF NOT EXISTS design_corrective_no_delete "
            "BEFORE DELETE ON design_corrective_admissions BEGIN "
            "SELECT RAISE(ABORT, 'design corrective admissions are append-only'); END")
        conn.execute(_DDL_CASCADE_OUTBOX)
        conn.execute(_DDL_EXTERNAL_OP)
        conn.execute(_DDL_WORK_INTENTS)
        for _stmt in _DDL_MIGRATE_WORK_INTENT_TARGET:
            try:
                conn.execute(_stmt)
            except Exception as exc:
                if _schema_lock_error(exc):
                    raise
                pass  # column already exists
        try:
            conn.execute(_DDL_MIGRATE_EXTERNAL_OP_ADMITTED)
        except Exception as exc:
            if _schema_lock_error(exc):
                raise
            pass  # column already exists
        try:
            conn.execute("ALTER TABLE external_op ADD COLUMN merge_repo TEXT")
        except sqlite3.OperationalError as exc:
            if "duplicate column name" not in str(exc).lower():
                raise
        try:
            conn.execute("ALTER TABLE pr_announcements ADD COLUMN claim_token TEXT NOT NULL DEFAULT ''")
        except Exception as exc:
            if _schema_lock_error(exc):
                raise
            pass  # column already exists
        # Migrate existing DBs: add project column if absent
        try:
            conn.execute(_DDL_MIGRATE_STATUS_CHANGED_AT)
        except Exception as exc:
            if _schema_lock_error(exc):
                raise
            pass  # column already exists
        try:
            conn.execute(_DDL_MIGRATE_PROJECT)
        except Exception as exc:
            if _schema_lock_error(exc):
                raise
            pass  # column already exists
        try:
            conn.execute(_DDL_MIGRATE_LAST_ACTIVITY)
        except Exception as exc:
            if _schema_lock_error(exc):
                raise
            pass  # column already exists
        try:
            conn.execute(_DDL_MIGRATE_PUSH_AT)
        except Exception as exc:
            if _schema_lock_error(exc):
                raise
            pass  # column already exists
        try:
            conn.execute(_DDL_MIGRATE_DISPATCH_PANE)
        except Exception as exc:
            if _schema_lock_error(exc):
                raise
            pass  # column already exists
        try:
            conn.execute(_DDL_MIGRATE_ERROR_INFO)
        except Exception as exc:
            if _schema_lock_error(exc):
                raise
            pass  # column already exists
        if "quarantine_field" not in {row[1] for row in conn.execute("PRAGMA table_info(tasks)")}:
            try:
                conn.execute(_DDL_MIGRATE_QUARANTINE)
            except sqlite3.OperationalError as exc:
                if "duplicate column" not in str(exc).lower():
                    raise
        # G12 / D6: execution-state snapshot columns + append-only history.
        for _stmt in _DDL_MIGRATE_EXEC_STATE_COLUMNS:
            try:
                conn.execute(_stmt)
            except Exception as exc:
                if _schema_lock_error(exc):
                    raise
                pass  # column already exists
        conn.execute(_DDL_TASK_EXEC_EVENTS)
        conn.execute(_DDL_TASK_EXEC_EVENTS_INDEX)
        try:
            conn.execute(_DDL_MIGRATE_CLAIM_SOURCE)
        except Exception as exc:
            if _schema_lock_error(exc):
                raise
            pass  # column already exists
        # #202: durable context identity + lineage columns on task_attribution.
        for _stmt in _DDL_MIGRATE_ATTRIBUTION_COLUMNS:
            try:
                conn.execute(_stmt)
            except Exception as exc:
                if _schema_lock_error(exc):
                    raise
                pass  # column already exists
        # Create indexes for performance
        # #590/#558: the earlier expression index called json_extract on every
        # inserted context, including legacy malformed rows outside a limited
        # /tasks listing. Replace it once; the versioned safe index persists.
        conn.execute("DROP INDEX IF EXISTS idx_tasks_project_pr_context")
        for idx_stmt in _DDL_INDEXES.strip().split('\n'):
            if idx_stmt.strip():
                conn.execute(idx_stmt)
        # #1404: a heartbeat or an unrelated event can invalidate data_version
        # during a long project scan. Track just the inputs to refresh_project_rows
        # so the next attempt can reuse that scan. Triggers cover other processes
        # and direct SQL writers too. No history or existing rows to backfill.
        conn.execute("CREATE TABLE IF NOT EXISTS admission_projection_version ("
                     "id INTEGER PRIMARY KEY CHECK(id=1), version INTEGER NOT NULL)")
        if not conn.execute("SELECT 1 FROM admission_projection_version").fetchone():
            conn.execute("INSERT OR IGNORE INTO admission_projection_version VALUES (1, 0)")
        conn.execute("CREATE TRIGGER IF NOT EXISTS admission_projection_insert AFTER INSERT ON tasks "
                     "BEGIN UPDATE admission_projection_version SET version=version+1; END")
        conn.execute("CREATE TRIGGER IF NOT EXISTS admission_projection_delete AFTER DELETE ON tasks "
                     "BEGIN UPDATE admission_projection_version SET version=version+1; END")
        conn.execute("CREATE TRIGGER IF NOT EXISTS admission_projection_update AFTER UPDATE OF "
                     "task_id, task_type, status, verdict, created_at, pr_number, project, "
                     "result_posted_at, status_changed_at, receipt_id, context ON tasks "
                     "BEGIN UPDATE admission_projection_version SET version=version+1; END")
        self._migrate_legacy_cloud_cost(conn)
        self._migrate_legacy_findings(conn)
        self._migrate_legacy_task_rows(conn)

    @staticmethod
    def _migrate_legacy_task_rows(conn: sqlite3.Connection) -> None:
        """Convert lossless legacy values and flag rows that still cannot be read."""
        marker = "legacy_task_rows_v1"
        if conn.execute("SELECT 1 FROM task_metadata_migrations WHERE name=?",
                        (marker,)).fetchone():
            return
        for row in conn.execute("SELECT task_id, context, findings FROM tasks").fetchall():
            task_id = row["task_id"]
            field = ""
            try:
                context = json.loads(row["context"])
                if not isinstance(context, dict):
                    field = "context"
                elif isinstance(context.get("fix_round"), str) and re.fullmatch(
                        r"\+?[0-9]+", context["fix_round"].strip()):
                    context["fix_round"] = int(context["fix_round"].strip())
                    conn.execute("UPDATE tasks SET context=? WHERE task_id=?",
                                 (json.dumps(context, ensure_ascii=False), task_id))
            except (TypeError, ValueError):
                field = "context"
            if not field:
                try:
                    _stored_context(json.dumps(context), task_id)
                except MalformedStoredRow:
                    field = "fix_round"
            if not field:
                try:
                    _stored_findings(row["findings"], task_id)
                except MalformedStoredRow:
                    field = "findings"
            if field:
                conn.execute("UPDATE tasks SET quarantine_field=?, status='needs_human' "
                             "WHERE task_id=?", (field, task_id))
        conn.execute("INSERT OR IGNORE INTO task_metadata_migrations (name) VALUES (?)",
                     (marker,))

    @staticmethod
    def _migrate_legacy_findings(conn: sqlite3.Connection) -> None:
        """Preserve old object findings as text before strict result reads (#931)."""
        marker = "legacy_dict_findings_v1"
        if conn.execute("SELECT 1 FROM task_metadata_migrations WHERE name=?",
                        (marker,)).fetchone():
            return
        rows = conn.execute("SELECT task_id, findings FROM tasks WHERE findings IS NOT NULL").fetchall()
        for row in rows:
            try:
                findings = json.loads(row["findings"])
            except (TypeError, ValueError):
                continue  # Malformed JSON remains a typed read refusal.
            if not isinstance(findings, list) or not any(isinstance(item, dict) for item in findings):
                continue
            converted = [json.dumps(item, sort_keys=True, ensure_ascii=False)
                         if isinstance(item, dict) else item for item in findings]
            conn.execute("UPDATE tasks SET findings=? WHERE task_id=?",
                         (json.dumps(converted, ensure_ascii=False), row["task_id"]))
        conn.execute("INSERT OR IGNORE INTO task_metadata_migrations (name) VALUES (?)",
                     (marker,))

    @staticmethod
    def _migrate_legacy_cloud_cost(conn: sqlite3.Connection) -> None:
        """Turn old cloud credit and interval repairs into a one-time migration."""
        marker = "legacy_cloud_cost_v1"
        if conn.execute("SELECT 1 FROM task_metadata_migrations WHERE name=?",
                        (marker,)).fetchone():
            return
        now = time.time()
        rows = conn.execute("SELECT task_id, context, status, status_changed_at, "
                            "last_activity_at FROM tasks").fetchall()
        try:
            settle = float(os.getenv("AGENT_CREW_CLOUD_COST_SETTLE_SECONDS", "900"))
        except ValueError:
            settle = 900.0
        if not math.isfinite(settle) or settle < 0:
            settle = 900.0
        for row in rows:
            try:
                context = _stored_context(row["context"], row["task_id"])
            except MalformedStoredRow:
                continue  # The ordinary read path will refuse this row.
            changed = False
            for prefix, attribution_id in (("cloud_", row["task_id"]),
                                            ("cloud_shadow_", f"cloud-shadow:{row['task_id']}")):
                began = context.get(prefix + "attempt_started_at") or context.get(prefix + "launched_at")
                if (row["status"] not in ("pending", "in_progress")
                        and isinstance(began, (int, float))
                        and not isinstance(context.get(prefix + "ended_at"), (int, float))):
                    stamps = (row["status_changed_at"], row["last_activity_at"])
                    context[prefix + "ended_at"] = next(
                        (stamp for stamp in stamps if isinstance(stamp, (int, float))
                         and stamp >= began), now)
                    changed = True
                if (context.get(prefix + "usd") is not None
                        and context.get(prefix + "cost_finalized_at")
                        and context.get(prefix + "credit_before_fetched_at") is None):
                    ended = context.get(prefix + "ended_at")
                    overlaps = []
                    if isinstance(began, (int, float)) and isinstance(ended, (int, float)):
                        for other in rows:
                            for shadow, other_prefix in ((False, "cloud_"),
                                                         (True, "cloud_shadow_")):
                                if other["task_id"] == row["task_id"] and other_prefix == prefix:
                                    continue
                                try:
                                    other_context = _stored_context(other["context"], other["task_id"])
                                except MalformedStoredRow:
                                    continue
                                other_began = (other_context.get(other_prefix + "attempt_started_at")
                                               or other_context.get(other_prefix + "launched_at"))
                                other_ended = other_context.get(other_prefix + "ended_at")
                                if (isinstance(other_began, (int, float))
                                        and other_began <= ended + settle
                                        and (not isinstance(other_ended, (int, float))
                                             or other_ended + settle >= began)):
                                    overlaps.append(("cloud-shadow:" if shadow else "")
                                                    + other["task_id"])
                    overlaps = sorted(set(overlaps))
                    cost_status = ("UNKNOWN_OVERLAP" if overlaps
                                   else "UNKNOWN_NO_FRESH_READING")
                    context[prefix + "usd"] = None
                    context[prefix + "cost_overlaps"] = overlaps
                    conn.execute("UPDATE task_attribution SET cloud_usd=NULL, "
                                 "cloud_cost_status=?, cloud_cost_overlaps=? WHERE task_id=?",
                                 (cost_status, json.dumps(overlaps), attribution_id))
                    changed = True
            if changed:
                conn.execute("UPDATE tasks SET context=? WHERE task_id=?",
                             (json.dumps(context), row["task_id"]))
        conn.execute("INSERT OR IGNORE INTO task_metadata_migrations (name) VALUES (?)",
                     (marker,))

    @staticmethod
    def _backfill_legacy_task_metadata(conn: sqlite3.Connection) -> None:
        """Idempotently translate old generated IDs into durable fields (#929)."""
        marker = "opaque_task_ids_v1"
        if conn.execute("SELECT 1 FROM task_metadata_migrations WHERE name = ?",
                        (marker,)).fetchone():
            return
        for row in conn.execute("SELECT task_id, context FROM tasks"):
            try:
                context = json.loads(row["context"] or "{}")
            except (TypeError, ValueError):
                continue
            if not isinstance(context, dict):
                continue
            task_id = row["task_id"]
            changed = False
            fix = re.fullmatch(r"fix-.+-r([1-9][0-9]*)", task_id)
            retry = re.fullmatch(r"retry-(.+)-a[1-9][0-9]*", task_id)
            if fix and not context.get("fix_round"):
                context["fix_round"] = int(fix.group(1))
                changed = True
            if retry and not context.get("retry_of"):
                context["retry_of"] = context.get("original_task_id") or retry.group(1)
                changed = True
            if retry and not context.get("lineage_root_task_id"):
                root = str(context.get("provider_capacity_root") or retry.group(1))
                for _ in range(_CEA_LINEAGE_MAX_DEPTH):
                    ancestor = re.fullmatch(r"(?:retry|fallback)-(.+)-[ad][1-9][0-9]*", root)
                    if ancestor is None:
                        break
                    root = ancestor.group(1)
                context["lineage_root_task_id"] = root
                changed = True
            if changed:
                conn.execute("UPDATE tasks SET context = ? WHERE task_id = ?",
                             (json.dumps(context), task_id))
        for row in conn.execute("SELECT id, kind, target_task_id FROM gates"):
            if row["kind"] and row["target_task_id"]:
                continue
            gate_id = row["id"]
            if gate_id.startswith("risk-tier3-test-"):
                kind, target = "test", gate_id[len("risk-tier3-test-"):]
            elif gate_id.startswith("risk-tier3-"):
                kind, target = "review", gate_id[len("risk-tier3-"):]
            else:
                continue
            conn.execute("UPDATE gates SET kind = ?, target_task_id = ? WHERE id = ?",
                         (kind, target, gate_id))
        # Another initializer can finish the same idempotent backfill after
        # our marker read. Treat its committed claim as success.
        conn.execute("INSERT OR IGNORE INTO task_metadata_migrations (name) VALUES (?)",
                     (marker,))

    def _connect(self) -> sqlite3.Connection:
        # sqlite3's timeout parameter installs a 10,000 ms busy_timeout on
        # every connection; #705 verifies it for dispatch and poll reads.
        conn = sqlite3.connect(self._read_only_uri or self._db_path, uri=self._read_only_uri is not None,
                               timeout=10, check_same_thread=False,
                               factory=(_TimedConnection if request_sqlite_timing.get() is not None
                                        else sqlite3.Connection))
        conn.row_factory = sqlite3.Row
        # #1410: WAL needs no fsync per commit for crash safety, only for
        # power-loss durability of the newest commits. A rollback journal does
        # (a DB kept out of WAL in __init__), so it keeps SQLite's FULL default.
        # Both PRAGMAs are connection settings and take no lock.
        if getattr(self, "_wal_enabled", False):
            try:
                _apply_wal_connection_pragmas(conn)
            except BaseException:
                conn.close()
                raise
        return conn

    # ── #309 K1: project coordinator handoff authority ──────────────────

    @staticmethod
    def _unknown(value: Optional[str]) -> str:
        """Keep absent coordinator attribution explicit rather than guessed."""
        return str(value).strip() if value is not None and str(value).strip() else "unknown"

    def _coordinator_project_on(self, conn) -> str:
        row = conn.execute(
            "SELECT project FROM tasks WHERE project <> '' ORDER BY created_at ASC LIMIT 1"
        ).fetchone()
        return (row["project"] if row else "") or ""

    def _coordinator_state_on(self, conn) -> dict:
        row = conn.execute("SELECT * FROM coordinator_state WHERE id=1").fetchone()
        if row is None:
            return {
                "project": self._coordinator_project_on(conn), "coordinator_id": "unknown",
                "coordinator_generation": 0, "provider": "unknown", "model": "unknown",
                "provider_session_id": "unknown", "checkpoint_ref": "",
                "previous_receipt_hash": "", "handoff_reason": "", "updated_at": 0.0,
            }
        return {key: row[key] for key in row.keys() if key != "id"}

    def get_coordinator_state(self) -> dict:
        """Read the project-local coordinator authority; missing is explicit unknown."""
        conn = self._connect()
        try:
            return self._coordinator_state_on(conn)
        finally:
            conn.close()

    @staticmethod
    def _coordinator_receipt_hash(event: str, state: dict) -> str:
        material = {"event": event, **state}
        return hashlib.sha256(
            json.dumps(material, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def advance_coordinator(
        self, *, coordinator_id: str, generation: int, provider: str = "unknown",
        model: str = "unknown", provider_session_id: str = "unknown",
        handoff_reason: str = "", previous_receipt_hash: str = "",
    ) -> dict:
        """Atomically advance the durable coordinator generation (#309 K1).

        ``generation`` is an externally supplied compare-and-swap target.  A
        stale/equal proposal is quarantined as a receipt and cannot alter the
        authority, task rows, contexts, or worker lineage.  This mirrors the
        runtime_stop higher-generation-wins authority, but has no scheduler or
        fleet dependency.
        """
        try:
            requested = int(generation)
        except (TypeError, ValueError):
            requested = -1
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            current = self._coordinator_state_on(conn)
            current_generation = int(current["coordinator_generation"] or 0)
            now = time.time()
            project = current["project"] or self._coordinator_project_on(conn)
            if requested <= current_generation:
                rejected = {
                    "project": project, "coordinator_id": self._unknown(coordinator_id),
                    "coordinator_generation": requested, "provider": self._unknown(provider),
                    "model": self._unknown(model), "provider_session_id": self._unknown(provider_session_id),
                    "checkpoint_ref": "", "previous_receipt_hash": previous_receipt_hash or "",
                    "handoff_reason": handoff_reason or "", "updated_at": now,
                }
                receipt_hash = self._coordinator_receipt_hash("stale_generation_rejected", rejected)
                conn.execute(
                    "INSERT OR IGNORE INTO coordinator_receipts "
                    "(receipt_hash,event,project,coordinator_id,coordinator_generation,provider,model,provider_session_id,checkpoint_ref,previous_receipt_hash,handoff_reason,created_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (receipt_hash, "stale_generation_rejected", project, rejected["coordinator_id"],
                     requested, rejected["provider"], rejected["model"], rejected["provider_session_id"],
                     "", rejected["previous_receipt_hash"], rejected["handoff_reason"], now),
                )
                conn.execute("COMMIT")
                return {"accepted": False, "quarantined": True, "receipt_hash": receipt_hash,
                        "current": current, "reason": "stale coordinator_generation"}
            state = {
                "project": project, "coordinator_id": self._unknown(coordinator_id),
                "coordinator_generation": requested, "provider": self._unknown(provider),
                "model": self._unknown(model), "provider_session_id": self._unknown(provider_session_id),
                "checkpoint_ref": f"coordinator:{project}:{self._unknown(coordinator_id)}:{requested}",
                "previous_receipt_hash": previous_receipt_hash or "",
                "handoff_reason": handoff_reason or "", "updated_at": now,
            }
            receipt_hash = self._coordinator_receipt_hash("handoff_accepted", state)
            conn.execute(
                "INSERT INTO coordinator_state "
                "(id,project,coordinator_id,coordinator_generation,provider,model,provider_session_id,checkpoint_ref,previous_receipt_hash,handoff_reason,updated_at) "
                "VALUES (1,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET project=excluded.project, coordinator_id=excluded.coordinator_id, "
                "coordinator_generation=excluded.coordinator_generation, provider=excluded.provider, model=excluded.model, "
                "provider_session_id=excluded.provider_session_id, checkpoint_ref=excluded.checkpoint_ref, "
                "previous_receipt_hash=excluded.previous_receipt_hash, handoff_reason=excluded.handoff_reason, updated_at=excluded.updated_at",
                (state["project"], state["coordinator_id"], requested, state["provider"], state["model"],
                 state["provider_session_id"], state["checkpoint_ref"], state["previous_receipt_hash"],
                 state["handoff_reason"], now),
            )
            conn.execute(
                "INSERT INTO coordinator_receipts "
                "(receipt_hash,event,project,coordinator_id,coordinator_generation,provider,model,provider_session_id,checkpoint_ref,previous_receipt_hash,handoff_reason,created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (receipt_hash, "handoff_accepted", state["project"], state["coordinator_id"], requested,
                 state["provider"], state["model"], state["provider_session_id"], state["checkpoint_ref"],
                 state["previous_receipt_hash"], state["handoff_reason"], now),
            )
            conn.execute("COMMIT")
            return {"accepted": True, "quarantined": False, "receipt_hash": receipt_hash, **state}
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def list_coordinator_receipts(self, limit: int = 50) -> list:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM coordinator_receipts ORDER BY created_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def export_project_runtime_state(self) -> dict:
        """A portable successor-coordinator snapshot; it never mutates runtime state."""
        conn = self._connect()
        try:
            tasks = []
            for row in conn.execute("SELECT * FROM tasks ORDER BY created_at ASC").fetchall():
                item = dict(row)
                item["context"] = json.loads(item["context"] or "{}")
                item["findings"] = json.loads(item["findings"] or "[]")
                item["error_info"] = json.loads(item["error_info"]) if item.get("error_info") else None
                tasks.append(item)
            receipts = []
            for row in conn.execute("SELECT * FROM task_attribution ORDER BY created_at ASC").fetchall():
                item = dict(row)
                item["worker_provider"] = item.pop("agent", "unknown") or "unknown"
                item["worker_provider_session_id"] = item.pop("provider_session_id", "unknown") or "unknown"
                item["worker_model"] = item.pop("model", "unknown") or "unknown"
                receipts.append(item)
            return {
                "schema_version": 1, "coordinator": self._coordinator_state_on(conn),
                "tasks": tasks, "worker_receipts": receipts,
                "gates": [dict(row) for row in conn.execute("SELECT * FROM gates ORDER BY created_at ASC").fetchall()],
                "claims": {
                    "cascade_outbox": [dict(row) for row in conn.execute("SELECT * FROM cascade_outbox ORDER BY created_at ASC").fetchall()],
                    "external_operations": [dict(row) for row in conn.execute("SELECT * FROM external_op ORDER BY reserved_at ASC").fetchall()],
                },
                "coordinator_receipts": self.list_coordinator_receipts(),
            }
        finally:
            conn.close()

    # ── #314 §1: DB-backed STOP epoch (authoritative) ────────────────────
    #
    # 원자적 STOP 판단의 최종 권위는 runtime_stop 단일행이다. enqueue/dequeue/discuss는
    # 자신의 BEGIN IMMEDIATE 트랜잭션 안에서 이 행을 읽어 게이트한다 → STOP writer의
    # commit이 이 트랜잭션의 SELECT 전에 끝나면 SQLite write 직렬화로 반드시 보인다
    # (file-read TOCTOU 제거). pause.json은 부팅/외부 신호로만 남고 원자결정 근거가 아니다.

    def _stop_dir(self) -> str:
        return os.path.dirname(self._db_path)

    def _read_stop_row(self, conn) -> dict:
        """runtime_stop 단일행을 읽어 정규화. 행 없음=기본 unpaused(부팅 reconcile이 seeding).
        읽기 예외는 호출측에서 fail-closed 처리.

        P6: the row now also carries ``state``/``reason``/``decision_id``. A DB
        that predates the migration (read-only handle, older process) still
        answers: the fallback SELECT reads the #314 columns and derives the state
        from ``paused``, because STOPPED == paused is the compatibility rule.
        """
        try:
            row = conn.execute(
                "SELECT epoch, paused, incident, note, updated_at, state, reason, decision_id "
                "FROM runtime_stop WHERE id=1").fetchone()
            has_p6 = True
        except sqlite3.OperationalError:
            row = conn.execute(
                "SELECT epoch, paused, incident, note, updated_at FROM runtime_stop WHERE id=1"
            ).fetchone()
            has_p6 = False
        if row is None:
            return {"epoch": 0, "paused": False, "incident": None, "note": None,
                    "updated_at": 0.0, "state": "ACTIVE", "reason": None, "decision_id": None}
        paused = bool(row["paused"])
        state = (row["state"] if has_p6 else None) or ("STOPPED" if paused else "ACTIVE")
        if state not in RUNTIME_STATES:
            state = "STOPPED"  # unknown value ⇒ fail-closed (P7 "runtime state unreadable")
        return {"epoch": int(row["epoch"] or 0), "paused": paused,
                "incident": row["incident"], "note": row["note"],
                "updated_at": row["updated_at"] or 0.0,
                "state": state,
                "reason": (row["reason"] if has_p6 else None),
                "decision_id": (row["decision_id"] if has_p6 else None)}

    # ── P6 runtime state (ADR E11 @6cbce565 Π P6, §4) ───────────────────────

    def get_runtime_state(self) -> dict:
        """The P6 row as one value: ``{state, epoch, reason, decision_id, paused,
        incident, note, updated_at, effective_state, pause_json_tightening}``.

        The pause.json signal is reconciled into the row first, so what this
        reports is what the gates decided on: ``effective_state == state`` unless
        the signal could not be judged at all, in which case both read STOPPED
        without that being written down (P7 fail-closed). P6 keeps pause.json a
        *tighten-only input* — it can raise the state, never lower it — so the row
        remains the single store and no union of two sources can loosen anything.
        A read failure is reported as STOPPED (P7: "runtime state unreadable ⇒
        treated as STOPPED", already the #314 behaviour).
        """
        reconciled = self.reconcile_pause_signal()
        try:
            conn = self._connect()
        except Exception:
            return {"state": "STOPPED", "effective_state": "STOPPED", "epoch": None,
                    "paused": True, "reason": "runtime_state_unreadable", "decision_id": None,
                    "incident": None, "note": None, "updated_at": None,
                    "pause_json_tightening": None, "read_failed": True}
        try:
            row = self._read_stop_row(conn)
        except Exception:
            return {"state": "STOPPED", "effective_state": "STOPPED", "epoch": None,
                    "paused": True, "reason": "runtime_state_unreadable", "decision_id": None,
                    "incident": None, "note": None, "updated_at": None,
                    "pause_json_tightening": None, "read_failed": True}
        finally:
            conn.close()
        row["pause_json_tightening"] = self._pausejson_signal()[0]
        # The row is authoritative; `reconciled` only differs from it when the
        # signal was unreadable (tighten-only, never written) or a writer raced us.
        row["effective_state"] = self._tighten(row["state"], reconciled)
        row["read_failed"] = False
        return row

    @staticmethod
    def _tighten(a: str, b: str) -> str:
        """"the more restrictive value wins" (P6, on the `fleet_runtimes.json` mirror)."""
        return a if _RUNTIME_TIGHTNESS.get(a, 3) >= _RUNTIME_TIGHTNESS.get(b, 3) else b

    @staticmethod
    def _looks_like_owner(who: str) -> bool:
        """A *shape* test, never an authority test.

        ⛔This used to be called ``_is_owner`` and was the only thing standing
          between ``who="owner:attacker"`` and an ACTIVE runtime. It is kept as a
          cheap early refusal for calls that do not even claim to be the owner;
          the claim itself is decided by :attr:`_runtime_authority`.
        """
        w = (who or "").strip().lower()
        return w == "owner" or w.startswith("owner:")

    def _transition_refusal(self, frm: str, to: str, who: str, decision_id, entered_by,
                            quarantine_entry: bool) -> Optional[str]:
        """The P6 transition table as one predicate. ``None`` = permitted.

        Tightening is always permitted, for any authenticated principal. Loosening
        is where authority lives:

        * QUARANTINED/STOPPED → looser: **owner only**, naming a T0 decision_id —
          "the requester does not self-attest".
        * DRAINING → ACTIVE: the principal that set DRAINING, or the owner, and
          only if that DRAINING was not entered by a quarantine trigger.
        """
        if _RUNTIME_TIGHTNESS[to] >= _RUNTIME_TIGHTNESS[frm]:
            return None
        if frm in ("QUARANTINED", "STOPPED"):
            if not self._looks_like_owner(who):
                return (f"{frm} → {to} is a loosening transition: owner only (P6). "
                        f"requester={who!r}")
            return self._authority_refusal(frm, to, who, decision_id)
        if frm == "DRAINING":
            if quarantine_entry:
                return ("DRAINING was entered via a quarantine trigger; it may not be loosened "
                        "without an owner decision (P6)")
            if entered_by and who == entered_by:
                # P6 gives the principal that set DRAINING the right to undo its
                # own drain. That is not the owner authority below and does not
                # borrow it: it can only reverse a state that same principal
                # chose, and a quarantine entry was already refused above.
                return None
            if self._looks_like_owner(who):
                return self._authority_refusal(frm, to, who, decision_id)
            return (f"DRAINING → {to} may be made by the principal that set DRAINING "
                    f"({entered_by!r}) or the owner; requester={who!r}")
        return None

    def _authority_refusal(self, frm: str, to: str, who: str,
                           decision_id: Optional[str]) -> Optional[str]:
        """Ask the verifier whether this owner claim is one. ``None`` = granted.

        A verifier that raises is a verifier that did not grant. P7's fail
        direction applies to loosening without exception: the one thing worse
        than refusing a real owner is admitting a fake one.
        """
        try:
            verdict = self._runtime_authority.verify(frm=frm, to=to, who=who, decision_id=decision_id)
        except Exception as exc:
            return (f"{frm} → {to}: the P6 authority verifier failed ({exc!r}); "
                    f"loosening refused (P7)")
        if getattr(verdict, "granted", False):
            return None
        return f"{frm} → {to}: {getattr(verdict, 'reason', 'loosening refused (P6)')}"

    def _last_draining_entry(self, conn) -> tuple[Optional[str], bool]:
        """Who put the runtime into DRAINING last, and whether a quarantine trigger did it."""
        row = conn.execute(
            "SELECT who, trigger_kind FROM runtime_state_events WHERE to_state='DRAINING' "
            "ORDER BY id DESC LIMIT 1").fetchone()
        if row is None:
            return None, False
        who = row["who"] if isinstance(row, sqlite3.Row) else row[0]
        trigger_kind = row["trigger_kind"] if isinstance(row, sqlite3.Row) else row[1]
        # Existing databases have NULL in this additive column. Unknown
        # provenance cannot authorize a self-undrain after migration.
        return who, trigger_kind != "manual"

    def transition_runtime_state(self, to_state: str, *, who: str, reason: Optional[str] = None,
                                 decision_id: Optional[str] = None, incident: Optional[str] = None,
                                 note: Optional[str] = None,
                                 evidence: Optional[str] = None,
                                 trigger_kind: Optional[str] = None) -> dict:
        """Move the runtime to ``to_state`` and record the transition (P6).

        One ``BEGIN IMMEDIATE`` covers read, authority check, row write and event
        append, so the epoch a caller is told about is the epoch the gates will
        read. ``epoch`` increments on every accepted transition, including the ones
        that only change ``reason``/``decision_id``… except a no-op to the same
        state, which is recorded but does not burn an epoch.

        Raises :class:`RuntimeTransitionRefused` when P6 does not grant the
        requester the authority to loosen. Tightening never raises.
        """
        to_state = (to_state or "").strip().upper()
        if to_state not in RUNTIME_STATES:
            raise ValueError(f"unknown runtime state {to_state!r}; expected one of {RUNTIME_STATES}")
        if trigger_kind not in (None, "manual", "quarantine") or (
                trigger_kind and to_state != "DRAINING"):
            raise ValueError("trigger_kind must be 'manual' or 'quarantine' on DRAINING")
        if to_state == "DRAINING" and trigger_kind is None:
            trigger_kind = "quarantine" if who == "runtime" else "manual"
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cur = self._read_stop_row(conn)
            frm = cur["state"]
            entered_by, quarantine_entry = self._last_draining_entry(conn)
            refusal = self._transition_refusal(frm, to_state, who, decision_id,
                                               entered_by, quarantine_entry)
            if refusal:
                conn.execute("ROLLBACK")
                raise RuntimeTransitionRefused(refusal)
            same = (frm == to_state)
            new_epoch = int(cur["epoch"]) if same else int(cur["epoch"]) + 1
            paused = 1 if to_state == "STOPPED" else 0
            kept_incident = incident if incident is not None else cur["incident"]
            conn.execute(
                "INSERT INTO runtime_stop (id, epoch, paused, incident, note, updated_at, "
                "state, reason, decision_id) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET epoch=excluded.epoch, paused=excluded.paused, "
                "incident=excluded.incident, note=excluded.note, updated_at=excluded.updated_at, "
                "state=excluded.state, reason=excluded.reason, decision_id=excluded.decision_id",
                (new_epoch, paused, kept_incident, note, time.time(), to_state, reason, decision_id))
            direction = ("same" if same
                         else "tighten" if _RUNTIME_TIGHTNESS[to_state] > _RUNTIME_TIGHTNESS[frm]
                         else "loosen")
            conn.execute(
                "INSERT INTO runtime_state_events (epoch, from_state, to_state, direction, who, "
                "reason, trigger_kind, decision_id, incident, note, evidence, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (new_epoch, frm, to_state, direction, who, reason, trigger_kind,
                 decision_id, kept_incident, note, evidence, time.time()))
            conn.execute("COMMIT")
            return {"state": to_state, "from_state": frm, "epoch": new_epoch,
                    "direction": direction, "paused": bool(paused), "reason": reason,
                    "decision_id": decision_id, "incident": kept_incident}
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def runtime_state_events(self, limit: int = 50) -> List[dict]:
        """The append-only transition log, newest first (P6 audit trail)."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT id, epoch, from_state, to_state, direction, who, reason, decision_id, "
                "incident, note, evidence, trigger_kind, created_at FROM runtime_state_events "
                "ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def _record_runtime_event_on(self, conn, *, frm: str, to: str, epoch: int, who: str,
                                 reason: Optional[str] = None, decision_id: Optional[str] = None,
                                 incident: Optional[str] = None, note: Optional[str] = None) -> None:
        """Append a transition event inside a caller's transaction (legacy paths)."""
        direction = ("same" if frm == to
                     else "tighten" if _RUNTIME_TIGHTNESS.get(to, 3) > _RUNTIME_TIGHTNESS.get(frm, 0)
                     else "loosen")
        try:
            conn.execute(
                "INSERT INTO runtime_state_events (epoch, from_state, to_state, direction, who, "
                "reason, decision_id, incident, note, evidence, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)",
                (epoch, frm, to, direction, who, reason, decision_id, incident, note, time.time()))
        except Exception:
            logger.warning("runtime_state_events 기록 실패 (%s → %s)", frm, to)

    def _runtime_state_in_txn(self, conn) -> str:
        """The P6 state the gates act on, under the caller's write lock.

        One source: the ``runtime_stop`` row. The external pause.json signal is
        reconciled **into** that row (row + event, same transaction) before it is
        read, so a gate decision and the audit trail can never describe different
        states. Read failure ⇒ STOPPED (P7).
        """
        try:
            return self._reconcile_pause_signal_in_txn(conn)
        except Exception:
            return "STOPPED"  # P7: unreadable state is treated as STOPPED

    def get_stop_epoch(self) -> dict:
        """현재 STOP 권위 상태 {epoch, paused, incident, note, updated_at} (관측/미러용)."""
        conn = self._connect()
        try:
            return self._read_stop_row(conn)
        finally:
            conn.close()

    def _authorize_legacy_loosening_in_txn(self, conn, *, frm: str, to: str, who: str,
                                           decision_id: Optional[str], api: str) -> None:
        """P6 authority for the #314-era entry points, which predate the state machine.

        A legacy caller may still *tighten* freely. Loosening is the same decision
        wherever it is made, so it goes through the same predicate the P6 path uses —
        owner principal, a named T0 decision, and the containment check that refuses
        to loosen a DRAINING/quarantine the runtime entered by itself. Before this,
        ``set_stop_epoch(False)`` and ``resume_stop()`` wrote ACTIVE straight into the
        row with ``decision_id=None``: an unauthenticated resume path around P6.
        """
        if _RUNTIME_TIGHTNESS[to] >= _RUNTIME_TIGHTNESS[frm]:
            return
        entered_by, quarantine_entry = self._last_draining_entry(conn)
        refusal = self._transition_refusal(frm, to, who, decision_id, entered_by, quarantine_entry)
        if refusal:
            raise RuntimeTransitionRefused(f"{api}: {refusal}")

    def set_stop_epoch(self, paused: bool, incident: Optional[str] = None,
                       note: Optional[str] = None, *,
                       who: str = "legacy:set_stop_epoch",
                       decision_id: Optional[str] = None) -> int:
        """STOP 권위 전이. **DB에서 epoch를 먼저 +1 할당·commit**한다(§1: DB가 linearization point).
        cli pause/resume는 이 반환 epoch로 pause.json을 미러링해 두 소스의 generation을 일치시킨다.
        반환: 새 epoch.

        ``paused=False`` is a P6 loosening and carries P6's authority requirement:
        pass ``who="owner…"`` and the ``decision_id`` of the T0 decision, or the call
        raises :class:`RuntimeTransitionRefused`. Tightening is unchanged.
        """
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cur = self._read_stop_row(conn)
            new_epoch = int(cur["epoch"]) + 1
            new_state = "STOPPED" if paused else "ACTIVE"
            self._authorize_legacy_loosening_in_txn(
                conn, frm=cur["state"], to=new_state, who=who, decision_id=decision_id,
                api="legacy set_stop_epoch(paused=False)")
            conn.execute(
                "INSERT INTO runtime_stop (id, epoch, paused, incident, note, updated_at, state, "
                "decision_id) VALUES (1, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET epoch=excluded.epoch, paused=excluded.paused, "
                "incident=excluded.incident, note=excluded.note, updated_at=excluded.updated_at, "
                "state=excluded.state, decision_id=excluded.decision_id",
                (new_epoch, 1 if paused else 0, incident, note, time.time(), new_state,
                 decision_id))
            self._record_runtime_event_on(conn, frm=cur["state"], to=new_state, epoch=new_epoch,
                                          who=who, reason=note, decision_id=decision_id,
                                          incident=incident, note=note)
            conn.execute("COMMIT")
            return new_epoch
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def resume_stop(self, generation: int, incident: Optional[str] = None, *,
                    who: str = "legacy:resume_stop",
                    decision_id: Optional[str] = None) -> dict:
        """generation-aware resume (DB 권위 CAS). `generation`은 새 epoch 목표이며 **현재 epoch보다
        커야** 한다 — 그렇지 않으면 stale resume으로 거부(그 사이 새 STOP이 epoch를 올렸을 수 있음).
        cli는 이 결과 epoch로 pause.json을 미러링한다. 반환: {resumed, epoch, reason}.

        P6: resume loosens the runtime, so it requires an owner principal in ``who``
        and the T0 ``decision_id``; otherwise :class:`RuntimeTransitionRefused`."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cur = self._read_stop_row(conn)
            if not cur["paused"]:
                conn.execute("ROLLBACK")
                # incident도 반환해 cli가 pause.json에 provenance를 mirror할 수 있게 한다.
                return {"resumed": True, "epoch": cur["epoch"], "reason": "not paused",
                        "incident": cur["incident"]}
            if int(generation) <= int(cur["epoch"]):
                conn.execute("ROLLBACK")
                return {"resumed": False, "epoch": cur["epoch"],
                        "reason": f"stale resume gen {generation} <= current epoch {cur['epoch']} — 거부",
                        "incident": cur["incident"], "still_paused": True}
            # P6: unpausing is a loosening. Same predicate as transition_runtime_state —
            # owner + a named T0 decision + the containment check — or refuse.
            self._authorize_legacy_loosening_in_txn(
                conn, frm=cur["state"], to="ACTIVE", who=who, decision_id=decision_id,
                api="legacy resume_stop()")
            # DB는 resume 후에도 incident를 provenance로 보존한다(명시 incident 없으면 기존 유지).
            _kept_incident = incident if incident is not None else cur["incident"]
            conn.execute(
                "INSERT INTO runtime_stop (id, epoch, paused, incident, note, updated_at, state, "
                "decision_id) VALUES (1, ?, 0, ?, ?, ?, 'ACTIVE', ?) "
                "ON CONFLICT(id) DO UPDATE SET epoch=excluded.epoch, paused=0, "
                "incident=excluded.incident, note=excluded.note, updated_at=excluded.updated_at, "
                "state='ACTIVE', decision_id=excluded.decision_id",
                (int(generation), _kept_incident, "resumed via cli", time.time(), decision_id))
            self._record_runtime_event_on(conn, frm=cur["state"], to="ACTIVE", epoch=int(generation),
                                          who=who, reason="resumed via cli",
                                          decision_id=decision_id, incident=_kept_incident)
            conn.execute("COMMIT")
            # cli는 이 incident를 pause.json에도 mirror해 두 소스의 provenance를 일치시킨다.
            return {"resumed": True, "epoch": int(generation), "reason": "resumed",
                    "incident": _kept_incident}
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def _pausejson_signal(self) -> tuple[bool, bool]:
        """The external pause.json/global STOP signal as ``(armed, readable)``.

        P6 gives the runtime **one** state store. pause.json is an *input* to it —
        an operator or another project can arm a pause without going through this
        DB — not a second authority the gates consult at decision time. It is read
        here and reconciled into ``runtime_stop`` (see
        :meth:`_reconcile_pause_signal_in_txn`); nothing else reads it.

        ``readable`` is False when the file could not be judged. That is still
        fail-closed for the current decision, but it is deliberately **not**
        latched into the row: a transient read error must not leave the fleet in a
        STOPPED state only an owner T0 decision can leave.
        """
        try:
            from agent_crew import pause as _p
            return bool(_p.is_paused(self._stop_dir())), True
        except Exception:
            return True, False  # fail-closed for this decision, not written down

    def _pausejson_active(self) -> bool:
        """Back-compat shim for #314 callers. Prefer the reconciled row."""
        return self._pausejson_signal()[0]

    def _reconcile_pause_signal_in_txn(self, conn) -> str:
        """Fold the pause.json signal into the one row **and** the event log, inside
        the caller's ``BEGIN IMMEDIATE``. Returns the row's state afterwards.

        This is what makes "the gates read the row" true. Before it, the gate path
        returned STOPPED while ``runtime_stop.state`` still said ACTIVE, so the row,
        the event log, ``/health`` and the gates could all disagree about the same
        instant (codex review of 10153bf, P1 #2).

        Tighten-only, as P6 requires: an armed pause.json raises the state; a
        disarmed one never lowers it, because loosening is an owner decision with a
        T0 record behind it.
        """
        armed, readable = self._pausejson_signal()
        if not armed:
            return self._read_stop_row(conn)["state"]
        if not readable:
            # Unjudgeable input: fail closed for this decision only (P7), no write.
            return "STOPPED"
        cur = self._read_stop_row(conn)
        if _RUNTIME_TIGHTNESS[cur["state"]] >= _RUNTIME_TIGHTNESS["STOPPED"]:
            return cur["state"]
        epoch = int(cur["epoch"]) + 1
        conn.execute(
            "INSERT INTO runtime_stop (id, epoch, paused, incident, note, updated_at, state, "
            "reason, decision_id) VALUES (1, ?, 1, ?, ?, ?, 'STOPPED', ?, NULL) "
            "ON CONFLICT(id) DO UPDATE SET epoch=excluded.epoch, paused=1, "
            "incident=excluded.incident, note=excluded.note, updated_at=excluded.updated_at, "
            "state='STOPPED', reason=excluded.reason, decision_id=NULL",
            (epoch, cur["incident"], cur["note"], time.time(), "pause.json armed externally"))
        self._record_runtime_event_on(conn, frm=cur["state"], to="STOPPED", epoch=epoch,
                                      who="pause.json", reason="pause.json armed externally",
                                      incident=cur["incident"], note=cur["note"])
        return "STOPPED"

    def reconcile_pause_signal(self) -> str:
        """:meth:`_reconcile_pause_signal_in_txn` with its own transaction, and the
        row's state afterwards.

        The write lock is taken **only when there is something to fold in** — an
        armed, readable pause.json above a looser row. Every other call is the
        plain row read it was before, because this runs on the enqueue/claim
        prechecks and a ``BEGIN IMMEDIATE`` per gate check would turn ordinary
        write contention into spurious fail-closed refusals.

        Fail-closed: when a pause is armed and the fold cannot be written, report
        STOPPED rather than guess.
        """
        armed, readable = self._pausejson_signal()
        try:
            conn = self._connect()
        except Exception:
            return "STOPPED"
        try:
            if not armed:
                return self._read_stop_row(conn)["state"]
            if not readable:
                return "STOPPED"        # unjudgeable input: fail closed, write nothing (P7)
            row = self._read_stop_row(conn)
            if _RUNTIME_TIGHTNESS[row["state"]] >= _RUNTIME_TIGHTNESS["STOPPED"]:
                return row["state"]     # already folded in, or tighter
            try:
                conn.execute("BEGIN IMMEDIATE")
                state = self._reconcile_pause_signal_in_txn(conn)
                conn.execute("COMMIT")
                return state
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                return "STOPPED"
        except Exception:
            return "STOPPED"
        finally:
            conn.close()

    def _runtime_gate(self, state: str, point) -> "_cea_callsites.RuntimeGateOutcome":
        """Relay the row's state to P6 and return **its** answer (§11.2 #12).

        ⛔The queue does not decide what a runtime state permits. It reads the
          row — it is the only thing holding the write lock that can — and
          :func:`agent_crew.cea.callsites.gate_runtime_state` resolves it out of
          the same P6 matrix the validator uses. Before this, these call sites
          answered ``state != "ACTIVE"`` inline, which was a second decision
          implementation of T3's subject matter and counted as an extra guard in
          ``docs/sev0/cea-guard-inventory.md`` §3.
        """
        return _cea_callsites.gate_runtime_state(state, point=point)

    def _stop_active_in_txn(self, conn, *, point=None) -> bool:
        """호출자가 BEGIN IMMEDIATE로 write-lock을 쥔 상태에서 STOP을 확인.
        권위=runtime_stop(원자 linearization point) + additive pause.json 신호.
        읽기 실패(테이블 손상 등)는 fail-closed(=paused, 차단).

        The state comes from the row; the verdict comes from P6 (:meth:`_runtime_gate`).
        """
        point = point or _cea_validator.ValidationPoint.CLAIM
        return not self._runtime_gate(self._runtime_state_in_txn(conn), point).proceed

    def _stop_active_precheck(self, *, point=None) -> bool:
        """트랜잭션 밖 빠른 사전확인(권위 아님 — in-txn 재확인이 최종). 실패는 fail-closed.

        Takes its own short write transaction so the pause.json signal is
        reconciled into the row here too; the answer is then the row's — and the
        verdict on that answer is P6's, not this method's.
        """
        point = point or _cea_validator.ValidationPoint.CLAIM
        return not self._runtime_gate(self.reconcile_pause_signal(), point).proceed

    def _reconcile_stop_on_boot(self) -> None:
        """§1 부팅 화해: pause.json(미러/외부신호) vs runtime_stop(DB권위).
        더 높은 epoch가 승자. 같은 epoch인데 (paused/incident)가 다르면 화해 불가 →
        fail-closed(paused 유지 + note에 conflict 기록). 손상/판정불가도 fail-closed.
        결과를 DB에 다시 기록해 수렴시킨다. (pause.json 미러 재기록은 cli 경로 소관.)"""
        state_dir = self._stop_dir()
        # pause.json 관측값(generation=epoch 미러). 실패는 fail-closed로 취급.
        pj_paused, pj_epoch, pj_incident, pj_ok = True, -1, None, False
        try:
            from agent_crew import pause as _pausemod
            st = _pausemod.pause_state(state_dir)
            pj_paused = bool(st.get("paused"))
            gens = []
            for scope_rec in (st.get("global"), st.get("project")):
                if isinstance(scope_rec, dict):
                    try:
                        gens.append(int(scope_rec.get("generation", 0) or 0))
                    except Exception:
                        gens.append(0)
            pj_epoch = max(gens) if gens else 0
            best = -1
            for s in st.get("active_scopes", []) or []:
                try:
                    g = int(s.get("generation", 0) or 0)
                except Exception:
                    g = 0
                if g >= best:
                    best, pj_incident = g, s.get("incident")
            pj_ok = True
        except Exception:
            pj_paused, pj_epoch, pj_incident, pj_ok = True, -1, None, False
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            db = self._read_stop_row(conn)
            db_epoch, db_paused, db_incident = db["epoch"], db["paused"], db["incident"]
            note = None
            if not pj_ok:
                # pause.json 판정 불가 → fail-closed: paused 유지, epoch는 db 유지(+conflict note).
                win_paused, win_epoch, win_incident = True, max(db_epoch, 0), db_incident
                note = "boot-reconcile: pause.json 판정불가 → fail-closed paused"
            elif pj_epoch > db_epoch:
                win_paused, win_epoch, win_incident = pj_paused, pj_epoch, pj_incident
            elif db_epoch > pj_epoch:
                win_paused, win_epoch, win_incident = db_paused, db_epoch, db_incident
            else:
                # 같은 epoch — STOP 판단이 실제로 갈릴 때만 CONFLICT(fail-closed). incident는 STOP
                # 상태에서만 의미 있는 provenance이므로, 둘 다 unpaused면 incident mismatch는 conflict가
                # 아니다(canary#1이 잡은 버그: resume 후 pause.json incident=None vs db incident=set을
                # 같은 epoch에서 conflict로 오판 → 무한 fail-closed re-pause).
                if bool(pj_paused) != bool(db_paused):
                    # (1) paused 값 자체가 다름 → 화해 불가 → fail-closed
                    win_paused, win_epoch, win_incident = True, db_epoch, (db_incident or pj_incident)
                    note = (f"boot-reconcile CONFLICT: 같은 epoch({db_epoch}) paused 불일치 "
                            f"pj={pj_paused} vs db={db_paused} → fail-closed paused. 사람 개입 필요.")
                    logger.critical(note)
                elif db_paused and (pj_incident != db_incident):
                    # (2) 둘 다 paused=true인데 incident가 다름 → 화해 불가 → fail-closed
                    win_paused, win_epoch, win_incident = True, db_epoch, (db_incident or pj_incident)
                    note = (f"boot-reconcile CONFLICT: 같은 epoch({db_epoch}) 둘다 paused인데 incident "
                            f"불일치 pj={pj_incident} vs db={db_incident} → fail-closed paused. 사람 개입 필요.")
                    logger.critical(note)
                else:
                    # (3) 둘 다 unpaused(incident mismatch 무해) 또는 둘 다 paused+incident 일치 →
                    #     정상. DB incident를 provenance 기준으로 유지.
                    win_paused, win_epoch, win_incident = db_paused, db_epoch, db_incident
            # P6: the reconciled verdict lands in `state` too. pause.json can only
            # *tighten* here — a higher pause.json generation that says paused wins,
            # but the row's own non-ACTIVE state (QUARANTINED/DRAINING, which
            # pause.json cannot express) is never lowered by it.
            #
            # ⛔Tighten-only has to mean STOPPED stays STOPPED as well.
            #   The two lines that used to follow read:
            #
            #       if not win_paused and db["state"] == "STOPPED":
            #           win_state = "ACTIVE"
            #
            #   so a pause.json file carrying a higher generation and `paused:
            #   false` loosened a STOPPED runtime to ACTIVE at boot, with
            #   `decision_id=None` and no principal at all — around the very
            #   authority check `set_stop_epoch`/`resume_stop` were just made to
            #   enforce (codex re-review of the s1-fix, P1 #1, second half). A file
            #   on disk is a *signal*, not a decision record: it names no owner, no
            #   T0 decision and no build. It may raise the drawbridge; it may not
            #   lower it.
            loosening_refused = None
            win_state = "STOPPED" if win_paused else db["state"]
            if not win_paused and db["state"] == "STOPPED":
                loosening_refused = (
                    f"boot-reconcile REFUSED: pause.json (generation {pj_epoch}) is unpaused but the "
                    f"row is STOPPED. pause.json may only tighten (P6): it carries no principal, no "
                    f"T0 decision record and no build commit, so it cannot authorise a loosening. "
                    f"Runtime stays STOPPED — resume via `resume_stop(who=..., decision_id=...)`.")
                logger.critical(loosening_refused)
                win_paused, win_state = True, "STOPPED"
                win_epoch = db_epoch          # a refused signal does not get to set the generation
                win_incident = db_incident
                note = loosening_refused if note is None else f"{note} | {loosening_refused}"
            conn.execute(
                "INSERT INTO runtime_stop (id, epoch, paused, incident, note, updated_at, state) "
                "VALUES (1, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET epoch=excluded.epoch, paused=excluded.paused, "
                "incident=excluded.incident, note=excluded.note, updated_at=excluded.updated_at, "
                "state=excluded.state",
                (int(win_epoch), 1 if win_paused else 0, win_incident, note, time.time(), win_state))
            if win_state != db["state"] or loosening_refused:
                # A refusal is recorded too (frm == to). "The runtime declined to
                # come back up and here is why" is exactly the thing an operator
                # needs to find afterwards; a silent refusal reads as a hang.
                self._record_runtime_event_on(conn, frm=db["state"], to=win_state,
                                              epoch=int(win_epoch), who="boot-reconcile",
                                              reason=note or "pause.json reconciled into the row",
                                              incident=win_incident, note=note)
            conn.execute("COMMIT")
        except Exception:
            # 화해 자체가 실패 → fail-closed로 paused 행을 남기려 시도(최후의 안전장치).
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            try:
                c2 = self._connect()
                c2.execute(
                    "INSERT INTO runtime_stop (id, epoch, paused, incident, note, updated_at) "
                    "VALUES (1, 0, 1, NULL, 'boot-reconcile 실패 → fail-closed paused', ?) "
                    "ON CONFLICT(id) DO UPDATE SET paused=1, "
                    "note='boot-reconcile 실패 → fail-closed paused', updated_at=excluded.updated_at",
                    (time.time(),))
                c2.commit()
                c2.close()
            except Exception:
                logger.critical("runtime_stop boot reconcile 및 fail-closed 기록 모두 실패")
        finally:
            conn.close()

    # ══════════════════════════════════════════════════════════════════
    # ADR P2 — admission. `enqueue_with_receipt` is the ONLY writer of a
    # task row, and every task row names the receipt that admitted it.
    # ══════════════════════════════════════════════════════════════════

    def _enqueue_context(self, task: TaskRequest) -> dict:
        """The context the row will carry — resolved once, before admission.

        Split out of :meth:`enqueue` so the intent the engine sees and the row
        that gets written are built from the *same* dict. Resolving the issue
        number twice would let the receipt describe a task the row does not.
        """
        # Keep the two structured issue aliases consistent at the enqueue
        # boundary; task descriptions are never an identity source.
        #
        # ⛔A copy, never the caller's dict. A caller may reuse the TaskRequest,
        #   and a backfill written through would be found by a later pass as if
        #   the caller had supplied it.
        context = dict(task.context or {})
        # ⛔The row stores the resolver's answer, full stop. Gating on
        #   `isinstance(..., int)` let `True` through — bool is a subclass of
        #   int — so a task the advisory had already resolved to #294 was
        #   persisted as `issue: true`, which is the advisory and the row
        #   disagreeing about one task: precisely the defect this PR closes
        #   (review of PR #295). A value that is not an issue number is dropped
        #   rather than left to join as issue #1.
        resolved = task_issue_number(task)
        if resolved is not None:
            context["issue"] = resolved
            context["issue_number"] = resolved
        else:
            context.pop("issue", None)
            context.pop("issue_number", None)
        return context

    def _trusted_enqueue_context(self, task: TaskRequest, *,
                                 successor_provenance: object | None) -> dict:
        """Return admission context after enforcing the lineage trust boundary.

        Lineage is authority to re-admit an existing receipt, not caller
        metadata.  HTTP, MCP, CLI, and direct adapter requests therefore lose
        every lineage key.  Only an in-process successor constructor holding
        the private object capability may retain them.
        """
        context = self._enqueue_context(task)
        if successor_provenance is _CEA_SYSTEM_SUCCESSOR_PROVENANCE:
            if "risk_tier" in context and (
                    type(context["risk_tier"]) is not int
                    or not 0 <= context["risk_tier"] <= 3):
                context.pop("risk_tier")
            parent_id = (context.get("prev_task_id")
                         or _cea_lineage_parent_from_ctx(context))
            if parent_id and "risk_tier" not in context:
                parent = self.get_task(parent_id, compact=True)
                if parent is not None and isinstance(parent.context, dict):
                    parent_tier = parent.context.get("risk_tier")
                    if type(parent_tier) is int and 0 <= parent_tier <= 3:
                        context["risk_tier"] = parent_tier
            return context

        dropped = [key for key in _CEA_LINEAGE_PARENT_KEYS if key in context]
        for key in dropped:
            context.pop(key, None)
        if dropped:
            logger.warning("cea: dropped untrusted lineage keys for task %s: %s",
                           task.task_id, ", ".join(dropped))

        # ``task://`` is a derived anchor, not a portable handle to somebody
        # else's receipt. Every caller anchor is canonicalised *before* this
        # check, so spelling variants cannot bypass it. Caller anchors are
        # bounded as documented above. Malformed explicit anchors reach the
        # engine for refusal; unsupported and foreign task anchors are dropped.
        explicit = _cea_str_tuple(context.get("scope_anchors"))
        invalid = _cea_first_invalid_scope_anchor(explicit)
        if invalid is not None:
            context["scope_anchors"] = [invalid]
            return context
        kept = _cea_sanitise_caller_scope_anchors(explicit, task.task_id)
        if explicit:
            if kept:
                context["scope_anchors"] = list(kept)
            else:
                context.pop("scope_anchors", None)
        if explicit and tuple(explicit) != kept:
            logger.warning("cea: dropped caller scope anchors for task %s: %s",
                           task.task_id, ", ".join(explicit))
        return context

    @property
    def project_identity(self) -> str:
        """The project this queue *is*, read off its own state directory.

        Production lays a queue out as ``<base>/<project>/tasks.db`` (``crew
        setup``), so the directory holding the DB is the project — the same
        identity ``server._server_identity`` already falls back to for #248,
        and for the same reason: the caller-supplied name is absent on most
        paths, while the path is always there.

        This is what the §7 adapters that *synthesise* their own TaskRequest
        (the loop, the discussion panel, the cascades, triage, the server's
        retry and stale-review requeues) name as their project when nothing
        upstream named one. They have no transport to read it from — before
        s4j they simply left it empty, and the engine crashed on the frozen
        contract (`$.project` non-empty) inside every one of them.

        ⛔Never a *substitute* for a project the caller did name. `POST /tasks`,
          `crew enqueue` and `watch.run_cycle` carry the caller's project and
          keep it: back-filling there would let a task be admitted under a
          rollout mode its submitter did not choose. Those refuse instead
          (`PROJECT_REQUIRED`).

        ``""`` when there is nothing to read — an in-memory DB, a bare
        filename, or a DB sitting directly in the ``.agent_crew`` root. Empty
        is then refused with a receipt, which is the honest answer; guessing
        ``"agent_crew"`` from the package name would not be.
        """
        path = str(self._db_path or "")
        if not path or path == ":memory:":
            return ""
        parent = os.path.basename(os.path.dirname(os.path.abspath(path)))
        if not parent or parent in (".agent_crew", "/", "."):
            return ""
        return parent

    @property
    def declared_project(self) -> str:
        """The project this queue was **declared** to serve — ``state.json``'s ``project``.

        ``crew setup`` writes ``<base>/<project>/state.json`` next to
        ``tasks.db`` with ``"project": "<name>"`` in it, and that file is the
        same identity ``/health`` reports (``server._server_identity``). It is a
        *declaration*, not an inference, which is the whole difference between
        this property and :attr:`project_identity` — and the reason only this
        one is allowed to contradict a caller (s4k, see
        :meth:`_project_from_queue_identity`).

        ``""`` when there is no state file, it is unreadable, or it names no
        project. Read once and cached: a queue does not change which project it
        is while the process lives, and admission would otherwise stat a file on
        every enqueue.
        """
        if self._declared_project is None:
            self._declared_project = self._read_declared_project()
        return self._declared_project

    def _holds_task_type(self, provider: str, task_type: str,
                         role_to_agent: Optional[Mapping[str, str]]) -> bool:
        """Whether ``provider`` holds ``task_type`` under the CURRENT role map (#891).

        ``state.json`` next to the DB -- the file the dispatcher reads -- is
        re-read on every claim. ``role_to_agent`` is the caller's snapshot and
        can only narrow that answer, never widen it: the role map may have
        changed between the snapshot and this claim (review of PR #916 round 4).
        No state file means no declared map, so the snapshot (if any) is all
        there is (bare test queues). A state file that cannot be read fails closed.
        """
        if role_to_agent is not None and task_type not in provider_task_types(provider, role_to_agent):
            return False
        path = str(self._db_path or "")
        if not path or path == ":memory:":
            return True
        state_path = os.path.join(os.path.dirname(os.path.abspath(path)), "state.json")
        if not os.path.exists(state_path):
            return True
        try:
            with open(state_path, "r", encoding="utf-8") as fh:
                state = json.load(fh)
            current = effective_role_mapping(state, project=self.queue_project)[0]
        except Exception:
            logger.warning("#891: unreadable %s; refusing %s claim", state_path, provider)
            return False
        return task_type in provider_task_types(provider, current)

    def _read_declared_project(self) -> str:
        """``state.json``'s ``project``, or ``""``. Never raises — an unreadable
        state file means "not declared", not "admission is down"."""
        path = str(self._db_path or "")
        if not path or path == ":memory:":
            return ""
        state_path = os.path.join(os.path.dirname(os.path.abspath(path)), "state.json")
        try:
            with open(state_path, "r", encoding="utf-8") as fh:
                return str((json.load(fh) or {}).get("project") or "").strip()
        except Exception:
            return ""

    @property
    def queue_project(self) -> str:
        """The project an ingress is admitted under when it names none (s4k).

        The declaration first, the directory second. Both are "the queue's own
        identity"; they differ only in how sure of it we are, and
        :meth:`_project_from_queue_identity` spends that difference.
        """
        return self.declared_project or self.project_identity

    #: s4k: an ingress named a project that is not this queue's.
    #: Not in :mod:`agent_crew.cea.engine` with the engine's own codes on
    #: purpose — the engine cannot detect this one, because which project a
    #: queue *is* is a fact about the queue (``state.json``), not about the
    #: intent. :func:`agent_crew.cea.refusal_http.status_for` maps it to 403 by
    #: its outcome, which is the right answer: it is a decision, not a deferral.
    PROJECT_MISMATCH = "PROJECT_MISMATCH"
    IMPLEMENT_SLOT_BUSY = "IMPLEMENT_SLOT_BUSY"

    def _max_open_implement(self) -> Optional[int]:
        """Live project admission cap; an absent or invalid setting is disabled."""
        path = str(self._db_path or "")
        if not path or path == ":memory:":
            return None
        state_path = os.path.join(os.path.dirname(os.path.abspath(path)), "state.json")
        try:
            with open(state_path, "r", encoding="utf-8") as fh:
                value = (json.load(fh) or {}).get("max_open_implement")
        except (OSError, ValueError, TypeError):
            return None
        return value if type(value) is int and value > 0 else None

    def _open_implement_task_id(self, project: str, cap: int) -> Optional[str]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT task_id FROM tasks WHERE project=? AND task_type='implement' "
                "AND status IN ('pending', 'in_progress') ORDER BY created_at, task_id "
                "LIMIT ?", (project, cap),
            ).fetchall()
            return rows[0]["task_id"] if len(rows) >= cap else None
        finally:
            conn.close()

    @contextlib.contextmanager
    def _implement_admission_lock(self, task: TaskRequest):
        """Serialize capped admissions through receipt authorization and insert."""
        if task.task_type != "implement" or self._max_open_implement() is None:
            yield
            return
        path = os.path.join(os.path.dirname(os.path.abspath(self._db_path)),
                            ".implement-admission.lock")
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _project_from_queue_identity(self, task: TaskRequest):
        """``(task, refusal)`` — §7's project rule, applied once for every adapter.

        s4k. Two halves, and they are deliberately not symmetric:

        * **Fill.** A request that names no project is admitted under
          :attr:`queue_project`. Before s4k the HTTP ingress admitted such a
          request with ``project=''``, which the engine refused
          ``PROJECT_REQUIRED`` — so ``POST /tasks`` without a top-level
          ``project`` key was a 403 against a queue that knew perfectly well
          which project it was. Every §7 adapter reaches this method (it is on
          :meth:`enqueue`, the one admission entry all fourteen share), so the
          rule is the same for MCP, the CLI, cron/watch, the pipeline cascades,
          the loop, the discussion panel and the retry/requeue/recovery paths
          without any of them repeating it.

        * **Refuse.** A request that names a *different* project than the queue
          is refused: an ingress does not get to choose which project it is
          admitting for, because the project selects the rollout mode
          (:func:`agent_crew.cea.engine.resolve_mode`), the lineage namespace
          and the policy snapshot. Choosing it from a request body is choosing
          your own enforcement.

        * **Repository.** When ``context.target_repo`` names a repository,
          compare it with this queue's state-backed worktree origin. An unknown
          origin or a mismatch uses the same refusal receipt; without a target
          repo, existing admission behavior is unchanged (#397, owner 12167).

        ⛔The refusal fires only against :attr:`declared_project`, never against
          the directory-derived guess. Filling a gap with a guess produces a
          working admission; *refusing* over a guess destroys work that was
          legitimate — a queue at ``/tmp/pytest-xyz/t.db`` is not evidence that
          the caller's ``project`` is wrong. The residue is stated rather than
          hidden: on a queue with no ``state.json`` an ingress can still name
          any project, and the way to close that is to give the queue a
          declaration, not to harden the guess.

        ⛔``context.project`` is not a source and never becomes one. The project
          is read from the request's own ``project`` field or from the queue;
          a second spelling inside a free-form dict is a second place a caller
          could steer admission from, and :func:`intent_for_task` reads
          ``task.project`` alone (pinned by the s4k static test).
        """
        named = str(getattr(task, "project", "") or "").strip()
        declared = self.declared_project
        if not named:
            identity = self.queue_project
            task = _with_project(task, identity) if identity else task
        elif declared and named != declared:
            return task, (self.PROJECT_MISMATCH,
                          f"§7.1 step 2: this queue admits for project {declared!r} "
                          f"(state.json), and the ingress named {named!r}. An ingress "
                          f"translates a transport; it does not choose the project its "
                          f"task is admitted under — the project selects the rollout "
                          f"mode, the lineage namespace and the policy snapshot (P4, §3)")
        context = task.context if isinstance(task.context, dict) else {}
        if "target_repo" in context and context["target_repo"] is not None:
            raw_target = str(context["target_repo"]).strip()
            if "://" in raw_target or raw_target.startswith("git@"):
                # The shared parser extracts slugs, but accepts a substring of
                # any URL. Check the host first so a foreign URL containing
                # `github.com/owner/repo` in its path cannot claim that repo.
                github_remote = re.match(
                    r"(?i)\A(?:https://github\.com/|ssh://git@github\.com/|git@github\.com:)",
                    raw_target)
                target = (_extract_repo_from_url(raw_target.lower()) or "") if github_remote else ""
            else:
                target = raw_target.removesuffix(".git")
            repos = self._project_repos
            if len(repos) != 1:
                return task, (self.PROJECT_MISMATCH,
                              f"context.target_repo={raw_target!r} was set, but this "
                              f"crew could not determine one project repository from "
                              f"its worktree origins (found {len(repos)}). Refusing admission")
            own_repo = repos[0]
            if (not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", target)
                    or target.casefold() != own_repo.casefold()):
                return task, (self.PROJECT_MISMATCH,
                              f"context.target_repo={raw_target!r} does not match "
                              f"this crew project's origin {own_repo!r}")
        return task, None

    def _admission_project(self, task: TaskRequest) -> Optional[str]:
        """Whose rollout mode governs this admission (s4k).

        The queue's declaration when there is one, so that a request body can
        never select the mode it is judged under — the half-enforced state
        :meth:`cea_config_for_receipt` exists to prevent, one call site earlier.
        Otherwise the task's own project, which is what s4j did everywhere.
        """
        declared = self.declared_project
        if declared:
            return declared
        return str(getattr(task, "project", "") or "").strip() or None

    def cea_config(self, project: Optional[str] = None) -> "_CeaEngineConfig":
        """The engine config in force — ``shadow`` unless the env says otherwise.

        Cached: the five call sites ask for it on every enqueue, claim, dispatch
        and result, and a mode that could change between two of them would mean
        one task was half-enforced.

        ``project`` selects the per-project rollout override
        (:func:`agent_crew.cea.engine.resolve_mode`), cached per project for the
        same reason. Rollout is per-project because a single process-wide switch
        makes the fleet cross the shadow→enforce boundary together, so the first
        project ready to move waits on the last — and nobody moves.

        ⛔An explicit config passed to the constructor still wins for every
          project. A test or an operator who pinned the mode pinned it; silently
          re-resolving from the environment underneath them would make the
          override advisory.

        ⛔The four *post-admission* call sites do not pass their caller's idea of
          the project down: they go through :meth:`cea_config_for_receipt`, which
          reads the project off the task's own **receipt**. A task admitted under
          one project's mode must not be claimable or finishable under another's.
        """
        if self._cea_config_override is not None:
            return self._cea_config_override
        key = (project or "").strip() or None
        cached = self._cea_config_by_project.get(key)
        if cached is None:
            cached = _CeaEngineConfig.from_env(project=key)
            self._cea_config_by_project[key] = cached
        return cached

    def cea_config_for_receipt(self, receipt: Optional[dict]) -> "_CeaEngineConfig":
        """The rollout mode in force for the project **named on this receipt** (T3).

        The four post-admission call sites — claim, dispatch, execute_start,
        result — and the §8 re-admission gate all resolve their mode here, so a
        lineage is decided end-to-end by one project's rollout setting.

        ⛔Before this, they read the process-wide mode. A process serving a
          project pinned to ``shadow`` while ``AGENT_CREW_CEA_MODE=enforce``
          therefore *enforced* on it: s4c saw ``POST /result`` answer 409 from
          the RESULT nonce rule (``NONCE_MISSING``, which is exactly what
          ``shadow`` exists to record rather than refuse) before the T5 artifact
          gate ever ran. Half-enforced is the one state rollout must not have.

        The receipt's ``project`` is the right source and the row's is not: the
        receipt is what admission signed, the row's ``project`` column is what a
        caller wrote. A receipt with no project (or none at all) falls back to
        the process-wide mode — see :meth:`_cea_legacy_row_report_on` for what
        happens to a row that has no receipt to ask.
        """
        project = ""
        if isinstance(receipt, dict):
            project = str(receipt.get("project") or "").strip()
        return self.cea_config(project or None)

    def cea_engine(self, project: Optional[str] = None):
        """The T1 engine (in-process, or a socket client when one is configured).

        Cached **per project** for the same reason as :meth:`cea_config`, plus a
        practical one: constructing it re-reads the signing key from disk, and
        the claim path runs on every poll of an idle queue.

        ⛔``project`` is not decoration. Before s4j this always built the engine
          from ``cea_config()`` — the *process-wide* mode — so admission decided
          under one mode while :meth:`enqueue_with_receipt` gated the very same
          task under ``cea_config(task.project)``. A project pinned to ``shadow``
          inside a process running ``enforce`` was therefore admitted by an
          enforcing engine, which is the half-enforced state
          :meth:`cea_config_for_receipt` exists to prevent, one call site
          earlier. The post-admission sites still resolve from the *receipt*;
          admission is the one place the project is known from the task.
        """
        key = (project or "").strip() or None
        cached = self._cea_engine_cache.get(key)
        if cached is None:
            cached = _cea_get_engine(config=self.cea_config(key),
                                     **(self._cea_providers or {}))
            self._cea_engine_cache[key] = cached
        return cached

    def _signed_round_request(self, task, context, scope):
        extra = (context or {}).get("technical_extra_round")
        tier3 = "tier3_decision_id" in (context or {})
        if (task.task_type != "implement" or not isinstance(extra, dict)
                or not (tier3 or "design_reconciliation" in extra or "replaces_task_id" in extra)):
            return False
        if tier3:
            check_tier3_round(task.task_id, context)
            # Inheritance and the enqueue cascade replace these fields. An
            # explicit refusal on the submitted row must survive both steps.
            submitted = task.context or {}
            cascade = submitted.get("cea_cascade")
            if isinstance(cascade, dict) and cascade.get("human_gate_required") is True:
                raise LineageHumanGateError(task.task_id, "owner_gate")
            risk = submitted.get("risk_declaration")
            if "risk_declaration" in submitted and (
                    not isinstance(risk, dict) or risk.get("declaration_source") != "explicit"):
                raise LineageHumanGateError(task.task_id, "unknown_capability")
        config = self.cea_config(scope)
        if config.endpoint or config.broker_socket:
            authority = "tier3" if tier3 else "design"
            raise LineageHumanGateError(task.task_id, f"{authority}_authority:unverified")
        return True

    def authorize_task(self, task: TaskRequest, *, context: Optional[dict] = None,
                       provenance: "_CeaProvenance" = _CeaProvenance.DIRECT,
                       retry: bool = False):
        """Run T1 admission for a task and record the receipt (ADR §7.1 step 2).

        ⛔Temporary, and temporary in a specific way: step 2b replaces this with
          the §7 ingress adapters, each authenticating with its own token and
          declaring its own work class. What it must not become is a *bypass* —
          the legacy ``POST /tasks`` path reaches the engine through this method
          rather than around it, which is why the sole-writer test can assert
          that no task row exists without a receipt.

        The receipt is committed on its own connection before the row is
        written. The asymmetry is deliberate: a receipt without a task row is
        exactly what P2 asks for when admission refuses ("the audit row exists
        either way"), while a task row without a receipt is the thing the
        ``tasks.receipt_id`` trigger makes impossible.
        """
        # s4j: the engine is resolved for **this task's project**, so admission
        # decides under the same rollout mode `enqueue_with_receipt` then gates
        # it with. A task with no project resolves the process-wide mode and is
        # refused PROJECT_REQUIRED by the engine — a BLOCK receipt, not a raise.
        scope = self._admission_project(task)
        self._signed_round_request(task, task.context if context is None else context, scope)
        engine = self.cea_engine(scope)
        caller = _cea_in_process_caller(provenance)
        intent = intent_for_task(task, context=context, queue_identity=scope)
        conn = self._connect()
        try:
            if retry and task.task_type == "implement":
                # Refuse a lost parent binding before retry authorization can
                # change the parent's receipt or attempt count.
                route = context if context is not None else task.context
                if parent_id := _cea_lineage_parent_from_ctx(route):
                    check_design_route(conn, parent_id, route, route.get("agent_override"))
            auth = engine.authorize(conn, intent, caller, retry=retry)
            conn.commit()
        finally:
            conn.close()
        return auth

    def _verify_crew_delegation_in_txn(self, conn, fields: dict) -> None:
        from agent_crew import limits as _limits
        from agent_crew import lineage_human_gate as _lhg

        path = str(self._db_path or "")
        project_dir = os.path.dirname(os.path.abspath(path)) if path and path != ":memory:" else ""
        authorizer = fields.get("authorizer")
        try:
            signer, = _lhg.lineage_authorizers(fields["project"])
        except _lhg.LineageAuthorityError:
            signer = None
        if not authorizer or signer != authorizer or _limits.get_string_limit(project_dir, "auto_first_extra_round") != authorizer:
            conn.rollback()
            raise LineageHumanGateError(fields["review_task_id"], "auto_extra_round_delegation_changed")

    def _round_policy_version(self):
        """Detect snapshot replacement or a high-water mark advance while waiting."""
        reader = self._cea_providers.get("snapshots")
        version = []
        for path in (getattr(reader, "path", None), getattr(reader, "hwm_path", None)):
            if path:
                try:
                    stat = os.stat(path)
                    version.append((stat.st_dev, stat.st_ino, stat.st_ctime_ns, stat.st_size))
                except OSError:
                    version.append(None)
        return version

    def _round_snapshot(self, task, context, scope):
        """Read current producer authority outside the write lock, even in CEA OFF."""
        from agent_crew.cea.input_providers.snapshot import CanonicalPolicySnapshotReader

        reader = self._cea_providers.get("snapshots")
        if (not isinstance(reader, CanonicalPolicySnapshotReader)
                or getattr(reader.verifier, "algorithm", None) != "ed25519"):
            return None
        intent = intent_for_task(task, context=context, queue_identity=scope)
        try:
            if "tier3_decision_id" in context and intent.identity.capability_id == "lineage_design_round":
                # Only the companion decision uses the tier capability. Keep
                # the receipt and the design decision scoped to the row.
                identity = replace(intent.identity, capability_id="lineage_tier3_round")
                return reader.current(intent, decision_intents={
                    context["tier3_decision_id"]: replace(intent, identity=identity),
                })
            return reader.current(intent)
        except Exception:
            return None

    def _stop_state_readonly(self, conn) -> Optional[str]:
        """:meth:`_runtime_state_in_txn` when answering it writes nothing.

        ``None`` when a pause.json fold is owed (only the locked path may write
        it) or the state could not be read (the locked path fails closed).
        """
        try:
            armed, readable = self._pausejson_signal()
            if not armed:
                return self._read_stop_row(conn)["state"]
            if not readable:
                return "STOPPED"
            row = self._read_stop_row(conn)
            if _RUNTIME_TIGHTNESS[row["state"]] >= _RUNTIME_TIGHTNESS["STOPPED"]:
                return row["state"]
        except Exception:
            pass
        return None

    def design_only_fix_root(self, root, review, pr_number) -> bool:
        """Check the automatic fix against the project after the GitHub read.

        The cascade's ancestor walk alone misses siblings and other PR owners.
        Only a positive diff needs the project snapshot.
        """
        from agent_crew.github import pr_changes_only_design
        from agent_crew.lineage_human_gate import (
            _project_rows,
            design_only_root,
            replacement_pr,
            successor_pr_identity,
        )

        repo = review.context.get("repo")
        key = replacement_pr(root.pr_number, root.context, repo)
        request = (pr_number, review.context)
        if not key or successor_pr_identity(*request) != key or not pr_changes_only_design(*key):
            return False
        with contextlib.closing(self._connect()) as conn:
            parsed = _project_rows(conn, review.project)
        for row, ctx, *_ in parsed:
            if row["task_id"] == root.task_id:
                return (ctx.get("cap_inherited_from") == root.context["cap_inherited_from"]
                        and design_only_root(row, ctx, repo, {key: True}, parsed=parsed, request=request))
        return False

    def _implement_admission_reads(self, conn, task: TaskRequest, context: dict, *,
                                   scope: str, verified_owner: bool, parsed,
                                   work_intent=None, admitted_receipt=None, comment_records=None,
                                   pr_states=None, design_prs=None, allow_pr_state_lookup: bool = False,
                                   current_pr_head: str = "", rebuild_facts=None):
        """The implement gates' decision, writing nothing:
        (grant, survivor, inherit).

        Refusals raise exactly as under the lock. ``grant`` is the extra-round
        admission still to be recorded; ``survivor`` the active sibling whose
        refusal evidence is still to be written; ``inherit`` the context a
        superseding root is stamped with (#1216), or ``None``.
        """
        from agent_crew.lineage_human_gate import (
            active_implement_sibling, admit_lineage_extra_round,
            admit_superseding_root, declared_supersession_roots,
            read_design_only_prs, read_landed_pr_states, _intent_lineage,
        )
        # A system retry may have re-derived agent_override from implementer_agent.
        # Check the parent's durable grant before making any admission writes.
        retry_parent = _cea_lineage_parent_from_ctx(context)
        if retry_parent:
            check_design_route(conn, retry_parent, context, context.get("agent_override"))
        pr_number = (_normalize_pr_number(task.pr_number)
                     or _normalize_pr_number(context.get("pr_number")))
        original_root = context.get("lineage_root_task_id")
        inherited_roots = declared_supersession_roots(parsed or [], task.description, context)
        receipt_reads = {}
        # #1092: a fallback reuses only previously fetched PR evidence.
        if allow_pr_state_lookup and parsed:
            if design_prs is None:
                design_prs = {}
            read_design_only_prs(parsed, context, inherited_roots, design_prs)
            pr_states = read_landed_pr_states(
                conn, parsed, project=scope, context=context,
                task_id=task.task_id, pr=pr_number, work_intent=work_intent,
                inherited_roots=inherited_roots, pr_states=pr_states,
                receipt_reads=receipt_reads)
        # A declared supersession reaches the lineage it names; the RCA behind
        # it is judged by admit_superseding_root after the lineage gate, so a
        # dangling explicit edge is refused as such first (#1216).
        context = _intent_lineage(
            conn, parsed or [], project=scope, context=context,
            task_id=task.task_id, pr=pr_number, work_intent=work_intent,
            admitted_receipt=admitted_receipt, verify_receipt=self.cea_engine(scope).verify,
            inherited_roots=inherited_roots, pr_states=pr_states)

        def admit(task_context, receipt=admitted_receipt):
            # A tier-3 preview must prove the exception before lifting any
            # labels. The writer reads the current policy again after precheck.
            preview = (self._round_snapshot(task, task_context, scope)
                       if "tier3_decision_id" in task_context else None)
            return admit_lineage_extra_round(
                conn, project=scope, pr_number=pr_number,
                issue_number=task_context.get("issue", task_context.get("issue_number")),
                task_context=task_context, task_id=task.task_id,
                verified_owner=verified_owner, parsed=parsed, record=False,
                pr_states=pr_states, design_prs=design_prs, allow_pr_state_lookup=allow_pr_state_lookup,
                comment_records=comment_records,
                verify_execute_start=_cea_store.consumed_by_execute_start,
                current_pr_head=current_pr_head, admitted_receipt=receipt,
                branch=task.branch, rebuild_facts=rebuild_facts, verified_snapshot=preview,
                receipt_reads=receipt_reads)

        def dry_run(candidate):
            # The gate itself judges the hint; nothing is recorded (record=False).
            # A repost mints a fresh receipt whose intent names the candidate's
            # capability, so the dry run must not judge it by the old intent.
            receipt = admitted_receipt
            identity = ((receipt or {}).get("provenance") or {}).get("intent_identity")
            if isinstance(identity, dict):
                import copy as _copy
                receipt = _copy.deepcopy(receipt)
                receipt["provenance"]["intent_identity"]["capability_id"] = (
                    candidate.get("capability_id") or identity.get("capability_id"))
            # The whole read-only admission sequence of this enqueue, so a hint
            # never passes one gate and fails the next.
            if conn.execute("SELECT 1 FROM tasks WHERE task_id=?", (task.task_id,)).fetchone():
                return "task_id_exists"
            # Work-intent binding and lineage resolution are not on this
            # read-only path, so no hint for any request or lineage that a
            # work intent touches (Codex PR 1452 r4 P1-1).
            if work_intent or candidate.get("external_operation_id"):
                return "work_intent_bound"
            linked = {candidate.get("prev_task_id"), candidate.get("lineage_root_task_id")} - {None, ""}
            for (raw,) in conn.execute("SELECT task_ids FROM work_intents WHERE project=?", (scope,)):
                try:
                    if linked & set(json.loads(raw or "[]")):
                        return "work_intent_bound"
                except (TypeError, ValueError):
                    return "work_intent_bound"
            try:
                admit(candidate, receipt)
                admit_superseding_root(
                    conn, project=scope, description=task.description,
                    task_context=candidate, task_id=task.task_id, parsed=parsed, design_prs=design_prs,
                    pr_states=pr_states)
            except LineageHumanGateError as refusal:
                return refusal.reason
            if active_implement_sibling(
                    conn, project=task.project, pr_number=pr_number,
                    task_context=candidate, task_id=task.task_id,
                    parsed=parsed if task.project == scope else None):
                return "active_sibling"
            return None

        try:
            grant = admit(context)
        except LineageHumanGateError as exc:
            from agent_crew.next_admissible import attach
            raise attach(exc, conn, project=scope, task_id=task.task_id, context=context,
                         parsed=parsed, design_prs=design_prs, dry_run=None)  # no hints: PR 1452 r5
        # Declared supersession needs the same RCA record and inherits that
        # lineage's cap history. Inherited history, never root independence.
        try:
            inherit = admit_superseding_root(
                conn, project=scope, description=task.description,
                task_context=context, task_id=task.task_id, parsed=parsed, design_prs=design_prs,
                pr_states=pr_states)
        except LineageHumanGateError as exc:
            from agent_crew.next_admissible import attach
            raise attach(exc, conn, project=scope, task_id=task.task_id, context=context,
                         parsed=parsed, design_prs=design_prs)
        survivor = active_implement_sibling(
            conn, project=task.project, pr_number=pr_number,
            task_context=context, task_id=task.task_id,
            parsed=parsed if task.project == scope else None)
        if context.get("lineage_root_task_id") != original_root:
            inherit = {**(inherit or {}), "lineage_root_task_id": context["lineage_root_task_id"]}
        return grant, survivor, inherit

    def retire_closed_lineage(self, task_id: str, *, project: Optional[str] = None,
                              authority: str = "coordinator", reason: str = "",
                              pr_closure_lookup=None) -> dict:
        """Retire a failed correction whose PRs are all verified closed unmerged (#1290).

        Verifies closed-unmerged PR state via GitHub OUTSIDE any SQLite write
        lock, then re-checks preconditions and appends a per-root
        ``lineage_retired`` row into ``task_exec_events`` under
        ``BEGIN IMMEDIATE``. Idempotent.
        """
        from agent_crew.lineage_human_gate import (
            LineageHumanGateError, retire_closed_lineage as _retire_closed_lineage,
        )
        conn = self._connect()
        try:
            target_project = project
            if target_project is None:
                row = conn.execute(
                    "SELECT project FROM tasks WHERE task_id=?", (task_id,),
                ).fetchone()
                if row is None or not row["project"]:
                    raise LineageHumanGateError(
                        task_id, "UNKNOWN_LINEAGE:retirement_root_unresolved")
                target_project = row["project"]
            return _retire_closed_lineage(
                conn, project=target_project, task_id=task_id,
                authority=authority, reason=reason,
                pr_closure_lookup=pr_closure_lookup,
            )
        finally:
            conn.close()

    def _admission_precheck(self, conn, task: TaskRequest, context: dict, **kwargs):
        """Try the normal read, deferring unexpected errors to a cold refresh."""
        try:
            return self._read_admission_snapshot(
                conn, task, context, allow_pr_state_lookup=True, **kwargs)
        except (PausedError, LineageHumanGateError, TaskAlreadyExistsError):
            raise
        except Exception:
            logger.debug("admission precheck for %s deferred to a fresh read",
                         task.task_id, exc_info=True)
            return None

    def _read_admission_snapshot(
            self, conn, task: TaskRequest, context: dict, *, scope: str,
            verified_owner: bool, resolved_review_sha: str, capacity_predecessor: str,
            work_intent=None, admitted_receipt=None, comment_records=None,
            pr_states=None, design_prs=None, current_pr_head: str = "", rebuild_facts=None,
            allow_pr_state_lookup: bool = False,
            previous: Optional["_AdmissionSnapshot"] = None) -> Optional["_AdmissionSnapshot"]:
        """#1194: decide admission from one consistent state, before the lock.

        The checks run in the locked order — STOP, lineage gate, active
        sibling, duplicate review, then the task_id. A refusal that writes
        nothing (STOP, a lineage refusal, an existing task_id) is raised from
        here and never takes the write lock. A refusal that records evidence
        (sibling, duplicate review) and every admission go on to the locked
        path, which reuses what was read here only if ``PRAGMA data_version``
        shows no commit in between.

        ⛔No transaction is held across this. In rollback-journal mode a read
        transaction's SHARED lock stops another writer's COMMIT, so holding one
        through the JSON parsing and lineage work would move the long hold onto
        that writer (review c7615047344 of PR #1200). Each statement takes its
        SHARED lock for its own rows only; consistency comes from
        ``data_version`` being the same before the first read and after the
        last, and a refusal is raised only from a consistent state.

        ``previous`` is an earlier snapshot whose parsed contexts are reused
        for unchanged rows. A failed precheck gets a short locked STOP check
        and a fresh read outside the lock, without another external lookup.
        """
        snapshot = _AdmissionSnapshot()
        started = conn.execute("PRAGMA data_version").fetchone()[0]
        try:
            state = self._stop_state_readonly(conn)
            if state is None:
                return None
            if not self._runtime_gate(state, _cea_validator.ValidationPoint.ENQUEUE).proceed:
                raise PausedError(f"enqueue blocked by runtime STOP (task_id={task.task_id})")
            if task.task_type == "implement":
                if task.project == scope:
                    from agent_crew.lineage_human_gate import refresh_project_rows
                    snapshot.projection_version = conn.execute(
                        "SELECT version FROM admission_projection_version WHERE id=1").fetchone()[0]
                    if previous and previous.projection_version == snapshot.projection_version:
                        snapshot.parsed = previous.parsed
                    else:
                        snapshot.parsed = refresh_project_rows(
                            conn, scope, previous.parsed if previous else None)
                snapshot.grant, snapshot.survivor, snapshot.inherit = (
                    self._implement_admission_reads(
                        conn, task, context, scope=scope, verified_owner=verified_owner,
                        parsed=snapshot.parsed,
                        work_intent=work_intent, admitted_receipt=admitted_receipt,
                        comment_records=comment_records, pr_states=pr_states, design_prs=design_prs,
                        allow_pr_state_lookup=allow_pr_state_lookup,
                        current_pr_head=current_pr_head, rebuild_facts=rebuild_facts))
                if snapshot.survivor:
                    return snapshot.taken(conn, started)
            if task.task_type in ("review", "test"):
                snapshot.review_rows = self._duplicate_review_rows(conn, task)
                duplicate_id = self._duplicate_review_in_txn(
                    conn, task, context, now=time.time(),
                    ttl=self.review_reservation_ttl(), expired=[],
                    resolved_sha=resolved_review_sha,
                    ignore_active_task_id=capacity_predecessor,
                    rows=snapshot.review_rows, contexts=snapshot.review_contexts)
                if duplicate_id and context.get("allow_duplicate_review") is not True:
                    return snapshot.taken(conn, started)
            row = conn.execute("SELECT status FROM tasks WHERE task_id = ?",
                               (task.task_id,)).fetchone()
            if row is not None:
                raise TaskAlreadyExistsError(task.task_id, row["status"])
            return snapshot.taken(conn, started)
        except (PausedError, LineageHumanGateError, TaskAlreadyExistsError):
            # Only a refusal read from one state is an answer; one decided
            # across a concurrent commit is decided again.
            if snapshot.consistent(conn, started):
                raise
            return snapshot
        finally:
            # The precheck writes nothing. Anything that opened a transaction
            # here (an implicit one before stray DML) ends with it.
            if conn.in_transaction:
                conn.rollback()

    @staticmethod
    def _enqueue_priority(conn, task: TaskRequest, context: dict) -> int:
        """Use only the stored same-project parent and root for an unpinned row."""
        if not isinstance(task.priority, DefaultPriority):
            return task.priority

        # A retry can retain prev_task_id from the previous pipeline stage.
        # Its direct parent is the retried task.
        def parent_id(ctx):
            return _cea_lineage_parent_from_ctx(ctx) or ctx.get("prev_task_id")

        previous = parent_id(context)
        parent_priority = None
        seen = {task.task_id}
        while isinstance(previous, str) and previous and previous not in seen:
            seen.add(previous)
            row = conn.execute(
                "SELECT priority, context FROM tasks WHERE task_id=? AND project=?",
                (previous, task.project),
            ).fetchone()
            if row is None or type(row["priority"]) is not int or not 1 <= row["priority"] <= 5:
                break
            if parent_priority is None:
                parent_priority = row["priority"]
            previous = parent_id(TaskQueue._row_context(row))
            if not previous:
                return min(parent_priority, row["priority"])
        # No reachable root: use only a verified local parent, if any.
        return parent_priority if parent_priority is not None else task.priority

    def _prepare_admission(self, task: TaskRequest, receipt: dict, *,
                           context: Optional[dict] = None, _capacity_predecessor: str = "",
                           _successor_provenance: object | None = None,
                           _work_intent: Optional[dict] = None, _intent_from: str = "",
                           conn=None) -> PreparedAdmission:
        """Prepare immutable admission inputs outside the SQLite write lock (#1381)."""
        context = copy.deepcopy(self._enqueue_context(task) if context is None else context)
        lineage_shadow.bind_receipt(receipt)
        # #1249: also covers internal fix successors and direct receipt writes.
        role = TASK_TYPE_TO_ROLE.get(task.task_type)
        enforce_agy_claude_role(role, context.get("agent_override"))
        if task.task_type == "implement":
            enforce_agy_claude_role(role, context.get("implementer_agent"))
        elif task.task_type == "discuss":
            enforce_agy_claude_role(role, context.get("agent"))
        # #1253: admission_head_sha is strictly server-stamped from the live head.
        context.pop("admission_head_sha", None)
        from agent_crew.union_tests import validate as validate_constituents
        validate_constituents(self, task, context)
        missing_root_risk = (_is_root_task(
                                 task, context,
                                 successor_provenance=_successor_provenance)
                             and "risk_tier" not in context
                             and "risk_declaration" not in context)
        missing_root_issue = (task.task_type == "implement" and _is_root_task(
                                  task, context,
                                  successor_provenance=_successor_provenance)
                              and not _is_issue_number(context.get("issue")))
        scope = self._admission_project(task)
        engine = self.cea_engine(scope)
        # ENQUEUE is the one call site that resolves rollout from the *task*:
        # it is where the project first becomes known, and the receipt it writes
        # is what the four post-admission sites will read it back from. s4k: the
        # queue's own declaration wins over the task when there is one, so a
        # request body cannot pick the mode it is judged under.
        enqueue_config = self.cea_config(scope)
        reuse = receipt.get("reuse") or {}
        owner_candidate = (task.task_type == "implement"
                           and receipt.get("decision") in ("ALLOW", "REVIEW")
                           and reuse.get("approver_identity_verified") is True
                           and bool(reuse.get("approved_by")))
        signed_round = self._signed_round_request(task, context, scope)
        verified = False
        if enqueue_config.recording or (owner_candidate and not signed_round):
            current = _cea_callsites.current_inputs(engine, receipt)
            gate = _cea_callsites.gate_enqueue(
                receipt, task_id=task.task_id, current=current,
                config=enqueue_config)
            # Reuse the single ENQUEUE validation for owner proof. A JSON
            # assertion or an unenforced refusal never supplies this override.
            verified = (current.signature_verification is True
                        and gate.outcome is _CeaOutcome.PROCEED
                        and receipt.get("decision") in ("ALLOW", "REVIEW"))
        verified_owner = owner_candidate and verified and not signed_round
        if not enqueue_config.recording:
            # Off-mode records no verdict. Never use gate_off as authority.
            gate = _cea_callsites.gate_off(_cea_validator.ValidationPoint.ENQUEUE, receipt)
        reason = receipt.get("reason")
        if (not gate.proceed and isinstance(reason, dict)
                and reason.get("code") == "BROKER_UNREACHABLE"):
            text = str(reason.get("text") or "CEA broker unavailable")
            gate = replace(gate, result=replace(gate.result,
                                                reason=f"BROKER_UNREACHABLE: {text}"))
        context["cea_enqueue"] = gate.as_record()
        # §11.1 row 13 / §11.2 #14: the review/test contract is decided HERE —
        # once, on the admission path, where T1 already is — and stored on the
        # row. ``pipeline.py`` reads it back and decides nothing, which is what
        # stops it being a second decision implementation (guard inventory §3).
        context[_cea_cascade.CONTEXT_KEY] = _cea_cascade.decide(
            task.description, context, receipt).as_record()
        owner_conflict = (not gate.proceed
                          and gate.outcome is _CeaOutcome.HUMAN_GATE
                          and (receipt.get("reason") or {}).get("code") == "OWNER_CONFLICT"
                          and receipt.get("decision") == "HUMAN_GATE"
                          and receipt.get("intent_hash")
                          and receipt.get("binding", {}).get("matched_capability"))
        if not gate.proceed and not owner_conflict:
            raise AdmissionRefused(gate)
        extra_grant = context.get("technical_extra_round")
        if (task.task_type == "implement"
                and isinstance(extra_grant, dict) and extra_grant.get("issued_by") == "crew"
                and receipt.get("decision") == "BLOCK"
                and isinstance(reason, dict) and reason.get("code") == self.IMPLEMENT_SLOT_BUSY):
            raise LineageHumanGateError(
                context.get("prev_task_id") or task.task_id, self.IMPLEMENT_SLOT_BUSY)
        if owner_conflict:
            context["owner_conflict"] = {
                "intent_hash": receipt["intent_hash"],
                "generation": int(receipt.get("binding", {}).get("policy_generation") or 0),
                "last_attempt_generation": int(receipt.get("binding", {}).get("policy_generation") or 0),
            }
        receipt_id = receipt.get("receipt_id")
        # A coordinator can enqueue a review before it has a reviewed_sha.
        # Resolve outside the SQLite write lock; the dispatch-time check still
        # pins and verifies the head if it moves after this lookup.
        resolved_review_sha = ""
        unknown_review_head = False
        if task.task_type in ("review", "test") and not any(
            isinstance(context.get(key), str)
            and _CEA_COMMIT_RE.fullmatch(context[key].strip())
            for key in ("reviewed_sha", "expected_head_sha", "head_sha")
        ):
            resolved_review_sha = self._resolve_review_head(task, context)
            unknown_review_head = not resolved_review_sha
        resolved_implement_head = ""
        if task.task_type == "implement" and any(
            k in context for k in ("prev_task_id", "technical_extra_round", "replaces_task_id")
        ):
            resolved_implement_head = self._resolve_implement_head(task, context)
        from agent_crew.lineage_human_gate import (
            read_comment_design_records,
            read_design_rebuild_facts,
        )
        comment_records = read_comment_design_records(context)
        rebuild_facts = None
        if task.task_type == "implement":
            # #1515: GitHub is read here, outside any transaction. The gate
            # refuses facts that no longer match the rows it decides on.
            if conn is not None:
                rebuild_facts = read_design_rebuild_facts(
                    conn, project=scope or "", context=context, branch=task.branch)
            else:
                with contextlib.closing(self._connect()) as read_conn:
                    rebuild_facts = read_design_rebuild_facts(
                        read_conn, project=scope or "", context=context, branch=task.branch)
        return PreparedAdmission(
            task=task, receipt=receipt, context=context, scope=scope, engine=engine,
            gate=gate, owner_conflict=bool(owner_conflict), verified_owner=bool(verified_owner),
            signed_round=bool(signed_round), missing_root_risk=bool(missing_root_risk),
            missing_root_issue=bool(missing_root_issue), receipt_id=receipt_id,
            resolved_review_sha=resolved_review_sha, unknown_review_head=unknown_review_head,
            resolved_implement_head=resolved_implement_head, comment_records=comment_records,
            rebuild_facts=rebuild_facts, capacity_predecessor=_capacity_predecessor,
            work_intent=copy.deepcopy(_work_intent) if _work_intent is not None else None,
            intent_from=_intent_from)

    def admit_on(self, conn: sqlite3.Connection, prepared: PreparedAdmission,
                 snapshot: Optional[_AdmissionSnapshot] = None, *,
                 policy=None, pr_states: Optional[Mapping] = None) -> AdmittedTask | AdmissionRefusal:
        """Write the admitted task row inside the caller's transaction (#1381).

        The sole ``INSERT INTO tasks`` in the product. Never calls ``BEGIN``,
        ``COMMIT`` or a full ``ROLLBACK``, and opens no connection. Refusals
        that record evidence roll back to a local ``SAVEPOINT`` and return
        :class:`AdmissionRefusal`.
        """
        task = prepared.task
        context = copy.deepcopy(prepared.context)
        snap = snapshot if snapshot is not None else _AdmissionSnapshot()
        owner_conflict, receipt_id = prepared.owner_conflict, prepared.receipt_id
        conn.execute("SAVEPOINT admit_on")
        released = False
        try:
            # #314 §2: 권위는 runtime_stop 행. 같은 write-lock 트랜잭션에서 읽으므로
            # STOP writer의 commit이 이 INSERT 전에 끝났으면 반드시 보인다(TOCTOU 제거).
            if self._stop_active_in_txn(conn, point=_cea_validator.ValidationPoint.ENQUEUE):
                raise PausedError(f"enqueue blocked by runtime STOP (task_id={task.task_id})")
            binding = None
            if task.task_type == "test" and context.get("auto_batch_sources"):
                parent = conn.execute("SELECT context FROM tasks WHERE task_id=?",
                                      (context.get("prev_task_id"),)).fetchone()
                if parent and json.loads(parent["context"] or "{}").get("auto_batch_abandoned"):
                    from agent_crew.union_tests import InvalidConstituentsError
                    raise InvalidConstituentsError("union handoff abandoned; original tests resumed")
            if task.task_type == "implement":
                from agent_crew.lineage_human_gate import (
                    LineageSiblingActiveError, record_lineage_extra_round,
                )
                grant, survivor = snap.grant, snap.survivor
                inherit = copy.deepcopy(snap.inherit) if snap.inherit is not None else None
                if survivor:
                    # The grant is not written yet, so the refusal evidence
                    # commits alone, as it did after discarding the grant.
                    conn.execute("ROLLBACK TO SAVEPOINT admit_on")
                    self._append_exec_event_on(
                        conn, task.task_id, "lineage_sibling_refused", time.time(),
                        existing_task_id=survivor, code=LineageSiblingActiveError.code)
                    conn.execute("RELEASE SAVEPOINT admit_on")
                    released = True
                    return AdmissionRefusal(
                        LineageSiblingActiveError.code, "lineage_sibling_refused",
                        survivor, LineageSiblingActiveError(survivor))
                if parent_id := _cea_lineage_parent_from_ctx(context):
                    binding = check_design_route(conn, parent_id, context, context.get("agent_override"))
                if grant is not None:
                    if grant[1].get("issued_by") == "crew":
                        self._verify_crew_delegation_in_txn(conn, grant[1])
                    event_id = record_lineage_extra_round(conn, grant, verified_snapshot=policy)
                    fields = grant[1]
                    if fields["grant_kind"] == "design_rebuild_round":
                        # #1515: the event retains the design review as evidence.
                        # Persist a new root so ordinary rounds see only its own chain.
                        # The gate refused any external_operation_id naming an intent
                        # that already holds tasks, so the bind below adds the
                        # first task of this root to its intent, never a second root.
                        for key in _LINEAGE_LINK_KEYS:
                            context.pop(key, None)
                        inherit["lineage_root_task_id"] = task.task_id
                        inherit["cap_inherited_from"]["design_rebuild_event_id"] = event_id
                    if "corrective_design_task_id" in fields:
                        binding = {
                            "grant_kind": fields["grant_kind"], "grant_task_id": task.task_id,
                            "finding": fields["finding"], "failure_rca": fields["failure_rca"],
                            "triager_family": provider_family(fields["failure_rca"]["triager_family"]),
                            "design_task_id": fields["corrective_design_task_id"],
                            "design_producer_family": fields["design_producer_family"],
                        }
                if binding:
                    binding = dict(binding, requested_implementer=context["agent_override"])
                if inherit:
                    # Server-stamped: the inherited count is read from the
                    # superseded lineage, never from the request.
                    context.update(inherit)
                if prepared.resolved_implement_head:
                    # #1253: server-stamped live PR head at admission.
                    context["admission_head_sha"] = prepared.resolved_implement_head
            admit_at = time.time()
            reservation_ttl = self.review_reservation_ttl()
            expired_reservations: list = []
            duplicate_id = self._duplicate_review_in_txn(
                conn, task, context, now=admit_at, ttl=reservation_ttl,
                expired=expired_reservations, resolved_sha=prepared.resolved_review_sha,
                ignore_active_task_id=prepared.capacity_predecessor,
                rows=snap.review_rows, contexts=snap.review_contexts)
            if duplicate_id:
                if context.get("allow_duplicate_review") is True:
                    self._append_exec_event_on(
                        conn, task.task_id, "duplicate_review_override", time.time(),
                        existing_task_id=duplicate_id)
                else:
                    # Discard admission writes without releasing the lock
                    # between validating the survivor and auditing the refusal.
                    conn.execute("ROLLBACK TO SAVEPOINT admit_on")
                    if task.task_type == "review":
                        # This review has no row to mark blocked: admission
                        # refused it before the survivor's eventual verdict.
                        # Preserve the same cascade route as a dispatch-time
                        # duplicate before reporting the existing task id.
                        self._adopt_blocked_review_lineage_in_txn(
                            conn, duplicate_id, task, context)
                    self._append_exec_event_on(
                        conn, task.task_id, "duplicate_review_refused", time.time(),
                        existing_task_id=duplicate_id, code=DuplicateReviewError.code)
                    conn.execute("RELEASE SAVEPOINT admit_on")
                    released = True
                    return AdmissionRefusal(
                        DuplicateReviewError.code, "duplicate_review_refused",
                        duplicate_id, DuplicateReviewError(duplicate_id))
            if prepared.unknown_review_head:
                self._append_exec_event_on(
                    conn, task.task_id, "duplicate_check_skipped_unknown_head",
                    admit_at, branch=task.branch,
                    pr_number=_normalize_pr_number(context.get("pr_number"))
                    or _normalize_pr_number(task.pr_number))
            # #415: written in the admission transaction, so the event exists
            # iff the stale reservation actually let this task in.
            for stale_id, since in expired_reservations:
                self._append_exec_event_on(
                    conn, stale_id, "review_reservation_expired", admit_at,
                    admitted_task_id=task.task_id, reserved_since=since,
                    age_seconds=round(admit_at - since, 3),
                    ttl_seconds=reservation_ttl)
                logger.warning(
                    "review reservation expired: pending unpinned %s (%.0fs >= ttl %.0fs) "
                    "no longer blocks %s", stale_id, admit_at - since,
                    reservation_ttl, task.task_id)
            if (task.task_type == "implement"
                    and context.get("allow_parallel_implement") is True):
                cap = self._max_open_implement()
                if cap is not None:
                    row = conn.execute(
                        "SELECT task_id FROM tasks WHERE project=? "
                        "AND task_type='implement' "
                        "AND status IN ('pending', 'in_progress') "
                        "ORDER BY created_at, task_id LIMIT 1",
                        (task.project,),
                    ).fetchone()
                    if row:
                        self._append_exec_event_on(
                            conn, task.task_id, "parallel_implement_override",
                            time.time(), existing_task_id=row["task_id"], cap=cap)
            if prepared.intent_from:
                context.pop("external_operation_id", None)
                current_intent = self._current_work_intent_on(conn, prepared.intent_from)
                if current_intent:
                    context["external_operation_id"] = current_intent
            conn.execute(
                """
                INSERT INTO tasks (task_id, task_type, description, branch, priority, context, status, created_at, project, receipt_id, pr_number)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task.task_id,
                    task.task_type,
                    task.description,
                    task.branch,
                    self._enqueue_priority(conn, task, context),
                    json.dumps(context),
                    "needs_human" if owner_conflict else "pending",
                    time.time(),
                    task.project,
                    receipt_id,
                    _normalize_pr_number(task.pr_number)
                    or _normalize_pr_number(context.get("pr_number")),
                ),
            )
            if prepared.work_intent is not None:
                self._insert_work_intent_on(conn, prepared.work_intent, task.task_id, admit_at,
                                            blocked=bool(owner_conflict))
            elif isinstance(context.get("external_operation_id"), str) and context["external_operation_id"]:
                self._bind_work_intent_on(conn, context["external_operation_id"],
                                          task.task_id, admit_at, project=task.project)
            if prepared.missing_root_risk:
                self._append_exec_event_on(conn, task.task_id, "missing_risk_metadata",
                                           admit_at)
            # §3: the row exists, so the receipt is QUEUED. Inside the same
            # transaction, through the engine's guarded transition — which is
            # where the lifecycle graph and the lineage claim are kept in step.
            mutate = None
            if binding:
                current = _cea_store.current_receipt(conn, receipt_id)
                if not current or current.get("task_id") != task.task_id:
                    raise LineageHumanGateError(task.task_id, "corrective_round:binding_missing")
                mutate = {"provenance": {**(current.get("provenance") or {}),
                                         DESIGN_CORRECTIVE_V1: binding}}
            admitted = self._cea_transition_in_txn(
                conn, prepared.engine, receipt_id, "HELD" if owner_conflict else "QUEUED",
                note=DESIGN_CORRECTIVE_V1 if binding else f"enqueue: {prepared.gate.outcome.value}",
                mutate=mutate)
            if binding:
                _index_design_binding(conn, task.task_id, admitted, binding)
            lineage_shadow.admit(conn, task, lineage_shadow.attempt.get(),
                                 prepared.resolved_implement_head, pr_states or {}, owner_conflict)
            parked = not owner_conflict and self._park_gemini_if_held(
                conn, task.task_id, task.task_type, context.get("agent_override"),
                context=context)
            conn.execute("RELEASE SAVEPOINT admit_on")
            released = True
            return AdmittedTask(task.task_id, context, bool(parked), admitted)
        except BaseException:
            if not released:
                try:
                    conn.execute("ROLLBACK TO SAVEPOINT admit_on")
                    conn.execute("RELEASE SAVEPOINT admit_on")
                except sqlite3.Error:
                    pass
            raise

    def _after_admission_commit(self, prepared: PreparedAdmission, admitted: AdmittedTask) -> None:
        """Best-effort post-commit telemetry and notifications after admission (#1381)."""
        task = prepared.task
        context = admitted.context
        if prepared.missing_root_risk:
            logger.warning("implement root %s missing risk_tier and risk_declaration",
                           task.task_id)
        if prepared.missing_root_issue:
            logger.warning("implement root %s enqueued without issue_number",
                           task.task_id)
        # #342(C): risk declaration is strictly post-commit telemetry.  Even
        # an unexpected classifier exception can never veto the task INSERT,
        # and a failure leaves the declaration honestly unknown.
        declaration = _unknown_risk_declaration()
        try:
            declaration = _normalize_risk_declaration(
                risk_declaration(task.description, context)
            )
            retry_on_sqlite_lock(
                self.patch_context, task.task_id, {"risk_declaration": declaration}
            )
        except Exception:
            logger.exception("risk declaration telemetry failed after enqueue for %s", task.task_id)
        # Shadow telemetry is strictly post-commit and best-effort: a policy
        # reader, receipt write, or future adapter bug can never veto domain
        # admission (including through an unfamiliar exception class).
        try:
            shadow = shadow_recommendation(task)
            now = time.time()
            conn = self._connect()
            try:
                conn.execute(
                    """INSERT OR IGNORE INTO tokenomics_shadow_receipts
                       (task_id, decision_source, policy_version, recommendation_json,
                        actual_execution_json, evidence_json, created_at, updated_at,
                        quality_evidence_state, quality_veto_reason,
                        quality_recommendation_json, quality_actual_action)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (task.task_id, shadow["decision_source"], shadow["policy_version"],
                     json.dumps(shadow.get("raw_recommendation", shadow["recommendation"])),
                     json.dumps({"cascade": "baseline", "task_type": task.task_type,
                                 "shadow_reason": shadow["reason"]}),
                     json.dumps(_quality_evidence_envelope({
                         "outcome": None, "independent_review_correct": None,
                         "required_context_recalled": None, "context_growth_tokens": None,
                         "retry_of": None, "fallback_of": None,
                         "token_observations": {
                             "uncached_input_tokens": None, "cache_write_tokens": None,
                             "cache_read_tokens": None, "output_tokens": None,
                             "reasoning_tokens": None,
                         },
                     }, declaration)), now, now,
                     shadow.get("quality_evidence_state", "legacy_absent"),
                     shadow.get("quality_veto_reason"),
                     json.dumps(shadow.get("raw_recommendation", shadow["recommendation"])),
                     "baseline"),
                )
                conn.commit()
            finally:
                conn.close()
        except Exception:
            logger.exception("tokenomics shadow receipt failed after enqueue for %s", task.task_id)
        # Successors may cite an already-published predecessor decision before
        # their own task ID appears in the contract. Admission fields above
        # remain the immutable observation made for this task ID.
        if isinstance(context.get("prev_task_id"), str):
            try:
                if self._cited_shadow_decision(task.task_id) is not None:
                    self._refresh_shadow_after_commit(task.task_id)
            except Exception:
                logger.exception("tokenomics successor shadow refresh failed for %s", task.task_id)
        if admitted.parked:
            self.reroute_stale_provider_bindings(
                pool_signal.GEMINI_POOL, (), parked_task_id=task.task_id)
        if prepared.owner_conflict:
            try:
                self._request_owner_approval(task, prepared.receipt, context=context)
            except Exception:
                logger.exception("OWNER_CONFLICT request failed after parking %s", task.task_id)
        if task.task_type == "test" and context.get("constituent_prs"):
            from agent_crew.union_tests import supersede
            try:
                supersede(self, self.get_task(task.task_id))
            except Exception:
                # Admission already committed: never turn a post-commit error
                # into a retry of the task INSERT. Cancellation itself is atomic.
                logger.exception("union supersession failed for %s", task.task_id)

    @lineage_shadow.watch
    def enqueue_with_receipt(self, task: TaskRequest, receipt: dict, *,
                             context: Optional[dict] = None,
                             _capacity_predecessor: str = "",
                             _successor_provenance: object | None = None,
                             _work_intent: Optional[dict] = None,
                             _intent_from: str = "") -> str:
        """Write the task row for an admitted intent. **The only writer there is.**

        P2: "without a valid receipt there is no enqueue". That is a property of
        the queue, not of the callers, so there is exactly one ``INSERT INTO
        tasks`` in the product and it lives in :meth:`admit_on`, behind the
        ENQUEUE call site. A second writer is a test failure
        (``tests/unit/test_sev0_cea_s2c_writer_callsites.py``), because a second
        writer is how the check gets skipped by accident a year from now.

        Inside one ``BEGIN IMMEDIATE``, in this order:

        1. the #313/#314 STOP gate (unchanged — it is the safety authority);
        2. the ENQUEUE validator call site (:mod:`agent_crew.cea.callsites`);
        3. the row, carrying ``receipt_id``;
        4. the receipt's ``ISSUED → QUEUED`` lifecycle row.

        So the row and the receipt that admitted it commit together or not at
        all, which is what makes "every QUEUED row has a live receipt" a fact
        about the database rather than a convention.

        In ``shadow`` mode a refusal is recorded on the row
        (``context.cea_enqueue``) and the task proceeds. In ``enforce`` a
        verified OWNER_CONFLICT human gate is parked; other refusals raise
        :class:`AdmissionRefused` without writing a task row.

        ``_intent_from`` names the task whose current work intent the new row
        joins. It is read under the write lock, so a concurrent rebind or
        unbind is never overridden by an older copy (#1509).
        """
        prepared = self._prepare_admission(
            task, receipt, context=context, _capacity_predecessor=_capacity_predecessor,
            _successor_provenance=_successor_provenance, _work_intent=_work_intent,
            _intent_from=_intent_from)
        pr_states: dict[tuple[str, int], dict] = {}
        conn = self._connect()
        try:
            # #1404: never turn an invalidated snapshot into a project scan
            # under BEGIN IMMEDIATE. The final refresh uses the same evidence
            # as the former locked fallback, with the same data_version fence.
            reads = dict(scope=prepared.scope or "", verified_owner=prepared.verified_owner,
                         resolved_review_sha=prepared.resolved_review_sha,
                         capacity_predecessor=prepared.capacity_predecessor,
                         work_intent=prepared.work_intent, admitted_receipt=prepared.receipt,
                         comment_records=prepared.comment_records, pr_states=pr_states,
                         design_prs={}, current_pr_head=prepared.resolved_implement_head,
                         rebuild_facts=prepared.rebuild_facts)
            snapshot = None
            for attempt in range(_ADMISSION_SNAPSHOT_ATTEMPTS + 1):
                read = (self._admission_precheck if attempt < _ADMISSION_SNAPSHOT_ATTEMPTS
                        else self._read_admission_snapshot)
                snapshot = read(conn, task, prepared.context, previous=snapshot, **reads)
                if snapshot is None:
                    # A pause.json fold or a failed precheck. STOP still wins
                    # before any further reads, including the cold fallback.
                    conn.execute("BEGIN IMMEDIATE")
                    stopped = self._stop_active_in_txn(
                        conn, point=_cea_validator.ValidationPoint.ENQUEUE)
                    conn.rollback()
                    if stopped:
                        raise PausedError(f"enqueue blocked by runtime STOP (task_id={task.task_id})")
                    snapshot = self._read_admission_snapshot(conn, task, prepared.context, **reads)
                if snapshot is None or snapshot.data_version is None:
                    continue
                policy = None
                if prepared.signed_round and snapshot.grant and not snapshot.survivor:
                    policy_version = self._round_policy_version()
                    policy = self._round_snapshot(task, prepared.context, prepared.scope)
                conn.execute("BEGIN IMMEDIATE")
                if snapshot.unchanged(conn) and (
                        policy is None or policy_version == self._round_policy_version()):
                    break
                conn.rollback()
            else:
                # The existing bounded SQLite contention retry handles churn.
                raise sqlite3.OperationalError("database is locked: admission snapshot changed")
            outcome = self.admit_on(
                conn, prepared, snapshot, policy=policy, pr_states=pr_states)
            conn.commit()
            if isinstance(outcome, AdmissionRefusal):
                raise outcome.exception
            if lineage_shadow.wire.get() is not None:
                lineage_shadow.wire.get()["stored"] = True
        except sqlite3.IntegrityError as e:
            # #273: task_id is the primary key, so a duplicate insert raises
            # here. Report the existing row's status rather than letting the
            # bare IntegrityError surface as an opaque 500 with no detail.
            conn.rollback()
            if not _is_duplicate_task_id(e):
                # ⛔Only the task_id conflict is a duplicate. `tasks` has six
                #   NOT NULL columns, and the first version of this catch
                #   reported a NOT NULL violation as "already exists" with
                #   status='unknown' (the follow-up SELECT found nothing,
                #   because nothing was there). That is worse than the 500 it
                #   replaced: a caller told "already exists" stops and treats
                #   the work as in flight, where a caller told "the insert
                #   failed" retries or escalates. A write bug turned into a
                #   false duplicate loses the task silently (review of PR #274).
                raise
            row = conn.execute(
                "SELECT status FROM tasks WHERE task_id = ?", (task.task_id,)
            ).fetchone()
            existing_status = row["status"] if row is not None else "unknown"
            raise TaskAlreadyExistsError(task.task_id, existing_status) from None
        except BaseException:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.close()
            lineage_shadow.evidence(lineage_shadow.attempt.get(), pr_states)
        self._after_admission_commit(prepared, outcome)
        return outcome.task_id

    def _request_owner_approval(self, task: TaskRequest, receipt: dict, *,
                                context: Optional[dict] = None) -> None:
        """One best-effort coordinator request per intent, with STOP admission."""
        intent_hash = receipt["intent_hash"]
        op_key = f"owner-approval:{intent_hash}"
        reserved = self.external_op_reserve(op_key, task.pr_number)
        if not reserved.get("admitted") or not reserved.get("reserved"):
            return
        matched = (receipt.get("binding") or {}).get("matched_capability") or {}
        payload = {
            "project": task.project,
            "capability_id": matched.get("id"),
            "intent_hash": intent_hash,
            "task_id": task.task_id,
            "pr_number": task.pr_number or (context or task.context).get("pr_number"),
            "capability_owner": matched.get("owner"),
            "owner_coordinator": matched.get("owner"),
        }
        command = os.getenv("AGENT_CREW_CEA_OWNER_REQUEST_CMD", "").strip()
        try:
            if command:
                subprocess.run(shlex.split(command), input=json.dumps(payload), text=True,
                               capture_output=True, timeout=10, check=True)
            else:
                logger.warning("OWNER_CONFLICT approval request unconfigured: task=%s intent=%s",
                               task.task_id, intent_hash)
            retry_on_sqlite_lock(self.external_op_mark, op_key, "done")
        except Exception as exc:
            logger.warning("OWNER_CONFLICT approval request failed: task=%s type=%s",
                           task.task_id, type(exc).__name__)
            retry_on_sqlite_lock(self.external_op_mark, op_key, "failed", last_error=type(exc).__name__)

    def parked_owner_conflict_count(self) -> int:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM tasks WHERE status='needs_human' "
                "AND json_valid(context) AND json_type(context, '$.owner_conflict')='object'"
            ).fetchone()
            return int(row["n"])
        finally:
            conn.close()

    def owner_approval_request_counts(self) -> dict[str, int]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT state, COUNT(*) AS n FROM external_op "
                "WHERE op_key LIKE 'owner-approval:%' GROUP BY state"
            ).fetchall()
            counts = {r["state"]: int(r["n"]) for r in rows}
            return {"total": sum(counts.values()), "failed": counts.get("failed", 0)}
        finally:
            conn.close()

    OWNER_CONFLICT_RETRY_SECONDS = 60.0
    OWNER_CONFLICT_TRANSIENT_CODES = frozenset({
        "RUNTIME_STATE_FORBIDS", "RUNTIME_EPOCH_ADVANCED",
        "BUDGET_EXHAUSTED", "BUDGET_UNVERIFIED",
    })

    def _finish_owner_readmission(self, task_id: str, successor_id: str) -> bool:
        """Retire a parked task only after its recorded successor exists."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            # #1081: the row's own preconditions are read under the write lock;
            # only a row that meets them reaches the single status writer.
            eligible = conn.execute(
                "SELECT 1 FROM tasks WHERE task_id=? AND status='needs_human' "
                "AND json_extract(context, '$.owner_conflict.successor_task_id')=? "
                "AND EXISTS (SELECT 1 FROM tasks WHERE task_id=?)",
                (task_id, successor_id, successor_id),
            ).fetchone()
            changed = eligible is not None and bool(_task_state.transition(
                conn, task_id, "owner_readmission_retire", ("needs_human",),
                {"summary": f"owner approval re-admitted as {successor_id}"}))
            conn.commit()
            return changed
        finally:
            conn.close()

    def readmit_parked_owner_conflicts(self) -> list[str]:
        """Recheck parked intents on a new generation or bounded transient retry."""
        from agent_crew.cea.providers import SignatureStatus
        from agent_crew.cea.wiring import _snapshot

        conn = self._connect()
        try:
            task_ids = [r["task_id"] for r in conn.execute(
                "SELECT task_id FROM tasks WHERE status='needs_human' "
                "AND json_valid(context) AND json_type(context, '$.owner_conflict')='object'"
            ).fetchall()]
        finally:
            conn.close()
        admitted = []
        for task_id in task_ids:
            task = self.get_task(task_id)
            if task is None or task.status != "needs_human":
                continue
            try:
                scope = self._admission_project(task)
                intent = intent_for_task(task, context=task.context, queue_identity=scope)
                engine = self.cea_engine(scope)
                conn = self._connect()
                try:
                    _, source_receipt = self._cea_receipt_for_task_on(conn, task_id)
                finally:
                    conn.close()
                marker = task.context["owner_conflict"]
                if (source_receipt is None
                        or source_receipt.get("decision") != "HUMAN_GATE"
                        or (source_receipt.get("reason") or {}).get("code") != "OWNER_CONFLICT"
                        or source_receipt.get("intent_hash") != marker.get("intent_hash")):
                    continue
                if self.cea_config(scope).mode == "enforce" and not engine.verify(source_receipt):
                    continue
                recorded_successor = marker.get("successor_task_id")
                if recorded_successor and self._finish_owner_readmission(
                        task_id, recorded_successor):
                    continue
                if self.external_op_get(f"owner-approval:{source_receipt['intent_hash']}") is None:
                    self._request_owner_approval(task, source_receipt, context=task.context)
                reader = getattr(engine, "snapshots", None)
                if reader is None:
                    reader, _, _ = _snapshot(dict(os.environ), mode=self.cea_config(scope).mode)
                snapshot = reader.current(intent) if reader is not None else None
                if (snapshot is None or not snapshot.available
                        or snapshot.signature is not SignatureStatus.VALID
                        or snapshot.generation <= int(marker["last_attempt_generation"])):
                    continue
                if (snapshot.generation == marker.get("retry_generation")
                        and time.time() < float(marker.get("retry_not_before") or 0)):
                    continue
                # Claim the generation before calling the broker. A second dispatcher
                # process cannot make another attempt for this task and generation.
                successor_id = f"owner-readmit-{task_id}-g{snapshot.generation}"
                conn = self._connect()
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    row = conn.execute("SELECT context, status FROM tasks WHERE task_id=?",
                                       (task_id,)).fetchone()
                    if row is None or row["status"] != "needs_human":
                        conn.rollback()
                        continue
                    context = json.loads(row["context"])
                    owner_marker = dict(context.get("owner_conflict") or {})
                    previous_generation = int(owner_marker.get("last_attempt_generation", 0))
                    if snapshot.generation <= previous_generation:
                        conn.rollback()
                        continue
                    if (snapshot.generation == owner_marker.get("retry_generation")
                            and time.time() < float(owner_marker.get("retry_not_before") or 0)):
                        conn.rollback()
                        continue
                    owner_marker["last_attempt_generation"] = snapshot.generation
                    owner_marker["successor_task_id"] = successor_id
                    owner_marker.pop("retry_generation", None)
                    owner_marker.pop("retry_not_before", None)
                    context["owner_conflict"] = owner_marker
                    conn.execute("UPDATE tasks SET context=? WHERE task_id=?",
                                 (json.dumps(context), task_id))
                    conn.commit()
                finally:
                    conn.close()
                # The task receipt is immutable at the database boundary. Re-admit
                # into a successor row; the parked row remains as the audit record.
                successor_context = dict(context)
                successor_context.pop("owner_conflict", None)
                successor_context["original_task_id"] = task_id
                successor_context["retry_of"] = task_id
                successor_context["prev_task_id"] = task_id
                successor = TaskRequest(
                    task_id=successor_id, task_type=task.task_type,
                    description=task.description, branch=task.branch,
                    priority=DefaultPriority(task.priority), context=successor_context,
                    project=task.project, pr_number=task.pr_number)
                approved: bool | None = None
                enqueued = False
                retryable = False
                try:
                    auth = self.authorize_task(successor, context=successor_context, retry=True)
                    receipt = auth.receipt
                    reuse = receipt.get("reuse") or {}
                    approved = bool(reuse.get("approver_identity_verified")
                                    and reuse.get("approved_by"))
                    if not approved:
                        continue
                    # The enqueue gate is the authority on which receipt codes
                    # this rollout enforces. An unenforced BLOCK still goes
                    # through that gate and may be admitted with its audit row.
                    if receipt.get("decision") not in ("ALLOW", "REVIEW"):
                        code = str((receipt.get("reason") or {}).get("code") or "")
                        if _cea_callsites.enforcing(self.cea_config(scope),
                                                    reason_code=code):
                            retryable = code in self.OWNER_CONFLICT_TRANSIENT_CODES
                            continue
                    self.enqueue_with_receipt(successor, receipt, context=successor_context)
                    enqueued = True
                except AdmissionRefused as exc:
                    # A validator refusal unrelated to runtime state is a
                    # completed decision for this generation, not a retry.
                    code = exc.gate.reason.partition(":")[0].strip()
                    if code in ("DECISION_BLOCK", "DECISION_HUMAN_GATE"):
                        code = str((receipt.get("reason") or {}).get("code") or code)
                    retryable = (approved is not False
                                 and code in self.OWNER_CONFLICT_TRANSIENT_CODES)
                    raise
                except Exception:
                    # Transport/write errors are not owner decisions. Retry them
                    # with a bound even if authorization returned no receipt.
                    retryable = approved is not False
                    raise
                finally:
                    if retryable and not enqueued and self.get_task(successor_id) is None:
                        conn = self._connect()
                        try:
                            conn.execute("BEGIN IMMEDIATE")
                            conn.execute(
                                "UPDATE tasks SET context=json_set(context, "
                                "'$.owner_conflict.last_attempt_generation', ?, "
                                "'$.owner_conflict.retry_generation', ?, "
                                "'$.owner_conflict.retry_not_before', ?) "
                                "WHERE task_id=? AND status='needs_human' "
                                "AND json_extract(context, "
                                "'$.owner_conflict.last_attempt_generation')=?",
                                (previous_generation, snapshot.generation,
                                 time.time() + self.OWNER_CONFLICT_RETRY_SECONDS,
                                 task_id, snapshot.generation))
                            conn.commit()
                        finally:
                            conn.close()
                self._finish_owner_readmission(task_id, successor_id)
                admitted.append(successor_id)
            except Exception:
                logger.exception("owner approval re-admission failed for %s", task_id)
        return admitted

    def missing_root_risk_metadata_count(self) -> int:
        """Durable count of admitted implement roots lacking both risk inputs."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT COUNT(*) FROM task_exec_events WHERE event='missing_risk_metadata'").fetchone()
            return int(row[0])
        finally:
            conn.close()

     #: #415: how long a pending, unpinned review/test may reserve its PR or
    #: branch. Same bound as the reviewer's absolute dispatch cap
    #: (``AGENT_CREW_DISPATCH_TIMEOUT_REVIEWER`` default): a reservation that
    #: has waited longer than a review may even run is not about to run — its
    #: provider is exhausted or its pane is gone. Override with
    #: ``AGENT_CREW_REVIEW_RESERVATION_TTL_SECONDS``.
    REVIEW_RESERVATION_TTL = 3600.0

    @classmethod
    def review_reservation_ttl(cls) -> float:
        try:
            value = float(os.getenv("AGENT_CREW_REVIEW_RESERVATION_TTL_SECONDS",
                                    cls.REVIEW_RESERVATION_TTL))
        except (TypeError, ValueError, OverflowError):
            return cls.REVIEW_RESERVATION_TTL
        return (value if math.isfinite(value) and value > 0
                else cls.REVIEW_RESERVATION_TTL)

    def _resolve_implement_head(self, task: TaskRequest, context: dict) -> str:
        """Resolve the live PR head SHA at implement admission (#1253).

        Returns ``""`` when no PR is attached or lookup is unavailable so
        ordinary admission stays non-blocking (and never prompts git over
        HTTPS) while replacement head continuity remains fail-closed.
        """
        from agent_crew.lineage_human_gate import successor_pr_identity

        identity = successor_pr_identity(task.pr_number, context)
        if identity is None:
            return ""
        # _resolve_review_head prefers a configured repository over context.
        if self._project_repos and identity[0] not in self._project_repos:
            return ""
        try:
            return self._resolve_review_head(task, context)
        except Exception:
            return ""

    def _resolve_review_head(self, task: TaskRequest, context: dict) -> str:
        """Resolve an unpinned review against this queue's repository identity."""
        from agent_crew.github import branch_head_sha, pr_head_sha

        repos = self._project_repos
        repo = (repos[0] if len(repos) == 1 else
                str(context.get("repo") or task.project or "").strip())
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
            return ""
        pr = _normalize_pr_number(context.get("pr_number"))
        if pr is None:
            pr = _normalize_pr_number(task.pr_number)
        try:
            sha = (pr_head_sha(pr, repo=repo, timeout=5.0) if pr is not None
                   else branch_head_sha(task.branch, repo=repo))
        except Exception as exc:
            raise MalformedStoredRow(f"review head lookup failed for task {task.task_id}") from exc
        # An absent head is a valid lookup result while a PR is being opened;
        # a transport exception above is not.
        return (sha.strip().lower() if isinstance(sha, str)
                and _CEA_COMMIT_RE.fullmatch(sha.strip()) else "")

    @staticmethod
    def _duplicate_review_in_txn(conn, task: TaskRequest, context: dict, *,
                                 dispatch: bool = False,
                                 now: Optional[float] = None,
                                 ttl: Optional[float] = None,
                                 expired: Optional[list] = None,
                                 resolved_sha: str = "",
                                 ignore_active_task_id: str = "",
                                 rows: Optional[list] = None,
                                 contexts: Optional[dict] = None) -> Optional[str]:
        """Find a standing review/test of this target under the write lock.

        #1194: ``rows`` is :meth:`_duplicate_review_rows` already read, and
        ``contexts`` a cache of the contexts parsed from them, so the decision
        taken before the write lock is not re-read under it when nothing
        changed in between.

        Pending reviews without a pin will use the current head at dispatch, so
        they reserve their PR or branch at enqueue. Once a task has prepared
        its head, only an in-progress or judged-complete task at that exact SHA
        can suppress it.

        #415: that reservation is bounded. When ``now`` and ``ttl`` are given, a
        pending unpinned row that entered pending (``created_at``, or the
        ``last_activity_at`` a requeue stamps) at least ``ttl`` seconds before
        ``now`` stops reserving; it is appended to ``expired`` as
        ``(task_id, reserved_since)`` for the caller to record. The row itself
        is untouched, and if it is dispatched later the dispatch-time check
        still refuses it against whatever review has pinned that head.
        """
        if task.task_type not in ("review", "test"):
            return None
        sha = (context.get("reviewed_sha") if dispatch else
               resolved_sha or context.get("reviewed_sha")
               or context.get("expected_head_sha") or context.get("head_sha"))
        sha = (sha.strip().lower() if isinstance(sha, str)
               and _CEA_COMMIT_RE.fullmatch(sha.strip()) else None)
        pr = _normalize_pr_number(context.get("pr_number"))
        if pr is None:
            pr = _normalize_pr_number(task.pr_number)
        if pr is None and not task.branch:
            return None
        if rows is None:
            rows = TaskQueue._duplicate_review_rows(conn, task)
        if contexts is None:
            contexts = {}
        for row in rows:
            # Capacity re-admission creates the replacement before cancelling
            # its active predecessor. Only that trusted predecessor is ignored;
            # another review/test of this target still blocks admission.
            if (row["task_id"] == ignore_active_task_id
                    and row["status"] == "in_progress"):
                continue
            old = contexts.get(row["task_id"])
            if old is None:
                old = contexts[row["task_id"]] = _stored_context(
                    row["context"], row["task_id"])
            old_pr = _normalize_pr_number(old.get("pr_number"))
            if old_pr is None:
                old_pr = _normalize_pr_number(row["pr_number"])
            if pr is not None:
                if old_pr != pr:
                    continue
            # PR-less reports can share a branch and head without reviewing
            # the same implement task.
            elif (old_pr is not None or row["branch"] != task.branch
                  or old.get("prev_task_id") != context.get("prev_task_id")):
                continue
            old_sha = (old.get("reviewed_sha") if dispatch else
                       old.get("reviewed_sha") or old.get("expected_head_sha")
                       or old.get("head_sha"))
            old_sha = (old_sha.strip().lower() if isinstance(old_sha, str)
                       and _CEA_COMMIT_RE.fullmatch(old_sha.strip()) else None)
            if row["status"] == "pending" and dispatch:
                continue
            if row["status"] == "pending" and old_sha is None and not dispatch:
                since = max(float(row["created_at"] or 0.0),
                            float(row["last_activity_at"] or 0.0))
                if now is not None and ttl is not None and now - since >= ttl:
                    if expired is not None:
                        expired.append((row["task_id"], since))
                    continue
                return row["task_id"]
            if sha is not None and old_sha == sha:
                return row["task_id"]
        return None

    @staticmethod
    def _duplicate_review_rows(conn, task: TaskRequest) -> list:
        """The rows :meth:`_duplicate_review_in_txn` matches ``task`` against."""
        return conn.execute(
            "SELECT task_id, branch, pr_number, context, status, created_at, "
            "last_activity_at FROM tasks "
            "WHERE project=? AND task_type=? AND task_id<>? "
            "AND quarantine_field='' "
            "AND (status IN ('pending', 'in_progress') "
            "OR (status='completed' AND (task_type='test' "
            "OR (verdict IS NOT NULL AND trim(verdict) <> '')))) "
            "ORDER BY created_at",
            (task.project, task.task_type, task.task_id),
        ).fetchall()

    def record_prepared_review_base(self, task_id: str, base_context: dict) -> bool:
        """Pin a claimed review/test or end it before delivery if already judged.

        The duplicate lookup, context write and terminal refusal share one
        SQLite write lock. ``False`` means the server must not push this task.
        """
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT task_type, description, branch, project, pr_number, "
                "context, status FROM tasks WHERE task_id=?",
                (task_id,),
            ).fetchone()
            if row is None or row["status"] != "in_progress":
                conn.rollback()
                return False
            old_context = json.loads(row["context"] or "{}")
            context = {**old_context, **base_context}
            request = TaskRequest(
                task_id=task_id, task_type=row["task_type"],
                description=row["description"], branch=row["branch"],
                project=row["project"], context=context, pr_number=row["pr_number"],
            )
            existing = self._duplicate_review_in_txn(conn, request, context, dispatch=True)
            if existing and context.get("allow_duplicate_review") is not True:
                if row["task_type"] == "review":
                    self._adopt_blocked_review_lineage_in_txn(
                        conn, existing, request, context)
                summary = f"DUPLICATE_REVIEW: existing task {existing} reviews this head"
                context["duplicate_review_survivor"] = existing
                conn.execute(
                    "UPDATE tasks SET status='blocked', summary=?, context=? "
                    "WHERE task_id=?",
                    (summary, json.dumps(context), task_id),
                )
                self._append_exec_event_on(
                    conn, task_id, "duplicate_review_refused", time.time(),
                    existing_task_id=existing, code=DuplicateReviewError.code)
                self._record_end_on(conn, task_id, time.time(), "duplicate_review_refused",
                                    posted=False, existing_task_id=existing)
                conn.commit()
                self.settle_unused_task_receipt(task_id, note=summary)
                return False
            if existing:
                self._append_exec_event_on(
                    conn, task_id, "duplicate_review_override", time.time(),
                    existing_task_id=existing)
            conn.execute("UPDATE tasks SET context=? WHERE task_id=?",
                         (json.dumps(context), task_id))
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _adopt_blocked_review_lineage_in_txn(
            conn, survivor_id: str, blocked: TaskRequest, blocked_ctx: dict) -> None:
        """Give the review that actually runs the suppressed pipeline's route.

        The duplicate check already proved PR and reviewed head match. Keep
        the admission receipt on the survivor; only the branch and lineage
        metadata used by the existing result cascade are amended here.
        """
        parent = blocked_ctx.get("prev_task_id")
        if not isinstance(parent, str) or not parent:
            return
        survivor = conn.execute(
            "SELECT task_type, status, branch, context FROM tasks WHERE task_id=?",
            (survivor_id,),
        ).fetchone()
        if survivor is None or survivor["task_type"] != "review":
            return
        try:
            context = json.loads(survivor["context"] or "{}")
        except (TypeError, ValueError):
            return
        if not isinstance(context, dict):
            return
        adopted_from = context.get("duplicate_review_lineage_from")
        if adopted_from and adopted_from != blocked.task_id:
            return
        if survivor["status"] == "completed" and conn.execute(
            "SELECT 1 FROM tasks WHERE task_type IN ('implement', 'test') "
            "AND CASE WHEN json_valid(context) "
            "THEN json_extract(context, '$.prev_task_id') END=? LIMIT 1",
            (survivor_id,),
        ).fetchone():
            return
        if context.get("prev_task_id") not in (None, "", parent):
            return
        old_repo, new_repo = context.get("repo"), blocked_ctx.get("repo")
        if old_repo and new_repo and old_repo != new_repo:
            return
        for key in ("prev_task_id", "fix_round", "issue", "issue_number",
                    "issue_title", "issue_body", "issue_url", "repo",
                    "implementer_agent", "reviewer_agent", "no_tester", "base_branch",
                    "lineage_root_task_id", "coordinator_managed", "coordinator_generation",
                    "risk_declaration", "risk_tier_source"):
            if key == "no_tester" and survivor["status"] == "completed":
                continue  # A completed approval may already have started a tester.
            if context.get(key) is None and blocked_ctx.get(key) is not None:
                context[key] = blocked_ctx[key]
        rounds = [round_ for round_ in (context.get("fix_round"),
                                         blocked_ctx.get("fix_round"))
                  if type(round_) is int and round_ >= 0]
        if rounds:
            context["fix_round"] = max(rounds)
        tiers = [tier for tier in (context.get("risk_tier"), blocked_ctx.get("risk_tier"))
                 if type(tier) is int and 0 <= tier <= 3]
        if tiers:
            context["risk_tier"] = max(tiers)
        context["duplicate_review_lineage_from"] = blocked.task_id
        branch = survivor["branch"]
        base = context.get("base_branch") or os.getenv("AGENT_CREW_MAIN_BRANCH") or "main"
        if blocked.branch and (not branch or branch == base):
            context["cascade_branch"] = blocked.branch
        conn.execute(
            "UPDATE tasks SET context=? WHERE task_id=?",
            (json.dumps(context), survivor_id),
        )

    @staticmethod
    def _insert_work_intent_on(conn, intent: dict, task_id: Optional[str], now: float, *,
                               blocked: bool = False) -> None:
        op_id = intent["external_operation_id"]
        slo = float(intent["execution_slo_s"])
        blocker = ({"blocker_type": "human_gate", "reason": "owner approval required",
                    "unblock_action": "approve the task admission gate",
                    "owner": intent["coordinator_identity"], "next_check_at": now + slo}
                   if blocked else None)
        conn.execute(
            "INSERT INTO work_intents (external_operation_id, project, repo, issue, "
            "target_repo, target_issue, "
            "received_at, admitted_at, task_ids, coordinator_identity, "
            "coordinator_session, priority, risk_tier, state, blocker, last_progress_at, "
            "execution_slo_s, next_check_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (op_id, intent["project"], intent["repo"], intent.get("issue"),
             intent.get("target_repo"), intent.get("target_issue"), now, now,
             json.dumps([task_id] if task_id else []), intent["coordinator_identity"],
             intent["coordinator_session"], int(intent["priority"]),
             int(intent["risk_tier"]), "BLOCKED" if blocked else "BOUND" if task_id else "ADMITTED",
             json.dumps(blocker) if blocker else None, now,
             slo, now + slo if blocked or not task_id else None))

    @staticmethod
    def _current_work_intent_on(conn, task_id: str) -> Optional[str]:
        """The intent ``task_id`` is bound to now; ``None`` if it never had one.

        Raises when an explicit unbind removed it: work that continues such a
        task has no admission, unlike work that never belonged to an intent.
        """
        row = conn.execute("SELECT context FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        if row is None:
            raise WorkIntentBindingError("work_intent_missing", "predecessor task does not exist")
        op_id = TaskQueue._row_context(row).get("external_operation_id")
        if isinstance(op_id, str) and op_id:
            return op_id
        # The key range covers every "work-intent:<id>" row through the index.
        unbound = conn.execute(
            "SELECT json_extract(fields, '$.external_operation_id') AS op_id "
            "FROM task_exec_events WHERE task_id >= 'work-intent:' AND task_id < 'work-intent;' "
            "AND event='work_intent_unbound' AND EXISTS (SELECT 1 FROM "
            "json_each(fields, '$.task_ids') WHERE value=?) ORDER BY event_id DESC LIMIT 1",
            (task_id,)).fetchone()
        if unbound is not None:
            raise WorkIntentBindingError("work_intent_missing",
                                         "predecessor was unbound from its work intent",
                                         unbound["op_id"])
        return None

    @staticmethod
    def _bind_work_intent_on(conn, op_id: str, task_id: str, now: float, *,
                             project: Optional[str] = None) -> None:
        row = conn.execute("SELECT task_ids, state, project FROM work_intents WHERE external_operation_id=?",
                           (op_id,)).fetchone()
        if row is None:
            raise WorkIntentBindingError("work_intent_missing", "work intent does not exist", op_id)
        if project is not None and row["project"] != project:
            raise WorkIntentBindingError("work_intent_project_mismatch",
                                         "task project differs from work intent", op_id)
        if row["state"] in ("REJECTED", "SUPERSEDED", "SUCCESS"):
            raise WorkIntentBindingError("work_intent_terminal", "work intent is terminal", op_id)
        ids = json.loads(row["task_ids"])
        if task_id not in ids:
            ids.append(task_id)
        conn.execute("UPDATE work_intents SET task_ids=?, state='BOUND', blocker=NULL, "
                     "last_progress_at=?, next_check_at=NULL WHERE external_operation_id=?",
                     (json.dumps(ids), now, op_id))

    @staticmethod
    def _bound_ancestors(by_id: dict, task_id: str) -> list:
        """Walk ``prev_task_id`` from ``task_id`` through the bound task rows.

        Stops at the first task outside the bound set or on a cycle, so a
        malformed context cannot loop.
        """
        chain, seen, current = [], set(), task_id
        while isinstance(current, str) and current in by_id and current not in seen:
            seen.add(current)
            chain.append(current)
            try:
                context = json.loads(by_id[current]["context"] or "{}")
            except (TypeError, ValueError):
                break
            current = context.get("prev_task_id") if isinstance(context, dict) else None
        return chain

    # A same-round retry cannot answer a needs_human request (#822).
    _SUPERSEDABLE_STATUSES = frozenset({"failed", "timed_out", "cancelled"})
    _UNSUCCESSFUL_BOUND_STATUSES = _SUPERSEDABLE_STATUSES | {
        "canceled", "needs_human", "blocked", "expired",
    }
    # The revision a task declares it works on (pipeline review -> test). It is
    # a compatibility check, never scope: two different test runs of one commit
    # share its SHA without being the same run (review of PR #822 at 1624758).
    _WORK_REVISION_KEYS = ("reviewed_sha", "expected_head_sha")

    @staticmethod
    def _row_context(row) -> dict:
        try:
            context = json.loads(row["context"] or "{}")
        except (TypeError, ValueError):
            return {}
        return context if isinstance(context, dict) else {}

    @staticmethod
    def _work_revision(context: dict) -> str:
        """The revision a task declares it works on, or ``""`` for none."""
        for key in TaskQueue._WORK_REVISION_KEYS:
            value = context.get(key)
            if isinstance(value, str) and value:
                return value
        return ""

    @staticmethod
    def _test_selection_identities_on(conn, task_ids: list) -> dict:
        """Persisted, dispatcher-verified test *treatment* per bound test (#278).

        ``task_attribution.effective_test_scope`` / ``test_scope_hash`` are
        written by the dispatcher from the admission receipt and the test
        policy in force (``server.py``, ``record_test_economics``); the
        request's ``context.test_scope`` is logged and ignored there (§7.2),
        so it is ignored here too (review of PR #822 at 97edc73). A task with
        no row, or NULL columns, has no identity.

        ⛔This is a *policy* fingerprint, not an executed-test identity:
          ``testing_policy.scope_fingerprint`` hashes the configuration and
          deliberately excludes the commands, so two different targeted runs
          under one policy share it (review of PR #822 at 00c959a). Nothing in
          the system persists which tests a run actually selected. It can
          therefore only *refute* a retry (different treatment => different
          work), never prove one.
        """
        if not task_ids:
            return {}
        placeholders = ",".join("?" for _ in task_ids)
        rows = conn.execute(
            f"SELECT task_id, effective_test_scope, test_scope_hash FROM task_attribution "
            f"WHERE task_id IN ({placeholders})",
            tuple(task_ids),
        ).fetchall()
        identities = {}
        for row in rows:
            scope, digest = row["effective_test_scope"], row["test_scope_hash"]
            if isinstance(scope, str) and scope and isinstance(digest, str) and digest:
                identities[row["task_id"]] = (scope, digest)
        return identities

    @staticmethod
    def _superseded_bound_tasks(by_id: dict, test_identities: dict) -> set:
        """Bound task ids whose failure is covered by a completed, trusted retry.

        A bound task in :data:`_SUPERSEDABLE_STATUSES` is superseded only by a
        completed bound task of the same ``task_type`` that the **system
        itself constructed as its retry** (#821; reviews of PR #822 at
        4afcda7, e7f639a, 1624758, 97edc73 and 00c959a): the completed task
        names the dead one -- directly or through a chain of bound successors
        -- in a system lineage key (:data:`_CEA_LINEAGE_PARENT_KEYS`:
        ``original_task_id`` from ``_auto_retry_failed_task`` and the
        owner-conflict re-admission, ``retry_of``, ``fallback_*``). HTTP
        ingress drops those keys (``_trusted_enqueue_context``), so only an
        in-process constructor can make this claim. Two compatibility checks
        can still refute the retry: the declared revision
        (:meth:`_work_revision`) must match, and where both tasks carry a
        persisted test treatment (:meth:`_test_selection_identities_on`) it
        must match too.

        Within a round a sibling run, shared parent or policy fingerprint
        cannot establish a retry. A later tested round is handled separately
        by _superseded_by_later_round (#823).
        """
        superseded = set()
        dead = {task_id: row for task_id, row in by_id.items()
                if row["status"] in TaskQueue._SUPERSEDABLE_STATUSES}
        if not dead:
            return superseded
        dead_revision = {task_id: TaskQueue._work_revision(TaskQueue._row_context(row))
                         for task_id, row in dead.items()}
        for other in by_id.values():
            if other["status"] != "completed":
                continue
            context = TaskQueue._row_context(other)
            revision = TaskQueue._work_revision(context)
            selection = test_identities.get(other["task_id"])
            # Walk the declared-parent chain through the bound rows (bounded,
            # cycle-safe) and lift every dead same-type, compatible ancestor --
            # a retry of a retry covers both rounds.
            parent, seen = _cea_lineage_parent_from_ctx(context), set()
            while (parent and parent in by_id and parent not in seen
                   and len(seen) < _CEA_LINEAGE_MAX_DEPTH):
                seen.add(parent)
                parent_row = by_id[parent]
                parent_selection = test_identities.get(parent)
                if (parent in dead and parent_row["task_type"] == other["task_type"]
                        and dead_revision[parent] == revision
                        and (parent_selection is None or selection is None
                             or parent_selection == selection)):
                    superseded.add(parent)
                parent = _cea_lineage_parent_from_ctx(TaskQueue._row_context(parent_row))
        return superseded

    @staticmethod
    def _superseded_by_later_round(by_id: dict) -> set:
        """Find stale failures covered by a later tested round of their lineage."""
        failed = [row for row in by_id.values()
                  if row["status"] in TaskQueue._UNSUCCESSFUL_BOUND_STATUSES]
        if not failed:
            return set()
        contexts = {key: TaskQueue._row_context(row) for key, row in by_id.items()}

        def lineage_root(key):
            # A hand review can become the recorded root of a fresh cascade.
            # Follow it through its bound predecessor to the original root.
            seen = set()
            while key in contexts:
                if key in seen:
                    return None
                seen.add(key)
                ctx = contexts[key]
                root = ctx.get("lineage_root_task_id")
                if isinstance(root, str) and root.strip() and root != key:
                    key = root
                    continue
                parent = ctx.get("prev_task_id")
                if not isinstance(parent, str) or parent not in contexts:
                    break
                key = parent
            return key

        latest = {}
        for key, row in by_id.items():
            if row["task_type"] != "test":
                continue
            root = lineage_root(key)
            if root and (root not in latest or row["created_at"] > latest[root]["created_at"]):
                latest[root] = row

        superseded = set()
        for row in failed:
            key = row["task_id"]
            test = latest.get(lineage_root(key))
            if (not test or test["status"] != "completed"
                    or test["created_at"] <= row["created_at"]):
                continue
            test_id = test["task_id"]
            # A sibling test off the same review or a retry of this test
            # still needs #821 provenance, even if it claims a higher round.
            previous = contexts[key].get("prev_task_id")
            if row["task_type"] == "test" and (
                    (previous and previous == contexts[test_id].get("prev_task_id"))
                    or _cea_lineage_parent_from_ctx(contexts[test_id]) == key):
                continue
            old = contexts[key].get("fix_round", 0)
            new = contexts[test_id].get("fix_round", 0)
            if type(old) is int and type(new) is int and 0 <= old < new:
                superseded.add(key)
                continue
            # A rebase can restart fix_round. Require a new completed stage
            # after the old terminal test or on the path continuing the
            # unsuccessful stage itself. Parallel siblings do not qualify.
            ancestors = TaskQueue._bound_ancestors(by_id, test_id)[1:]
            if row["task_type"] != "test" and key not in ancestors:
                continue
            if any(by_id[parent]["task_type"] in ("implement", "review")
                   and by_id[parent]["status"] == "completed"
                   and row["created_at"] < by_id[parent]["created_at"] < test["created_at"]
                   for parent in ancestors):
                superseded.add(key)
        return superseded

    @staticmethod
    def _terminalize_work_intent_on(conn, op_id: str, now: float, *,
                                    task_id: Optional[str] = None) -> bool:
        """Reconcile a bound operation and report whether it transitioned to SUCCESS.

        The invariant is: an operation is SUCCESS exactly when every bound task
        is completed or superseded and at least one is a completed test. Test is the
        pipeline's terminal role, so implement/review completion alone never
        closes the operation -- their normal successors may not be enqueued
        yet. But the test is not necessarily the *last* bound task to finish
        (review of PR #817, finding 1), so the check runs on every accepted
        result for a bound task, whatever its type.

        A completed review whose verdict is ``request_changes`` is not a
        successful bound task while it is *unresolved*: its fix successor has
        not been re-reviewed yet. It is resolved once a later bound review
        completed that descends from it through the ``prev_task_id`` chain
        **and** a completed bound implement (the fix) sits between the two
        reviews (review -> fix -> review); that later review's own verdict is
        then the one that counts. A historical request_changes therefore does
        not veto a lineage that was corrected and approved (review of PR #817
        at acff035). A re-review that descends directly from the vetoing
        review, with no completed fix in between, carries no correction and
        leaves the veto standing (review of PR #817 at 7b7f11e). SUCCESS
        itself is terminal; submit_result rejects later revisions to tasks
        belonging to a successful intent.

        A trusted retry can supersede a dead task within one round (#821).
        A later successful round can also resolve an earlier unsuccessful
        task, including a needs_human rebase (#823). Recheck only blockers
        for unsuccessful bound work, leaving other decisions and existing
        notice deadlines untouched. All reads and writes share the caller's
        transaction (result, bind or watchdog sweep).
        """
        if not isinstance(op_id, str) or not op_id:
            return False
        intent = conn.execute(
            "SELECT task_ids, state, coordinator_identity, execution_slo_s "
            "FROM work_intents WHERE external_operation_id=? AND (state='BOUND' OR "
            "(state='BLOCKED' AND CASE WHEN json_valid(blocker) THEN "
            "json_extract(blocker, '$.blocker_type') END='bound_tasks_unsuccessful'))",
            (op_id,),
        ).fetchone()
        if intent is None:
            return False
        try:
            task_ids = json.loads(intent["task_ids"] or "[]")
        except (TypeError, ValueError):
            return False
        if (not isinstance(task_ids, list) or not task_ids
                or (task_id is not None and task_id not in task_ids)):
            return False
        placeholders = ",".join("?" for _ in task_ids)
        rows = conn.execute(
            f"SELECT task_id, task_type, status, verdict, context, created_at FROM tasks "
            f"WHERE task_id IN ({placeholders})",
            tuple(task_ids),
        ).fetchall()
        # During submit_result these rows already reflect the accepted result.
        by_id = {row["task_id"]: row for row in rows}
        superseded = TaskQueue._superseded_bound_tasks(
            by_id, TaskQueue._test_selection_identities_on(conn, task_ids))
        superseded.update(TaskQueue._superseded_by_later_round(by_id))
        all_completed = (len(by_id) == len(task_ids)
                         and all(by_id[bound]["status"] == "completed" or bound in superseded
                                 for bound in task_ids))
        terminal_test_completed = any(
            row["task_type"] == "test" and row["status"] == "completed" for row in by_id.values())
        completed_reviews = [row for row in by_id.values()
                             if row["task_type"] == "review" and row["status"] == "completed"]
        resolved = set()
        for review in completed_reviews:
            # chain[0] is the review itself; every later entry is a bound
            # ancestor, nearest first. An earlier review is resolved only once a
            # completed implement has been passed on the way back to it -- that
            # is the fix the re-review actually looked at.
            corrected = False
            for ancestor in TaskQueue._bound_ancestors(by_id, review["task_id"])[1:]:
                row = by_id[ancestor]
                if row["task_type"] == "implement" and row["status"] == "completed":
                    corrected = True
                elif row["task_type"] == "review" and corrected:
                    resolved.add(ancestor)
        review_requires_fix = any(
            row["verdict"] == "request_changes" and row["task_id"] not in resolved
            for row in completed_reviews)
        succeeded = all_completed and terminal_test_completed and not review_requires_fix
        if succeeded:
            reason = "all bound tasks completed; terminal test completed"
            if superseded:
                reason = ("all bound tasks completed or superseded by a retry or later round "
                          f"({', '.join(sorted(superseded))}); terminal test completed")
            conn.execute(
                "UPDATE work_intents SET state='SUCCESS', blocker=NULL, "
                "decision_reason=?, decision_authority=?, last_progress_at=?, "
                "next_check_at=NULL WHERE external_operation_id=? AND state=?",
                (reason, "agent_crew:task_result", now, op_id, intent["state"]),
            )
            return True
        if intent["state"] == "BOUND":
            # #823: a bound operation must not disappear into a permanent
            # BOUND state after every active task has ended unsuccessfully.
            # Superseded dead rounds are ignored. Completed-but-nonterminal stages
            # (for example request_changes awaiting its fix) also stay BOUND.
            active = {row["task_id"] for row in by_id.values()
                      if row["status"] in ("pending", "in_progress")}
            unsuccessful = {
                row["task_id"]: row["status"] for row in by_id.values()
                if row["task_id"] not in superseded
                and row["status"] in TaskQueue._UNSUCCESSFUL_BOUND_STATUSES
            }
            if unsuccessful and not active:
                statuses = ", ".join(
                    f"{bound}={unsuccessful[bound]}" for bound in sorted(unsuccessful))
                next_check_at = now + float(intent["execution_slo_s"])
                blocker = {
                    "blocker_type": "bound_tasks_unsuccessful",
                    "reason": f"all active bound work ended; {statuses}",
                    "unblock_action": "retry/bind a successor task or reject the operation",
                    "owner": intent["coordinator_identity"],
                    "next_check_at": next_check_at,
                }
                conn.execute(
                    "UPDATE work_intents SET state='BLOCKED', blocker=?, "
                    "decision_reason=?, decision_authority=?, last_progress_at=?, "
                    "next_check_at=? "
                    "WHERE external_operation_id=? AND state='BOUND'",
                    (json.dumps(blocker), blocker["reason"],
                     "agent_crew:task_result", now, next_check_at, op_id),
                )

        return False

    def admit_work_intent(self, intent: dict) -> dict:
        """Deduplicate an external operation; optional first task shares enqueue's txn."""
        op_id = intent["external_operation_id"]
        has_target_repo = "target_repo" in intent
        has_target_issue = "target_issue" in intent
        if (has_target_repo != has_target_issue or
                (has_target_repo and (
                    not isinstance(intent["target_repo"], str) or
                    not intent["target_repo"].strip() or
                    isinstance(intent["target_issue"], bool) or
                    not isinstance(intent["target_issue"], int) or
                    intent["target_issue"] <= 0))):
            raise ValueError("target_repo and target_issue must be a nonempty repo and positive integer issue")
        existing = self.get_work_intent(op_id)
        if has_target_repo and intent.get("task") is not None:
            if existing is not None and existing["task_ids"]:
                if (existing["target_repo"] is not None
                        and (existing["target_repo"], existing["target_issue"]) != (
                            intent["target_repo"], intent["target_issue"])):
                    raise WorkIntentTargetConflict("work intent target conflicts with existing target")
                return existing
            raise ValueError("target requires a task-less work intent")
        if existing is not None:
            if not has_target_repo:
                return existing
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT project, repo, issue, coordinator_identity, state, task_ids, "
                    "target_repo, target_issue FROM work_intents WHERE external_operation_id=?",
                    (op_id,),
                ).fetchone()
                if row["target_repo"] is not None:
                    if (row["target_repo"], row["target_issue"]) != (
                            intent["target_repo"], intent["target_issue"]):
                        raise WorkIntentTargetConflict("work intent target conflicts with existing target")
                elif (not json.loads(row["task_ids"])
                      and row["state"] not in ("SUCCESS", "REJECTED", "SUPERSEDED")
                      and all(intent.get(key) == row[key] for key in (
                          "project", "repo", "issue", "coordinator_identity"))):
                    now = time.time()
                    conn.execute("UPDATE work_intents SET target_repo=?, target_issue=? "
                                 "WHERE external_operation_id=?",
                                 (intent["target_repo"], intent["target_issue"], op_id))
                    self._append_exec_event_on(
                        conn, "work-intent:" + op_id, "work_intent_target_set", now,
                        target_repo=intent["target_repo"], target_issue=intent["target_issue"])
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
            return self.get_work_intent(op_id)
        task_data = intent.get("task")
        if task_data is not None:
            task = TaskRequest(**task_data)
            ctx = task.context if isinstance(task.context, dict) else {}
            for key, expected in (("issue", intent["issue"]), ("risk_tier", intent["risk_tier"]),
                                  ("repo", intent["repo"])):
                if key in ctx and ctx[key] != expected:
                    raise ValueError(f"task {key} differs from work intent")
            task.context = {**ctx, "issue": intent["issue"], "risk_tier": intent["risk_tier"],
                            "repo": intent["repo"], "external_operation_id": op_id}
            task.priority = int(intent["priority"])
            if task.project != intent["project"]:
                raise ValueError("task project differs from work intent")
            try:
                self.enqueue(task, ingress="http.tasks", _work_intent=intent)
            except sqlite3.IntegrityError:
                existing = self.get_work_intent(op_id)
                if existing is None:
                    raise
                return self.admit_work_intent(intent)
        else:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                self._insert_work_intent_on(conn, intent, None, time.time())
                conn.commit()
            except sqlite3.IntegrityError:
                conn.rollback()
                if self.get_work_intent(op_id) is None:
                    raise
                return self.admit_work_intent(intent)
            finally:
                conn.close()
        return self.get_work_intent(op_id)

    def get_work_intent(self, op_id: str) -> Optional[dict]:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM work_intents WHERE external_operation_id=?",
                               (op_id,)).fetchone()
            if row is None:
                return None
            result = dict(row)
            result["task_ids"] = json.loads(result["task_ids"])
            result["blocker"] = json.loads(result["blocker"]) if result["blocker"] else None
            result["escalated"] = result["escalated_at"] is not None
            return result
        finally:
            conn.close()

    def list_work_intents(self, state: Optional[str] = None) -> list[dict]:
        conn = self._connect()
        try:
            ids = [r[0] for r in conn.execute(
                "SELECT external_operation_id FROM work_intents WHERE (? IS NULL OR state=?) "
                "ORDER BY received_at, external_operation_id", (state, state)).fetchall()]
        finally:
            conn.close()
        return [self.get_work_intent(op_id) for op_id in ids]

    def work_intent_counts(self) -> dict[str, int]:
        conn = self._connect()
        try:
            counts = {r[0]: r[1] for r in conn.execute(
                "SELECT state, COUNT(*) FROM work_intents GROUP BY state").fetchall()}
            counts["EXECUTION_STALLED_ESCALATED"] = conn.execute(
                "SELECT COUNT(*) FROM work_intents WHERE state='EXECUTION_STALLED' "
                "AND escalated_at IS NOT NULL").fetchone()[0]
            return counts
        finally:
            conn.close()

    @staticmethod
    def _bind_eligibility(intent, task, context: dict, op_id: str) -> tuple:
        """Target, risk-tier and causal checks shared by bind and rebind (#1415).

        Returns the task's (repo, issue, risk_tier) as they will be bound.
        """
        issue = context.get("issue", intent["issue"])
        repo = context.get("repo", intent["repo"])
        same_issue = issue == intent["issue"] and repo == intent["repo"]
        target = (intent["target_repo"] is not None
                  and context.get("repo") == intent["target_repo"]
                  and context.get("issue") == intent["target_issue"]
                  and isinstance(context.get("issue"), int)
                  and not isinstance(context.get("issue"), bool))
        if not same_issue and not target:
            if (intent["target_repo"] is not None
                    and issue == intent["target_issue"]
                    and repo != intent["target_repo"]):
                raise ValueError("task repo differs from work intent")
            if repo != intent["repo"] and repo != intent["target_repo"]:
                raise ValueError("task repo differs from work intent")
            raise ValueError("task issue differs from work intent")
        task_tier = context.get("risk_tier", intent["risk_tier"])
        if (isinstance(task_tier, bool) or not isinstance(task_tier, int)
                or not 0 <= task_tier <= 3 or task_tier > intent["risk_tier"]):
            raise ValueError("task risk_tier exceeds work intent ceiling or is invalid")
        if (task["status"] == "completed"
                and task["created_at"] < intent["received_at"]
                and context.get("external_operation_id") != op_id):
            raise ValueError("completed task predates work intent without causal provenance")
        return repo, issue, task_tier

    def bind_work_intent(self, op_id: str, task_id: str) -> dict:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            task = conn.execute("SELECT context, project, status, created_at "
                                "FROM tasks WHERE task_id=?",
                                (task_id,)).fetchone()
            intent = conn.execute("SELECT project, repo, issue, risk_tier, target_repo, "
                                  "target_issue, received_at FROM work_intents "
                                  "WHERE external_operation_id=?",
                                  (op_id,)).fetchone()
            if task is None or intent is None:
                raise KeyError("task or work intent not found")
            if task["project"] != intent["project"]:
                raise ValueError("task project differs from work intent")
            context = json.loads(task["context"] or "{}")
            if context.get("external_operation_id") not in (None, op_id):
                raise ValueError("task already bound to another work intent")
            repo, issue, task_tier = self._bind_eligibility(intent, task, context, op_id)
            if task["status"] not in ("pending", "in_progress", "completed"):
                raise ValueError(f"task is not active: {task['status']}")
            context["repo"] = repo
            context["issue"] = issue
            context["risk_tier"] = task_tier
            context["external_operation_id"] = op_id
            conn.execute("UPDATE tasks SET context=? WHERE task_id=?",
                         (json.dumps(context), task_id))
            now = time.time()
            self._bind_work_intent_on(conn, op_id, task_id, now,
                                      project=task["project"])
            # A directive may be bound after its pipeline has already run.
            # Recover only the existing same-project prev_task_id descendants;
            # an ineligible task stops propagation through its branch.
            children = {}
            for row in conn.execute(
                    "SELECT task_id, context, status, created_at FROM tasks "
                    "WHERE project=? ORDER BY created_at, task_id",
                    (task["project"],)).fetchall():
                child_context = self._row_context(row)
                parent = child_context.get("prev_task_id")
                if isinstance(parent, str) and parent:
                    children.setdefault(parent, []).append((row, child_context))
            ancestors, seen = [task_id], {task_id}
            for parent in ancestors:
                for child, child_context in children.get(parent, ()):
                    child_id = child["task_id"]
                    if child_id in seen:
                        continue
                    seen.add(child_id)
                    if child_context.get("external_operation_id") not in (None, op_id):
                        continue
                    if child["created_at"] < intent["received_at"]:
                        continue
                    child_issue = child_context.get("issue", intent["issue"])
                    child_repo = child_context.get("repo", intent["repo"])
                    child_same_issue = (child_issue == intent["issue"]
                                        and child_repo == intent["repo"])
                    child_target = (intent["target_repo"] is not None
                                    and child_context.get("repo") == intent["target_repo"]
                                    and child_context.get("issue") == intent["target_issue"]
                                    and isinstance(child_context.get("issue"), int)
                                    and not isinstance(child_context.get("issue"), bool))
                    child_tier = child_context.get("risk_tier", intent["risk_tier"])
                    if (not child_same_issue and not child_target
                            or isinstance(child_tier, bool)
                            or not isinstance(child_tier, int)
                            or not 0 <= child_tier <= 3
                            or child_tier > intent["risk_tier"]):
                        continue
                    child_context.update(repo=child_repo, issue=child_issue,
                                         risk_tier=child_tier,
                                         external_operation_id=op_id)
                    conn.execute("UPDATE tasks SET context=? WHERE task_id=?",
                                 (json.dumps(child_context), child_id))
                    self._bind_work_intent_on(conn, op_id, child_id, now,
                                              project=task["project"])
                    ancestors.append(child_id)
            self._terminalize_work_intent_on(conn, op_id, now, task_id=task_id)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        return self.get_work_intent(op_id)

    def decide_work_intent(self, op_id: str, state: str, *, blocker: Optional[dict] = None,
                           reason: str = "", authority: str = "") -> dict:
        if state not in ("BLOCKED", "SUPERSEDED", "REJECTED"):
            raise ValueError("invalid work intent decision")
        if state == "BLOCKED":
            required = ("blocker_type", "reason", "unblock_action", "owner", "next_check_at")
            if not isinstance(blocker, dict) or any(blocker.get(k) in (None, "") for k in required):
                raise ValueError("blocker_type, reason, unblock_action, owner, next_check_at required")
            if (any(not isinstance(blocker[k], str) or not blocker[k].strip()
                    for k in required[:-1])
                    or isinstance(blocker["next_check_at"], bool)
                    or not isinstance(blocker["next_check_at"], (int, float))
                    or not math.isfinite(blocker["next_check_at"])):
                raise ValueError("blocker fields must have text and a finite next_check_at")
        elif not reason or not authority:
            raise ValueError("reason and authority required")
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT state FROM work_intents WHERE external_operation_id=?",
                               (op_id,)).fetchone()
            if row is None:
                raise KeyError(op_id)
            if row["state"] == "SUCCESS":
                raise ValueError("work intent already terminal")
            if row["state"] in ("REJECTED", "SUPERSEDED") and row["state"] != state:
                raise ValueError("work intent already terminal")
            conn.execute("UPDATE work_intents SET state=?, blocker=?, decision_reason=?, "
                         "decision_authority=?, next_check_at=?, last_progress_at=? "
                         "WHERE external_operation_id=?",
                         (state, json.dumps(blocker) if blocker else None, reason or None,
                          authority or None, blocker["next_check_at"] if blocker else None,
                          time.time(), op_id))
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        return self.get_work_intent(op_id)

    def unbind_work_intent(self, op_id: str, task_ids: list, *, reason: str,
                           authority: str, rebind_to: Optional[str] = None) -> dict:
        """Remove stale task ids from an intent, optionally moving them (#1415).

        Bind is append-only, and the lineage gate reads intents in every
        state, so a root left behind by a closed PR blocks every later
        admission for the intent. Only the binding data changes: the intent's
        ``task_ids`` and each moved task's ``external_operation_id``. Every
        refusal leaves both intents untouched (one transaction).
        """
        if (not isinstance(task_ids, list) or not task_ids
                or any(not isinstance(t, str) or not t for t in task_ids)):
            raise TypeError("task_ids must be a nonempty list of task ids")
        if any(not isinstance(v, str) or not v.strip() for v in (reason, authority)):
            raise TypeError("reason and authority must be nonblank strings")
        if rebind_to is not None and (not isinstance(rebind_to, str) or not rebind_to.strip()):
            raise TypeError("rebind_to must be a work intent id")
        if rebind_to == op_id:
            raise ValueError("rebind_to must differ from the source work intent")
        removed = list(dict.fromkeys(task_ids))
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            intent = conn.execute("SELECT task_ids, project, state, blocker FROM work_intents "
                                  "WHERE external_operation_id=?", (op_id,)).fetchone()
            if intent is None:
                raise KeyError("work intent not found")
            target = None
            if rebind_to is not None:
                target = conn.execute(
                    "SELECT project, repo, issue, risk_tier, target_repo, target_issue, "
                    "received_at FROM work_intents WHERE external_operation_id=?",
                    (rebind_to,)).fetchone()
                if target is None:
                    raise KeyError("rebind_to work intent not found")
                if target["project"] != intent["project"]:
                    raise ValueError("rebind_to work intent belongs to another project")
            before = json.loads(intent["task_ids"])
            unbound = [t for t in removed if t not in before]
            if unbound:
                raise ValueError(f"task not bound to this work intent: {', '.join(unbound)}")
            after = [t for t in before if t not in removed]
            if not after:
                raise ValueError("unbind would leave the work intent with no task ids")
            # A live descendant still bound here would keep running under an
            # intent whose root no longer explains it. Every lineage link the
            # gate follows counts, not only prev_task_id: an auto-retry carries
            # retry_of/original_task_id and no prev_task_id.
            children = {}
            for row in conn.execute("SELECT task_id, status, context FROM tasks "
                                    "WHERE project=?", (intent["project"],)).fetchall():
                row_context = self._row_context(row)
                for parent in {row_context.get(key) for key in _LINEAGE_LINK_KEYS}:
                    if isinstance(parent, str) and parent and parent != row["task_id"]:
                        children.setdefault(parent, []).append(row)
            remaining = set(after)
            frontier, seen = list(removed), set(removed)
            for parent in frontier:
                for child in children.get(parent, ()):
                    if child["task_id"] in seen:
                        continue
                    seen.add(child["task_id"])
                    if (child["task_id"] in remaining
                            and child["status"] not in TERMINAL_TASK_STATUSES):
                        raise ValueError(
                            f"{parent} has a live descendant still bound: "
                            f"{child['task_id']} ({child['status']})")
                    frontier.append(child["task_id"])
            now = time.time()
            conn.execute("UPDATE work_intents SET task_ids=?, last_progress_at=? "
                         "WHERE external_operation_id=?", (json.dumps(after), now, op_id))
            for task_id in removed:
                row = conn.execute("SELECT context, project, status, created_at FROM tasks "
                                   "WHERE task_id=?", (task_id,)).fetchone()
                context = self._row_context(row) if row is not None else {}
                owned = context.get("external_operation_id") in (None, op_id)
                if rebind_to is not None:
                    # Rebind is a bind: it must pass the same target, tier and
                    # causal checks, and never moves a row it cannot account for.
                    if row is None:
                        raise ValueError(f"cannot rebind {task_id}: task not found")
                    if not owned:
                        raise ValueError(f"cannot rebind {task_id}: task is bound to "
                                         "another work intent")
                    if row["project"] != target["project"]:
                        raise ValueError(f"cannot rebind {task_id}: task project differs "
                                         "from work intent")
                    try:
                        repo, issue, tier = self._bind_eligibility(
                            target, row, context, rebind_to)
                    except ValueError as exc:
                        raise ValueError(f"cannot rebind {task_id}: {exc}") from exc
                    context.update(repo=repo, issue=issue, risk_tier=tier,
                                   external_operation_id=rebind_to)
                elif row is None or not owned:
                    continue
                else:
                    context.pop("external_operation_id", None)
                conn.execute("UPDATE tasks SET context=? WHERE task_id=?",
                             (json.dumps(context), task_id))
            target_before = target_after = None
            if rebind_to is not None:
                target_before = json.loads(conn.execute(
                    "SELECT task_ids FROM work_intents WHERE external_operation_id=?",
                    (rebind_to,)).fetchone()["task_ids"])
                for task_id in removed:
                    self._bind_work_intent_on(conn, rebind_to, task_id, now,
                                              project=intent["project"])
                target_after = json.loads(conn.execute(
                    "SELECT task_ids FROM work_intents WHERE external_operation_id=?",
                    (rebind_to,)).fetchone()["task_ids"])
            self._append_exec_event_on(
                conn, "work-intent:" + op_id, "work_intent_unbound", now,
                external_operation_id=op_id, authority=authority, reason=reason,
                task_ids=removed, before=before, after=after, rebind_to=rebind_to,
                rebind_before=target_before, rebind_after=target_after)
            # An automatic unsuccessful-work blocker was computed over the old
            # binding; recompute it from the remaining ids instead of leaving
            # it citing a task that is no longer bound.
            try:
                blocker = json.loads(intent["blocker"]) if intent["blocker"] else None
            except (TypeError, ValueError):
                blocker = None
            if (intent["state"] == "BLOCKED" and isinstance(blocker, dict)
                    and blocker.get("blocker_type") == "bound_tasks_unsuccessful"):
                conn.execute("UPDATE work_intents SET state='BOUND', blocker=NULL, "
                             "decision_reason=NULL, decision_authority=NULL, "
                             "next_check_at=NULL WHERE external_operation_id=?", (op_id,))
            self._terminalize_work_intent_on(conn, op_id, now)
            if rebind_to is not None:
                self._terminalize_work_intent_on(conn, rebind_to, now)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        return self.get_work_intent(op_id)

    def advance_work_intents(self, now: float) -> list[tuple[str, str]]:
        """Reconcile unsuccessful work and surface due notices on the watchdog tick."""
        notices = []
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute("SELECT external_operation_id, state, next_check_at, "
                                "execution_slo_s, escalated_at FROM work_intents "
                                "WHERE state IN ('ADMITTED', 'EXECUTION_STALLED', 'BLOCKED')").fetchall()
            for row in rows:
                op_id = row["external_operation_id"]
                # A pre-existing blocker may already have sent its one notice
                # (next_check_at=NULL). Reconcile before checking the deadline.
                if (row["state"] == "BLOCKED"
                        and self._terminalize_work_intent_on(conn, op_id, now)):
                    continue
                # Re-enter the durable notice claim after a crash between the
                # ADMITTED -> STALLED commit and notification delivery.
                if row["state"] == "EXECUTION_STALLED":
                    notices.append((op_id, "work_intent_stalled"))
                if row["next_check_at"] is None or now < row["next_check_at"]:
                    continue
                if row["state"] == "ADMITTED":
                    conn.execute("UPDATE work_intents SET state='EXECUTION_STALLED', "
                                 "last_progress_at=?, next_check_at=? WHERE external_operation_id=?",
                                 (now, now + row["execution_slo_s"], op_id))
                    notices.append((op_id, "work_intent_stalled"))
                elif row["state"] == "BLOCKED":
                    conn.execute("UPDATE work_intents SET next_check_at=NULL "
                                 "WHERE external_operation_id=?", (op_id,))
                    notices.append((op_id, "work_intent_blocked_due:" +
                                    str(row["next_check_at"])))
                elif row["escalated_at"] is None:
                    conn.execute("UPDATE work_intents SET escalated_at=?, next_check_at=NULL "
                                 "WHERE external_operation_id=?", (now, op_id))
                    self._append_exec_event_on(conn, "work-intent:" + op_id,
                                               "work_intent_escalated", now,
                                               external_operation_id=op_id)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        return notices

    @lineage_shadow.watch
    def enqueue(self, task: TaskRequest, *, ingress: Optional[str] = None,
                provenance: Optional["_CeaProvenance"] = None,
                _successor_provenance: object | None = None,
                _work_intent: Optional[dict] = None, _intent_from: str = "") -> str:
        """Admit a task and write its row — the one path every §7 adapter takes.

        ``ingress`` names the adapter from
        :data:`agent_crew.cea.adapters.INGRESSES`; it resolves to the
        provenance the receipt carries. §7's adapter is *translate →
        authenticate → engine*, and this method is the last two thirds of it:
        the caller translates its transport into a ``TaskRequest`` and says
        which ingress it is, and admission happens here, once, for everyone.

        ⛔Naming the ingress buys that ingress nothing. ``caller_provenance``
          is an audit field (§3), never an admission input, and under one uid
          identity is ``UNVERIFIED`` for all of them (P2a). What it buys is a
          receipt that can answer "where did this task come from" — which the
          old uniform ``direct`` default could not, because it labelled watch
          ingestion, retries, cascades and operator commands identically.

        ``provenance=`` remains for callers holding an enum directly (the unit
        suites, and adapters not yet in the registry). Passing neither is
        ``DIRECT``, and the static §7 test refuses that for any call site in
        the product.
        """
        task.__post_init__()  # Catch context mutations after construction.
        from agent_crew.union_tests import fill, validate as validate_constituents
        task, constituents_unread = fill(self, task)
        validate_constituents(self, task, task.context)
        if ingress is not None:
            if provenance is not None:
                raise ValueError("pass ingress or provenance, not both — the registry "
                                 "is what maps one to the other")
            provenance = _cea_adapters.provenance_of(ingress)
        provenance = provenance or _CeaProvenance.DIRECT
        # s4k: the project comes from the queue's own identity when the request
        # named none, and a request that named a different one is refused here
        # rather than admitted under a project it chose for itself.
        with self._implement_admission_lock(task):
            task, refusal = self._project_from_queue_identity(task)
            # #924b: Gemini is Athena-only. Judged against the queue's own
            # identity, never the request's project, and refused whole.
            # #1171: the agent_override of an implement task is judged with the
            # request's own task_type, which is the row being stored.
            _gemini_detail = gemini_context_refusal(self.queue_project, task.context,
                                                    task_type=task.task_type)
            if _gemini_detail is not None:
                raise RoleResolutionError(GEMINI_ATHENA_ONLY, _gemini_detail)
            # #1123: a gemini implementer_agent without its matching override
            # would be admitted for gemini and run on the default implementer.
            refuse_gemini_implementer_unbound(task.task_type, task.context)
            if ingress is not None and isinstance(task.context, dict) and "risk_tier" in task.context:
                validate_http_root_risk(task.context)
            context = self._trusted_enqueue_context(
                task, successor_provenance=_successor_provenance)
            # Product producers name their ingress. Bare enqueue() remains the
            # legacy test/fixture API; every production adapter is checked.
            if ingress is not None:
                validate_http_root_risk(context)
                validate_local_inputs(context)
                _pin_refusal = provider_pin_refusal(task.task_type, context)
                if _pin_refusal is not None:
                    raise ValueError(_pin_refusal)
            if _successor_provenance is _CEA_SYSTEM_SUCCESSOR_PROVENANCE:
                if (ingress == "cascade.fix" and context.get("artifact_kind") != "rebase"
                        and (type(context.get("fix_round")) is not int
                             or context["fix_round"] < 1)):
                    raise ValueError("fix successor requires fix_round")
                if ingress == "retry.failed_task" and not (
                        isinstance(context.get("retry_of"), str)
                        and context["retry_of"].strip()):
                    raise ValueError("retry successor requires retry_of")
            # The row column and legacy context consumers must see the same
            # PR. Accept either input spelling, then use one normalized value
            # for admission, duplicate detection, and persistence.
            field_pr = _normalize_pr_number(task.pr_number)
            context_pr = _normalize_pr_number(context.get("pr_number"))
            if field_pr is not None and context_pr is not None and field_pr != context_pr:
                raise ValueError("task pr_number differs from context.pr_number")
            canonical_pr = field_pr if field_pr is not None else context_pr
            if canonical_pr is not None:
                context["pr_number"] = canonical_pr
            # A verified HTTP parent can supply lineage metadata after the
            # public boundary has validated this request's own risk fields.
            # A claimed prev_task_id alone does not waive that boundary.
            if ingress == "http.tasks":
                parent_id = context.get("prev_task_id")
                parent = self.get_task(parent_id, compact=True) if isinstance(parent_id, str) and parent_id else None
                if parent is not None and parent.task_id != task.task_id:
                    seen = {task.task_id}
                    while parent.task_id not in seen:
                        seen.add(parent.task_id)
                        previous = parent.context.get("prev_task_id") if isinstance(parent.context, dict) else None
                        ancestor = self.get_task(previous, compact=True) if isinstance(previous, str) and previous else None
                        if ancestor is None:
                            break
                        parent = ancestor
                    root_context = parent.context if isinstance(parent.context, dict) else {}
                    root_tier = root_context.get("risk_tier")
                    if (isinstance(root_tier, int) and not isinstance(root_tier, bool)
                            and 0 <= root_tier <= 3):
                        if context.get("risk_tier") != root_tier:
                            raise InvalidRiskTierError(
                                "successor context.risk_tier must equal the root risk tier")
                        context["risk_tier"] = root_tier
                    if isinstance(root_context.get("risk_declaration"), dict):
                        context["risk_declaration"] = root_context["risk_declaration"]
            if refusal is None and task.task_type == "implement":
                cap = self._max_open_implement()
                extra_grant = context.get("technical_extra_round")
                crew_extra = (ingress == "cascade.fix" and isinstance(extra_grant, dict)
                              and extra_grant.get("issued_by") == "crew")
                is_system_successor = (
                    not crew_extra
                    and _successor_provenance is _CEA_SYSTEM_SUCCESSOR_PROVENANCE
                    and (_cea_is_lineage_successor(task, context)
                         or (ingress == "cascade.fix" and context.get("fix_round") is not None
                             and context.get("prev_task_id")))
                )
                if cap is not None and not is_system_successor:
                    existing = self._open_implement_task_id(task.project, cap)
                    if existing and context.get("allow_parallel_implement") is not True:
                        refusal = (
                            self.IMPLEMENT_SLOT_BUSY,
                            f"Project {task.project!r} already has {cap} open implement "
                            f"task(s); open task_id={existing!r}",
                        )
            if refusal is None:
                # A retry/fallback successor is the same intent as its parent
                # (P4), so it goes through the engine's retry re-admission rather
                # than opening a second lineage for one piece of work.
                auth = self.authorize_task(
                    task, context=context, provenance=provenance,
                    retry=(
                        _successor_provenance is _CEA_SYSTEM_SUCCESSOR_PROVENANCE
                        and _cea_is_lineage_successor(task, context or {})
                    ))
            else:
                auth = self._refuse_admission(task, context=context, provenance=provenance,
                                              code=refusal[0], text=refusal[1])
            capacity_predecessor = ""
            if (_successor_provenance is _CEA_SYSTEM_SUCCESSOR_PROVENANCE
                    and ingress == "retry.failed_task"
                    and context.get("push_refusal_reason") == "codex_capacity"
                    and context.get("provider_capacity_root")):
                capacity_predecessor = str(context.get("original_task_id") or "")
            admitted_id = self.enqueue_with_receipt(
                task, auth.receipt, context=context,
                _capacity_predecessor=capacity_predecessor,
                _successor_provenance=_successor_provenance,
                _work_intent=_work_intent, _intent_from=_intent_from)
            if constituents_unread:
                self.record_exec_event(admitted_id, "constituents_unread",
                                       pr=task.pr_number or task.context.get("pr_number"))
            # The promotion denominator is natural, admitted project ingress.
            # Cascades/retries, lineage children, and even shadow-admitted
            # project refusals must not count toward that floor.
            natural_ingress = (
                refusal is None and _successor_provenance is None
                and not context.get("prev_task_id")
                and not context.get("original_task_id")
                and provenance not in {
                    _CeaProvenance.CASCADE, _CeaProvenance.RETRY,
                    _CeaProvenance.WATCHDOG,
                }
            )
            if natural_ingress:
                try:
                    _shadow_decision_log.record_ingress_decision(task.description, task.project)
                except Exception:
                    logging.getLogger(__name__).warning(
                        "ADR-004 shadow logger failed", exc_info=True)
            return admitted_id

    def _refuse_admission(self, task: TaskRequest, *, context: Optional[dict],
                          provenance: "_CeaProvenance", code: str, text: str):
        """Mint the P2 audit row for a refusal the *queue* found (s4k).

        The engine cannot find this one: which project a queue is belongs to
        ``state.json``, not to the intent. So the queue decides and the engine
        records, which keeps the invariant that every admission — allowed or
        refused — leaves exactly one receipt, written by the one component that
        signs them.

        ⛔The receipt names :attr:`declared_project`, not the project the
          request asked for. The audit row belongs to the queue that refused;
          keying it to the requested project would file the evidence of a
          cross-project attempt under the project it was aimed at, where the
          queue that refused it would never find it. The requested name is not
          lost — it is in ``reason.text`` and on the row's own ``project``
          column.
        """
        scope = self._admission_project(task)
        engine = self.cea_engine(scope)
        if not hasattr(engine, "refuse"):
            # A socket client speaks `authorize`, not this. A BLOCK needs no
            # policy input and no remote judgement — it is already decided — so
            # mint it in-process against the same config, where the receipt
            # lands in the store `enqueue_with_receipt` reads it back from.
            from agent_crew.cea.engine import AuthorizationEngine as _CeaEngine
            engine = _CeaEngine(config=self.cea_config(scope))
        scoped = _with_project(task, self.declared_project or task.project)
        intent = intent_for_task(scoped, context=context, queue_identity=scope)
        caller = _cea_in_process_caller(provenance)
        conn = self._connect()
        try:
            auth = engine.refuse(conn, intent, caller, code=code, text=text)
            conn.commit()
        finally:
            conn.close()
        return auth

    # ── the receipt side of a task row ────────────────────────────────

    @staticmethod
    def _cea_transition_in_txn(conn, engine, receipt_id: Optional[str], state: str,
                               *, note: Optional[str] = None,
                               mutate: Optional[dict] = None) -> Optional[dict]:
        """Return the appended lifecycle revision, or None on recording failure.

        Corrective admission requires the returned revision for its index.
        For ordinary work this stays best-effort by design: a lifecycle row
        that cannot be written must not roll back work the validator already
        approved, and an engine reached over a socket keeps its receipts in its
        own store, where this process cannot append at all. The refusal path is
        the gate above, never a failure to record history.
        """
        if not receipt_id or not hasattr(engine, "transition"):
            return
        try:
            return engine.transition(conn, receipt_id, state, note=note, mutate=mutate)
        except sqlite3.OperationalError as exc:
            if str(exc) != "no such table: authorization_receipts":
                raise
            logger.warning("cea: receipt %s could not be moved to %s", receipt_id, state,
                           exc_info=True)
        except Exception:
            logger.warning("cea: receipt %s could not be moved to %s", receipt_id, state,
                           exc_info=True)

    def _cea_receipt_for_task_on(self, conn, task_id: str) -> tuple[Optional[str], Optional[dict]]:
        """``(receipt_id, receipt)`` for a task row, reading the receipt store.

        ``(None, None)`` for a row written before step 2c: those rows have no
        receipt and there is no honest substitute, so each call site decides what
        to do about it rather than being handed a fabricated one.
        """
        row = conn.execute("SELECT receipt_id FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
        receipt_id = (row["receipt_id"] if row is not None else None) or None
        if not receipt_id:
            return None, None
        try:
            return receipt_id, _cea_store.current_receipt(conn, receipt_id)
        except sqlite3.OperationalError as exc:
            if str(exc) != "no such table: authorization_receipts":
                raise
            # Apply the same legacy/no-receipt policy as an empty store.
            # Indexed corrective admissions cannot take this path.
            design_route_binding(conn, task_id)
            return receipt_id, None

    def _begin_result_write(self, conn, task_id: str):
        """Fetch provider inputs without a writer, then pin their exact receipt.

        The provider may use a socket or another connection. A concurrent
        start, revocation or new attempt invalidates its answer. The nonce,
        task status and STOP are still read inside the result transaction.
        """
        for _ in range(_ADMISSION_SNAPSHOT_ATTEMPTS):
            observed = self._cea_receipt_for_task_on(conn, task_id)
            receipt = observed[1]
            current = None
            if receipt is not None and self.cea_config_for_receipt(receipt).recording:
                try:
                    current = _cea_callsites.current_inputs(self.cea_engine(), receipt)
                except Exception as exc:
                    # Only surface provider errors if the result reaches the
                    # gate. Late evidence still has its own 409 contract.
                    current = exc
            conn.execute("BEGIN IMMEDIATE")
            locked = self._cea_receipt_for_task_on(conn, task_id)
            if observed == locked:
                return locked[0], locked[1], current
            conn.rollback()
        raise sqlite3.OperationalError("database is locked: result receipt changed")

    def _cea_result_gate_on(self, conn, receipt: dict, *, nonce: Optional[str],
                            presenter: Optional[str], config, current):
        """Read the RESULT gate without consuming a nonce or moving a receipt."""
        if not config.recording:
            return _cea_callsites.gate_off(_cea_validator.ValidationPoint.RESULT, receipt)
        if isinstance(current, Exception):
            raise current
        nrow = _cea_store.nonce_row(conn, nonce) if nonce else None
        return _cea_callsites.gate_result(
            receipt, nonce=nonce, presenter=presenter,
            current=replace(
                current, presenter=presenter,
                nonce_unused=(None if nrow is None else nrow.get("used_at") is None),
                nonce_consumed_by=(None if nrow is None else nrow.get("used_by")),
                nonce_attempt=(None if nrow is None else nrow.get("attempt"))),
            config=config)

    #: The receipt field J7 writes when the admitted review/test contract
    #: reduces a tester's scope. Read at dispatch, never written there.
    CEA_J7_TEST_SCOPE_KEY = "j7_test_scope"
    CEA_J7_TEST_SCOPE_SOURCE_KEY = "j7_test_scope_source"

    def cea_admitted_test_scope(self, task_id: str) -> Optional[dict]:
        """The test-scope reduction the task's **admission receipt** carries, or ``None``.

        §7.2 / invariant 7: J7 ``review_test_matrix``, read once at admission, is
        the only review/test decision, and no ingress may reduce it. So a
        reduced scope is honoured only when the receipt says so — the request's
        ``context.test_scope`` is an ingress claim and does not count.

        ``None`` means "no reduction admitted": no receipt row, a receipt with no
        J7 scope field, or one that names anything but ``targeted``. Each of
        those keeps full scope; none is an error.
        """
        conn = self._connect()
        try:
            _, receipt = self._cea_receipt_for_task_on(conn, task_id)
        except Exception:
            logger.warning("cea: receipt lookup for test scope failed task=%s", task_id,
                           exc_info=True)
            return None
        finally:
            conn.close()
        if not isinstance(receipt, dict):
            return None
        extra = receipt.get("extra") if isinstance(receipt.get("extra"), dict) else {}
        if extra.get(self.CEA_J7_TEST_SCOPE_KEY) != "targeted":
            return None
        source = str(extra.get(self.CEA_J7_TEST_SCOPE_SOURCE_KEY) or "j7").strip() or "j7"
        return {"test_scope": "targeted", "source_kind": source,
                "receipt_id": receipt.get("receipt_id")}

    @staticmethod
    def patch_context_in_txn(conn, task_id: str, extra: dict) -> None:
        """Merge keys into a row's context inside the caller's transaction.

        :meth:`patch_context` opens its own connection, which would deadlock
        against the ``BEGIN IMMEDIATE`` the result path already holds.
        """
        row = conn.execute("SELECT context FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
        if row is None:
            return
        try:
            ctx = json.loads(row["context"] or "{}")
        except (TypeError, ValueError):
            ctx = {}
        ctx.update(extra)
        if TaskQueue._ROUTE_FIELDS.intersection(extra):
            TaskQueue._check_route_patch(conn, task_id, ctx)
        conn.execute("UPDATE tasks SET context = ? WHERE task_id = ?",
                     (json.dumps(ctx), task_id))

    #: The exec-event name for "a row with no receipt reached a P2 call site".
    #: One vocabulary, so ``/health`` counts the same thing the log line says.
    CEA_LEGACY_ROW_EVENT = "cea_legacy_row"

    #: The exec-event name for "this task ended but its worker was left running
    #: and we could not signal it". Carries the pid when we know one, so the
    #: process an operator has to hunt down is named in the history.
    WORKER_ORPHANED_EVENT = "worker_orphaned"

    def _cea_report_legacy_row_on(self, conn, task_id: str, *, point: str,
                                  config, at: Optional[float] = None) -> None:
        """REPORT a receipt-less row at a P2 call site: one log line, one event.

        A row admitted before step 2c has no receipt, so the gate cannot be
        asked (:meth:`_cea_receipt_for_task_on` returns ``(None, None)`` and
        stays honest about it). Under ``enforce`` claim already refuses such a
        row; under ``shadow`` it runs — and the number a deployment actually
        needs before it turns enforcement on is *how many of these are left*,
        which a log line alone cannot answer after the fact.

        So the measurement is a durable row in ``task_exec_events``, counted by
        :meth:`cea_legacy_rows` and reported at ``/health`` under
        ``cea.legacy_rows``. Recording only, in the same transaction as the
        mutation it describes but under its own SAVEPOINT: a lost audit row is a
        gap in the evidence, a raised exception here would be a changed claim.

        ⛔The mode recorded is the **process-wide** one. There is no receipt, so
          there is no signed project to key a per-project override off, and
          trusting the row's own ``project`` column for that would let a caller
          pick which rollout mode applies to it — the one thing
          :meth:`cea_config_for_receipt` exists to prevent.
        """
        ts = time.time() if at is None else at
        logger.warning(
            "cea: REPORT legacy-row task_id=%s point=%s mode=%s enforced=%s — "
            "no receipt (admitted before step 2c); enforce refuses, shadow counts",
            task_id, point, config.mode, config.enforcing)
        try:
            conn.execute("SAVEPOINT cea_legacy_report")
            self._append_exec_event_on(
                conn, task_id, self.CEA_LEGACY_ROW_EVENT, ts, point=point,
                mode=config.mode, enforced=config.enforcing, reason="NO_RECEIPT")
            conn.execute("RELEASE SAVEPOINT cea_legacy_report")
        except Exception:
            logger.exception("cea: legacy-row report failed task_id=%s point=%s",
                             task_id, point)
            with contextlib.suppress(Exception):
                conn.execute("ROLLBACK TO SAVEPOINT cea_legacy_report")
                conn.execute("RELEASE SAVEPOINT cea_legacy_report")

    def cea_legacy_rows(self) -> dict:
        """How many receipt-less rows are left, and where they were seen.

        ``total`` / ``open`` come from the rows themselves — the ground truth,
        including rows no call site has touched yet. ``reported`` counts
        *distinct tasks* seen at each P2 point, so a row that was claimed twice
        is one legacy row and not two.

        Read-only, and it never raises: ``/health`` is what a poller uses to
        find out the server is wrong, so it must not be the thing that breaks.
        """
        out = {"total": 0, "open": 0, "by_status": {}, "reported": {},
               "event": self.CEA_LEGACY_ROW_EVENT}
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS n FROM tasks"
                " WHERE receipt_id IS NULL OR receipt_id = '' GROUP BY status").fetchall()
            for row in rows:
                status = row["status"] or ""
                out["by_status"][status] = int(row["n"])
                out["total"] += int(row["n"])
                if status in ("pending", "in_progress"):
                    out["open"] += int(row["n"])
            seen = conn.execute(
                "SELECT json_extract(fields, '$.point') AS point,"
                " COUNT(DISTINCT task_id) AS n FROM task_exec_events"
                " WHERE event = ? GROUP BY point", (self.CEA_LEGACY_ROW_EVENT,)).fetchall()
            for row in seen:
                out["reported"][row["point"] or "unknown"] = int(row["n"])
        except Exception as exc:
            out["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            with contextlib.suppress(Exception):
                conn.close()
        return out

    def _cea_claim_gate(self, conn, task_id: str, *, agent: str = "", role: str = ""):
        """P2 CLAIM — ``None`` for a pre-2c row that has no receipt at all.

        ⛔``None`` is not "PROCEED". It says the question could not be asked,
          which is the honest answer for a row admitted before receipts existed;
          the caller treats it as "no gate ran" and the row keeps behaving as it
          did yesterday. Under ``enforce`` this is the gap step 2b closes by
          making every ingress mint a receipt — it is not closed by pretending a
          missing receipt passed.
        """
        receipt_id, receipt = self._cea_receipt_for_task_on(conn, task_id)
        if receipt is None:
            if receipt_id:
                logger.warning("cea: task %s names receipt %s, which is not in the store",
                               task_id, receipt_id)
            return None
        claim_config = self.cea_config_for_receipt(receipt)
        if not claim_config.recording:
            return _cea_callsites.gate_off(_cea_validator.ValidationPoint.CLAIM, receipt)
        engine = self.cea_engine()
        claimant = agent or role or None
        return _cea_callsites.gate_claim(
            receipt, claimant=claimant,
            current=_cea_callsites.current_inputs(engine, receipt, claimant=claimant),
            config=claim_config)

    #: Every ``pending -> in_progress`` mutation names itself here. The static
    #: test in ``tests/unit/test_sev0_cea_s2b_adapters.py`` asserts that the set
    #: of methods containing that UPDATE is exactly this set, and that each one
    #: calls :meth:`claim_through_gate`.
    CLAIM_MUTATION_METHODS = ("dequeue", "dequeue_discuss_for_agent")

    def claim_through_gate(self, conn, task_id: str, *, agent: str = "", role: str = "",
                           claimed_via: str = "", now: Optional[float] = None):
        """Take a row ``pending -> in_progress`` behind the P2 CLAIM gate.

        The one place that mutation happens, for the same reason
        :meth:`enqueue_with_receipt` is the one place a row is written: P2's
        claim is about *where the code calls the validator from*, and a second
        claim path is exactly how the gate stops running without any behavioural
        test noticing. ``dequeue_discuss_for_agent`` was that second path — it
        flipped the row while the receipt stayed ``QUEUED`` (codex review of
        ``8993bdb``, P1); routing it here is what makes the property hold rather
        than the docstring assert it.

        Returns ``(claimed: bool, gate)``. ``claimed=False`` means the caller
        must ``ROLLBACK`` and treat the task as not taken. The caller holds the
        ``BEGIN IMMEDIATE``; nothing here commits.
        """
        # A worker can write arbitrary queue rows and receipts in tasks.db.
        # Verify the broker's public-key grant against the row being claimed,
        # before any state change or subprocess spawn.
        row = conn.execute("SELECT task_type, branch, description, context, receipt_id, project "
                           "FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        if row and row["task_type"] == "implement":
            try:
                check_design_route(conn, task_id, json.loads(row["context"]), agent)
            except LineageHumanGateError as exc:
                logger.warning("claim refused: %s", exc)
                point = _cea_validator.ValidationPoint.CLAIM
                result = _cea_validator.ValidationResult(
                    point, _CeaOutcome.HELD, exc.reason, row["receipt_id"])
                return False, _cea_callsites.GateOutcome(point, result, proceed=False, enforced=True)
        try:
            receipt_id, signed = self._cea_receipt_for_task_on(conn, task_id)
        except (ValueError, TypeError, KeyError):
            receipt_id, signed = (row["receipt_id"] if row else None), None
        # The signed receipt fixes the rollout project. The task row is worker
        # writable and must not be able to select a weaker ENFORCE_CODES set.
        claim_config = (self.cea_config_for_receipt(signed) if signed is not None
                        else self.cea_config(row["project"] if row else None))
        mode = claim_config.mode
        if mode in ("enforce", "test"):
            verified, nonce = False, None
            if row is not None and signed is not None:
                try:
                    public = _signed_receipt.load_public(os.environ.get(
                        "AGENT_CREW_CEA_RECEIPT_PUBKEY_FILE", _signed_receipt.DEFAULT_PUBLIC))
                    verified, nonce = _signed_receipt.verify(signed, public, task_id=task_id,
                        receipt_id=receipt_id, enforce_codes=claim_config.enforce_codes,
                        payload=_signed_receipt.payload_hash(
                            task_type=row["task_type"], branch=row["branch"],
                            description=row["description"], context=json.loads(row["context"] or "{}")))
                except (OSError, ValueError, TypeError, KeyError):
                    verified = False
            if verified and mode == "enforce":
                # A separate claim table survives receipt-row replacement. The
                # INSERT is atomic under the dequeue transaction's write lock.
                conn.execute("CREATE TABLE IF NOT EXISTS signed_receipt_spent "
                             "(nonce TEXT PRIMARY KEY, receipt_id TEXT NOT NULL, spent_at REAL NOT NULL)")
                try:
                    conn.execute("INSERT INTO signed_receipt_spent VALUES (?, ?, ?)",
                                 (nonce, receipt_id, time.time()))
                except sqlite3.IntegrityError:
                    verified = False
            if mode == "test":
                self._append_exec_event_on(conn, task_id, "signed_receipt_check", time.time(),
                                           outcome="VALID" if verified else "REFUSED_UNSIGNED_RECEIPT")
            elif not verified:
                logger.warning("cea: REFUSED_UNSIGNED_RECEIPT task=%s receipt=%s", task_id, receipt_id)
                return False, None
        gate = self._cea_claim_gate(conn, task_id, agent=agent, role=role)
        if gate is None:
            # A row with no receipt at all — admitted before step 2c, or by a
            # writer that predates the trigger. There is nothing to validate, so
            # under `enforce` it is not runnable: "no enqueue, no claim ...
            # without a valid receipt" (P2) reads the same way for a receipt
            # that is missing as for one that is refused. Under `shadow` it runs
            # and is *reported*, which is the count that says how many such rows
            # are still out there before a deployment turns enforcement on.
            legacy_config = self.cea_config()
            if _cea_callsites.enforcing(legacy_config):
                logger.warning("cea: claim refused for %s — NO_RECEIPT under enforce", task_id)
                return False, None
            if legacy_config.recording:
                self._cea_report_legacy_row_on(conn, task_id, point="claim",
                                               config=legacy_config, at=now)
        if gate is not None and not gate.proceed:
            # P6/P3 say what happens next (HELD returns to the engine, BLOCK
            # stays put). Either way it is not claimed now, and the row is left
            # pending for the state that produced the answer to clear.
            logger.warning("cea: claim refused for %s — %s", task_id, gate.reason)
            return False, gate
        at = time.time() if now is None else now
        conn.execute(
            "UPDATE tasks SET status = 'in_progress', last_activity_at = ?, "
            "claim_source = ? WHERE task_id = ?",
            (at, claimed_via, task_id),
        )
        self._record_claim_on(conn, task_id, at, role=role or None,
                              agent=agent or None, via=claimed_via)
        if gate is not None:
            self._cea_transition_in_txn(conn, self.cea_engine(), gate.receipt_id,
                                        "CLAIMED", note=f"claim: {gate.outcome.value}")
        return True, gate

    #: Every ``in_progress -> pending`` mutation names itself here, and each one
    #: is a key of :data:`agent_crew.cea.callsites.REQUEUE_CALL_SITES`. A sixth
    #: method that flips a claimed row back to pending without going through
    #: :meth:`requeue_through_gate` is the §8 bypass the registry exists to
    #: expose.
    REQUEUE_MUTATION_METHODS = ("requeue", "requeue_dispatcher_claim",
                                "defer_push_delivery", "defer_prep_retry",
                                "reset_stale_to_pending")

    def requeue_through_gate(self, conn, task_id: str, *, path: str,
                             reason: str = "") -> tuple[bool, object]:
        """Return a claimed row to the queue behind the ADR §8 re-admission rule.

        Returns ``(requeue: bool, outcome)``. ``requeue=False`` means the caller
        must leave the row where it is.

        Before this, the three requeue paths set ``tasks.status='pending'`` and
        left the receipt sitting in ``CLAIMED`` with no lifecycle row at all, so
        the queue and the receipt store disagreed about the same task: the row
        said "take me", the receipt said "somebody already did", and under
        enforcement the claim gate then refused it forever — the task was
        stranded pending with no record of why (s4h, ADR §8).

        What happens to the receipt, in the same transaction as the status write:

        * **reuse** (B unchanged, an attempt left) — the receipt goes to ``HELD``
          carrying ``attempt + 1`` and a ``RE-QUEUED`` note. ``HELD`` and not
          ``QUEUED`` because P3's answer for a claim that did not happen is
          literally *"task → HELD with reason"*, ``claim`` accepts ``HELD``
          (:data:`~agent_crew.cea.validator._POINT_STATES`), and the enqueue path
          stays the one writer of ``QUEUED``.
        * **re-admission** (drift, or the attempt budget is spent) — the old
          receipt is ``SUPERSEDED``. The row still goes back to pending, and the
          claim gate then refuses it under enforcement until admission runs
          again: ⛔this method does **not** re-authorise. Minting a replacement
          here would put a second admission entry in the product, and the
          ``tasks.receipt_id`` trigger forbids repointing the row at it anyway.
        * **HELD** (P7, B′ unavailable) — the receipt is held, unchanged attempt.
        """
        receipt_id, receipt = self._cea_receipt_for_task_on(conn, task_id)
        engine = self.cea_engine()
        # The §8 gate is not one of P2's five, but it decides on the same
        # receipt in the same lineage, so it reads the same project's mode.
        config = self.cea_config_for_receipt(receipt)
        if receipt is None:
            logger.warning("cea: requeue refused for %s via %s — NO_RECEIPT", task_id, path)
            self._record_end_on(conn, task_id, time.time(), "requeue_refused_no_receipt",
                                posted=False)
            return False, None
        gate = _cea_callsites.gate_requeue(
            receipt, path=path, current=_cea_callsites.current_inputs(engine, receipt),
            config=config)
        note = f"RE-QUEUED via {path}: {gate.reason}" + (f" [{reason}]" if reason else "")
        if gate.outcome is _CeaOutcome.PROCEED:
            self._cea_transition_in_txn(conn, engine, gate.receipt_id, "HELD", note=note,
                                        mutate={"attempt": gate.attempt})
        elif gate.outcome is _CeaOutcome.HELD:
            self._cea_transition_in_txn(conn, engine, gate.receipt_id, "HELD", note=note)
        elif gate.outcome is _CeaOutcome.RE_ADMIT:
            self._cea_transition_in_txn(conn, engine, gate.receipt_id, "SUPERSEDED", note=note)
        self.patch_context_in_txn(conn, task_id, {"cea_requeue": gate.as_record()})
        return True, gate

    # ── one-shot PR announcements (#250 review) ───────────────────────
    #
    # ⛔The claim is a ROW, not a check. The exhaustion notice used to do
    #   "does the PR already have this comment?" then post, and two results
    #   completing together both read "no" and both posted — the same
    #   check-then-act that could not be used for the fix task id in #244, for
    #   the same reason. The PRIMARY KEY below is the arbiter: exactly one
    #   caller wins the insert, across threads AND processes sharing this file.

    #: An unposted claim older than this is assumed to belong to a process that
    #: died between claiming and posting, and may be taken over. Without it a
    #: crash in that window would suppress the escalation permanently.
    PR_ANNOUNCEMENT_STALE_AFTER = 300.0

    def claim_pr_announcement(self, pr_number: int, kind: str, *,
                              claimed_by: str = "",
                              stale_after: float = PR_ANNOUNCEMENT_STALE_AFTER):
        """Win the right to post `kind` on `pr_number` exactly once.

        Returns an opaque **claim token** to exactly one caller, or ``None``.
        Every later operation on the row must present that token.

        ⛔The token is a fencing token, and without it the lease is unsafe. A
          takeover after `stale_after` does not stop the previous owner from
          still running: if A is merely slow rather than dead, B reclaims, and
          then A — unaware — marks B's claim posted, or releases it. Both let a
          second notice reach the PR, which is exactly what this table exists to
          prevent (review of PR #251, round 3). Ownership is therefore checked
          in SQL on every write, not assumed from having once held the claim.
        """
        token = uuid.uuid4().hex
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT claimed_at, posted_at FROM pr_announcements "
                "WHERE pr_number=? AND kind=?", (int(pr_number), kind)).fetchone()
            now = time.time()
            if row is not None:
                if row["posted_at"] is not None:
                    conn.rollback()
                    return None
                if now - (row["claimed_at"] or 0) < stale_after:
                    conn.rollback()
                    return None
                conn.execute(
                    "UPDATE pr_announcements SET claimed_at=?, claimed_by=?, claim_token=? "
                    "WHERE pr_number=? AND kind=? AND posted_at IS NULL",
                    (now, claimed_by, token, int(pr_number), kind))
            else:
                conn.execute(
                    "INSERT INTO pr_announcements "
                    "(pr_number, kind, claimed_at, claimed_by, claim_token) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (int(pr_number), kind, now, claimed_by, token))
            conn.commit()
            return token
        except sqlite3.IntegrityError:
            # A concurrent writer won the insert. That is the mechanism working.
            return None
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def owns_pr_announcement(self, pr_number: int, kind: str, token: str) -> bool:
        """Do we still hold this claim, and is it still unposted?

        Called immediately before the external side effect. A lease-expired
        worker must not post: it cannot un-post a comment afterwards, and the
        row it would update no longer belongs to it.
        """
        if not token:
            return False
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT 1 FROM pr_announcements WHERE pr_number=? AND kind=? "
                "AND claim_token=? AND posted_at IS NULL",
                (int(pr_number), kind, token)).fetchone()
            return row is not None
        finally:
            conn.close()

    def mark_pr_announcement_posted(self, pr_number: int, kind: str,
                                    token: str = "") -> bool:
        """Record that the notice was published. Returns whether it applied.

        Conditional on ownership: a worker whose lease was taken over cannot
        mark the NEW owner's claim as posted and silence it.
        """
        conn = self._connect()
        try:
            cur = conn.execute(
                "UPDATE pr_announcements SET posted_at=? "
                "WHERE pr_number=? AND kind=? AND claim_token=? AND posted_at IS NULL",
                (time.time(), int(pr_number), kind, token))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()

    def release_pr_announcement(self, pr_number: int, kind: str,
                                token: str = "") -> bool:
        """Give the claim back after a failed post. Returns whether it applied.

        ⛔Two conditions, and both are load-bearing. Only an UNPOSTED claim is
          released — clearing a posted one would let the notice be published
          twice. And only OUR claim: a worker whose lease expired must not
          delete the live claim of whoever took over, which would hand a third
          worker the right to post alongside them.
        """
        conn = self._connect()
        try:
            cur = conn.execute(
                "DELETE FROM pr_announcements WHERE pr_number=? AND kind=? "
                "AND claim_token=? AND posted_at IS NULL",
                (int(pr_number), kind, token))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()

    def pr_announcement_state(self, pr_number: int, kind: str):
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT pr_number, kind, claimed_at, claimed_by, posted_at "
                "FROM pr_announcements WHERE pr_number=? AND kind=?",
                (int(pr_number), kind)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def reroute_stale_provider_bindings(self, provider: str,
                                        held_task_types: tuple[str, ...],
                                        reviewer_holder: Optional[str] = None, *,
                                        parked_task_id: Optional[str] = None) -> list[str]:
        """Clear ``agent_override=provider`` from pending tasks whose type the
        provider no longer holds, so the current role holder claims them (#891).

        #986: a review is never rerouted onto its own implementer's provider.
        When ``reviewer_holder`` is the implementer's family, rerouting turns an
        independent review into a guaranteed ``reviewer_matches_implementer``
        refusal. Such a review keeps its override and is stamped once with
        ``reroute_held_reason`` naming the missing independent reviewer.

        #1301: for a specific pool park, replace the binding in place. Do
        not extend the pending sweep's write lock over Quota or lineage reads.
        """
        if parked_task_id is not None:
            # The park has committed. Contention must not abort dispatch
            # or report a failed enqueue. The next tick retries this row.
            try:
                return self._reroute_parked_binding(parked_task_id, provider)
            except Exception:
                logger.exception("pool reroute deferred for %s", parked_task_id)
                return []
        held = tuple(held_task_types)
        held_sql = f" AND task_type NOT IN ({','.join('?' for _ in held)})" if held else ""
        conn = self._connect()
        try:
            # #1277: this runs for every role-bound provider on every 2 s
            # dispatcher tick and almost always finds nothing. Under the
            # rollback journal even an empty BEGIN IMMEDIATE ... COMMIT takes
            # RESERVED, then waits (holding PENDING, which shuts out new
            # readers) for every reader to finish: 566 of 665 lock errors on
            # 8105. Select first without a write lock; only open the write
            # transaction for a nonempty candidate set. Re-read the full
            # decision under RESERVED: either the type or the implementer
            # family may have changed since the unlocked probe.
            query = (
                "SELECT task_id, task_type, json_extract(context, '$.implementer_agent'),"
                " json_extract(context, '$.reroute_held_reason')"
                " FROM tasks WHERE status = 'pending'"
                " AND json_extract(context, '$.agent_override') = ?" + held_sql)
            params = (provider, *held)

            def needs_hold(task_type, implementer):
                return (task_type == "review" and reviewer_holder and implementer
                        and provider_family(implementer) == provider_family(reviewer_holder))

            for locked in (False, True):
                if locked:
                    conn.execute("BEGIN IMMEDIATE")
                # Release the probe cursor before taking the write lock,
                # even when any() stops at the first actionable row.
                with contextlib.closing(conn.execute(query, params)) as rows:
                    if locked:
                        candidates = rows.fetchall()
                    elif not any(reason is None or not needs_hold(kind, impl)
                                 for _, kind, impl, reason in rows):
                        return []
            ids = []
            for task_id, kind, implementer, held_reason in candidates:
                # Clearing this binding would allow pickup by an unknown role holder.
                if kind == "implement":
                    try:
                        if design_route_binding(conn, task_id):
                            continue
                    except LineageHumanGateError as exc:
                        logger.warning("stale reroute held: %s", exc)
                        continue
                if needs_hold(kind, implementer):
                    if held_reason is not None:
                        continue
                    reason = (f"no_independent_reviewer: reviewer role holder "
                              f"{reviewer_holder} matches implementer {implementer}; "
                              f"kept agent_override={provider}")
                    conn.execute(
                        "UPDATE tasks SET context=json_set(context, '$.reroute_held_reason', ?) "
                        "WHERE task_id=?", (reason, task_id))
                    logger.warning("reroute: keeping review %s bound — %s", task_id, reason)
                    continue
                conn.execute(
                    "UPDATE tasks SET context=json_set(json_remove(context, '$.agent_override'),"
                    " '$.rerouted_from_provider', ?) WHERE task_id=?", (provider, task_id))
                ids.append(task_id)
            conn.execute("COMMIT")
            return ids
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    _REROUTE_REFUSED_MODEL_ESCALATION = "reroute_refused:model_escalation"

    @staticmethod
    def _family_bound_reroute_families(
        context: object,
        *,
        rca: object = None,
        rca_override: bool = False,
        excluded_families: Sequence[str] = (),
        force_bound: bool = False,
    ) -> set[str] | None:
        """Validated RCA-authorized target families for a family-bound admission,
        or ``None`` if the row is not family-bound (#1417).

        A row carrying ``model_escalation``, a ``corrective_round`` grant, or a
        #1339 design-corrective binding depends on its implementer family. Only
        provider families whose ``model_escalation`` passes
        ``model_escalation_refusal`` against the authoritative RCA (and are not
        excluded as the corrective triager) may receive a pool-hold reroute.
        Unvalidated or family-less bindings return an empty set so the row stays
        parked in ``waiting_pool``.
        """
        if not isinstance(context, dict):
            return set() if force_bound else None
        has_escalation = "model_escalation" in context
        grant = context.get("technical_extra_round")
        is_corrective = (
            force_bound
            or (isinstance(grant, dict) and grant.get("grant_kind") == "corrective_round")
        )
        if not has_escalation and not is_corrective:
            return None
        if not has_escalation:
            return set()
        effective_rca = rca if rca_override else task_failure_rca(context)
        if model_escalation_refusal(context, effective_rca) is not None:
            return set()
        families = {
            provider_family(family)
            for family in context["model_escalation"]
        }
        if is_corrective and isinstance(effective_rca, dict):
            triager = effective_rca.get("triager_family")
            if isinstance(triager, str) and triager.strip():
                families.discard(provider_family(triager))
        for excluded in excluded_families:
            if isinstance(excluded, str) and excluded.strip():
                families.discard(provider_family(excluded))
        return families

    def family_bound_reroute_families(
        self,
        task: TaskRequest,
        conn: Optional[sqlite3.Connection] = None,
    ) -> set[str] | None:
        """Validated RCA-authorized reroute families for ``task``, consulting
        any durable #1339 ``design_route_binding`` receipt when present (#1417)."""
        own_conn = conn is None
        db = self._connect() if own_conn else conn
        try:
            try:
                binding = design_route_binding(db, task.task_id)
            except LineageHumanGateError:
                return set()
        finally:
            if own_conn:
                db.close()
        if binding is not None:
            return self._family_bound_reroute_families(
                task.context,
                rca=binding["failure_rca"],
                rca_override=True,
                excluded_families=(binding["triager_family"],),
                force_bound=True,
            )
        return self._family_bound_reroute_families(task.context)

    def _reroute_parked_binding(self, task_id: str, pool: str) -> list[str]:
        if self.pool_route is None:
            return []
        conn = self._connect()
        try:
            def candidate():
                row = conn.execute(
                    "SELECT t.*, e.event_id, e.fields FROM tasks t JOIN task_exec_events e "
                    "ON e.event_id=(SELECT MAX(event_id) FROM task_exec_events "
                    "WHERE task_id=t.task_id AND event='pool_hold_parked') "
                    "WHERE t.task_id=? AND t.status='waiting_pool' AND t.quarantine_field='' "
                    "AND t.task_type IN ('implement','fix') "
                    "AND json_extract(e.fields,'$.pool')=? "
                    "AND json_extract(e.fields,'$.code') IN ('POOL_HOLD', ?) "
                    "AND NOT EXISTS (SELECT 1 FROM task_exec_events WHERE task_id=t.task_id "
                    "AND event IN ('claimed','dispatched','pushed','started','heartbeat','requeued'))",
                    (task_id, pool, pool_signal.GEMINI_HOLD)).fetchone()
                if (row is None or row["claim_source"] or row["last_activity_at"]
                        or row["dispatch_pane_id"] or row["push_at"]
                        or any(row[k] is not None for k, _ in _EXEC_STATE_COLUMN_TYPES)):
                    return None
                return row

            def refuse_model_escalation(target: str | None = None) -> list[str]:
                already = conn.execute(
                    "SELECT 1 FROM task_exec_events WHERE task_id=? AND event=? AND event_id>?",
                    (task_id, self._REROUTE_REFUSED_MODEL_ESCALATION, row["event_id"]),
                ).fetchone()
                if already is not None:
                    return []
                conn.execute("PRAGMA busy_timeout=0")
                conn.execute("BEGIN IMMEDIATE")
                if (candidate() != row or self._stop_active_in_txn(conn)
                        or conn.execute(
                            "SELECT 1 FROM task_exec_events WHERE task_id=? AND event=? "
                            "AND event_id>?",
                            (task_id, self._REROUTE_REFUSED_MODEL_ESCALATION, row["event_id"]),
                        ).fetchone() is not None):
                    conn.rollback()
                    return []
                grant = task.context.get("technical_extra_round")
                grant_kind = grant.get("grant_kind") if isinstance(grant, dict) else None
                park_fields = json.loads(row["fields"] or "{}")
                self._append_exec_event_on(
                    conn, task_id, self._REROUTE_REFUSED_MODEL_ESCALATION, time.time(),
                    pool=pool,
                    agent_override=task.context.get("agent_override"),
                    implementer_agent=task.context.get("implementer_agent"),
                    target=target,
                    model_escalation=task.context.get("model_escalation"),
                    grant_kind=grant_kind,
                    park_event_id=row["event_id"],
                    reason=park_fields.get("reason"))
                conn.commit()
                return []

            row = candidate()
            if row is None:
                return []
            task = self._task_from_row(row)
            if task.context.get("provider_pin"):
                return []
            # A signed dispatch binds these exact context fields.
            try:
                _, receipt = self._cea_receipt_for_task_on(conn, task_id)
            except LineageHumanGateError as exc:
                logger.warning("pool reroute held: %s", exc)
                return []
            if _signed_receipt.DISPATCH_BINDING in ((receipt or {}).get("provenance") or {}):
                return []
            allowed_families = self.family_bound_reroute_families(task, conn=conn)
            pool_family = provider_family(pool)
            if allowed_families is not None and not (allowed_families - {pool_family}):
                return refuse_model_escalation()
            route = self.pool_route(task, pool)
            if route is None:
                if allowed_families is not None:
                    return refuse_model_escalation()
                return []
            if (allowed_families is not None
                    and provider_family(route.implementer) not in allowed_families):
                return refuse_model_escalation(target=route.implementer)
            context = dict(task.context, agent_override=route.implementer,
                           implementer_agent=route.implementer, reviewer_agent=route.reviewer)
            fields = {"claim_source": "", "context": json.dumps(context)}
            conn.execute("PRAGMA busy_timeout=0")
            conn.execute("BEGIN IMMEDIATE")
            # Includes the park event id, context and receipt. A cancel,
            # re-park, claim or competing tick invalidates this decision.
            if candidate() != row or self._stop_active_in_txn(conn):
                conn.rollback()
                return []
            try:
                check_design_route(conn, task_id, context, route.implementer)
            except LineageHumanGateError as exc:
                logger.warning("pool reroute held: %s", exc)
                conn.rollback()
                return []
            if not _task_state.transition(conn, task_id, "provider_rerouted", "waiting_pool", fields):
                conn.rollback()
                return []
            self._append_exec_event_on(
                conn, task_id, "provider_rerouted", time.time(),
                **{"from": task.context.get("agent_override") or pool, "to": route.implementer},
                reason=json.loads(row["fields"])["reason"], pool_reading=route.pool_reading,
                reviewer_agent=route.reviewer)
            conn.commit()
            return [task_id]
        finally:
            conn.close()

    def _bind_reviewer_on(self, conn, task_id, context, target, effective, now):
        """Record the binding in the transaction that found the pending review."""
        implementer = context["implementer_agent"]
        replaced = effective if effective != target else None
        context["agent_override"] = target
        context["independent_review_binding"] = {
            "provider": target, "implementer_agent": implementer, "replaced": replaced, "at": now,
        }
        conn.execute("UPDATE tasks SET context=? WHERE task_id=?", (json.dumps(context), task_id))
        self._append_exec_event_on(
            conn, task_id, "independent_review_bound", now,
            provider=target, implementer_agent=implementer, replaced=replaced)

    def _resolve_chatgpt_review_on(self, conn, task_id, context, preference, now):
        """Resolve a pending ChatGPT review, including a previous #1371 pick.

        Return the selected provider, or None to use the normal #986 path.
        Keep reviewer_agent as lineage intent. Only agent_override routes work.
        """
        implementer = context.get("implementer_agent")
        if provider_family(implementer) not in ("claude", "gemini"):
            return None
        override = context.get("agent_override")
        binding = context.get("independent_review_binding") or {}
        preferred = (override == "codex" and binding.get("provider") == "codex"
                     and binding.get("replaced") == "chatgpt")
        if override and override != "chatgpt" and not preferred:
            return None

        use_codex, hold = preference
        if use_codex:
            if preferred:
                return "codex"
            context.pop("reviewer_fallback", None)
            context.pop("reviewer_fallback_reason", None)
            self._bind_reviewer_on(conn, task_id, context, "codex", "chatgpt", now)
            return "codex"

        # Release only our own preference, never an explicit Codex pick.
        if preferred:
            context.pop("independent_review_binding")
            if context.get("reviewer_agent") == "chatgpt":
                context["agent_override"] = "chatgpt"
            else:
                context.pop("agent_override")
        if hold and (context.get("reviewer_fallback") != "codex_hold"
                     or context.get("reviewer_fallback_reason") != hold):
            context["reviewer_fallback"] = "codex_hold"
            context["reviewer_fallback_reason"] = hold
            logger.warning("review %s: reviewer_fallback=codex_hold (%s)", task_id, hold)
        elif not hold and context.get("reviewer_fallback") == "codex_hold":
            context.pop("reviewer_fallback")
            context.pop("reviewer_fallback_reason", None)
        elif not preferred:
            return "chatgpt"
        conn.execute("UPDATE tasks SET context=? WHERE task_id=?", (json.dumps(context), task_id))
        return "chatgpt"

    def bind_independent_reviews(
        self, reviewer_holder: Optional[str], dispatchable: Sequence[str], *,
        owner: str = INDEPENDENT_REVIEW_OWNER,
    ) -> dict[str, list[str]]:
        """Give each pending review an independent, dispatchable reviewer (#986).

        A review needs one when its ``context.implementer_agent`` is the same
        provider family as its effective reviewer (``agent_override``, else the
        role-map ``reviewer_holder``). ``dispatchable`` lists the providers the
        caller can actually dispatch a review to right now, in preference order.

        - On ChatGPT crews prefer an admitted, available Codex for Claude or
          Gemini work (#1371). Revisit that preference until the row is claimed.
        - An existing override that is already independent AND dispatchable is
          kept and marked ``independent_review_binding`` (the PR #987 path).
        - Otherwise the first independent dispatchable provider is bound.
        - With none, the review is BLOCKED once with ``INDEPENDENT_REVIEW_UNAVAILABLE``
          (op/task/PR, owner, resume trigger). It is never left for the
          implementer's provider to claim and refuse into ``needs_human``.

        Returns ``{"bound": [...], "blocked": [...]}`` for this sweep only.
        """
        out: dict[str, list[str]] = {"bound": [], "blocked": []}
        preference = (_chatgpt_review_preference(dispatchable)
                      if reviewer_holder == "chatgpt" else None)
        now = time.time()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                "SELECT task_id, pr_number, context FROM tasks WHERE status = 'pending'"
                " AND task_type = 'review'"
                " AND json_extract(context, '$.implementer_agent') IS NOT NULL"
                " ORDER BY priority ASC, created_at ASC").fetchall()
            for row in rows:
                task_id = row["task_id"]
                context = json.loads(row["context"] or "{}")
                implementer = context.get("implementer_agent")
                if not isinstance(implementer, str) or not implementer.strip():
                    continue
                if preference is not None:
                    before = context.get("agent_override")
                    selected = self._resolve_chatgpt_review_on(conn, task_id, context, preference, now)
                    if selected:
                        if selected == "codex" and before != selected:
                            out["bound"].append(task_id)
                        continue
                family = provider_family(implementer)
                override = context.get("agent_override")
                effective = override or reviewer_holder
                holder_is_impl = bool(reviewer_holder) and provider_family(
                    reviewer_holder) == family
                # An independent override only needs checking when dropping it
                # would land the review on the implementer's family, or when we
                # bound it ourselves (a retry/reroute stays independent).
                if not effective or (provider_family(effective) != family and not (
                        override and (holder_is_impl
                                      or context.get("independent_review_binding")))):
                    continue
                candidates = [p for p in dispatchable
                              if p and provider_family(p) != family]
                if override and override in candidates:
                    target = override
                else:
                    target = candidates[0] if candidates else None
                if target:
                    binding = context.get("independent_review_binding") or {}
                    if override == target and binding.get("provider") == target:
                        continue
                    self._bind_reviewer_on(conn, task_id, context, target, effective, now)
                    out["bound"].append(task_id)
                    continue
                block = {
                    "reason": INDEPENDENT_REVIEW_UNAVAILABLE,
                    "op": "review", "task_id": task_id,
                    "pr_number": row["pr_number"] or context.get("pr_number"),
                    "implementer_agent": implementer,
                    "reviewer_agent": effective,
                    "owner": owner,
                    "resume_trigger": (
                        f"make a non-{family} reviewer dispatchable on this crew "
                        "(AGENT_CREW_CLOUD_ENABLED=1 for claude_cloud, or map reviewer "
                        f"to a non-{family} provider), then re-enqueue this review"),
                    "at": now,
                }
                summary = (f"{INDEPENDENT_REVIEW_UNAVAILABLE}: implementer {implementer}; "
                           f"reviewer {effective} is the same family and no independent "
                           "reviewer is dispatchable")
                context["independent_review_block"] = block
                conn.execute(
                    "UPDATE tasks SET status='blocked', claim_source='', summary=?, context=?,"
                    " error_info=? WHERE task_id=? AND status='pending'",
                    (summary, json.dumps(context), json.dumps(block), task_id))
                self._append_exec_event_on(conn, task_id, "independent_review_blocked", now,
                                           implementer_agent=implementer,
                                           reviewer_agent=effective)
                out["blocked"].append(task_id)
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        for task_id in out["blocked"]:
            logger.warning("review %s blocked: %s", task_id, INDEPENDENT_REVIEW_UNAVAILABLE)
            self.settle_unused_task_receipt(task_id, note=INDEPENDENT_REVIEW_UNAVAILABLE)
        return out

    def block_independent_reviews(self, provider: str, detail: str, *,
                                  owner: str = INDEPENDENT_REVIEW_OWNER) -> list[str]:
        """End pending reviews bound to ``provider`` for independence when that
        provider cannot dispatch (#986). Same typed block as above, once."""
        conn = self._connect()
        try:
            ids = [r[0] for r in conn.execute(
                "SELECT task_id FROM tasks WHERE status='pending' AND task_type='review'"
                " AND json_extract(context, '$.agent_override') = ?"
                " AND json_extract(context, '$.independent_review_binding') IS NOT NULL",
                (provider,)).fetchall()]
        finally:
            conn.close()
        return [task_id for task_id in ids
                if self._block_one_independent_review(task_id, provider, detail, owner)]

    def _block_one_independent_review(self, task_id: str, provider: str, detail: str,
                                      owner: str) -> bool:
        now = time.time()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT status, pr_number, context FROM tasks WHERE task_id=?",
                               (task_id,)).fetchone()
            if row is None or row["status"] != "pending":
                conn.execute("ROLLBACK")
                return False
            context = json.loads(row["context"] or "{}")
            implementer = context.get("implementer_agent")
            family = provider_family(implementer)
            block = {
                "reason": INDEPENDENT_REVIEW_UNAVAILABLE, "op": "review", "task_id": task_id,
                "pr_number": row["pr_number"] or context.get("pr_number"),
                "implementer_agent": implementer, "reviewer_agent": provider,
                "detail": detail, "owner": owner,
                "resume_trigger": (
                    f"restore dispatch for {provider} (or map reviewer to a non-{family} "
                    "provider), then re-enqueue this review"),
                "at": now,
            }
            context["independent_review_block"] = block
            conn.execute(
                "UPDATE tasks SET status='blocked', claim_source='', summary=?, context=?,"
                " error_info=? WHERE task_id=? AND status='pending'",
                (f"{INDEPENDENT_REVIEW_UNAVAILABLE}: {provider} cannot dispatch ({detail})",
                 json.dumps(context), json.dumps(block), task_id))
            self._append_exec_event_on(conn, task_id, "independent_review_blocked", now,
                                       implementer_agent=implementer, reviewer_agent=provider,
                                       detail=detail)
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        logger.warning("review %s blocked: %s (%s)", task_id, INDEPENDENT_REVIEW_UNAVAILABLE, detail)
        self.settle_unused_task_receipt(task_id, note=INDEPENDENT_REVIEW_UNAVAILABLE)
        return True

    #: The exact artifact a ChatGPT review request was dispatched with (#1216
    #: rev3.1 D2). Written once by :meth:`freeze_review_request`; no context
    #: merge may change it afterwards. The reply is accepted against it.
    FROZEN_REQUEST_KEY = "chatgpt_request_artifact"

    @staticmethod
    def _merged_context_on(conn, task_id: str, extra: dict) -> Optional[dict]:
        """``extra`` merged into the stored context, validated, or ``None`` for
        no such row. A dispatched request artifact is immutable: a merge that
        would change :attr:`FROZEN_REQUEST_KEY` is refused (rev3.1 D2)."""
        row = conn.execute("SELECT context FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        if row is None:
            return None
        existing = _stored_context(row["context"], task_id)
        frozen = existing.get(TaskQueue.FROZEN_REQUEST_KEY)
        if (TaskQueue.FROZEN_REQUEST_KEY in extra and frozen is not None
                and extra[TaskQueue.FROZEN_REQUEST_KEY] != frozen):
            raise ValueError(
                f"context.{TaskQueue.FROZEN_REQUEST_KEY} is frozen once dispatched (#1216 D2)")
        merged = {**existing, **extra}
        round_no = merged.get("fix_round")
        if "fix_round" in merged and (type(round_no) is not int or round_no < 0):
            raise ValueError("context.fix_round must be a non-negative integer")
        json.dumps(merged, allow_nan=False)
        return merged

    _ROUTE_FIELDS = frozenset({"agent_override", "implementer_agent", "reviewer_agent",
                               "model_escalation", "provider_pin"})

    @staticmethod
    def _check_route_patch(conn, task_id, merged):
        if check_design_route(conn, task_id, merged, merged.get("agent_override")):
            row = conn.execute("SELECT receipt_id FROM tasks WHERE task_id=?", (task_id,)).fetchone()
            receipt = _cea_store.current_receipt(conn, row["receipt_id"])
            if _signed_receipt.DISPATCH_BINDING in ((receipt or {}).get("provenance") or {}):
                raise LineageHumanGateError(task_id, "corrective_round:signed_binding")

    def patch_context(self, task_id: str, extra: dict) -> bool:
        """Merge ``extra`` into task context and report whether a row was updated."""
        conn = self._connect()
        try:
            rerouting = self._ROUTE_FIELDS.intersection(extra)
            if rerouting:
                conn.execute("BEGIN IMMEDIATE")
            merged = self._merged_context_on(conn, task_id, extra)
            if merged is None:
                return False
            if rerouting:
                self._check_route_patch(conn, task_id, merged)
            changed = conn.execute(
                "UPDATE tasks SET context=? WHERE task_id=?",
                (json.dumps(merged), task_id),
            ).rowcount
            conn.commit()
            return changed == 1
        finally:
            conn.close()

    @contextlib.contextmanager
    def _review_write(self):
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            yield conn

    @staticmethod
    def _review_event_on(conn, task_id, sha, event):
        from agent_crew.chatgpt_review import RequestBindingConflict
        rows = conn.execute(
            "SELECT fields FROM task_exec_events WHERE task_id=? AND event=? "
            "AND lower(json_extract(fields,'$.sha'))=lower(?)", (task_id, event, sha)).fetchall()
        if len(rows) > 1:
            raise RequestBindingConflict("multiple records for the same request")
        return json.loads(rows[0][0]) if rows else {}

    @classmethod
    def _frozen_review_request_on(cls, conn, task_id, sha):
        return cls._review_event_on(conn, task_id, sha, "chatgpt_request_frozen").get("request")

    @classmethod
    def _review_state_on(cls, conn, task_id, sha):
        fields = cls._review_event_on(conn, task_id, sha, "chatgpt_request_frozen")
        binding = cls._review_event_on(conn, task_id, sha, "chatgpt_request_posted")
        return fields.get("artifact"), fields.get("request"), binding

    def review_request_state(self, task_id, sha):
        with contextlib.closing(self._connect()) as conn:
            conn.execute("BEGIN")
            return self._review_state_on(conn, task_id, sha)

    @classmethod
    def _review_dispatch_on(cls, conn, task_id, sha, attempt, artifact, request):
        from agent_crew import chatgpt_review as cr
        row = conn.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        target = request["thread"]
        if (not row or row["status"] != "in_progress" or row["task_type"] != "review"
                or row["dispatch_target"] != f"{target['repo']}#{target['number']}"
                or row["dispatch_channel"] != cr.DISPATCH_CHANNEL
                or row["dispatch_agent"] != cr.PROVIDER_NAME
                or not attempt or row["dispatch_attempt"] != attempt):
            raise cr.StaleDispatch("inactive or stale review dispatch")
        task = cls._task_from_row(row)
        if cr._pinned(task) != (artifact["pr_number"], sha):
            raise cr.StaleDispatch("review pins changed")
        if not task.context.get("repo"):
            task.context["repo"] = artifact["scope"]["repo"]
        if cr._artifact_snapshot(task, sha) != artifact:
            raise cr.RequestBindingConflict("artifact changed during dispatch")
        return task

    def freeze_review_request(self, task_id: str, *, event: str, sha: str, artifact: dict,
                              extra: dict, at=None, request=None, attempt=None, review_history=None):
        """Elect the initial poster and persist the exact request and old artifact together."""
        from agent_crew import chatgpt_review as cr
        with self._review_write() as conn:
            stored, original, _ = self._review_state_on(conn, task_id, sha)
            if stored is not None and original is None and request is not None:
                return "legacy", None
            if stored is not None and stored != artifact:
                raise cr.RequestBindingConflict("already frozen with another artifact")
            if request is not None:
                task = self._review_dispatch_on(conn, task_id, sha, attempt, artifact, request)
                if original is not None:
                    if cr._canonical(original) != cr._canonical(request):
                        raise cr.RequestBindingConflict("different request already frozen")
                    return "existing", original
                if (event != cr.REVIEW_REQUEST_FROZEN_EVENT
                        or task.context.get("chatgpt_request_pending_sha") == sha
                        or request["requested_at"] != at
                        or request["deadline_at"] != at + cr.timeout_seconds()
                        or request["lineage"] != cr._lineage_evidence(conn, task)
                        or request["project"] != task.project
                        or any(request[k] != artifact[k] for k in
                               ("task_id", "sha", "pr_number", "kind", "scope"))
                        or request["repo"] != artifact["scope"]["repo"]
                        or not cr._valid_request(request)):
                    raise cr.RequestBindingConflict("request identity changed before freeze")
            elif stored is not None:
                return "legacy" if original is None else "existing", original
            merged = self._merged_context_on(conn, task_id, extra)
            if merged is None:
                raise ValueError("task missing")
            frozen = merged.get(self.FROZEN_REQUEST_KEY)
            if frozen is not None and frozen != artifact and (
                    not isinstance(frozen, dict) or str(frozen.get("sha")).lower() == sha.lower()):
                raise cr.RequestBindingConflict("already frozen with another artifact")
            merged[self.FROZEN_REQUEST_KEY] = artifact
            if request:
                for key in ("chatgpt_request_comment_id", "chatgpt_request_url", "chatgpt_thread",
                            "chatgpt_requested_at", "chatgpt_last_poll_at", "chatgpt_reposted_at"):
                    merged.pop(key, None)
                merged.update(repo=request["repo"], chatgpt_request_pending_at=at,
                              chatgpt_request_pending_sha=sha,
                              chatgpt_request_pending_thread=request["thread"],
                              chatgpt_request_pending_base=request["base_sha"],
                              chatgpt_request_pending_producer=request["producer"])
            self._append_exec_event_on(conn, task_id, event, time.time() if at is None else at,
                                       artifact=artifact, sha=sha, request=request, attempt=attempt,
                                       review_history=review_history)
            conn.execute("UPDATE tasks SET context=? WHERE task_id=?", (json.dumps(merged), task_id))
            return "newly_created", self._frozen_review_request_on(conn, task_id, sha)

    def bind_review_request(self, task_id, *, sha, row, attempt, via):
        """Compare the observed GitHub carrier and comment under the dispatch lock."""
        from agent_crew import chatgpt_review as cr
        with self._review_write() as conn:
            artifact, request, binding = self._review_state_on(conn, task_id, sha)
            if not request or via not in ("post", "readback", "recover") or not cr._verified(request, row):
                raise cr.RequestBindingConflict("original request identity unverified")
            task = self._review_dispatch_on(conn, task_id, sha, attempt, artifact, request)
            if task.context.get(self.FROZEN_REQUEST_KEY) != artifact:
                raise cr.RequestBindingConflict("frozen artifact projection changed")
            evidence = dict(row, sha=sha, rid=request["rid"])
            if binding:
                if any(binding.get(k) != v for k, v in evidence.items()):
                    raise cr.RequestBindingConflict("different original already bound")
            else:
                binding = dict(evidence, via=via)
                self._append_exec_event_on(conn, task_id, cr.POSTED_EVENT, time.time(), **binding)
            merged = self._merged_context_on(conn, task_id, cr._projection(request, binding))
            conn.execute("UPDATE tasks SET context=? WHERE task_id=?", (json.dumps(merged), task_id))
            return binding

    @staticmethod
    def _frozen_request_on(conn, task_id: str, event: str, sha: str) -> Optional[dict]:
        """The artifact frozen for ``(task_id, sha)`` through ``conn``, or ``None``."""
        for row in conn.execute(
                "SELECT fields FROM task_exec_events WHERE task_id=? AND event=? "
                "ORDER BY event_id", (task_id, event)):
            try:
                fields = json.loads(row["fields"])
            except (TypeError, ValueError):
                continue
            if (isinstance(fields, dict) and isinstance(fields.get("artifact"), dict)
                    and str(fields.get("sha") or "").lower() == sha.lower()):
                return fields["artifact"]
        return None

    def frozen_review_request(self, task_id: str, *, event: str, sha: str) -> Optional[dict]:
        """:meth:`_frozen_request_on` on its own read connection."""
        conn = self._connect()
        try:
            return self._frozen_request_on(conn, task_id, event, sha)
        finally:
            conn.close()

    def reserve_cloud_shadow_launch(self, task_id: str) -> bool:
        """Reserve one shadow launch per review before invoking a paid CLI."""
        conn = self._connect()
        try:
            cursor = conn.execute(
                "UPDATE tasks SET context=json_set(context, "
                "'$.cloud_shadow_launch_reserved_at', ?) "
                "WHERE task_id=? AND task_type='review' "
                "AND json_extract(context, '$.cloud_shadow_launch_reserved_at') IS NULL "
                "AND json_extract(context, '$.cloud_shadow_session_id') IS NULL",
                (time.time(), task_id),
            )
            conn.commit()
            return cursor.rowcount == 1
        finally:
            conn.close()

    def mark_needs_human(self, task_id: str, summary: str, extra: dict) -> bool:
        """Move a task to ``needs_human`` and merge ``extra`` into its context.

        #588: a BLOCK from the PRE_MERGE conformance gate stops an auto-merge
        after the loop's tasks have already completed; this parks the task for
        a human with the gate receipt attached. Returns False if no such task.
        """
        conn = self._connect()
        try:
            lineage = lineage_shadow.prepare(conn, self.db_path, task_id)
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT context FROM tasks WHERE task_id=?",
                               (task_id,)).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                return False
            merged = {**json.loads(row["context"] or "{}"), **extra}
            conn.execute(
                "UPDATE tasks SET status='needs_human', summary=?, context=? WHERE task_id=?",
                (summary, json.dumps(merged), task_id))
            lineage_shadow.store(conn, task_id, lineage, time.time())
            conn.execute("COMMIT")
            return True
        except Exception:
            with contextlib.suppress(Exception):
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def has_not_run_refusal(self, task_id: str) -> bool:
        from agent_crew.lineage_human_gate import has_not_run_refusal

        conn = self._connect()
        try:
            row = conn.execute("SELECT task_id, task_type, context FROM tasks WHERE task_id=?",
                               (task_id,)).fetchone()
            return bool(row and has_not_run_refusal(conn, row, json.loads(row["context"])))
        finally:
            conn.close()

    def backfill_not_run_refusals(self) -> None:
        """Repair pre-#1358 applied cascades. Never re-run a historical rebase decision."""
        from agent_crew.script_tester import not_run_trigger

        conn = self._connect()
        try:
            candidates = conn.execute(
                "SELECT t.task_id, t.status, t.error_info FROM tasks t "
                "JOIN cascade_outbox o ON o.parent_task_id=t.task_id "
                "WHERE t.task_type='test' AND t.status IN ('failed','needs_human') "
                "AND o.state='applied' AND t.quarantine_field='' "
                "AND json_valid(t.error_info) AND json_valid(t.context) "
                "AND json_extract(t.context, '$.cascade_outcome') IS NULL "
                "AND json_extract(t.context, '$.lineage_terminal_reason') IS NULL "
                "AND json_extract(t.error_info, '$.reason') IN "
                "('host_suite_contended','script_test_merge_conflict')"
            ).fetchall()
        finally:
            conn.close()
        for row in candidates:
            trigger = not_run_trigger(row["status"], json.loads(row["error_info"]))
            if trigger:
                # The old producer didn't persist why it skipped a rebase.
                code = "rebase_not_enqueued" if trigger == "script_test_merge_conflict" else trigger
                retry_on_sqlite_lock(self.record_successor_refusal, row["task_id"],
                                     f"test_not_run:{code}", backfill=True)

    @staticmethod
    def _not_run_evidence(conn, task_id, code, backfill):
        """Recheck the accepted result and absence of a child under the writer lock."""
        from agent_crew.pipeline import pr_number_mismatch
        from agent_crew.script_tester import not_run_trigger

        row = conn.execute(
            "SELECT t.status, t.context, t.error_info, t.pr_number, o.result_json "
            "FROM tasks t JOIN cascade_outbox o ON o.parent_task_id=t.task_id "
            "WHERE t.task_id=? AND t.task_type='test' AND t.quarantine_field='' "
            "AND o.state=? AND o.task_type='test'",
            (task_id, "applied" if backfill else "replaying"),
        ).fetchone()
        if not row or code not in TEST_NOT_RUN_CODES:
            return None
        ctx = json.loads(row["context"])
        result = json.loads(row["result_json"])
        info = json.loads(row["error_info"] or "null")
        trigger = not_run_trigger(row["status"], info)
        if (not trigger or result.get("task_id") != task_id or result.get("status") != row["status"]
                or result.get("error_info") != info or result.get("pr_number") != row["pr_number"]
                or pr_number_mismatch(row["pr_number"], ctx.get("pr_number"))
                or "auto_batch_attempt" in ctx or ctx.get("cascade_outcome")
                or ctx.get("lineage_terminal_reason")
                or (trigger == "host_suite_contended") != (code == "host_suite_contended")
                or (trigger == "script_test_merge_conflict" and backfill != (code == "rebase_not_enqueued"))):
            return None
        if conn.execute(
            "SELECT 1 FROM tasks WHERE json_valid(context) AND "
            "(json_extract(context, '$.prev_task_id')=? OR json_extract(context, '$.original_task_id')=?)",
            (task_id, task_id),
        ).fetchone():
            return None
        event = conn.execute(
            "SELECT event_id FROM task_exec_events WHERE task_id=? AND event='result' "
            "AND json_extract(fields, '$.outcome')='not_run' ORDER BY event_id DESC LIMIT 1",
            (task_id,),
        ).fetchone()
        return event["event_id"] if event else None

    def record_successor_refusal(self, task_id: str, reason: str = "", *,
                                 backfill: bool = False,
                                 notice: tuple[str, str] | None = None) -> Optional[str]:
        """Commit the marker, event and any owed delivery together (#1081, #1313)."""
        from agent_crew.lineage_human_gate import durable_cap_refusal

        terminal = f"successor_refused: {reason}"
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            reason_code = None
            if reason.startswith("test_not_run:"):
                reason_code = reason.removeprefix("test_not_run:")
                evidence = self._not_run_evidence(conn, task_id, reason_code, backfill)
                if evidence is None:
                    return "NO_NOT_RUN_EVIDENCE"
                evidence_ids = [evidence]
            elif backfill:
                row = conn.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
                if row is None:
                    return "UNKNOWN_LINEAGE"
                ctx = json.loads(row["context"])
                named = ((row["project"] == "athena" and ctx.get("issue", ctx.get("issue_number")) == 1060)
                         or (row["project"] == "alfred" and task_id ==
                             "test-review-fix-review-impl-674-alfred-adapter-r0-r1-r1"))
                if not named or row["task_type"] != "test":
                    raise ValueError("refusal backfill is restricted to the approved test lineages")
                prior = durable_cap_refusal(conn, task_id)
                if prior:
                    return "PROVEN_REFUSAL"
                info = json.loads(row["error_info"] or "{}")
                if row["status"] != "failed" or info.get("kind") != "test_failure":
                    return "INFRA_RETRY"  # no fabricated cap receipt
                reason = "REFUSAL_RECEIPT_MISSING"
                evidence_ids = []
                for event in conn.execute(
                        "SELECT event_id, event, fields FROM task_exec_events WHERE task_id=? "
                        "AND event IN ('coordinator_notice','fix_grant_exhausted') ORDER BY event_id", (task_id,)):
                    fields = json.loads(event["fields"])
                    terminal_proof = fields.get("terminal_reason")
                    used, cap = fields.get("fix_round"), fields.get("fix_round_cap")
                    if event["event"] == "fix_grant_exhausted":
                        used, cap = fields.get("round"), fields.get("grant")
                        terminal_proof = "successor_refused: fix_grant_exhausted"
                    if (terminal_proof in ("successor_refused: fix_budget_exhausted",
                                          "successor_refused: fix_rounds_exhausted",
                                          "successor_refused: fix_grant_exhausted")
                            and type(used) is int and type(cap) is int and cap >= 0
                            and used > cap):
                        reason = terminal_proof.split(": ", 1)[1]
                        evidence_ids.append(event["event_id"])
                        break
                terminal = f"successor_refused: {reason}"
            # Replay diagnostics are recorded below, but cannot replace a
            # cascade's historical cap refusal (or restore ordinary admission).
            cap_terminal = durable_cap_refusal(conn, task_id)
            # Freeze the original untyped delivery's identity BEFORE changing
            # the mutable outcome or adding a new typed event. A different
            # outcome must neither relabel nor consume that historical lease.
            original = self._snapshot_legacy_refusal_on(conn, task_id)
            if original == terminal and not conn.execute(
                "SELECT 1 FROM task_exec_events WHERE task_id=? "
                "AND event='legacy_refusal_recovered'", (task_id,),
            ).fetchone():
                self._append_exec_event_on(
                    conn, task_id, "legacy_refusal_recovered", time.time(),
                    terminal_reason=terminal, kind="successor_refused:" + reason)
            conn.execute(
                "UPDATE tasks SET context=json_patch(context, ?) WHERE task_id=?",
                (json.dumps({"lineage_terminal_reason": cap_terminal or terminal,
                             "cascade_outcome": terminal}), task_id))
            if not conn.execute(
                "SELECT 1 FROM task_exec_events WHERE task_id=? "
                "AND event='successor_refused' "
                "AND json_extract(fields, '$.terminal_reason')=?",
                (task_id, terminal),
            ).fetchone():
                self._append_exec_event_on(
                    conn, task_id, "successor_refused", time.time(),
                    terminal_reason=terminal, reason_code=reason_code,
                    **({"backfill": True, "evidence_event_ids": evidence_ids}
                       if backfill else {}))
            if notice:
                self._queue_coordinator_notice_on(conn, task_id, *notice)
            conn.commit()
            return ("PROVEN_REFUSAL" if reason != "REFUSAL_RECEIPT_MISSING"
                    else "REFUSAL_RECEIPT_MISSING")
        finally:
            conn.close()

    def merge_task_context(self, task_id: str, updates: dict, *,
                           notice: tuple[str, str] | None = None) -> None:
        """Best-effort-safe JSON merge for result metadata written after submit.

        This intentionally has no STOP admission or cascade behaviour: callers
        use it only after ``submit_result`` committed the terminal result.
        """
        if not updates:
            return
        conn = self._connect()
        try:
            conn.execute(
                "UPDATE tasks SET context = json_patch(context, ?) WHERE task_id = ?",
                (json.dumps(updates), task_id),
            )
            if notice:
                self._queue_coordinator_notice_on(conn, task_id, *notice)
            conn.commit()
        finally:
            conn.close()

    def dequeue(
        self, agent: str = "", role: str = "", *, claimed_via: str = "",
        claim_source: str = "", skip_task_ids: Optional[set[str]] = None,
        skip_deferred: bool = False, role_to_agent: Optional[Mapping[str, str]] = None,
        override_task_type: Optional[str] = None,
        independent_review_only: bool = False,
    ) -> Optional[TaskRequest]:
        """Atomically dequeue the next pending task for ``agent`` / ``role``.

        Resolution order (Issue #106 phase 3 — supports dynamic role
        reassignment via ``context.agent_override``):

        1. ``agent`` given: prefer tasks whose ``context.agent_override``
           equals ``agent``, regardless of task_type. Operator overrides
           (``crew run --reviewer gemini``) and the rate-limit fallback
           chain both flow through this path.
        2. ``role`` given (with or without ``agent``): tasks of the
           matching task_type WHERE either no override is set or the
           override claims this agent. The latter clause prevents an
           agent from stealing a task explicitly routed to another
           agent. If the best override is for a different task type,
           it takes precedence. Within the role, rank both sets by
           priority, then created_at (#1411).
        3. Neither given: any pending task, ordered by priority.

        ``skip_deferred`` (G_DT): the tmux push path passes True so a task
        backed off after a refused push (`defer_push_delivery`) does not keep
        winning the ORDER BY and starving the tasks behind it. Other consumers
        (dispatcher, MCP) leave it False — the backoff is about a pane, not
        the task.
        Provider-capacity backoff (`push_refusal_reason == 'codex_capacity'`)
        applies to every claimant, including MCP and HTTP polling (#581).
        Pane refusals remain specific to push delivery.
        ``claim_source`` is server-owned provenance for recovery. Skipped IDs
        let push delivery pass a busy queue head during this scheduling pass.
        ``override_task_type`` limits the override-only claim for checkout
        workers without a default role.

        #986: ``agent`` never claims a review whose ``implementer_agent`` is its
        own provider family -- that claim could only be refused into
        ``needs_human``. ``independent_review_only`` lets a role-bound backend
        that does not hold the reviewer role claim exactly the reviews bound to
        it for independence (``independent_review_binding``), and nothing else.
        """
        _gemini_override_types: tuple[str, ...] = ()
        if agent and gemini_athena_only_refusal(self.queue_project, agent):
            # #924b/#1171/#1281: a gemini-family claimant outside Athena claims
            # nothing -- except task types its project allowlist permits
            # (implement and/or review), bound to it by agent_override. The
            # claim is narrowed in SQL so the stored row's task_type decides,
            # never the caller's role or the task context.
            allowed_types = tuple(
                t for t in ("implement", "review")
                if gemini_athena_only_refusal(self.queue_project, agent,
                                              task_type=t) is None
            )
            role_type = _ROLE_TO_TYPE.get(role) if role else None
            if independent_review_only:
                if role != "reviewer" or "review" not in allowed_types:
                    logger.warning("dequeue: %s refused — %s", agent, GEMINI_ATHENA_ONLY)
                    return None
            else:
                if (not allowed_types
                        or (role and role_type not in allowed_types)
                        or (override_task_type is not None
                            and override_task_type not in allowed_types)
                        or (role_type and override_task_type
                            and role_type != override_task_type)):
                    logger.warning("dequeue: %s refused — %s", agent, GEMINI_ATHENA_ONLY)
                    return None
                if override_task_type:
                    _gemini_override_types = (override_task_type,)
                elif role_type:
                    _gemini_override_types = (role_type,)
                else:
                    _gemini_override_types = allowed_types
        _now = time.time()
        if skip_deferred:
            _defer_sql = (" AND COALESCE(json_extract(context, '$.push_not_before'), 0) <= "
                          + repr(_now))
        else:
            _defer_sql = (" AND NOT (COALESCE(json_extract(context, '$.push_refusal_reason'), '')"
                          " IN ('codex_capacity', 'integration_review', '" + PREP_TRANSIENT + "')"
                          " AND COALESCE(json_extract(context,"
                          " '$.push_not_before'), 0) > " + repr(_now) + ")")
        # #1249: restrict both override and default claims by the stored
        # type, even for role-less pulls and rows predating the restriction.
        if is_agy_claude(agent):
            _defer_sql += " AND task_type IN ('review', 'test')"
        # #311/#314 STOP 전파: 런타임 STOP 활성이면 어떤 task도 claim/start하지 않는다.
        # 이 한 지점이 tmux push(_try_push_next)와 MCP GET /tasks/next를 모두 덮어
        # 큐 드레인·successor/retry stage 시작을 막는다. in-flight는 자기 원자단위까지만.
        # 사전확인은 빠른 fail용(권위 아님) — 최종 판단은 아래 in-txn 재확인.
        if self._stop_active_precheck():
            return None
        # A review can arrive or Codex can reopen after the dispatcher's
        # binding sweep. Recheck the actual ChatGPT candidate before claiming.
        preference = (_chatgpt_review_preference(self.review_providers())
                      if agent == "chatgpt" and self.review_providers else None)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            # #314 §2: 권위는 runtime_stop 행. write-lock 임계구역 안에서 재확인한다.
            # 사전확인과 commit 사이에 STOP이 authoritative가 됐어도 여기서 잡혀
            # 어떤 task도 pending->in_progress로 커밋되지 않는다(TOCTOU 제거). fail-closed.
            if self._stop_active_in_txn(conn):
                conn.execute("ROLLBACK")
                return None
            row = None
            skipped = set(skip_task_ids or ())
            if agent:
                family = provider_family(agent)
                skipped.update(
                    tid for tid, impl in conn.execute(
                        "SELECT task_id, json_extract(context, '$.implementer_agent') FROM tasks"
                        " WHERE status = 'pending' AND task_type = 'review'"
                        " AND json_extract(context, '$.implementer_agent') IS NOT NULL")
                    if isinstance(impl, str) and impl and provider_family(impl) == family)
            skipped = sorted(skipped)
            skip_sql = f" AND task_id NOT IN ({','.join('?' for _ in skipped)})" if skipped else ""
            if independent_review_only:
                if not agent or role != "reviewer":
                    conn.execute("ROLLBACK")
                    return None
                row = conn.execute(
                    f"""
                    SELECT * FROM tasks
                    WHERE status = 'pending' AND task_type = 'review'
                      AND json_extract(context, '$.agent_override') = ?
                      AND json_extract(context, '$.independent_review_binding.provider') = ?
                      {_defer_sql} {skip_sql}
                    ORDER BY priority ASC, created_at ASC
                    LIMIT 1
                    """,
                    (agent, agent, *skipped),
                ).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    return None
            elif agent:
                # Stage 1 — explicit override claim for this agent.
                # #891: a role-bound backend has no checkout of its own, so its
                # binding only counts for the role it is claiming as right now.
                # Checked here, inside the claim transaction: a stale binding
                # enqueued after the dispatcher's reroute sweep is still refused.
                # Fail closed: with no (known) role there is nothing to check the
                # binding against, so a role-less pull claims no bound task.
                role_bound = agent in ROLE_BOUND_PROVIDERS
                bound_type = _ROLE_TO_TYPE.get(role) if role_bound else None
                bound_sql = " AND task_type = ?" if bound_type else ""
                bound_params: list[object] = [bound_type] if bound_type else []
                if _gemini_override_types:
                    placeholders = ",".join("?" for _ in _gemini_override_types)
                    bound_sql += f" AND task_type IN ({placeholders})"
                    bound_params.extend(_gemini_override_types)
                elif override_task_type:
                    bound_sql += " AND task_type = ?"
                    bound_params.append(override_task_type)
                # Review of PR #916 (round 3): the role is the caller's claim,
                # not a fact. A backend that lost the role since its binding was
                # written (reviewer handed back to codex) claims nothing as that
                # role -- neither its own stale binding nor an unbound task.
                if bound_type and not self._holds_task_type(agent, bound_type, role_to_agent):
                    conn.execute("ROLLBACK")
                    return None
            if row is None and agent and not (role_bound and bound_type is None):
                row = conn.execute(
                    f"""
                    SELECT * FROM tasks
                    WHERE status = 'pending'
                      AND json_extract(context, '$.agent_override') = ?
                      {bound_sql} {_defer_sql} {skip_sql}
                    ORDER BY priority ASC, created_at ASC
                    LIMIT 1
                    """,
                    (agent, *bound_params, *skipped),
                ).fetchone()

            # #106: an off-role override reassigns the agent for this claim.
            # #1411: within the same role, let an urgent unbound fix compete
            # with the best override on priority and FIFO.
            override_row = row
            row = None
            task_type_filter = _ROLE_TO_TYPE.get(role)
            # An independent-review claim is the bound query above or nothing:
            # stage 2 has no independence filter, so it must not compete.
            if (role and not independent_review_only
                    and (override_row is None or override_row["task_type"] == task_type_filter)):
                # Stage 2 — default role, skipping tasks claimed by others.
                if task_type_filter is None:
                    conn.execute("ROLLBACK")
                    raise ValueError(f"Unknown role: {role!r}. Must be one of {list(_ROLE_TO_TYPE)}")
                # #1102/#1171/#1281: where gemini is allowed via per-task
                # override only (implement everywhere allowed; review on
                # widened non-Athena projects), it claims only tasks bound to
                # it by agent_override (stage 1). Unbound work stays the role
                # holder's, so stage 2 offers gemini none of it. Elsewhere
                # the #889 claim-then-refuse backstop is unchanged.
                if (agent and is_gemini_family(agent)
                        and ((task_type_filter == "implement"
                              and role_policy_refusal("implementer", agent, self.queue_project) is None)
                             or (task_type_filter == "review"
                                 and gemini_athena_only_refusal(self.queue_project, agent) is not None))):
                    pass
                elif agent:
                    row = conn.execute(
                        f"""
                        SELECT * FROM tasks
                        WHERE status = 'pending' AND task_type = ?
                          AND (
                            json_extract(context, '$.agent_override') IS NULL
                            OR json_extract(context, '$.agent_override') = ?
                          )
                          {_defer_sql} {skip_sql}
                        ORDER BY priority ASC, created_at ASC
                        LIMIT 1
                        """,
                        (task_type_filter, agent, *skipped),
                    ).fetchone()
                else:
                    row = conn.execute(
                        f"""
                        SELECT * FROM tasks
                        WHERE status = 'pending' AND task_type = ?
                          {_defer_sql} {skip_sql}
                        ORDER BY priority ASC, created_at ASC
                        LIMIT 1
                        """,
                        (task_type_filter, *skipped),
                    ).fetchone()
            if override_row is not None and (
                    row is None
                    or (override_row["priority"], override_row["created_at"])
                    <= (row["priority"], row["created_at"])):
                row = override_row

            if row is None and not agent and not role:
                row = conn.execute(
                    f"""
                    SELECT * FROM tasks
                    WHERE status = 'pending'
                      {_defer_sql} {skip_sql}
                    ORDER BY priority ASC, created_at ASC
                    LIMIT 1
                    """,
                    skipped,
                ).fetchone()

            if row is None:
                conn.execute("ROLLBACK")
                return None

            context = json.loads(row["context"])
            if (preference is not None and row["task_type"] == "review"
                    and self._resolve_chatgpt_review_on(
                        conn, row["task_id"], context, preference, _now) == "codex"):
                conn.commit()
                return None
            agent_override = context.get("agent_override") if isinstance(context, dict) else None
            if self._park_gemini_if_held(conn, row["task_id"], row["task_type"],
                                         agent_override, agent, context=context):
                conn.commit()
                self.reroute_stale_provider_bindings(
                    pool_signal.GEMINI_POOL, (), parked_task_id=row["task_id"])
                return None

            # ── P2 CLAIM call site, inside the critical section ──────────
            # The claim and the receipt check commit together: a task that fails
            # the check is never left half-claimed, and a claim that wins the
            # race never runs without the check having seen the same B′.
            claimed, _claim_gate = self.claim_through_gate(
                conn, row["task_id"], agent=agent, role=role, claimed_via=claim_source or claimed_via)
            if not claimed:
                conn.execute("ROLLBACK")
                return None
            conn.execute("COMMIT")

            return TaskRequest(
                task_id=row["task_id"],
                task_type=row["task_type"],
                description=row["description"],
                branch=row["branch"],
                priority=row["priority"],
                context=context,
                project=row["project"] if row["project"] else "",
            )
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    @staticmethod
    def _refuse_undispatched_result_on(conn, task_id: str, prior_status: str,
                                       result: TaskResult, *,
                                       worker_entry: bool = False) -> bool:
        """#1050: True when this result reports on work that never started.

        Plan: Alfred option (a) 023138z (#1050 c7072954527 blocker). The broad
        rule applies at the worker-facing entry points only — HTTP
        ``POST /tasks/{id}/result`` and the MCP ``submit_result`` tool pass
        ``worker_entry=True``. There any result is refused on a ``waiting_pool``
        row or on a row with no dispatch provenance (``dispatched_at`` NULL and
        no ``dispatched`` exec event), whatever its status or reason.

        Server-internal terminal writes never pass it: ``_fail_if_active``
        ends claimed rows before ``record_dispatch`` (no_worktree, prep
        failures, dispatch_exception) and the canary completes a review
        *instead of* dispatching it. For them only the original rule holds —
        every ``waiting_pool`` row, and a wrapper timeout on a never-dispatched
        pending row. ``worker_entry`` is a code-level caller boundary, not a
        request field, header or env.
        """
        if prior_status == "waiting_pool":
            return True
        if not worker_entry:
            info = result.error_info if isinstance(result.error_info, dict) else {}
            if (prior_status != "pending" or result.status == "completed"
                    or info.get("reason") != "wrapper_timeout"):
                return False
        row = conn.execute("SELECT dispatched_at FROM tasks WHERE task_id=?",
                           (task_id,)).fetchone()
        if row is not None and row["dispatched_at"]:
            return False
        try:
            dispatched = conn.execute(
                "SELECT 1 FROM task_exec_events WHERE task_id=? AND event='dispatched' "
                "LIMIT 1", (task_id,)).fetchone()
        except sqlite3.OperationalError:
            # No event table to consult: a worker result with no dispatched_at
            # is still unproven; the narrow internal rule stays permissive.
            return worker_entry
        return dispatched is None

    def submit_result(self, task_id: str, result: TaskResult, *,
                      nonce: Optional[str] = None,
                      presenter: Optional[str] = None,
                      before_commit: Optional[ResultBeforeCommit] = None,
                      consume_receipt: bool = True,
                      expected_status: Optional[str] = None,
                      dispatcher_failed: bool = False,
                      dispatcher_timeout: bool = False,
                      allow_review_replay: bool = False,
                      cascade_owner: str | None = None,
                      validate_review: bool = False,
                      adopted_fallback_task_id: Optional[str] = None,
                      merge_owner: str = "",
                      worker_entry: bool = False) -> str:
        """Submit a task result. Returns the task_type of the completed task
        (so push-model callers can decide what to push next).

        P2's fifth call site: ``/result`` is a state transition, accepted only
        with the single-use dispatch nonce presented under ``executor_binding``.

        ⛔``nonce`` is optional **and today it is always absent**, because the
          pane protocol does not carry one yet — the task block that would hand
          it to the worker is step 2b (§7 adapters). So under ``enforce`` this
          gate refuses every result for ``NONCE_MISSING``, which is the honest
          reading of the contract and the reason ``enforce`` must not be turned
          on before 2b lands. Under ``shadow`` the answer is recorded on the
          row (``context.cea_result``) and the result is accepted, which is the
        measurement we are here to take. What it must never be is a gate that
        reports PROCEED because nobody presented anything.

        ``cascade_owner`` leases the live cascade until the caller marks it
        applied. Under STOP the row remains pending without a lease.

        ``expected_status`` is an in-transaction compare-and-set guard; a
        caller can refuse to overwrite a concurrently terminal result.
        ``before_commit`` runs after all normal result writes but before their
        commit, so companion evidence can be atomic with the result.  Set
        ``consume_receipt=False`` only for a terminal result that truthfully
        withdraws authorization (such as a canary suppression) rather than
        spending an executor invocation.

        ``late_result`` events are unverified evidence only. Their asserted
        verdict and commit must never become verdict, commit provenance, or a
        cascade, even when a presented nonce passes the read-only check.

        ``worker_entry=True`` is passed only by the worker-facing HTTP and MCP
        result entry points (#1050): see :meth:`_refuse_undispatched_result_on`.
        """
        result.__post_init__()  # The dataclass can be mutated before queue admission.
        conn = self._connect()
        try:
            if result.task_id != task_id:
                raise ValueError(f"task_id mismatch: argument {task_id!r} != result.task_id {result.task_id!r}")
            # Read the provider's own transcript before the terminal write. The
            # adapter boundary is deliberately provider-neutral here; failure
            # to observe a transcript is represented by NULL, never a guess.
            telemetry = self._extract_task_telemetry(conn, task_id)
            # #314 §3: result 저장·outbox 기록·pause 판단을 하나의 write-lock 트랜잭션으로 원자화한다.
            # 이렇게 해야 outbox의 state(pending=억제 / applied=라이브처리)가 결과 저장 시점의 STOP
            # 상태와 원자적으로 확정돼, 서버가 별도로 pause를 재확인하며 생기는 divergence가 사라진다.
            lineage = lineage_shadow.prepare(conn, self.db_path, task_id, result=result)
            _receipt_id, _receipt, current = self._begin_result_write(conn, task_id)
            row = conn.execute(
                "SELECT task_type, status, context, dispatch_attempt, result_posted_at "
                "FROM tasks WHERE task_id = ?",
                (task_id,)).fetchone()
            if row is None:
                raise ValueError(f"Task not found: {task_id!r}")
            prior_status = row["status"]
            if self._refuse_undispatched_result_on(conn, task_id, prior_status, result,
                                                  worker_entry=worker_entry):
                conn.execute("ROLLBACK")
                raise ParkedResultRejected(prior_status)
            task_context = _stored_context(row["context"], task_id)
            op_id = (task_context.get("external_operation_id")
                     if isinstance(task_context, dict) else None)
            if isinstance(op_id, str) and op_id:
                intent_state = conn.execute(
                    "SELECT state FROM work_intents WHERE external_operation_id=?",
                    (op_id,),
                ).fetchone()
                if intent_state is not None and intent_state["state"] == "SUCCESS":
                    conn.execute("ROLLBACK")
                    raise ValueError(
                        f"work intent {op_id!r} is terminal SUCCESS; result revision rejected")
            if (row["task_type"] == "review" and prior_status == "completed"
                    and not allow_review_replay):
                stored = conn.execute(
                    "SELECT result_json FROM cascade_outbox WHERE parent_task_id=?",
                    (task_id,)).fetchone()
                if stored is not None and json.loads(stored["result_json"]) == json.loads(_result_to_json(result)):
                    conn.execute("ROLLBACK")
                    raise DuplicateReviewResult()
                conn.execute("ROLLBACK")
                raise CompletedReviewRejected()
            system_failed = False
            if prior_status == "failed":
                # The execution history is best-effort instrumentation; its
                # absence must not stop an ordinary result submission.
                try:
                    last_end = conn.execute(
                        "SELECT event FROM task_exec_events WHERE task_id=? "
                        "AND event IN ('force_failed', 'dispatcher_failed', 'result') "
                        "ORDER BY event_id DESC LIMIT 1", (task_id,),
                    ).fetchone()
                except sqlite3.OperationalError:
                    last_end = None
                # Only queue and dispatcher end events establish system
                # authority. Worker-supplied error_info is never sufficient.
                system_failed = (last_end is not None and last_end["event"]
                                 in ("force_failed", "dispatcher_failed"))
            fallback = None
            adopted_fallback = False
            if (row["task_type"] == "implement"
                    and prior_status in ("failed", "timed_out")):
                # A provider fallback owns this lineage unless the HTTP path
                # cancelled it first. Check under the result write lock so a
                # fallback enqueued after the handler's read still wins.
                fallback = conn.execute(
                    "SELECT task_id, status FROM tasks WHERE task_id LIKE 'fallback-%' "
                    "AND json_extract(context, '$.original_task_id') = ? "
                    "ORDER BY created_at DESC LIMIT 1", (task_id,),
                ).fetchone()
                adopted_fallback = bool(
                    fallback and adopted_fallback_task_id == fallback["task_id"]
                    and fallback["status"] == "cancelled")
            ignored_for_fallback = bool(fallback and not adopted_fallback)
            # #883: a completed result already drove its cascade. A later
            # status change would re-run it (e.g. a retry implement on the
            # same branch while the review continues). Reviews have their own
            # rejection above; identical completed re-posts stay idempotent.
            completed_revision = (prior_status == "completed"
                                  and result.status != "completed")
            if ((prior_status in ("cancelled", "timed_out") or system_failed
                    or completed_revision)
                    and not adopted_fallback) or ignored_for_fallback:
                # Same write lock as cancel/timeout: evidence is durable, but
                # the terminal row, receipt, attribution and outbox stay put.
                evidence = {
                    "trust": "UNVERIFIED_LATE_EVIDENCE",
                    "nonce_presented": bool(nonce),
                    "presenter_asserted": presenter,
                }
                if _receipt is not None and nonce:
                    try:
                        late_gate = self._cea_result_gate_on(
                            conn, _receipt, nonce=nonce, presenter=presenter,
                            config=self.cea_config_for_receipt(_receipt), current=current)
                        # Use the validator's answer, not shadow mode's
                        # permissive `proceed`; this is never admission.
                        evidence["nonce_valid"] = late_gate.outcome is _CeaOutcome.PROCEED
                    except Exception:
                        # Evidence enrichment must not change the terminal
                        # result's 409 contract when CEA inputs are unavailable.
                        logger.exception("late-result nonce check unavailable task_id=%s", task_id)
                        evidence["nonce_valid"] = False
                self._append_exec_event_on(
                    conn, task_id, "late_result", time.time(),
                    prior_status=prior_status, status=result.status,
                    summary=result.summary[:4000] if result.summary else result.summary,
                    verdict=result.verdict, commit=result.commit,
                    fallback_task_id=fallback["task_id"] if ignored_for_fallback else None,
                    include_none=True, **evidence,
                )
                conn.execute("COMMIT")
                raise LateResultRejected(
                    prior_status, fallback["task_id"] if ignored_for_fallback else None)
            if row["task_type"] == "review" and validate_review:
                review_error = validate_review_result(
                    result, require_verdict=prior_status in ("pending", "in_progress"))
                if review_error:
                    conn.execute("ROLLBACK")
                    raise InvalidReviewResult(review_error)
            if expected_status is not None and row["status"] != expected_status:
                conn.execute("ROLLBACK")
                raise RuntimeError(
                    f"task {task_id!r} status is {row['status']!r}, expected {expected_status!r}"
                )
            task_type = row["task_type"]
            self._last_previous_status = row["status"]
            # ── P2 RESULT call site ──────────────────────────────────────
            # P3: drift here never kills in-flight work — the result is accepted
            # and flagged stale, and containment is on the successors. So this
            # gate refuses only on the tamper signals (unknown/spent nonce, a
            # presenter that is not the bound executor, a terminal receipt).
            result_gate = None
            if _receipt is not None:
                # The nonce claim table, not the receipt's caller-controlled
                # nonce list, proves EXECUTE_START spent this attempt's nonce.
                result_gate = self._cea_result_gate_on(
                    conn, _receipt, nonce=nonce, presenter=presenter,
                    config=self.cea_config_for_receipt(_receipt), current=current)
                self._last_cea_result_gate = result_gate
                if not result_gate.proceed:
                    conn.execute("ROLLBACK")
                    raise AdmissionRefused(result_gate)
            # Keep the complete script record once, atomically with the verdict.
            # Both error_info and cascade replay need IDs/counts and the receipt,
            # but neither consumes the per-node map.
            if task_type == "test" and isinstance(result.error_info, dict):
                script = result.error_info.get("script_test")
                if isinstance(script, dict):
                    head = script.get("head")
                    if isinstance(head, dict) and isinstance(head.get("node_outcomes"), dict):
                        self.patch_context_in_txn(conn, task_id, {"script_test": script})
                        compact = head.copy()
                        nodes = compact.pop("node_outcomes")
                        payload = json.dumps(nodes, sort_keys=True, separators=(",", ":"))
                        compact["node_outcomes_sha256"] = hashlib.sha256(payload.encode()).hexdigest()
                        result = replace(result, error_info={
                            **result.error_info, "script_test": {**script, "head": compact}})
            # #167: persist structured error_info for failed results so post-mortem
            # debugging has machine-readable data, not just the free-form summary.
            # #265: `timed_out` too — a consumer that sees "we stopped waiting"
            # needs the reason as badly as one that sees "it failed", and leaving
            # the field null there is exactly what made the cause unreadable.
            # `needs_human` also needs its stop reason for a coordinator to act.
            error_info_json = None
            if (result.status in ("failed", "timed_out", "blocked", "needs_human")
                    or (task_type in ("test", "discuss") and result.status == "completed")) and result.error_info:
                # #1025: a completed discuss keeps its capture warnings.
                error_info_json = json.dumps(result.error_info)
            # ⛔`status_changed_at` moves only when the status actually moves.
            #   Stamping it on every submission made a duplicate same-status
            #   POST look like a revision, and the whole point of the field is
            #   that a consumer can read it as "the verdict I saw was revised"
            #   (#265). A field that fires when nothing changed is worse than no
            #   field: it manufactures exactly the false signal it was added to
            #   remove. The CASE compares against the stored value inside the
            #   same statement, so a concurrent writer cannot slip between a
            #   read and a write.
            conn.execute(
                """
                UPDATE tasks
                SET status = ?, summary = ?, verdict = ?, findings = ?, pr_number = ?,
                    error_info = ?,
                    status_changed_at = CASE WHEN status = ? THEN status_changed_at
                                             ELSE ? END
                WHERE task_id = ?
                """,
                (
                    result.status,
                    result.summary,
                    result.verdict,
                    json.dumps(result.findings),
                    result.pr_number,
                    error_info_json,
                    result.status,
                    time.time(),
                    task_id,
                ),
            )
            # #202: record the final outcome on the attribution row too, in
            # the same transaction, so it's set regardless of whether this
            # came from the agent's own POST /tasks/{id}/result or an
            # internal dispatcher failure path (_fail_if_active calls this
            # method directly) — both funnel through here. status is set
            # alongside outcome/completed_at (not left at 'in_progress') so
            # the row can't end up internally contradictory — a terminal
            # outcome sitting next to a stale in_progress status broke
            # status-based external queries (review of PR #203, finding 3).
            outcome = result.status
            script_result = (result.error_info.get("script_test")
                             if task_type == "test" and isinstance(result.error_info, dict)
                             else None)
            if isinstance(script_result, dict):
                # Collection/setup errors can leave the task failed without a
                # verdict about the PR. Match the CLI's test-result decision.
                if result.status == "completed":
                    outcome = "completed"
                elif (script_result.get("reason") == "new_failures"
                      and script_result.get("new_failures")):
                    outcome = "failed"
                else:
                    outcome = "not_run"
            elif (isinstance(result.error_info, dict)
                  and result.error_info.get("provider_launched") is False
                  and result.error_info.get("not_run") is True):
                outcome = "not_run"
            elif result.status == "failed" and isinstance(result.error_info, dict):
                reason = result.error_info.get("reason")
                if reason:
                    outcome = f"failed:{reason}"
            now = time.time()
            conn.execute(
                "UPDATE task_attribution SET status=?, outcome=?, completed_at=?, updated_at=? WHERE task_id=?",
                (result.status, outcome, now, now, task_id),
            )
            # Bind the dispatcher refusal to this reservation in the same
            # transaction. Worker error_info cannot mint this evidence (#1282).
            end_fields = {}
            if result.status == "timed_out":
                # Only _fail_if_active can attest to a dispatcher timeout.
                # Neither a worker's error_info nor the shared result timestamp
                # distinguishes the two writers (#1459).
                if worker_entry:
                    end_fields["result_origin"] = "worker"
                elif (dispatcher_timeout and expected_status == "in_progress"
                      and row["result_posted_at"] is None and not result.commit):
                    end_fields["result_origin"] = "dispatcher"
                else:
                    end_fields["result_origin"] = "internal"
            if (task_type == "implement" and result.status == "completed" and nonce
                    and task_context.get("capability_id") == "lineage_design_round"):
                # Receipt attempts and dispatch counters can diverge on requeue.
                # Bind the result only to its own spent EXECUTE_START nonce.
                spent = _cea_store.nonce_row(conn, nonce)
                end_fields["receipt_attempt"] = (
                    spent["attempt"] if _cea_store.consumed_by_execute_start(spent)
                    and spent["receipt_id"] == _receipt_id else 0)
            if (dispatcher_failed and prior_status == "in_progress" and result.status == "failed"
                    and outcome == "not_run" and row["result_posted_at"] is None
                    and not result.commit and not result.verdict and not result.findings
                    and result.error_info.get("reason") == "prompt_too_large_for_argv"):
                end_fields["argv_refusal_attempt"] = row["dispatch_attempt"]
            # G12 / D6: same funnel, same transaction — agent POSTs and
            # internal failures (_fail_if_active) both end the lease here.
            self._record_end_on(conn, task_id, now,
                                "dispatcher_failed" if dispatcher_failed else "result",
                                posted=True, strict=(dispatcher_failed or result.status == "timed_out"
                                                     or bool(cascade_owner)),
                                status=result.status, outcome=outcome, **end_fields)
            lineage_shadow.store(conn, task_id, lineage, now)
            reviewed_for_refresh = None
            if task_type == "review" and result.status == "completed":
                reviewed_for_refresh = self._record_review_quality_on(
                    conn, task_id, task_context, result.verdict, now)
            self._terminalize_work_intent_on(conn, op_id, now, task_id=task_id)
            self._store_task_telemetry(conn, task_id, telemetry, now)
            # #204: completed_at >= started_at is expected to always hold —
            # started_at is set once at first dispatch and never rewritten
            # (see record_attribution). It can only be violated by clock
            # skew or a corrupted row; surface that explicitly rather than
            # silently handing a downstream consumer a negative-duration
            # window.
            attr_row = conn.execute(
                "SELECT started_at FROM task_attribution WHERE task_id=?", (task_id,)
            ).fetchone()
            if attr_row is not None:
                started_at = attr_row["started_at"]
                if started_at and started_at > now:
                    logger.warning(
                        f"task_attribution timing invariant violated for {task_id!r}: "
                        f"completed_at={now} < started_at={started_at}"
                    )
            # #314 §3: result 저장과 **같은 txn**에 cascade_outbox 원자 insert(같은 write-lock).
            # state는 이 시점 STOP에 따라 원자적으로 결정된다:
            #   paused  → 'pending'  (억제됨 — pause-aware executor(§4)가 재개 후 drain)
            #   unpaused→ 'applied'  (라이브 cascade가 동기 처리 — 부팅 executor가 재실행 안 함)
            # 이로써 "result 저장→crash→suppression 기록 전 continuation 유실"(B3-b)이 제거되고,
            # 서버는 outbox state만 보면 되어 pause 재확인 divergence가 사라진다.
            # INSERT OR IGNORE: 이미 있으면(replay 재호출) 기존 state 보존(pending/applied 안 뒤집음).
            # ⛔실패를 삼키지 않는다 — insert 실패 시 txn 전체 rollback되어 result도 미저장(원자성).
            # 게이트와 동일한 판단: pause.json을 이 txn 안에서 행으로 화해시킨 뒤 **행만** 읽는다.
            _state = self._runtime_state_in_txn(conn)
            _stop = self._read_stop_row(conn)
            _suppressed = _state != "ACTIVE"
            self._last_cascade_suppressed = _suppressed
            self._last_stop_epoch = int(_stop["epoch"])
            # #1277: a live test cascade owns a recoverable lease from
            # the instant its PASS commits. Never expose an applied row in
            # the window before reservation, publication or error handling.
            pr = _normalize_pr_number(result.pr_number or task_context.get("pr_number"))
            arm_merge = merge_owner and task_type == "test" and result.status == "completed" and pr
            if arm_merge and prior_status != "completed":
                # A corrected result supersedes a prior failure outbox. A
                # duplicate PASS must never replace an existing merge lease.
                conn.execute("DELETE FROM cascade_outbox WHERE parent_task_id=? "
                             "AND json_extract(result_json, '$.status')!='completed'", (task_id,))
            # A not_run cascade (#1313, #1358) and a PASS (#1277) each
            # need their own recoverable lease from the first commit.
            owner = None if _suppressed else (merge_owner if arm_merge else cascade_owner)
            outbox_state = "pending" if _suppressed else ("replaying" if owner else "applied")
            lease_expires_at = attempt_id = None
            if owner:
                lease_expires_at = (time.time() if arm_merge else now) + self.CASCADE_LEASE_TTL
                attempt_id = owner if arm_merge else uuid.uuid4().hex
            inserted = conn.execute(
                "INSERT OR IGNORE INTO cascade_outbox "
                "(parent_task_id, task_type, result_json, stop_epoch, state, created_at, updated_at, "
                "lease_owner, lease_expires_at, attempt_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (task_id, task_type, _result_to_json(result), int(_stop["epoch"]),
                 outbox_state, now, now, owner, lease_expires_at, attempt_id)).rowcount
            if inserted and arm_merge:
                self._arm_test_merge(conn, task_id, task_context, pr, result.error_info,
                                     attempt=int(bool(owner)))
            if result_gate is not None:
                # §3: the result is recorded, so the receipt is CONSUMED — the
                # terminal state that makes P4's replay refusal a fact. In the
                # same transaction as the result row, so a receipt never reads
                # CONSUMED for a result that did not commit.
                self.patch_context_in_txn(conn, task_id, {"cea_result": result_gate.as_record()})
                if consume_receipt:
                    mutate = None
                    if "receipt_attempt" in end_fields:
                        provenance = dict(_receipt.get("provenance") or {})
                        provenance["design_result"] = {
                            "at": now, "receipt_attempt": end_fields["receipt_attempt"]}
                        mutate = {"provenance": provenance}
                    self._cea_transition_in_txn(conn, self.cea_engine(), result_gate.receipt_id,
                                                "CONSUMED", mutate=mutate,
                                                note=f"result: {result_gate.outcome.value}")
            if before_commit is not None:
                before_commit(conn, result_gate, now)
            conn.commit()
            # Completion-time recommendations are intentionally a separate,
            # post-commit receipt.  Admission's decision fields are immutable:
            # a later quota-core report must not rewrite what was known when
            # the task entered the queue.
            try:
                retry_on_sqlite_lock(self._refresh_shadow_after_commit, task_id, outcome)
            except Exception:
                logger.exception("tokenomics completion shadow refresh failed for %s", task_id)
            if reviewed_for_refresh:
                try:
                    retry_on_sqlite_lock(self._refresh_shadow_after_commit, reviewed_for_refresh)
                except Exception:
                    logger.exception("reviewed task shadow refresh failed for %s",
                                     reviewed_for_refresh)
            return task_type
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def _extract_task_telemetry(self, conn: sqlite3.Connection, task_id: str) -> TaskTelemetry:
        row = conn.execute(
            """
            SELECT a.agent, a.worktree_path, a.provider_session_id, t.context
            FROM task_attribution AS a JOIN tasks AS t ON t.task_id=a.task_id
            WHERE a.task_id=?
            """,
            (task_id,),
        ).fetchone()
        if row is None:
            return TaskTelemetry()
        try:
            try:
                context = json.loads(row["context"] or "{}")
            except (TypeError, ValueError):
                context = {}
            boundary = (context.get("claude_transcript_start")
                        if isinstance(context, dict) else None)
            return self._telemetry_adapter.extract(
                provider=str(row["agent"] or ""),
                worktree_path=str(row["worktree_path"] or ""),
                provider_session_id=_TaskProviderSessionId(
                    str(row["provider_session_id"] or ""), boundary),
            )
        except Exception:
            logger.exception("task telemetry adapter failed for %s", task_id)
            return TaskTelemetry()

    def record_task_telemetry(self, task_id: str, telemetry: TaskTelemetry,
                              *, only_missing: bool = False) -> None:
        """Persist terminal provider-response observations after process exit."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            now = time.time()
            self._store_task_telemetry(conn, task_id, telemetry, now,
                                       only_missing=only_missing)
            conn.commit()
            # #334 may write final provider usage after submit_result. Refresh
            # the shadow receipt only after that telemetry is durable.
            try:
                self._refresh_shadow_after_commit(task_id)
            except Exception:
                logger.exception("late tokenomics completion shadow refresh failed for %s", task_id)
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    @staticmethod
    def _record_review_quality_on(conn: sqlite3.Connection, review_id: str,
                                  context: object, verdict: Optional[str], now: float) -> Optional[str]:
        """Attach a committed independent verdict to the directly reviewed task."""
        if not isinstance(context, dict) or not verdict:
            return
        reviewed_id = context.get("prev_task_id")
        if not isinstance(reviewed_id, str) or not reviewed_id or reviewed_id == review_id:
            return
        latest = conn.execute(
            "SELECT verdict FROM tasks WHERE task_type='review' AND status='completed' "
            "AND task_id<>? AND CASE WHEN json_valid(context) "
            "THEN json_extract(context, '$.prev_task_id') END=? "
            "ORDER BY created_at DESC, task_id DESC LIMIT 1",
            (reviewed_id, reviewed_id),
        ).fetchone()
        if latest is None:
            return
        observed = {"approve": True, "approved": True,
                    "request_changes": False, "changes_requested": False,
                    "reject": False, "rejected": False}.get(latest["verdict"])
        row = conn.execute(
            "SELECT evidence_json FROM tokenomics_shadow_receipts WHERE task_id=?",
            (reviewed_id,),
        ).fetchone()
        if row is None:
            return
        try:
            evidence = json.loads(row["evidence_json"] or "{}")
        except (TypeError, ValueError):
            evidence = {}
        if not isinstance(evidence, dict):
            evidence = {}
        evidence["independent_review_correct"] = observed
        conn.execute(
            "UPDATE tokenomics_shadow_receipts SET evidence_json=?, evidence_updated_at=?, "
            "updated_at=? WHERE task_id=?",
            (json.dumps(evidence), now, now, reviewed_id),
        )
        return reviewed_id

    @staticmethod
    def _shadow_economics_inputs(conn: sqlite3.Connection, task_id: str) -> Optional[sqlite3.Row]:
        return conn.execute(
            """SELECT uncached_input_tokens, cache_write_tokens, cache_read_tokens,
                      output_tokens, reasoning_tokens, context_window_tokens,
                      outcome, retry_of, fallback_of, required_context_recalled,
                      recall_not_applicable,
                      codex_thread_cumulative
               FROM task_attribution WHERE task_id=?""", (task_id,)).fetchone()

    @staticmethod
    def _refresh_shadow_economics(conn: sqlite3.Connection, task_id: str, now: float,
                                  outcome: Optional[str] = None) -> None:
        economics = TaskQueue._shadow_economics_inputs(conn, task_id)
        economics_json = None
        if economics is not None:
            economics_values = dict(economics)
            codex_cumulative = economics_values.pop("codex_thread_cumulative")
            if codex_cumulative:
                economics_values["codex_thread_cumulative"] = json.loads(codex_cumulative)
            economics_json = json.dumps(economics_values)
        token_observations = {
            key: (economics[key] if economics is not None else None)
            for key in ("uncached_input_tokens", "cache_write_tokens", "cache_read_tokens",
                        "output_tokens", "reasoning_tokens")
        }
        # quota-core #80 evidence contract: NULL is an observation of unknown,
        # never an inferred false/zero. Recall applicability and
        # `required_context_recalled` are written only by the memory producer;
        # review correctness is preserved from the reviewed task's receipt
        # after a direct review verdict (#342).
        evidence = {
            "outcome": outcome or (economics["outcome"] if economics is not None and "outcome" in economics.keys() else None),
            "independent_review_correct": None,
            "required_context_recalled": (
                None if economics is None else
                (None if economics["required_context_recalled"] is None
                 else bool(economics["required_context_recalled"]))),
            "context_growth_tokens": None,
            "retry_of": (economics["retry_of"] or None) if economics is not None and "retry_of" in economics.keys() else None,
            "fallback_of": (economics["fallback_of"] or None) if economics is not None and "fallback_of" in economics.keys() else None,
            "token_observations": token_observations,
        }
        task_row = conn.execute(
            "SELECT context FROM tasks WHERE task_id=?", (task_id,)
        ).fetchone()
        try:
            task_context = json.loads(task_row["context"] or "{}") if task_row is not None else {}
        except (TypeError, ValueError):
            task_context = {}
        envelope = _quality_evidence_envelope(
            evidence,
            task_context.get("risk_declaration") if isinstance(task_context, dict) else None,
        )
        prior = conn.execute(
            "SELECT evidence_json FROM tokenomics_shadow_receipts WHERE task_id=?", (task_id,)
        ).fetchone()
        if prior is not None:
            try:
                prior_evidence = json.loads(prior["evidence_json"] or "{}")
            except (TypeError, ValueError):
                prior_evidence = {}
            if (isinstance(prior_evidence, dict)
                    and isinstance(prior_evidence.get("canary_history"), list)):
                envelope["canary_history"] = prior_evidence["canary_history"]
            if (isinstance(prior_evidence, dict)
                    and isinstance(prior_evidence.get("independent_review_correct"), bool)):
                envelope["independent_review_correct"] = prior_evidence["independent_review_correct"]
            if (isinstance(prior_evidence, dict)
                    and prior_evidence.get("recall_not_applicable") is True):
                envelope["recall_not_applicable"] = True
        conn.execute(
            """UPDATE tokenomics_shadow_receipts
               SET outcome=COALESCE(?, outcome), economics_json=?, evidence_json=?, updated_at=? WHERE task_id=?""",
            (outcome, economics_json, json.dumps(envelope), now, task_id),
        )

    def record_required_context_recalled(
        self, task_id: str, observed: Optional[bool], *,
        recall_not_applicable: bool = False,
    ) -> None:
        """Persist Context Pack recall evidence without converting unknown to false (#342)."""
        if observed is not None and not isinstance(observed, bool):
            raise TypeError("required_context_recalled must be bool or None")
        if recall_not_applicable and observed is not None:
            raise ValueError("root recall is not applicable, so observation must be None")
        conn = self._connect()
        try:
            conn.execute(
                "UPDATE task_attribution SET required_context_recalled=?, "
                "recall_not_applicable=?, updated_at=? WHERE task_id=?",
                (None if observed is None else int(observed),
                 1 if recall_not_applicable else None, time.time(), task_id),
            )
            if recall_not_applicable:
                row = conn.execute(
                    "SELECT evidence_json FROM tokenomics_shadow_receipts WHERE task_id=?",
                    (task_id,),
                ).fetchone()
                if row is not None:
                    try:
                        evidence = json.loads(row["evidence_json"] or "{}")
                    except (TypeError, ValueError):
                        evidence = {}
                    if not isinstance(evidence, dict):
                        evidence = {}
                    evidence["recall_not_applicable"] = True
                    evidence["required_context_recalled"] = None
                    now = time.time()
                    conn.execute(
                        "UPDATE tokenomics_shadow_receipts SET evidence_json=?, "
                        "evidence_updated_at=?, updated_at=? "
                        "WHERE task_id=?",
                        (json.dumps(evidence), now, now, task_id),
                    )
            conn.commit()
        finally:
            conn.close()

    def _shadow_decision_after_result(self, task_id: str, produced_at: object) -> bool:
        """A quota decision is evidence only after its source task posted a result."""
        try:
            produced = datetime.fromisoformat(str(produced_at).replace("Z", "+00:00"))
            if produced.tzinfo is None:
                return False
            produced_s = produced.timestamp()
        except (TypeError, ValueError, OverflowError, OSError):
            return False
        state = self.get_exec_state(task_id)
        posted_at = state.get("result_posted_at") if isinstance(state, dict) else None
        return isinstance(posted_at, (int, float)) and not isinstance(posted_at, bool) \
            and produced_s > posted_at

    def _cited_shadow_decision(self, task_id: str) -> Optional[tuple[dict, str]]:
        """Walk prev_task_id toward the root, citing the nearest decision."""
        task = self.get_task(task_id, compact=True)
        seen = {task_id}
        stale = None
        while task is not None:
            context = task.context if isinstance(task.context, dict) else {}
            parent_id = context.get("prev_task_id")
            if not isinstance(parent_id, str) or not parent_id or parent_id in seen:
                break
            seen.add(parent_id)
            task = self.get_task(parent_id, compact=True)
            if task is None:
                break
            shadow = shadow_recommendation_for_task_id(parent_id)
            if shadow.get("decision_source") == "quota_core_contract":
                if self._shadow_decision_after_result(parent_id, shadow.get("produced_at")):
                    return shadow, parent_id
                if stale is None:
                    stale = shadow, parent_id
            receipt = self.get_tokenomics_shadow_receipt(parent_id)
            if receipt and receipt.get("shadow_decision_source") == "quota_core_contract":
                try:
                    stored = json.loads(receipt.get("shadow_recommendation_json") or "null")
                except (TypeError, ValueError):
                    stored = None
                if (isinstance(stored, dict) and not stored.get("cited_task_id")
                        and isinstance(stored.get("recommendation"), dict)):
                    candidate = ({"decision_source": "quota_core_contract",
                                  "policy_version": receipt.get("shadow_policy_version"),
                                  "recommendation": stored["recommendation"],
                                  "raw_recommendation": json.loads(
                                      receipt.get("quality_recommendation_json") or "null"),
                                  "quality_evidence_state": receipt.get("quality_evidence_state"),
                                  "quality_veto_reason": receipt.get("quality_veto_reason"),
                                  "produced_at": stored.get("produced_at"),
                                  "contract_sha": receipt.get("shadow_contract_sha"),
                                  "reason": "shadow_only"}, parent_id)
                    if self._shadow_decision_after_result(parent_id, stored.get("produced_at")):
                        return candidate
                    if stale is None:
                        stale = candidate
        return stale

    def _refresh_shadow_after_commit(self, task_id: str, outcome: Optional[str] = None,
                                     *, only_baseline: bool = False) -> None:
        """Best-effort completion-time policy observation (#342 Option A).

        This deliberately opens a new transaction after result/telemetry has
        committed.  It can therefore never roll back admission or task
        completion, and it records a later recommendation in separate fields
        rather than laundering the immutable admission-time receipt.
        """
        inputs = self._shadow_refresh_inputs(task_id)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            self._refresh_shadow_in_txn(conn, task_id, *inputs, time.time(), outcome,
                                        only_baseline)
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def _shadow_refresh_inputs(self, task_id: str) -> tuple[dict, Optional[str], object]:
        """Everything the shadow refresh decides from, read before any write lock."""
        shadow = shadow_recommendation_for_task_id(task_id)
        cited_task_id = None
        if shadow.get("decision_source") != "quota_core_contract":
            citation = self._cited_shadow_decision(task_id)
            if citation is not None:
                shadow, cited_task_id = citation
        produced_at = shadow.get("produced_at")
        if (shadow.get("decision_source") == "quota_core_contract" and not
                self._shadow_decision_after_result(cited_task_id or task_id, produced_at)):
            shadow = {"decision_source": "baseline", "policy_version": None,
                      "recommendation": None, "reason": "decision_not_after_result",
                      "contract_sha": shadow.get("contract_sha")}
            cited_task_id = None
        return shadow, cited_task_id, produced_at

    def _refresh_shadow_in_txn(self, conn: sqlite3.Connection, task_id: str, shadow: dict,
                               cited_task_id: Optional[str], produced_at: object, now: float,
                               outcome: Optional[str], only_baseline: bool) -> None:
        """The write half of :meth:`_refresh_shadow_after_commit`; caller owns the txn."""
        self._refresh_shadow_economics(conn, task_id, now, outcome)
        receipt = conn.execute(
            "SELECT created_at, shadow_decision_source, shadow_reason, "
            "evidence_updated_at, shadow_resolved_at "
            "FROM tokenomics_shadow_receipts WHERE task_id=?", (task_id,)).fetchone()
        evidence_pending = bool(
            receipt is not None and receipt["evidence_updated_at"] is not None
            and receipt["evidence_updated_at"] > (receipt["shadow_resolved_at"] or 0))
        if receipt is None or receipt["shadow_reason"] == "UNKNOWN_NOT_IN_CONTRACT" or (
                only_baseline and receipt["shadow_decision_source"] not in (None, "baseline")
                and not evidence_pending):
            return
        if evidence_pending:
            try:
                produced = datetime.fromisoformat(str(produced_at).replace("Z", "+00:00"))
                produced_s = produced.timestamp() if produced.tzinfo is not None else None
            except (TypeError, ValueError, OverflowError, OSError):
                produced_s = None
            if (shadow["decision_source"] != "quota_core_contract"
                    or produced_s is None
                    or produced_s < receipt["evidence_updated_at"]):
                # Keep the prior decision until quota-core has evaluated
                # the new verdict evidence. A missing/old contract cannot
                # resolve the pending evidence update.
                return
        if (now - receipt["created_at"] >= TOKENOMICS_SHADOW_SETTLE_SECONDS
                and receipt["shadow_decision_source"] in (None, "baseline")
                and shadow.get("reason") in ("task_decision_unavailable",
                                            "decision_not_after_result")):
            conn.execute(
                """UPDATE tokenomics_shadow_receipts
                   SET shadow_decision_source='baseline', shadow_reason='UNKNOWN_NOT_IN_CONTRACT',
                       shadow_resolved_at=?, updated_at=? WHERE task_id=?""",
                (now, now, task_id))
            return
        conn.execute(
            """UPDATE tokenomics_shadow_receipts
               SET shadow_decision_source=?, shadow_policy_version=?,
                   shadow_recommendation_json=?, shadow_contract_sha=?,
                   shadow_resolved_at=?, shadow_reason=?, updated_at=?,
                   quality_evidence_state=CASE WHEN ?='quota_core_contract'
                       THEN ? ELSE quality_evidence_state END,
                   quality_veto_reason=CASE WHEN ?='quota_core_contract'
                       THEN ? ELSE quality_veto_reason END,
                   quality_recommendation_json=CASE WHEN ?='quota_core_contract'
                       THEN ? ELSE quality_recommendation_json END
               WHERE task_id=?""",
            (shadow["decision_source"], shadow["policy_version"],
             (json.dumps({"produced_at": produced_at,
                          "recommendation": shadow["recommendation"],
                          **({"cited_task_id": cited_task_id} if cited_task_id else {})})
              if shadow["recommendation"] is not None else None), shadow.get("contract_sha"),
             now, shadow["reason"], now,
             shadow["decision_source"],
             shadow.get("quality_evidence_state", "legacy_absent"),
             shadow["decision_source"], shadow.get("quality_veto_reason"),
             shadow["decision_source"],
             json.dumps(shadow.get("raw_recommendation", shadow["recommendation"])),
             task_id),
        )

    @staticmethod
    def _shadow_sweep_receipt(conn: sqlite3.Connection, task_id: str,
                              cutoff: float) -> Optional[sqlite3.Row]:
        # Compare the state left by the attempt, including crossing the settle
        # deadline. updated_at is only a scheduling hint, not a refresh input.
        return conn.execute(
            """SELECT created_at, created_at <= ?, shadow_contract_sha, shadow_decision_source,
                      shadow_reason, shadow_resolved_at, evidence_updated_at, evidence_json
               FROM tokenomics_shadow_receipts WHERE task_id=?""", (cutoff, task_id)).fetchone()

    def _shadow_sweep_dependencies(self, conn: sqlite3.Connection, task_id: str) -> tuple:
        """Track inputs that can change independently of the receipt or policy.

        A predecessor may post a result or acquire a stored decision while
        the live contract stays put. Use narrow reads on the sweep connection
        rather than loading tasks and execution histories on every idle tick.
        """
        lineage = {}
        current = task_id
        while current and current not in lineage:
            if current not in self._shadow_task_inputs:
                self._shadow_task_inputs[current] = conn.execute(
                    """SELECT result_posted_at,
                              CASE WHEN json_valid(context) THEN
                                  json_extract(context, '$.prev_task_id') END AS parent,
                              CASE WHEN json_valid(context) THEN
                                  json_extract(context, '$.risk_declaration') END AS risk
                       FROM tasks WHERE task_id=?""", (current,)).fetchone()
            task = self._shadow_task_inputs[current]
            if task is None:
                break
            citation = None
            if current != task_id:
                citation = conn.execute(
                    """SELECT shadow_contract_sha, shadow_policy_version,
                              shadow_recommendation_json, quality_recommendation_json,
                              quality_evidence_state, quality_veto_reason
                       FROM tokenomics_shadow_receipts WHERE task_id=?
                         AND shadow_decision_source='quota_core_contract'""", (current,)).fetchone()
            lineage[current] = (task, citation)
            if not isinstance(task["parent"], str):
                break
            current = task["parent"]
        return self._shadow_economics_inputs(conn, task_id), lineage

    def reresolve_tokenomics_shadow_receipts(self, *,
                                            limit: int = TOKENOMICS_SHADOW_SWEEP_LIMIT) -> int:
        """Refresh the oldest changed receipts, up to the batch limit.

        Pending evidence can outlive many ticks. Remember successful attempts
        even when the cited decision must stay untouched until a fresh report.
        """
        if limit < 1:
            raise ValueError("limit must be positive")
        now = time.time()
        contract_sha = shadow_recommendation_for_task_id("").get("contract_sha")
        if contract_sha is None:
            return 0
        cutoff = now - TOKENOMICS_SHADOW_SETTLE_SECONDS
        attempts = self._shadow_sweep_attempts
        selected = []
        conn = self._connect()
        try:
            # #1404's triggers cover task insert/delete, context and
            # result_posted_at. Reuse only those columns until they change;
            # receipt citations and attribution can change independently.
            version = conn.execute(
                "SELECT version FROM admission_projection_version WHERE id=1").fetchone()[0]
            if version != self._shadow_task_version:
                self._shadow_task_inputs.clear()
                self._shadow_task_version = version
            # Allow room for all previously attempted rows so skipping them
            # cannot consume the batch or starve a changed receipt.
            rows = conn.execute(
                """SELECT task_id FROM tokenomics_shadow_receipts
                   WHERE COALESCE(shadow_reason, '') != 'UNKNOWN_NOT_IN_CONTRACT'
                     AND (((shadow_decision_source IS NULL OR shadow_decision_source='baseline')
                           AND (created_at <= ? OR COALESCE(shadow_contract_sha, '') != ?))
                          OR (evidence_updated_at IS NOT NULL
                              AND evidence_updated_at > COALESCE(shadow_resolved_at, 0)))
                   ORDER BY updated_at, created_at, task_id LIMIT ?""",
                (cutoff, contract_sha, limit + len(attempts)),
            ).fetchall()
            for row in rows:
                task_id = row["task_id"]
                try:
                    dependencies = self._shadow_sweep_dependencies(conn, task_id)
                    receipt = self._shadow_sweep_receipt(conn, task_id, cutoff)
                    if attempts.get(task_id) != (contract_sha, dependencies, receipt):
                        selected.append((task_id, dependencies))
                except Exception:
                    logger.exception("tokenomics shadow input check failed for %s", task_id)
                if len(selected) == limit:
                    break
            if len(rows) < limit + len(attempts):
                # The query covered all candidates. Drop settled/deleted rows.
                eligible = {row["task_id"] for row in rows}
                attempts = {k: v for k, v in attempts.items() if k in eligible}
                self._shadow_sweep_attempts = attempts
        finally:
            conn.close()
        # #1277: one write transaction for the whole batch instead of one per
        # row. Each rollback-journal COMMIT waits for every reader to leave;
        # up to 64 of them per watchdog tick were the second-largest source
        # of lock errors on 8105. Inputs are read first, outside the lock, and
        # a SAVEPOINT keeps one bad row from undoing the others.
        prepared = []
        for task_id, dependencies in selected:
            try:
                prepared.append((task_id, dependencies, self._shadow_refresh_inputs(task_id)))
            except Exception:
                logger.exception("tokenomics shadow re-resolution failed for %s", task_id)
        if not prepared:
            return 0
        refreshed = {}
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            for task_id, dependencies, inputs in prepared:
                conn.execute("SAVEPOINT shadow_row")
                try:
                    self._refresh_shadow_in_txn(conn, task_id, *inputs, now, None, True)
                    receipt = self._shadow_sweep_receipt(conn, task_id, cutoff)
                except Exception:
                    conn.execute("ROLLBACK TO shadow_row")
                    logger.exception("tokenomics shadow re-resolution failed for %s", task_id)
                else:
                    refreshed[task_id] = (contract_sha, dependencies, receipt)
                conn.execute("RELEASE shadow_row")
            conn.commit()
        except Exception:
            with contextlib.suppress(Exception):
                conn.rollback()
            raise
        finally:
            conn.close()
        attempts.update(refreshed)
        return len(refreshed)

    @staticmethod
    def _codex_token_observations(
        conn: sqlite3.Connection, task_id: str, telemetry: TaskTelemetry,
        attribution: sqlite3.Row, usage_fields: tuple[str, ...],
    ) -> list[tuple[str, int | str | None]]:
        """Derive one task's usage from its session's last durable cumulative row."""
        cumulative = {field: getattr(telemetry, field) for field in usage_fields}
        # A result POST can precede Codex's terminal turn.completed. The
        # null adapter observation must not erase usage already captured for
        # this task, nor create a fake all-null cumulative baseline.
        if all(value is None for value in cumulative.values()):
            return []
        session = telemetry.provider_session_id or attribution["provider_session_id"]
        index = attribution["session_task_index"] or 0
        previous = None
        if index > 1 and session and session != "unknown":
            previous = conn.execute(
                """SELECT codex_thread_cumulative FROM task_attribution
                   WHERE agent='codex' AND project=? AND provider_session_id=?
                     AND session_task_index < ? AND task_id != ?
                   ORDER BY session_task_index DESC, created_at DESC LIMIT 1""",
                (attribution["project"], session, index, task_id),
            ).fetchone()
        if index > 1 and previous is None:
            logger.warning(
                "codex usage delta unavailable for task=%s: no earlier attribution "
                "for session=%s index=%s", task_id, session or "unknown", index,
            )
        previous_values = None
        if previous is not None and previous["codex_thread_cumulative"]:
            try:
                previous_values = json.loads(previous["codex_thread_cumulative"])
            except (TypeError, ValueError):
                previous_values = None
        if not isinstance(previous_values, dict):
            previous_values = {}
        observed: list[tuple[str, int | str | None]] = []
        for field, current in cumulative.items():
            if index <= 1:
                delta = current
            else:
                prior = previous_values.get(field)
                delta = (current - prior if isinstance(current, int) and
                         isinstance(prior, int) and current >= prior else None)
            observed.append((field, delta))
        observed.append(("codex_thread_cumulative", json.dumps(cumulative)))
        return observed

    @staticmethod
    def _store_task_telemetry(
        conn: sqlite3.Connection, task_id: str, telemetry: TaskTelemetry, now: float,
        *, only_missing: bool = False,
    ) -> None:
        """Persist only observed values so absent provider fields remain NULL."""
        context_pack_hash = telemetry.context_pack_hash
        if context_pack_hash is None:
            row = conn.execute(
                "SELECT context FROM tasks WHERE task_id=?", (task_id,)
            ).fetchone()
            try:
                context = json.loads(row["context"] or "{}") if row is not None else {}
            except (TypeError, ValueError):
                context = {}
            if isinstance(context, dict) and isinstance(context.get("context_pack_hash"), str):
                context_pack_hash = context["context_pack_hash"]
        fields = (
            "uncached_input_tokens", "cache_write_tokens", "cache_read_tokens",
            "output_tokens", "reasoning_tokens", "context_window_tokens",
            "stable_prefix_hash",
        )
        values = [getattr(telemetry, field) for field in fields]
        attribution = conn.execute(
            "SELECT agent, project, provider_session_id, session_task_index, "
            "codex_thread_cumulative "
            "FROM task_attribution WHERE task_id=?", (task_id,)
        ).fetchone()
        if attribution is not None and attribution["agent"] == "codex":
            observed = TaskQueue._codex_token_observations(
                conn, task_id, telemetry, attribution, fields[:6],
            )
            if only_missing and attribution["codex_thread_cumulative"]:
                try:
                    old_cumulative = json.loads(attribution["codex_thread_cumulative"])
                except (TypeError, ValueError):
                    old_cumulative = {}
                if isinstance(old_cumulative, dict):
                    for index, (field, value) in enumerate(observed):
                        if field == "codex_thread_cumulative":
                            merged = {**json.loads(value), **{
                                key: old for key, old in old_cumulative.items()
                                if old is not None
                            }}
                            observed[index] = (field, json.dumps(merged))
            observed.extend((field, value) for field, value in zip(fields[6:], values[6:])
                            if value is not None)
        else:
            observed = [(field, value) for field, value in zip(fields, values) if value is not None]
        if context_pack_hash is not None:
            observed.append(("context_pack_hash", context_pack_hash))
        assignments = [
            f"{field}=COALESCE({field}, ?)" if only_missing and field != "codex_thread_cumulative"
            else f"{field}=?"
            for field, _ in observed
        ]
        params = [value for _, value in observed]
        # Dispatch attribution is authoritative when it named a model/session;
        # a transcript fills only an absent value, never rewrites lineage.
        if telemetry.model:
            assignments.append("model=CASE WHEN model IN ('', 'unknown') THEN ? ELSE model END")
            params.append(telemetry.model)
        if telemetry.provider_session_id:
            assignments.append(
                "provider_session_id=CASE WHEN provider_session_id IN ('', 'unknown') THEN ? ELSE provider_session_id END"
            )
            params.append(telemetry.provider_session_id)
        if not assignments:
            return
        conn.execute(
            f"UPDATE task_attribution SET {', '.join(assignments)}, updated_at=? WHERE task_id=?",
            params + [now, task_id],
        )
        # A transcript path proven from a fresh task's dispatch snapshot is a
        # provider-native session binding just like one parsed from CLI output.
        # Keep it on the exact context generation that ran this task, so the
        # next dispatch can take an ordinary byte-offset boundary.
        if telemetry.provider_session_id:
            conn.execute(
                """
                UPDATE context_state SET provider_session_id=?, updated_at=?
                WHERE context_id=(SELECT context_id FROM task_attribution WHERE task_id=?)
                """,
                (telemetry.provider_session_id, now, task_id),
            )

    # ── #314 §4: cascade outbox executor primitives (lease + CAS) ─────────
    #
    # executor는 pending(및 만료된 replaying) 행을 lease로 claim → stored result_json으로
    # cascade를 재실행(server 측 _run_result_cascade) → applied로 CAS. crash한 replaying은
    # lease 만료 후 다른 owner가 안전하게 reclaim(at-most-once는 successor stable id로 보장).

    #: replaying lease 유효기간. 이보다 오래된 replaying은 crash한 owner로 간주해 회수한다.
    CASCADE_LEASE_TTL = 300.0

    def outbox_pending(self, include_replaying: bool = True) -> List[dict]:
        """처리 대기(pending) + (옵션)회수 대상 replaying 행 목록."""
        conn = self._connect()
        try:
            # Both modes must imply the partial index predicate.
            rows = conn.execute(
                "SELECT * FROM cascade_outbox WHERE state IN ('pending','replaying') "
                "AND (? OR state='pending') ORDER BY created_at ASC, rowid ASC",
                (bool(include_replaying),),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def outbox_get(self, parent_task_id: str) -> Optional[dict]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM cascade_outbox WHERE parent_task_id=?", (parent_task_id,)
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def has_superseding_review(self, parent_task_id: str) -> bool:
        """Whether a newer review supersedes this task's reviewed PR head."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT 1 FROM tasks WHERE task_type='review' "
                "AND CASE WHEN json_valid(context) "
                "THEN json_extract(context, '$.superseded_review') END=? LIMIT 1",
                (parent_task_id,),
            ).fetchone()
            return row is not None
        finally:
            conn.close()

    def _arm_test_merge(self, conn, task_id, ctx, pr, info, *, attempt):
        script = info.get("script_test") if isinstance(info, dict) else None
        head = script.get("head_sha") if isinstance(script, dict) else ""
        self.patch_context_in_txn(conn, task_id, {"suppressed_merge": {
            "pr_number": pr, "repo": ctx.get("repo") or "",
            "review_task_id": ctx.get("prev_task_id") or "",
            "head_sha": head or ctx.get("reviewed_sha") or ctx.get("expected_head_sha") or "",
            "attempt": attempt,
        }})

    def outbox_claim(self, parent_task_id: str, owner: str,
                     ttl: Optional[float] = None) -> Optional[dict]:
        """lease CAS로 outbox 행을 claim. pending이거나 **만료된 replaying**(crash 회수)일 때만
        성공. rowcount=1인 claimer만 진행(동시 replay dedup). 반환: claim한 행 dict 또는 None."""
        ttl = self.CASCADE_LEASE_TTL if ttl is None else ttl
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            now = time.time()
            attempt = uuid.uuid4().hex
            cur = conn.execute(
                "UPDATE cascade_outbox SET state='replaying', lease_owner=?, attempt_id=?, "
                "lease_expires_at=?, updated_at=? "
                "WHERE parent_task_id=? AND (state='pending' "
                "   OR (state='replaying' AND (lease_expires_at IS NULL OR lease_expires_at < ?)))",
                (owner, attempt, now + ttl, now, parent_task_id, now))
            if cur.rowcount != 1:
                conn.execute("ROLLBACK")
                return None
            row = conn.execute(
                "SELECT * FROM cascade_outbox WHERE parent_task_id=?", (parent_task_id,)
            ).fetchone()
            if row["task_type"] == "test":
                # Charge the claim before any fallible bookkeeping, including
                # reserve itself. A crashed owner cannot reset this budget.
                test = conn.execute("SELECT context, status FROM tasks WHERE task_id=?",
                                    (parent_task_id,)).fetchone()
                if test and test["status"] == "completed":
                    ctx = json.loads(test["context"])
                    merge = ctx.get("suppressed_merge")
                    if isinstance(merge, dict):
                        merge["attempt"] = merge.get("attempt", 0) + 1
                        self.patch_context_in_txn(conn, parent_task_id, {"suppressed_merge": merge})
                    else:
                        # Pre-upgrade PASS committed under STOP, without a target.
                        result = json.loads(row["result_json"])
                        pr = _normalize_pr_number(result.get("pr_number") or ctx.get("pr_number"))
                        if pr and result.get("status") == "completed":
                            self._arm_test_merge(conn, parent_task_id, ctx, pr,
                                                 result.get("error_info"), attempt=1)
            conn.execute("COMMIT")
            return dict(row) if row else None
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def outbox_mark_applied(self, parent_task_id: str, owner: str) -> bool:
        """cascade 성공 후 replaying→applied CAS. 자기 lease일 때만 적용(회수된 lease는 무효).
        반환: 적용 여부."""
        conn = self._connect()
        try:
            cur = conn.execute(
                "UPDATE cascade_outbox SET state='applied', updated_at=? "
                "WHERE parent_task_id=? AND lease_owner=? AND state='replaying'",
                (time.time(), parent_task_id, owner))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()

    def outbox_finish_claim(self, parent_task_id: str, owner: str, *,
                            state: str) -> bool:
        """Resolve a replay lease without creating a successor.

        ``expired`` is a known stale continuation; ``pending`` retains one
        whose safety check could not be completed. Both require our lease so a
        concurrent reclaimer cannot have its decision overwritten.
        """
        if state not in ("expired", "pending"):
            raise ValueError("outbox claim may only become expired or pending")
        conn = self._connect()
        try:
            cur = conn.execute(
                "UPDATE cascade_outbox SET state=?, lease_owner=NULL, attempt_id=NULL, "
                "lease_expires_at=NULL, updated_at=? WHERE parent_task_id=? "
                "AND lease_owner=? AND state='replaying'",
                (state, time.time(), parent_task_id, owner))
            conn.commit()
            return cur.rowcount == 1
        finally:
            conn.close()

    def outbox_counts(self) -> dict:
        """Counts reported by /health for pending and expired continuations."""
        conn = self._connect()
        try:
            counts = {"pending": 0, "expired": 0}
            for state, count in conn.execute(
                    "SELECT state, count(*) FROM cascade_outbox "
                    "WHERE state IN ('pending','expired') GROUP BY state"):
                counts[state] = count
            return counts
        finally:
            conn.close()

    def outbox_reopen(self, parent_task_id: str) -> bool:
        """라이브 cascade 도중 STOP이 authoritative가 돼 successor enqueue가 PausedError로 거부되면,
        이미 'applied'로 찍힌 부모 outbox를 'pending'으로 되돌린다 → 재개 후 executor가 저장된
        result_json으로 전체 cascade를 멱등 재실행(거부된 successor 포함)한다. lease도 초기화.
        이것이 리뷰어가 지적한 'PausedError가 result 없이 억제 기록 → replay 스킵' 문제의 해법이다:
        outbox에는 이미 result가 있으므로 reopen만 하면 result-carrying replay가 보장된다."""
        conn = self._connect()
        try:
            cur = conn.execute(
                "UPDATE cascade_outbox SET state='pending', lease_owner=NULL, attempt_id=NULL, "
                "lease_expires_at=NULL, updated_at=? "
                "WHERE parent_task_id=? AND state IN ('applied','replaying')",
                (time.time(), parent_task_id))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()

    def defer_test_merge(self, task_id: str, merge: dict, *, owner: str = "") -> bool:
        """Atomically retain an owed merge and reopen its result for replay."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            updated = conn.execute(
                "UPDATE cascade_outbox SET state='pending', lease_owner=NULL, "
                "attempt_id=NULL, lease_expires_at=NULL, updated_at=? "
                "WHERE parent_task_id=? AND task_type='test' AND "
                "((state='replaying' AND lease_owner=?) OR (state='applied' AND ?=''))",
                (time.time(), task_id, owner, owner)).rowcount
            if not updated:
                conn.rollback()
                return False
            self.patch_context_in_txn(conn, task_id, {"suppressed_merge": merge})
            conn.commit()
            return True
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.close()

    def finish_test_merge(self, task_id: str, owner: str, *, outcome: str, cap: int,
                          failure: Optional[dict] = None, retry: bool = False,
                          implement_id: str = "", receipt: Optional[dict] = None,
                          refusal: str = "") -> tuple[bool, Optional[tuple[str, str, str]]]:
        """Commit the lease disposition, gate and durable notice together (#1277).

        A failed transaction leaves the original lease reclaimable. Only its
        current owner can settle it or change the associated implementation.
        """
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT json_extract(context, '$.suppressed_merge') "
                               "FROM tasks WHERE task_id=?", (task_id,)).fetchone()
            merge = json.loads(row[0])
            pr, head = merge["pr_number"], merge.get("head_sha") or ""
            if retry:
                current = conn.execute("SELECT * FROM external_op WHERE op_key=?",
                                       (f"merge:pr:{pr}",)).fetchone()
                if merge_receipt_stop(current, head, cap):
                    retry = False
            changed = conn.execute(
                "UPDATE cascade_outbox SET state=?, lease_owner=NULL, attempt_id=NULL, "
                "lease_expires_at=NULL, updated_at=? WHERE parent_task_id=? "
                "AND state='replaying' AND lease_owner=?",
                ("pending" if retry else "applied", time.time(), task_id, owner)).rowcount
            if not changed:
                raise RuntimeError("test merge lease lost")
            target = merge.get("gate_task_id") or implement_id or task_id
            notice = None
            if failure or merge.get("gate_task_id"):
                previous = conn.execute("SELECT status, summary, context FROM tasks WHERE task_id=?",
                                        (target,)).fetchone()
                gate = json.loads(previous["context"]).get("merge_test_gate") or {}
                ours = (gate.get("test_task_id") == task_id and gate.get("pr_number") == pr
                        and gate.get("head_sha") == head and gate.get("replay_owed"))
                status, summary = previous["status"], previous["summary"]
                event = None
                gate_update = None
                if failure:
                    # Never overwrite a later receipt, or anything from an
                    # unsuccessful reservation. The caller excludes CI vetoes
                    # and exhausted heads before arming this compare-and-set.
                    if receipt:
                        conn.execute(
                            "UPDATE external_op SET state='failed', attempt=attempt+1, last_error=? "
                            "WHERE op_key=? AND state=? AND attempt=? AND last_error IS ?",
                            (f"head={head or 'unknown'} {failure['error']}", f"merge:pr:{pr}",
                             receipt["state"], receipt["attempt"], receipt["last_error"]))
                    if not merge.get("gate_task_id"):
                        detail = (f"pr_number={pr} head={head or 'unknown'} stage={failure['stage']} "
                                  f"recorded=True replay_owed={retry} reason={failure['error']}")
                        notice = (target, "merge_bookkeeping_failed", detail)
                    merge["gate_task_id"] = target
                    if ours or not gate or gate.get("resolved"):
                        original = gate.get("previous_summary") if ours else summary
                        parked = target != task_id and (status == "completed" or
                            (ours and gate.get("parked") and status == "needs_human"
                             and summary == gate["error"]))
                        if parked:
                            event, summary = "premerge_gate_park", failure["error"]
                        gate_update = {
                            **failure, "pr_number": pr, "head_sha": head, "test_task_id": task_id,
                            "replay_owed": retry, "parked": bool(parked), "previous_summary": original}
                    self._append_exec_event_on(conn, target, "merge_bookkeeping_failed", time.time(),
                                               test_task_id=task_id, pr_number=pr, head_sha=head,
                                               replay_owed=retry, **failure)
                elif ours:
                    gate_update = {**gate, "replay_owed": False, "resolved": outcome}
                    if gate.get("parked") and status == "needs_human" and summary == gate["error"]:
                        event, summary = "premerge_gate_restore", gate["previous_summary"]
                if gate_update is not None:
                    self.patch_context_in_txn(conn, target, {"merge_test_gate": gate_update})
                if event and not _task_state.transition(conn, target, event, (status,),
                                                        {"summary": summary}):
                    raise RuntimeError(f"merge gate transition refused: {event} for {target}")
            if retry:
                self.patch_context_in_txn(conn, task_id, {"suppressed_merge": merge})
            else:
                conn.execute("UPDATE tasks SET context=json_remove(context, '$.suppressed_merge') "
                             "WHERE task_id=?", (task_id,))
            if refusal and not notice:
                notice = (task_id, "merge_replay_refused", f"pr_number={pr} reason_code={refusal}")
            if notice:
                # Notice leases are per task/kind. A later PASS on this
                # implementation must not inherit an earlier delivery.
                if target != task_id and notice[0] == target and conn.execute(
                        "SELECT 1 FROM task_exec_events WHERE task_id=? AND event IN "
                        "('coordinator_notice_pending','coordinator_notice') "
                        "AND (event = 'coordinator_notice_pending' "
                        "     OR COALESCE(json_extract(fields, '$.posted'), 1) != 0) "
                        "AND json_extract(fields, '$.kind')=? LIMIT 1", (target, notice[1])).fetchone():
                    notice = (task_id, notice[1], notice[2])
                self._append_exec_event_on(conn, notice[0], "coordinator_notice_pending",
                                           time.time(), kind=notice[1], detail=notice[2])
            conn.commit()
            return retry, notice
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ── #314 §5: external mutation receipt (merge idempotency) ────────────

    def pending_review_comments(self, *, before: Optional[int], limit: int) -> list[dict]:
        """Page through actual reviews, including lost reservations (#1394).

        Never take over pending/expired cascades or publish a reused canary verdict.
        A cursor lets an unverifiable PR defer without starving older reviews.
        """
        conn = self._connect()
        try:
            rows = conn.execute("""
                SELECT t.rowid AS cursor, t.task_id, t.dispatch_agent, b.result_json,
                       COALESCE(op.attempt, 0) AS attempt, op.state AS op_state, op.reserved_at
                FROM tasks t
                LEFT JOIN cascade_outbox b ON b.parent_task_id=t.task_id
                LEFT JOIN external_op op ON op.op_key='comment:review:' || t.task_id
                WHERE t.task_type='review' AND t.status='completed'
                  AND t.verdict IN ('approve','request_changes')
                  AND COALESCE(t.summary, '') != ?
                  AND (t.pr_number IS NOT NULL OR CASE WHEN json_valid(t.context)
                       THEN json_extract(t.context, '$.pr_number') END IS NOT NULL)
                  AND (b.state IS NULL OR b.state='applied')
                  AND (op.op_key IS NULL OR op.state='failed'
                       OR (op.state='reserved' AND op.reserved_at < ?))
                  AND (? IS NULL OR t.rowid < ?)
                ORDER BY t.rowid DESC LIMIT ?
            """, (_CANARY_SUPPRESSED_REASON, time.time() - self.CASCADE_LEASE_TTL,
                  before, before, limit))
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def skip_review_comment(self, candidate: dict, pr_number: int, reason: str) -> None:
        """Retire a terminal candidate without overwriting a concurrent publication.

        The GitHub reads happened outside the transaction. Only replace the
        receipt seen by the scan. A missing receipt has a NULL op_state, so
        it can only be inserted, never replace a newly created reservation.
        """
        conn = self._connect()
        try:
            conn.execute("""
                INSERT INTO external_op (op_key, state, pr_number, last_error, reserved_at)
                VALUES (?, 'skipped', ?, ?, ?)
                ON CONFLICT(op_key) DO UPDATE SET state='skipped', last_error=excluded.last_error
                WHERE external_op.state=? AND external_op.attempt=? AND external_op.reserved_at=?
            """, (f"comment:review:{candidate['task_id']}", pr_number, reason, time.time(),
                  candidate["op_state"], candidate["attempt"], candidate["reserved_at"]))
            conn.commit()
        finally:
            conn.close()

    def record_review_reserve_error(self, op_key: str, pr_number: int, error: str) -> None:
        """Record a missed live attempt without overwriting another publisher's receipt."""
        conn = self._connect()
        try:
            conn.execute("""
                INSERT INTO external_op (op_key, state, pr_number, attempt, last_error, reserved_at)
                VALUES (?, 'failed', ?, 1, ?, ?)
                ON CONFLICT(op_key) DO UPDATE SET last_error=excluded.last_error
                WHERE external_op.state='failed'
            """, (op_key, pr_number, error, time.time()))
            conn.commit()
        finally:
            conn.close()

    def external_op_reserve(self, op_key: str, pr_number: Optional[int] = None, *,
                            review_retry: bool = False) -> dict:
        """외부 GitHub mutation 시작 전 **원자적 STOP admission + reservation**(§5/재리뷰).

        같은 BEGIN IMMEDIATE 트랜잭션에서 runtime_stop을 확인해, unpaused일 때만 reservation과
        admitted_epoch를 기록하고 COMMIT한다. STOP이 이 reservation보다 먼저 linearize되면(=이미
        commit되어 있으면) 같은 write-lock 도메인에서 반드시 보여 admitted=False로 차단된다 → merge/
        comment 같은 remote mutation이 시작되지 않는다. reservation이 먼저 linearize됐다면 그 atomic
        remote operation만 완료가 허용된다(reviewer 규칙 그대로).

        반환:
          - paused/판정불가 → {"admitted": False, "state": "stop_blocked"|"error"} (mutation 금지)
          - unpaused → 기존/신규 행 dict + {"admitted": True, "reserved": 신규여부}. 호출측은
            state('reserved'/'done'/'failed')로 reconciliation.

        For review comments, only the caller with claimed=True may post. A
        recovery starts at attempt 1 even when the live receipt was lost, so
        one failed recovery exhausts the two attempts (live plus recovery).
        """
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            # 같은 txn: STOP이 먼저 commit됐으면 반드시 보인다. pause.json은 여기서
            # 행으로 화해되고, 판단은 그 행만 본다(P6: 게이트-타임 2차 권위 없음).
            state = self._runtime_state_in_txn(conn)
            stop = self._read_stop_row(conn)
            if state != "ACTIVE":
                conn.execute("ROLLBACK")
                return {"admitted": False, "state": "stop_blocked", "reserved": False,
                        "reason": f"runtime STOP epoch={stop['epoch']}"}
            cur = conn.execute(
                "INSERT OR IGNORE INTO external_op "
                "(op_key, state, pr_number, attempt, admitted_epoch, reserved_at) "
                "VALUES (?, 'reserved', ?, ?, ?, ?)",
                (op_key, pr_number, int(review_retry), int(stop["epoch"]), time.time()))
            newly = cur.rowcount == 1
            # A marker read alone cannot serialize two publishers. Only one can
            # claim a failed or abandoned comment under the same STOP write lock.
            claimed = newly
            if not newly and op_key.startswith("comment:review:"):
                # A reservation predating completion cannot be publishing
                # this result. Live re-entry still verifies the marker first.
                now = time.time()
                claimed = conn.execute("""
                    UPDATE external_op SET state='reserved', reserved_at=?, admitted_epoch=?,
                        attempt=MAX(attempt, ?)
                    WHERE op_key=? AND pr_number=? AND (
                        (state='failed' AND attempt < 2) OR
                        (state='reserved' AND (reserved_at < ? OR reserved_at <
                            (SELECT status_changed_at FROM tasks WHERE task_id=?))))
                """, (now, int(stop["epoch"]), int(review_retry), op_key, pr_number,
                      now - self.CASCADE_LEASE_TTL, op_key.removeprefix("comment:review:"))).rowcount == 1
            row = conn.execute("SELECT * FROM external_op WHERE op_key=?", (op_key,)).fetchone()
            conn.execute("COMMIT")
            d = dict(row)
            d["reserved"] = newly
            if op_key.startswith("comment:review:"):
                d["claimed"] = claimed
            d["admitted"] = True
            return d
        except Exception as exc:
            conn.rollback()
            logger.exception("external_op_reserve(%s) failed closed", op_key)
            return {"admitted": False, "state": "error", "reserved": False,
                    "locked": is_sqlite_locked_error(exc), "reason": str(exc)}
        finally:
            conn.close()

    def external_op_mark(self, op_key: str, state: str, *, last_error: Optional[str] = None,
                         inc_attempt: bool = False, merge_repo: str | None = None,
                         notice: tuple[str, str, str] | None = None) -> None:
        """external_op 상태 전이. state='done'이면 done_at 기록. inc_attempt면 attempt+1(재시도 backoff/cap용)."""
        conn = self._connect()
        try:
            done_at = time.time() if state == "done" else None
            # PR numbers are repository-local. Bind the successful receipt
            # atomically to the repo actually checked or merged by the driver.
            conn.execute(
                "UPDATE external_op SET state=?, last_error=?, attempt=attempt+?, "
                "done_at=?, merge_repo=? WHERE op_key=?",
                (state, last_error, int(inc_attempt), done_at, merge_repo, op_key))
            if notice:
                # Once a terminal receipt leaves the CI scan, only the
                # watchdog can recover a notice interrupted before delivery.
                self._queue_coordinator_notice_on(conn, *notice)
            conn.commit()
        finally:
            conn.close()

    def external_op_get(self, op_key: str) -> Optional[dict]:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM external_op WHERE op_key=?", (op_key,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def pending_ci_merge_ops(self) -> list[dict]:
        """Merge receipts awaiting a CI recheck or a due coordinator reminder."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM external_op WHERE op_key LIKE 'merge:pr:%' AND ("
                "(state='reserved' AND last_error LIKE '% CI pending since=%') OR "
                "(state='skipped' AND last_error GLOB 'head=* auto_merge_disabled since=*'))")
            pending = []
            for row in rows:
                op = dict(row)
                if op["state"] == "skipped":
                    match = re.fullmatch(
                        r"head=(\S+) auto_merge_disabled since=(\d+(?:\.\d+)?) review=(.+)",
                        op["last_error"], re.DOTALL)
                    if not match or time.time() - float(match[2]) < 15 * 60:
                        continue
                    op.update(head=match[1], review_task_id=match[3])
                pending.append(op)
            return pending
        finally:
            conn.close()

    def finish_merge_handoff(self, op: dict, pr_state: str) -> tuple[str, str, str] | None:
        """Consume only the handoff we checked, persisting any wake in the same commit."""
        with contextlib.closing(self._connect()) as conn, conn:
            checked = op["last_error"].replace(" since=", f" checked={pr_state} since=", 1)
            changed = conn.execute(
                "UPDATE external_op SET last_error=? WHERE op_key=? AND state='skipped' "
                "AND merge_repo=? AND last_error=?",
                (checked, op["op_key"], op["merge_repo"], op["last_error"])).rowcount
            if not changed or pr_state in ("merged", "closed"):
                return None
            notice = (op["review_task_id"], "merge_left_to_coordinator",
                      f"pr_number={op['pr_number']} head={op['head']} "
                      f"reason_code=auto_merge_disabled pr_state={pr_state}")
            self._queue_coordinator_notice_on(conn, *notice)
            return notice

    def external_op_reset_failed_head(self, op_key: str, head_sha: str) -> Optional[dict]:
        """Give a new PR head its own retry budget in the existing merge receipt."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM external_op WHERE op_key=?", (op_key,)).fetchone()
            if row and row["state"] == "failed" and head_sha and not (
                    row["last_error"] or "").startswith(f"head={head_sha} "):
                conn.execute("UPDATE external_op SET state='reserved', attempt=0, "
                             "last_error=NULL WHERE op_key=?", (op_key,))
                row = conn.execute("SELECT * FROM external_op WHERE op_key=?", (op_key,)).fetchone()
            conn.commit()
            return dict(row) if row else None
        finally:
            conn.close()

    # ── G12 / D6: execution-state instrumentation ─────────────────────────
    #
    # Most recorders are best-effort instrumentation. A dispatcher failure's
    # end marker is admission authority for late results, so that write must
    # succeed in the same transaction as the failed task row.

    @staticmethod
    def _append_exec_event_on(conn, task_id: str, event: str, at: float, *,
                              include_none: bool = False, **fields) -> None:
        conn.execute(
            "INSERT INTO task_exec_events (task_id, event, at, fields) VALUES (?, ?, ?, ?)",
            (task_id, event, at,
             json.dumps({k: v for k, v in fields.items() if include_none or v is not None},
                        sort_keys=True)),
        )

    def _snapshot_legacy_refusal_on(self, conn, task_id: str) -> str | None:
        """Append-only delivery identity, never used as admission evidence.

        Called under BEGIN IMMEDIATE before replay mutates context. Prefer
        unique historical typed evidence preceding the first generic claim.
        A marker-only row is usable before any typed replay, provided its
        current outcome does not contradict the marker.
        """
        previous = conn.execute(
            "SELECT fields FROM task_exec_events WHERE task_id=? "
            "AND event IN ('legacy_refusal_identity', 'legacy_refusal_recovered', "
            "'legacy_refusal_unresolved') ORDER BY event_id LIMIT 1",
            (task_id,),
        ).fetchone()
        if previous:
            return json.loads(previous[0]).get("terminal_reason")
        claim = conn.execute(
            "SELECT event_id, fields FROM task_exec_events WHERE task_id=? "
            "AND event='coordinator_notice' "
            "AND json_extract(fields, '$.kind')='successor_refused' "
            "ORDER BY event_id LIMIT 1", (task_id,),
        ).fetchone()
        if not claim or json.loads(claim[1]).get("detail") is not None:
            return None
        events = conn.execute(
            "SELECT event_id, json_extract(fields, '$.terminal_reason') "
            "FROM task_exec_events WHERE task_id=? AND event='successor_refused' "
            "ORDER BY event_id", (task_id,),
        ).fetchall()
        prefix = "successor_refused: "
        before = {row[1] for row in events if row[0] < claim[0]}
        original = None
        source = None
        if len(before) == 1:
            original = next(iter(before))
            source = "preclaim_event"
        elif not events:
            row = conn.execute(
                "SELECT context FROM tasks WHERE task_id=?", (task_id,),
            ).fetchone()
            ctx = json.loads(row[0]) if row else {}
            marker = ctx.get("lineage_terminal_reason")
            if ctx.get("cascade_outcome", marker) == marker:
                original = marker
                source = "pre_replay_marker"
        if isinstance(original, str) and original.startswith(prefix) and original[len(prefix):].strip():
            self._append_exec_event_on(
                conn, task_id, "legacy_refusal_identity", time.time(),
                kind="successor_refused", terminal_reason=original,
                claim_event_id=claim[0], source=source)
            return original
        # Terminal delivery disposition, not cap proof. Preserve the original
        # delivery history and never invent a reason or resend ambiguously.
        self._append_exec_event_on(
            conn, task_id, "legacy_refusal_unresolved", time.time(),
            kind="successor_refused", claim_event_id=claim[0],
            reason="original_refusal_identity_unproven")
        logger.warning("legacy refusal delivery unresolved task=%s claim=%s",
                       task_id, claim[0])
        return None

    def _queue_coordinator_notice_on(self, conn, task_id: str, kind: str, detail: str) -> None:
        """Persist delivery intent without consuming a notice attempt or reopening a lease."""
        if not conn.execute(
            "SELECT 1 FROM task_exec_events WHERE task_id=? "
            "AND event IN ('coordinator_notice_pending', 'coordinator_notice') "
            "AND (event = 'coordinator_notice_pending' "
            "     OR COALESCE(json_extract(fields, '$.posted'), 1) != 0) "
            "AND json_extract(fields, '$.kind')=?", (task_id, kind),
        ).fetchone():
            self._append_exec_event_on(conn, task_id, "coordinator_notice_pending",
                                       time.time(), kind=kind, detail=detail)

    def conflict_rebase_notice(self, task_id: str) -> str | None:
        """A committed refusal leaves only delivery to replay, never another enqueue."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT json_extract(fields, '$.kind') FROM task_exec_events "
                "WHERE task_id=? AND event='coordinator_notice_pending' "
                "AND json_extract(fields, '$.kind') GLOB ? "
                "ORDER BY event_id DESC LIMIT 1",
                (task_id, CONFLICT_REBASE_NOTICE_PREFIX + "*")).fetchone()
            return row[0] if row else None
        finally:
            conn.close()

    @staticmethod
    def _latest_notice_on(conn, task_id: str, kind: str):
        return conn.execute(
            "SELECT event, at, event_id, json_extract(fields, '$.posted') AS posted "
            "FROM task_exec_events WHERE task_id=? "
            "AND event IN ('coordinator_notice', 'coordinator_notice_failed', "
            "'coordinator_notice_ack_pending', 'coordinator_notice_delivered', "
            "'coordinator_notice_unresolved', 'coordinator_notice_gave_up') "
            "AND json_extract(fields, '$.kind')=? ORDER BY event_id DESC LIMIT 1",
            (task_id, kind),
        ).fetchone()

    def _unresolved_notice_on(self, conn, task_id, kind, claim_id, reason):
        # GET /tasks/{id} exposes this one reconciliation row alongside the
        # original payload. It is neither a receipt nor permission to resend.
        self._append_exec_event_on(
            conn, task_id, "coordinator_notice_unresolved", time.time(),
            kind=kind, claim_event_id=claim_id, reason=reason,
            outcome="AMBIGUOUS", disposition="UNRESOLVED")
        logger.warning("conflict notice UNRESOLVED task=%s kind=%s claim=%s reason=%s",
                       task_id, kind, claim_id, reason)

    def record_unresolved_conflict_notice(self, task_id: str, kind: str, *,
                                          expired_claim_id: int | None = None) -> None:
        """Recheck under the claim lock so a stale sweep cannot undo an ack."""
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            latest = self._latest_notice_on(conn, task_id, kind)
            if not latest or latest["event"] != "coordinator_notice" or latest["posted"] == 0:
                return
            if expired_claim_id is not None and latest["event_id"] != expired_claim_id:
                return
            reason = "lease_expired" if expired_claim_id is not None else "transport_uncertain"
            self._unresolved_notice_on(conn, task_id, kind, latest["event_id"], reason)

    def claim_coordinator_notice(self, task_id: str, kind: str, *, detail: str | None = None,
                                 posted: bool = True, state_reason: str | None = None) -> bool:
        """Lease a terminal-stall notice using the existing exec event log.

        The claim is durable across watchdog ticks and process restarts. It is
        taken under the queue write lock so two reconcilers cannot both wake
        the coordinator for the same task and reason (#773). When ``posted`` is
        False (#1441), record a suppressed ``coordinator_notice`` observation
        with ``posted=false`` (deduplicating repeated suppressions without
        blocking a later actionable delivery claim or consuming attempts).
        """
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            if kind == "successor_refused" and conn.execute(
                "SELECT 1 FROM task_exec_events WHERE task_id=? "
                "AND event='legacy_refusal_unresolved'", (task_id,),
            ).fetchone():
                conn.rollback()
                return False
            if conn.execute(
                "SELECT 1 FROM task_exec_events WHERE task_id=? "
                "AND event IN ('coordinator_notice_delivered', "
                "'coordinator_notice_unresolved', 'coordinator_notice_gave_up') "
                "AND json_extract(fields, '$.kind')=? LIMIT 1",
                (task_id, kind),
            ).fetchone():
                conn.rollback()
                return False
            latest = self._latest_notice_on(conn, task_id, kind)
            now = time.time()
            if latest and latest["event"] == "coordinator_notice_ack_pending":
                # Confirmed transport. Finish the interrupted write under the
                # same lock as the claim check, without granting another send.
                try:
                    self._ack_conflict_notice_on(conn, task_id, kind)
                    conn.commit()
                except sqlite3.Error:
                    conn.rollback()
                    logger.exception("conflict notice ack still pending task=%s kind=%s",
                                     task_id, kind)
                return False
            if latest and latest["event"] == "coordinator_notice":
                if latest["posted"] == 0:
                    if not posted:
                        conn.rollback()
                        return False
                else:
                    if now - latest["at"] < _COORDINATOR_NOTICE_LEASE_S:
                        conn.rollback()
                        return False
                    if kind.startswith(CONFLICT_REBASE_NOTICE_PREFIX):
                        self._unresolved_notice_on(conn, task_id, kind, latest["event_id"],
                                                   "lease_expired")
                        conn.commit()
                        return False
            if not posted:
                fields = {"kind": kind, "detail": detail, "posted": False}
                if state_reason is not None:
                    fields["state_reason"] = state_reason
                self._append_exec_event_on(conn, task_id, "coordinator_notice",
                                           now, **fields)
                conn.commit()
                return True
            attempts = conn.execute(
                "SELECT COUNT(*) FROM task_exec_events WHERE task_id=? "
                "AND event='coordinator_notice' "
                "AND json_extract(fields, '$.kind')=? "
                "AND COALESCE(json_extract(fields, '$.posted'), 1) != 0",
                (task_id, kind),
            ).fetchone()[0]
            if attempts >= _COORDINATOR_NOTICE_MAX_ATTEMPTS:
                # Also closes pre-upgrade failure histories without sending again.
                self._append_exec_event_on(conn, task_id, "coordinator_notice_gave_up",
                                           now, kind=kind, attempts=attempts)
                conn.commit()
                return False
            self._append_exec_event_on(conn, task_id, "coordinator_notice",
                                       now, kind=kind, detail=detail)
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def recovered_refusal_notice(self, task_id: str, kind: str) -> tuple[str, str | None]:
        """Resolve a typed replay to the original lease and delivery history."""
        # Conflict intent already has an atomic, scoped identity. Never alias
        # its lease to an unrelated legacy generic refusal on the same task.
        if kind.startswith(CONFLICT_REBASE_NOTICE_PREFIX):
            return kind, None
        if kind != "successor_refused" and not kind.startswith("successor_refused:"):
            return kind, None
        conn = self._connect()
        try:
            # Watchdog-only legacy histories must also reach an explicit
            # disposition, even when a typed replay never arrives.
            if kind == "successor_refused":
                conn.execute("BEGIN IMMEDIATE")
                self._snapshot_legacy_refusal_on(conn, task_id)
                conn.commit()
            row = conn.execute(
                "SELECT fields FROM task_exec_events WHERE task_id=? "
                "AND event IN ('legacy_refusal_identity', 'legacy_refusal_recovered') "
                "ORDER BY event_id LIMIT 1",
                (task_id,),
            ).fetchone()
            unresolved = conn.execute(
                "SELECT 1 FROM task_exec_events WHERE task_id=? "
                "AND event='legacy_refusal_unresolved'", (task_id,),
            ).fetchone()
        finally:
            conn.close()
        if row:
            terminal = json.loads(row[0])["terminal_reason"]
            # Identity is sufficient even when a typed replay never arrives.
            typed_kind = "successor_refused:" + terminal[len("successor_refused: "):]
            if kind in ("successor_refused", typed_kind):
                return "successor_refused", terminal
        if unresolved:
            # Without original identity, a replay cannot safely be classified
            # as distinct. Fail closed on delivery, retaining typed events.
            return "successor_refused", None
        return kind, None

    def coordinator_notice_detail(self, task_id: str, kind: str) -> str | None:
        """Read the original delivery payload, including after a failure or lease expiry."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT json_extract(fields, '$.detail') FROM task_exec_events "
                "WHERE task_id=? AND event IN ('coordinator_notice', 'coordinator_notice_pending') "
                "AND (event = 'coordinator_notice_pending' "
                "     OR COALESCE(json_extract(fields, '$.posted'), 1) != 0) "
                "AND json_extract(fields, '$.kind')=? "
                "AND json_extract(fields, '$.detail') IS NOT NULL "
                "ORDER BY event_id LIMIT 1", (task_id, kind)).fetchone()
            return row[0] if row else None
        finally:
            conn.close()

    def defer_conflict_notice_ack(self, task_id: str, kind: str) -> None:
        """Both ack calls may have committed before losing their responses."""
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            self._ack_conflict_notice_on(conn, task_id, kind, pending=True)

    def _ack_conflict_notice_on(self, conn, task_id: str, kind: str, *, pending=False) -> None:
        if not conn.execute(
            "SELECT 1 FROM task_exec_events WHERE task_id=? "
            "AND event='coordinator_notice_delivered' AND json_extract(fields, '$.kind')=?",
            (task_id, kind),
        ).fetchone():
            event = "coordinator_notice_ack_pending" if pending else "coordinator_notice_delivered"
            self._append_exec_event_on(conn, task_id, event, time.time(), kind=kind)

    def finish_coordinator_notice(self, task_id: str, kind: str, *, delivered: bool) -> bool:
        """Record delivery and return whether a failed notice remains retryable."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            if kind.startswith(CONFLICT_REBASE_NOTICE_PREFIX):
                if delivered:
                    self._ack_conflict_notice_on(conn, task_id, kind)
                    conn.commit()
                    return False
                # A late failure cannot reopen an already reconciled claim.
                latest = self._latest_notice_on(conn, task_id, kind)
                if not latest or latest["event"] != "coordinator_notice" or latest["posted"] == 0:
                    conn.rollback()
                    return False
            self._append_exec_event_on(
                conn, task_id,
                "coordinator_notice_delivered" if delivered else "coordinator_notice_failed",
                time.time(), kind=kind)
            retryable = False
            if not delivered:
                attempts = conn.execute(
                    "SELECT COUNT(*) FROM task_exec_events WHERE task_id=? "
                    "AND event='coordinator_notice' "
                    "AND json_extract(fields, '$.kind')=? "
                    "AND COALESCE(json_extract(fields, '$.posted'), 1) != 0",
                    (task_id, kind),
                ).fetchone()[0]
                retryable = attempts < _COORDINATOR_NOTICE_MAX_ATTEMPTS
                if not retryable:
                    self._append_exec_event_on(conn, task_id, "coordinator_notice_gave_up",
                                               time.time(), kind=kind, attempts=attempts)
            conn.commit()
            return retryable
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _suppressed_notice_is_now_actionable_on(
        self, conn, task_id: str, kind: str,
    ) -> bool:
        """Recheck even older merged_pr observations made without repo identity."""
        if not isinstance(kind, str) or (kind != "lineage_end" and not kind.startswith("lineage_end:")):
            return False
        row = self._task_rows(
            conn, "WHERE task_id=? AND quarantine_field=''", (task_id,),
        ).fetchone()
        if row is None or row["status"] not in ("completed", "needs_human", "failed", "cancelled"):
            return False
        return self._lineage_notice_state_on(conn, self._task_from_row(row), kind) is None

    def retryable_coordinator_notices(self) -> list[tuple[str, str]]:
        """Reconcile expired conflict claims and return only actionable retries."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "WITH latest AS (SELECT MAX(event_id) AS event_id, task_id, "
                "json_extract(fields, '$.kind') AS kind FROM task_exec_events "
                "WHERE event IN ('coordinator_notice_pending', 'coordinator_notice', 'coordinator_notice_failed', "
                "'coordinator_notice_ack_pending', 'coordinator_notice_delivered', "
                "'coordinator_notice_unresolved', 'coordinator_notice_gave_up') "
                # A pre-upgrade ack_pending may follow a committed delivery;
                # delivered, unresolved, and gave_up fences permanently close a key.
                "GROUP BY task_id, kind HAVING "
                "MAX(event IN ('coordinator_notice_delivered', "
                "'coordinator_notice_unresolved', 'coordinator_notice_gave_up'))=0) "
                "SELECT e.task_id, latest.kind, e.event, e.at, e.event_id, "
                "json_extract(e.fields, '$.posted') AS posted "
                "FROM latest "
                "JOIN task_exec_events e ON e.event_id=latest.event_id "
                "WHERE NOT (latest.kind='successor_refused' AND EXISTS ("
                "SELECT 1 FROM task_exec_events u WHERE u.task_id=latest.task_id "
                "AND u.event='legacy_refusal_unresolved'))",
            ).fetchall()
            now = time.time()
            retryable = []
            for task_id, kind, event, at, event_id, posted in rows:
                if event == "coordinator_notice":
                    if posted == 0:
                        if self._suppressed_notice_is_now_actionable_on(conn, task_id, kind):
                            retryable.append((task_id, kind))
                        continue
                    if now - at < _COORDINATOR_NOTICE_LEASE_S:
                        continue
                    if kind.startswith(CONFLICT_REBASE_NOTICE_PREFIX):
                        self.record_unresolved_conflict_notice(
                            task_id, kind, expired_claim_id=event_id)
                        continue
                elif event not in ("coordinator_notice_pending", "coordinator_notice_failed",
                                   "coordinator_notice_ack_pending"):
                    continue
                retryable.append((task_id, kind))
            return retryable
        finally:
            conn.close()

    def coordinator_notices_gave_up_24h(self) -> int:
        """Count terminal notice delivery failures in the trailing 24 hours."""
        conn = self._connect()
        try:
            return conn.execute(
                "SELECT COUNT(*) FROM task_exec_events "
                "WHERE event='coordinator_notice_gave_up' AND at>=?",
                (time.time() - 86400,),
            ).fetchone()[0]
        finally:
            conn.close()

    def _record_claim_on(self, conn, task_id: str, at: float, *, role: Optional[str],
                         agent: Optional[str], via: str) -> None:
        """Stamp a claim inside the dequeue transaction that made it.

        Same transaction on purpose — a claim that committed without its
        record is the state D6 exists to rule out — but under a SAVEPOINT, so
        a failed record rolls back alone and the claim still commits.
        `via` names the claiming path (`tmux_push`, `dispatcher`, `mcp`,
        `http_poll`); the provider is often resolved only after the claim and
        is recorded by `record_dispatch`.
        """
        commit, fingerprint = _claim_build()
        try:
            conn.execute("SAVEPOINT exec_claim")
            conn.execute(
                "UPDATE tasks SET claimed_at = ?, claimed_by_role = ?, claimed_by_agent = ?,"
                " claimed_via = ?, claim_build_commit = ?, claim_code_fingerprint = ?"
                " WHERE task_id = ?",
                (at, role, agent, via or None, commit, fingerprint, task_id),
            )
            self._append_exec_event_on(
                conn, task_id, "claimed", at, role=role, agent=agent, via=via or None,
                build_commit=commit, code_fingerprint=fingerprint)
            conn.execute("RELEASE SAVEPOINT exec_claim")
        except Exception as exc:
            logger.exception("exec-state: claim record failed task_id=%s", task_id)
            with contextlib.suppress(Exception):
                conn.execute("ROLLBACK TO SAVEPOINT exec_claim")
                conn.execute("RELEASE SAVEPOINT exec_claim")
            if is_sqlite_locked_error(exc):
                raise

    def _record_end_on(self, conn, task_id: str, at: float, event: str, *,
                       posted: bool, strict: bool = False, **fields) -> None:
        """End the lease and log how the task ended, inside the caller's txn.

        ``posted`` is True only for `submit_result` — a result that exists. A
        server-side force-fail ends the lease too, but no result was posted,
        and `result_posted_at` must not say one was.
        """
        try:
            conn.execute("SAVEPOINT exec_end")
            conn.execute(
                "UPDATE tasks SET lease_owner = NULL, lease_expires_at = NULL"
                + (", result_posted_at = ?" if posted else "") + " WHERE task_id = ?",
                ((at, task_id) if posted else (task_id,)))
            self._append_exec_event_on(conn, task_id, event, at, **fields)
            conn.execute("RELEASE SAVEPOINT exec_end")
        except Exception as exc:
            logger.exception("exec-state: %s record failed task_id=%s", event, task_id)
            with contextlib.suppress(Exception):
                conn.execute("ROLLBACK TO SAVEPOINT exec_end")
                conn.execute("RELEASE SAVEPOINT exec_end")
            if strict or is_sqlite_locked_error(exc):
                # A dispatcher-authored failure without its end marker could
                # later admit a worker result. Roll back the whole result.
                raise

    @staticmethod
    def _is_non_enforcing_nonce_compat_error(
        conn: sqlite3.Connection, receipt: dict, exc: Exception
    ) -> bool:
        """True only for the two demonstrably authorized non-enforcing
        nonce-mint compatibility cases (never called when enforcing, never for
        post-mint savepoint/release failures, never for lock errors):

        1. Verified duplicate ``UNIQUE(receipt_id, attempt)`` on
           ``dispatch_nonces`` when non-enforcing re-dispatch reuses an
           existing attempt that already has a row in ``dispatch_nonces``.
        2. Frozen-contract ``ReceiptStoreError`` when the receipt read from
           the store already carried the synthetic J7 ``extra`` field and
           stripping ``extra`` yields a schema-valid receipt.
        """
        if isinstance(exc, sqlite3.IntegrityError):
            msg = str(exc).lower()
            if (
                "unique constraint failed" not in msg
                or "dispatch_nonces.receipt_id" not in msg
                or "dispatch_nonces.attempt" not in msg
            ):
                return False
            receipt_id = receipt.get("receipt_id") if isinstance(receipt, dict) else None
            if not receipt_id:
                return False
            try:
                attempt = int(receipt["attempt"])
            except (KeyError, TypeError, ValueError):
                return False
            row = conn.execute(
                "SELECT 1 FROM dispatch_nonces WHERE receipt_id = ? AND attempt = ? LIMIT 1",
                (receipt_id, attempt),
            ).fetchone()
            return row is not None

        if isinstance(exc, _cea_store.ReceiptStoreError):
            if "receipt violates the frozen contract:" not in str(exc):
                return False
            if not isinstance(receipt, dict) or "extra" not in receipt:
                return False
            stripped = {k: v for k, v in receipt.items() if k != "extra"}
            return (
                bool(_cea_store.validate_receipt(receipt))
                and not _cea_store.validate_receipt(stripped)
            )

        return False

    def record_dispatch(self, task_id: str, *, channel: str, agent: Optional[str] = None,
                        target: Optional[str] = None, lease_owner: Optional[str] = None,
                        lease_seconds: Optional[float] = None,
                        ts: Optional[float] = None,
                        raise_on_locked: bool = False,
                        raise_on_error: bool = False,
                        context_patch: Optional[dict] = None) -> Optional[str]:
        """Record that a claimed task was handed to a worker — the P2 DISPATCH point.

        ``channel`` uses D6's vocabulary: ``tmux_pane``, ``claude_p``,
        ``codex_exec``, ``gemini_cli``, ``api``. ``target`` is the pane id or
        ``pid:<n>``. ``lease_seconds`` is the bound the handing path enforces
        (the dispatcher's kill timeout). Pane, MCP and HTTP-poll claims pass
        :func:`claim_lease_seconds` (#887): idleness still reaps a resolvable
        pane (#231), and the lease is the backstop when the pane cannot be.
        ``context_patch`` is committed with the dispatch channel so a
        reconciler cannot observe a cloud fix dispatch without its launch head.

        Returns the **single-use dispatch nonce** minted for this attempt, or
        ``None`` when none was minted (no receipt, or the gate refused). The
        worker presents it at ``POST /tasks/{id}/start`` and again with its
        result; a return value of ``None`` therefore means the two later call
        sites have nothing to check, which is exactly what ``enforce`` must
        refuse and what ``shadow`` is here to count.

        ⛔The nonce is minted only *after* the gate answers PROCEED. Minting
          first would leave a live nonce behind for a dispatch that was refused,
          and ``UNIQUE(receipt_id, attempt)`` would then refuse the legitimate
          retry as a duplicate.
        """
        at = time.time() if ts is None else ts
        expires = at + lease_seconds if lease_seconds is not None else None

        def _dispatch_once() -> Optional[str]:
            nonce: Optional[str] = None
            conn = self._connect()
            try:
                # Own the outer transaction before any nested savepoint/write.
                # RELEASE must never publish a nonce/receipt ahead of the task,
                # context and dispatched event that authorize provider handoff.
                lineage = lineage_shadow.prepare(conn, self.db_path, task_id, "dispatch", agent, patch=context_patch)
                conn.execute("BEGIN IMMEDIATE")
                dispatch_row = conn.execute(
                    "SELECT status, task_type, context, receipt_id, dispatch_attempt "
                    "FROM tasks WHERE task_id=?",
                    (task_id,)).fetchone()
                if dispatch_row is None or dispatch_row["status"] in TERMINAL_TASK_STATUSES:
                    conn.rollback()
                    return None
                design_dispatch = False
                if dispatch_row["task_type"] == "implement":
                    effective = json.loads(dispatch_row["context"])
                    design_dispatch = effective.get("capability_id") == "lineage_design_round"
                    effective.update(context_patch or {})
                    try:
                        check_design_route(conn, task_id, effective, agent)
                    except LineageHumanGateError as exc:
                        point = _cea_validator.ValidationPoint.DISPATCH
                        result = _cea_validator.ValidationResult(
                            point, _CeaOutcome.HELD, exc.reason, dispatch_row["receipt_id"])
                        raise AdmissionRefused(_cea_callsites.GateOutcome(
                            point, result, proceed=False, enforced=True)) from exc
                receipt_id, receipt = self._cea_receipt_for_task_on(conn, task_id)
                if receipt is None:
                    # A pre-2c row: there is no receipt, so DISPATCH cannot be asked
                    # and no nonce is minted — the two later call sites will have
                    # nothing to check. Say so once, durably (#s4i item 2). The
                    # refusal for such a row lives at claim; dispatch only counts.
                    legacy_config = self.cea_config()
                    if legacy_config.recording:
                        self._cea_report_legacy_row_on(conn, task_id, point="dispatch",
                                                       config=legacy_config, at=at)
                else:
                    engine = self.cea_engine()
                    dispatch_config = self.cea_config_for_receipt(receipt)
                    if not dispatch_config.recording:
                        # `off`: no verdict, but the nonce is still minted below —
                        # it is the executor-binding protocol, not a judgement.
                        gate = _cea_callsites.gate_off(
                            _cea_validator.ValidationPoint.DISPATCH, receipt)
                    else:
                        gate = _cea_callsites.gate_dispatch(
                            receipt, attempt=receipt.get("attempt"),
                            current=_cea_callsites.current_inputs(
                                engine, receipt, already_claimed=True),
                            config=dispatch_config)
                    if not gate.proceed:
                        logger.warning("cea: dispatch refused for %s — %s", task_id, gate.reason)
                        raise AdmissionRefused(gate)
                    if hasattr(engine, "mint_dispatch_nonce"):
                        conn.execute("SAVEPOINT cea_mint_nonce")
                        minted = False
                        try:
                            if design_dispatch:
                                # Bind actual producer and attempt to the nonce revision.
                                provenance = dict(receipt.get("provenance") or {})
                                provenance["design_dispatch"] = {
                                    "agent": agent, "at": at,
                                    "attempt": (dispatch_row["dispatch_attempt"] or 0) + 1,
                                    "receipt_attempt": receipt["attempt"],
                                }
                                receipt = dict(receipt, provenance=provenance)
                            _updated, _minted_nonce = engine.mint_dispatch_nonce(conn, receipt)
                            minted = True
                            conn.execute("RELEASE SAVEPOINT cea_mint_nonce")
                            nonce = _minted_nonce
                        except Exception as exc:
                            nonce = None
                            try:
                                conn.execute("ROLLBACK TO SAVEPOINT cea_mint_nonce")
                                conn.execute("RELEASE SAVEPOINT cea_mint_nonce")
                            except Exception as rb_exc:
                                logger.warning(
                                    "cea: dispatch nonce savepoint rollback failed for %s",
                                    task_id, exc_info=True,
                                )
                                if is_sqlite_locked_error(exc):
                                    raise exc from rb_exc
                                raise
                            # A nonce that could not be minted is a dispatch the two
                            # later call sites cannot check. Say so; do not invent one.
                            logger.warning("cea: dispatch nonce mint failed for %s", task_id,
                                           exc_info=True)
                            if is_sqlite_locked_error(exc) or minted or dispatch_config.enforcing:
                                raise
                            if raise_on_error and not self._is_non_enforcing_nonce_compat_error(
                                conn, receipt, exc
                            ):
                                raise
                cur = conn.execute(
                    "UPDATE tasks SET dispatched_at = ?, dispatch_channel = ?, dispatch_agent = ?,"
                    " dispatch_target = ?, dispatch_attempt = COALESCE(dispatch_attempt, 0) + 1,"
                    " lease_owner = ?, lease_expires_at = ?"
                    " WHERE task_id = ?",
                    (at, channel, agent, target, lease_owner, expires, task_id),
                )
                if cur.rowcount:
                    conn.execute(
                        "UPDATE tasks SET context=json_remove(context, '$.memory_delivery') WHERE task_id=?",
                        (task_id,))
                    conn.execute(
                        "UPDATE task_attribution SET required_context_recalled=NULL WHERE task_id=?",
                        (task_id,))
                    if context_patch:
                        row = conn.execute(
                            "SELECT context FROM tasks WHERE task_id = ?", (task_id,)
                        ).fetchone()
                        task_context = json.loads(row["context"] or "{}")
                        task_context.update(context_patch)
                        conn.execute("UPDATE tasks SET context = ? WHERE task_id = ?",
                                     (json.dumps(task_context), task_id))
                    lineage_shadow.store(conn, task_id, lineage, at, "dispatch")
                    attempt = conn.execute(
                        "SELECT dispatch_attempt FROM tasks WHERE task_id = ?", (task_id,)
                    ).fetchone()[0]
                    self._append_exec_event_on(
                        conn, task_id, "dispatched", at, channel=channel, agent=agent,
                        target=target, attempt=attempt, lease_owner=lease_owner,
                        receipt_attempt=receipt["attempt"] if design_dispatch and nonce else None,
                        lease_expires_at=expires)
                conn.commit()
                return nonce
            except Exception:
                # An uncertain rollback must propagate to strict callers too;
                # never hide it behind the original refusal or write failure.
                nonce = None
                conn.rollback()
                raise
            finally:
                conn.close()

        try:
            if raise_on_locked or raise_on_error:
                return _dispatch_once()
            return retry_on_sqlite_lock(_dispatch_once)
        except AdmissionRefused:
            raise
        except sqlite3.OperationalError as exc:
            logger.exception("exec-state: dispatch record failed task_id=%s", task_id)
            if (raise_on_locked and is_sqlite_locked_error(exc)) or raise_on_error:
                raise
        except Exception:
            logger.exception("exec-state: dispatch record failed task_id=%s", task_id)
            if raise_on_error:
                raise
        return None

    def bind_dispatch_target(self, task_id: str, *, target: str,
                             lease_owner: Optional[str] = None,
                             raise_on_locked: bool = False,
                             raise_on_error: bool = False) -> None:
        """Name the executor of a dispatch that was already decided.

        The DISPATCH gate answers before a subprocess exists, because the nonce
        it mints has to be *in* the prompt that spawns it. So the pid is bound
        afterwards. Callers that own a retry/fail-closed boundary pass
        ``raise_on_locked=True, raise_on_error=True``; direct callers still get
        bounded retry on SQLite lock contention rather than silently losing the pid.
        """
        def _write_once() -> None:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE tasks SET dispatch_target = ?, lease_owner = COALESCE(?, lease_owner)"
                    " WHERE task_id = ?", (target, lease_owner, task_id))
                conn.commit()
            except Exception:
                with contextlib.suppress(Exception):
                    conn.rollback()
                raise
            finally:
                conn.close()

        try:
            if raise_on_locked or raise_on_error:
                _write_once()
            else:
                retry_on_sqlite_lock(_write_once)
        except sqlite3.OperationalError as exc:
            logger.exception("exec-state: dispatch target bind failed task_id=%s", task_id)
            if (raise_on_locked and is_sqlite_locked_error(exc)) or raise_on_error:
                raise
        except Exception:
            logger.exception("exec-state: dispatch target bind failed task_id=%s", task_id)
            if raise_on_error:
                raise

    def start_execution(self, task_id: str, nonce: Optional[str], *,
                        presenter: Optional[str] = None) -> dict:
        """P2 EXECUTE_START — the one-shot go/no-go a pane asks for before it works.

        Serves ``POST /tasks/{task_id}/start {"nonce": ...}``. Returns
        ``{"go": bool, ...}``; the pane runs only on ``go``.

        The nonce is spent here, atomically (``store.consume_nonce`` is a
        conditional UPDATE), so two panes that both received the same task block
        cannot both start: the second one's spend loses and it is told so. The
        receipt moves ``CLAIMED → RUNNING`` in the same transaction.

        ⛔``nonce_unused`` comes from the nonce table, never from the receipt's
          own ``dispatch_nonces`` array. The receipt is caller-controlled data at
          all five points; the claim table is not.
        """
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            task_row = conn.execute("SELECT status, receipt_id FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            if task_row is not None and task_row["status"] == "cancelled":
                conn.execute("ROLLBACK")
                return {"go": False, "task_id": task_id, "receipt_id": task_row["receipt_id"],
                        "outcome": "BLOCK", "enforced": True,
                        "reason": "CANCELLED_ATTEMPT: task cancellation invalidated this authorization"}
            receipt_id, receipt = self._cea_receipt_for_task_on(conn, task_id)
            if receipt is None:
                conn.execute("ROLLBACK")
                return {"go": not _cea_callsites.enforcing(self.cea_config()),
                        "task_id": task_id, "receipt_id": receipt_id,
                        "reason": "NO_RECEIPT: this task row predates the receipt requirement, "
                                  "so there is nothing to check (P2)",
                        "outcome": None, "enforced": _cea_callsites.enforcing(self.cea_config())}
            engine = self.cea_engine()
            row = _cea_store.nonce_row(conn, nonce) if nonce else None
            gate_config = self.cea_config_for_receipt(receipt)
            if not gate_config.recording:
                gate = _cea_callsites.gate_off(
                    _cea_validator.ValidationPoint.EXECUTE_START, receipt)
            else:
                gate = _cea_callsites.gate_execute_start(
                    receipt, nonce=nonce,
                    current=_cea_callsites.current_inputs(
                        engine, receipt, presenter=presenter, already_dispatched=True,
                        nonce_unused=(None if row is None else row.get("used_at") is None)),
                    config=gate_config)
            spent = False
            if gate.proceed and nonce:
                # ⛔Tag *who* spent it. RESULT reads this back to tell
                #   "EXECUTE_START ran" from "somebody spent the nonce"; an
                #   untagged spend would let a result present an unspent nonce
                #   and look started (Codex review of 4d8538d, P1).
                spent = _cea_store.consume_nonce(
                    conn, nonce, used_by=_cea_store.consumer_tag(presenter or task_id))
                if not spent and gate.enforced:
                    # Lost the race for a single-use nonce: somebody else is
                    # already running this attempt.
                    conn.execute("ROLLBACK")
                    return {"go": False, "task_id": task_id, "receipt_id": receipt_id,
                            "outcome": "BLOCK", "enforced": True,
                            "reason": "NONCE_REUSED: the dispatch nonce was already spent "
                                      "(P4: single-use)"}
            if gate.proceed:
                self._cea_transition_in_txn(conn, engine, receipt_id, "RUNNING",
                                            note=f"execute_start: {gate.outcome.value}")
            conn.execute("COMMIT")
            answer = {"go": bool(gate.proceed), "task_id": task_id, "receipt_id": receipt_id,
                      "outcome": gate.outcome.value, "reason": gate.reason,
                      "enforced": gate.enforced, "nonce_spent": spent}
            if not gate.enforced and gate.outcome.value != "PROCEED":
                # #409: the gate's reason prose ("… re-admission requires …")
                #   reads as a refusal on its own. Label it on the go path so no
                #   field of the answer contradicts `go`. The enforced answer
                #   never reaches here and stays byte-identical.
                # PR #818: there is no "shadow mode" label any more — the
                #   historical value resolves to `off` (owner 2026-10-21), so a
                #   non-enforced verdict is advisory whatever was written. The
                #   `shadow_outcome` key is kept for clients already reading it.
                answer.update(advisory=True, shadow_outcome=gate.outcome.value,
                              reason="advisory (not enforced): " + str(gate.reason),
                              instruction=(
                                  "advisory verdict: not enforced — proceed; decide on go only"))
                if gate.review_required:
                    answer["review_required"] = True
            return answer
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def record_heartbeat(self, task_id: str, *, source: str, ts: Optional[float] = None) -> None:
        """Latest observed sign of life. Snapshot only — a heartbeat every
        tick in the history would bury the transitions it exists for.

        ``source`` says what was observed (`pane_busy`, `output_progress`,
        `worker_checkpoint`). ``output_progress`` means the dispatcher's
        subprocess log grew; it is the activity signal used by the idle timer.
        """
        at = time.time() if ts is None else ts

        def _write_once() -> None:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE tasks SET last_heartbeat_at = ?, last_heartbeat_source = ?"
                    " WHERE task_id = ? AND status = 'in_progress'",
                    (at, source, task_id),
                )
                conn.commit()
            finally:
                conn.close()

        try:
            retry_on_sqlite_lock(_write_once)
        except Exception:
            logger.exception("exec-state: heartbeat record failed task_id=%s", task_id)

    def get_exec_state(self, task_id: str) -> Optional[dict]:
        """Snapshot columns plus the ordered event history, for GET /tasks/{id}."""
        conn = self._connect()
        try:
            row = conn.execute(
                f"SELECT {', '.join(EXEC_STATE_COLUMNS)} FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if row is None:
                return None
            out = {key: row[key] for key in EXEC_STATE_COLUMNS}
            out["events"] = [
                {"event_id": e["event_id"], "event": e["event"], "at": e["at"],
                 **json.loads(e["fields"] or "{}")}
                for e in conn.execute(
                    "SELECT event_id, event, at, fields FROM task_exec_events"
                    " WHERE task_id = ? AND event != 'missing_risk_metadata' "
                    "ORDER BY event_id", (task_id,))
            ]
            return out
        finally:
            conn.close()

    def defer_push_delivery(self, task_id: str, pane_id: str, reason: str, *,
                            max_refusals: int, backoff_s: float) -> Optional[int]:
        """Back off a task whose tmux push was refused by its pane (G_DT).

        Counts refusals per pane in the task context (`push_refusals`), sets
        `push_not_before` (exponential: ``backoff_s * 2**(n-1)``), and puts the
        task back to pending — in one transaction, so the count and the
        requeue cannot disagree. Returns the count for this pane.

        At ``max_refusals`` the task is left in_progress and NOT requeued: the
        caller ends it visibly. Returns None if the task was not in_progress.
        """
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT status, context FROM tasks WHERE task_id = ?",
                               (task_id,)).fetchone()
            if row is None or row["status"] != "in_progress":
                conn.execute("ROLLBACK")
                return None
            ctx = json.loads(row["context"] or "{}")
            refusals = dict(ctx.get("push_refusals") or {})
            count = int(refusals.get(pane_id, 0)) + 1
            refusals[pane_id] = count
            ctx["push_refusals"] = refusals
            ctx["push_refusal_reason"] = reason
            ctx["push_not_before"] = time.time() + backoff_s * (2 ** (count - 1))
            status = "in_progress" if count >= max_refusals else "pending"
            if status == "pending":
                # §8: the receipt has to come back with the row (s4h).
                requeued, _gate = self.requeue_through_gate(
                    conn, task_id, path="queue.defer_push_delivery",
                    reason=f"pane {pane_id} refused: {reason}")
                if not requeued:
                    conn.execute("ROLLBACK")
                    return None
                # ⛔Re-read: requeue_through_gate patched the row's context with
                #   the §8 answer, and writing the stale copy back would drop it.
                row2 = conn.execute("SELECT context FROM tasks WHERE task_id = ?",
                                    (task_id,)).fetchone()
                if row2 is not None:
                    merged = json.loads(row2["context"] or "{}")
                    merged.update(ctx)
                    ctx = merged
            conn.execute("UPDATE tasks SET context = ?, status = ? WHERE task_id = ?",
                         (json.dumps(ctx), status, task_id))
            conn.execute("COMMIT")
            return count
        except Exception:
            with contextlib.suppress(Exception):
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def defer_integration_wait(self, task_id: str, wait: dict, *, expected_status: str,
                               expected_head_sha: str) -> bool:
        """CAS deferral only; source tests remain recoverable until real replacement."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT status, context FROM tasks WHERE task_id=?", (task_id,)).fetchone()
            if not row or row["status"] != expected_status:
                return False
            ctx = json.loads(row["context"] or "{}")
            if (ctx.get("expected_head_sha") or ctx.get("reviewed_sha")) != expected_head_sha:
                return False
            ctx.update(auto_batch_wait=wait, push_refusal_reason="integration_review",
                       push_not_before=wait["expires_at"])
            conn.execute("UPDATE tasks SET context=? WHERE task_id=?", (json.dumps(ctx), task_id))
            self._append_exec_event_on(conn, task_id, "integration_review_wait", time.time(), **wait)
            conn.commit()
            return True

    def release_integration_wait(self, task_id: str, review_id: str, *,
                                 replacement_unusable: bool = False) -> bool:
        """Return a waiting source to its normal test path.

        ``replacement_unusable`` is passed only after #1148 supersession of the
        live replacement cancelled nothing for this source: a row by that name
        is not coverage, so its status must not keep the source waiting. The
        union review is then left alone, since it may still cover others.

        The release disposition is source-specific and complete: the
        ``auto_batch_producer`` marker goes with the wait, so the next claim
        of this source cannot rejoin the review it was just released from
        (#1229 r3). The producer, its review and any running union test are
        untouched; they may still cover other sources.
        """
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT context FROM tasks WHERE task_id=? AND status='pending'", (task_id,)).fetchone()
            if not row:
                return False
            ctx = json.loads(row["context"] or "{}")
            if ctx.get("auto_batch_wait", {}).get("review_id") != review_id:
                return False
            replacement = conn.execute("SELECT status FROM tasks WHERE task_id=?",
                                       (f"test-{review_id}",)).fetchone()
            if (not replacement_unusable and replacement
                    and replacement["status"] in ("pending", "in_progress")):
                return False
            review = conn.execute("SELECT context FROM tasks WHERE task_id=?", (review_id,)).fetchone()
            if review and not replacement_unusable:
                review_context = json.loads(review["context"] or "{}")
                review_context["auto_batch_abandoned"] = True
                conn.execute("UPDATE tasks SET context=? WHERE task_id=?",
                             (json.dumps(review_context), review_id))
            ctx.pop("auto_batch_wait", None)
            producer = ctx.pop("auto_batch_producer", None)
            if ctx.get("push_refusal_reason") == "integration_review":
                ctx.pop("push_refusal_reason", None)
                ctx.pop("push_not_before", None)
            conn.execute("UPDATE tasks SET context=? WHERE task_id=?", (json.dumps(ctx), task_id))
            self._append_exec_event_on(conn, task_id, "integration_review_released", time.time(),
                                       review_id=review_id, producer=producer,
                                       replacement_unusable=replacement_unusable)
            conn.commit()
            return True

    def defer_prep_retry(self, task_id: str, *, delay_s: float, prep_error: str) -> bool:
        """Requeue a task whose worktree prep failed transiently, once (#896).

        A git ``TimeoutExpired`` under host load is infrastructure, not a
        broken task. In one transaction this counts the attempt
        (``prep_retry_count``), sets ``push_not_before`` with reason
        ``prep_transient`` (honoured by every dequeue) and requeues through the
        §8 gate. Returns False if the task was not in_progress or the gate kept
        it — the caller then ends it as before.
        """
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT status FROM tasks WHERE task_id = ?",
                               (task_id,)).fetchone()
            if row is None or row["status"] != "in_progress":
                conn.execute("ROLLBACK")
                return False
            requeued, _gate = self.requeue_through_gate(
                conn, task_id, path="queue.defer_prep_retry",
                reason=f"{PREP_TRANSIENT}: {prep_error}")
            if not requeued:
                conn.execute("COMMIT")   # keep the refusal's runtime event
                return False
            if (_gate is not None and _gate.outcome is _CeaOutcome.RE_ADMIT
                    and _gate.enforced):
                # ⛔The receipt would be SUPERSEDED and a pending row on it could
                #   never be claimed again. Leave the task in_progress; the
                #   caller ends it in needs_human exactly as before #896.
                conn.execute("ROLLBACK")
                return False
            # ⛔Re-read: requeue_through_gate patched the context (§8 answer).
            ctx = json.loads(conn.execute("SELECT context FROM tasks WHERE task_id = ?",
                                          (task_id,)).fetchone()["context"] or "{}")
            now = time.time()
            ctx.update({"prep_retry_count": int(ctx.get("prep_retry_count") or 0) + 1,
                        "prep_retry_error": prep_error,
                        "push_not_before": now + delay_s,
                        "push_refusal_reason": PREP_TRANSIENT})
            conn.execute(
                "UPDATE tasks SET context = ?, status = 'pending', claim_source = '' "
                "WHERE task_id = ? AND status = 'in_progress'",
                (json.dumps(ctx), task_id))
            self._record_end_on(conn, task_id, now, "requeued", posted=False,
                                not_before=now + delay_s, waste_reason=PREP_TRANSIENT,
                                waste_class="infra", prep_error=prep_error)
            conn.execute("COMMIT")
            return True
        except Exception:
            with contextlib.suppress(Exception):
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def defer_provider_capacity(self, task_id: str, *, delay_s: float, blocked_after_s: float,
                                provider_tag: str = "codex_capacity") -> Optional[dict]:
        """Requeue a task its provider refused for capacity, not before ``delay_s`` (#581).

        Capacity is an external outage, not a task failure: there is no
        attempt cap here and the task never ends from capacity alone. In one
        transaction it sets ``push_not_before`` with ``push_refusal_reason =
        provider_tag`` (honoured by every dequeue), counts the streak in the
        context, requeues through the §8 gate, and records the end as
        ``requeued`` with ``waste_reason='provider_capacity'`` (infra waste —
        tokenomics consumers exclude it from the #80 cohort). Once the streak
        has lasted ``blocked_after_s`` it appends ``provider_capacity_blocked``
        once, for the coordinator. Returns the streak state, or None if the
        task was not in_progress or the gate kept it.

        ⛔When the gate answers ``RE_ADMIT`` under enforcement (the attempt
          budget is spent, or B drifted), the receipt is SUPERSEDED and a
          pending row on it could never be claimed again. The row is then NOT
          put back to pending: it stays in_progress, the result carries
          ``readmit=True``, and the caller re-admits the work as a successor
          through admission (``server._readmit_provider_capacity``) and
          cancels this row. Nothing here mints or repoints a receipt.
        """
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT status, context FROM tasks WHERE task_id = ?",
                               (task_id,)).fetchone()
            if row is None or row["status"] != "in_progress":
                conn.execute("ROLLBACK")
                return None
            now = time.time()
            ctx = json.loads(row["context"] or "{}")
            count = int(ctx.get("provider_capacity_count") or 0) + 1
            since = float(ctx.get("provider_capacity_since") or now)
            blocked = (now - since >= blocked_after_s
                       and not ctx.get("provider_capacity_blocked_at"))
            requeued, _gate = self.requeue_through_gate(
                conn, task_id, path="queue.defer_provider_capacity",
                reason=f"{PROVIDER_CAPACITY}: {provider_tag}")
            if not requeued:
                conn.execute("COMMIT")   # keep the refusal's runtime event
                return None
            readmit = bool(_gate is not None and _gate.outcome is _CeaOutcome.RE_ADMIT
                           and _gate.enforced)
            # ⛔Re-read: requeue_through_gate patched the context (§8 answer).
            ctx = json.loads(conn.execute("SELECT context FROM tasks WHERE task_id = ?",
                                          (task_id,)).fetchone()["context"] or "{}")
            ctx.update({"push_not_before": now + delay_s,
                        "push_refusal_reason": provider_tag,
                        "provider_capacity_count": count,
                        "provider_capacity_since": since})
            if blocked:
                ctx["provider_capacity_blocked_at"] = now
            if readmit:     # stays in_progress until the caller cancels it
                conn.execute("UPDATE tasks SET context = ? WHERE task_id = ?",
                             (json.dumps(ctx), task_id))
            else:
                conn.execute(
                    "UPDATE tasks SET context = ?, status = 'pending', claim_source = '' "
                    "WHERE task_id = ? AND status = 'in_progress'",
                    (json.dumps(ctx), task_id))
            waste = {"waste_reason": PROVIDER_CAPACITY, "waste_class": "infra",
                     "provider_tag": provider_tag, "capacity_refusals": count,
                     "capacity_since": since}
            if readmit:
                self._append_exec_event_on(conn, task_id, "provider_capacity_readmit", now,
                                           gate_reason=_gate.reason, **waste)
            else:
                self._record_end_on(conn, task_id, now, "requeued", posted=False,
                                    not_before=now + delay_s, **waste)
            if blocked:
                self._append_exec_event_on(conn, task_id, "provider_capacity_blocked", now,
                                           blocked_for_s=round(now - since, 1), **waste)
            conn.execute("COMMIT")
            return {"count": count, "since": since, "not_before": now + delay_s,
                    "blocked": blocked, "readmit": readmit}
        except Exception:
            with contextlib.suppress(Exception):
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def requeue(self, task_id: str, *, reason: str = "") -> None:
        """Roll an in_progress task back to pending so it can be dequeued again.

        A §8 re-admission: the receipt moves with the row
        (:meth:`requeue_through_gate`), inside one ``BEGIN IMMEDIATE`` so the
        two cannot end up describing different tasks.
        """
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, lease_owner FROM tasks WHERE task_id = ?",
                (task_id,)).fetchone()
            if row is None or row["status"] != "in_progress":
                conn.execute("ROLLBACK")
                return
            unspawned = bool(row["lease_owner"]
                             and str(row["lease_owner"]).endswith(":pending"))
            requeued, _gate = self.requeue_through_gate(conn, task_id, path="queue.requeue",
                                                        reason=reason)
            if not requeued:
                if unspawned:
                    self._append_exec_event_on(
                        conn, task_id, "dispatch_unspawned", time.time(),
                        launch_state="not_launched", provider_launched=False,
                        **({"reason": reason} if reason else {}))
                conn.execute("COMMIT")   # keep the refusal's runtime event
                return
            conn.execute(
                "UPDATE tasks SET status = 'pending', claim_source = '' "
                "WHERE task_id = ? AND status = 'in_progress'",
                (task_id,),
            )
            # G12: the lease ends with the claim; the history keeps both.
            end_fields: dict = {"reason": reason} if reason else {}
            if unspawned:
                end_fields.update(launch_state="not_launched", provider_launched=False)
            self._record_end_on(conn, task_id, time.time(), "requeued", posted=False, **end_fields)
            conn.execute("COMMIT")
        except Exception:
            with contextlib.suppress(Exception):
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def park_codex_quota(self, task_id: str, *, failed_at: float,
                         reset_at: Optional[float],
                         account_fingerprint: Optional[str]) -> bool:
        """Hold an exhausted Codex claim on its existing task row (#653)."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT status FROM tasks WHERE task_id=?",
                               (task_id,)).fetchone()
            if row is None or row["status"] != "in_progress":
                conn.rollback()
                return False
            marker = {
                "failed_at": failed_at, "reset_at": reset_at,
                "account_fingerprint": account_fingerprint,
            }
            conn.execute(
                "UPDATE tasks SET status='blocked', claim_source='', "
                "summary='codex_quota_exhausted', error_info=? WHERE task_id=? "
                "AND status='in_progress'",
                (json.dumps({"reason": "codex_quota_exhausted",
                             "codex_quota_hold": marker}), task_id))
            self._record_end_on(conn, task_id, failed_at, "codex_quota_parked",
                                posted=False, reset_at=reset_at)
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def codex_quota_holds(self) -> List[dict]:
        """Read only rows carrying the durable quota marker, including a probe."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT task_id, status, error_info, dispatched_at, dispatch_target FROM tasks "
                "WHERE error_info LIKE '%\"codex_quota_hold\"%' "
                "ORDER BY created_at, task_id").fetchall()
            holds = []
            for row in rows:
                try:
                    marker = json.loads(row["error_info"] or "{}").get("codex_quota_hold")
                except (TypeError, ValueError):
                    continue
                if isinstance(marker, dict):
                    holds.append({"task_id": row["task_id"], "status": row["status"],
                                  "marker": marker, "dispatched_at": row["dispatched_at"],
                                  "dispatch_target": row["dispatch_target"]})
            return holds
        finally:
            conn.close()

    def codex_quota_probes(self, *, since: float) -> List[dict]:
        """Recover dispatched probes after a completed result clears error_info."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT t.task_id, t.status, t.dispatched_at, t.dispatch_target, "
                "e.at, e.fields, EXISTS (SELECT 1 FROM task_exec_events parked "
                "WHERE parked.task_id=e.task_id AND parked.event='codex_quota_parked' "
                "AND parked.event_id>e.event_id) AS reparked FROM task_exec_events e "
                "JOIN tasks t ON t.task_id=e.task_id "
                "WHERE e.event='codex_quota_resumed' AND e.at>=? ORDER BY e.at DESC",
                (since,)).fetchall()
            probes = []
            for row in rows:
                try:
                    if not json.loads(row["fields"] or "{}").get("probe"):
                        continue
                except (TypeError, ValueError):
                    continue
                probes.append({"task_id": row["task_id"], "status": row["status"],
                               "marker": {"probe": True, "resumed_at": row["at"]},
                               "reparked": bool(row["reparked"]),
                               "dispatched_at": row["dispatched_at"],
                               "dispatch_target": row["dispatch_target"]})
            return probes
        finally:
            conn.close()

    def resume_codex_quota(self, task_id: str, *, probe: bool, now: float) -> bool:
        """Requeue a parked task once, through STOP and the existing CEA gate."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT status, context, error_info FROM tasks WHERE task_id=?",
                               (task_id,)).fetchone()
            if row is None or row["status"] != "blocked" or self._stop_active_in_txn(conn):
                conn.rollback()
                return False
            error_info = json.loads(row["error_info"] or "{}")
            marker = error_info.get("codex_quota_hold")
            if not isinstance(marker, dict):
                conn.rollback()
                return False
            admitted, gate = self.requeue_through_gate(
                conn, task_id, path="queue.resume_codex_quota", reason="codex quota ready")
            if not admitted or (gate is not None and gate.outcome is _CeaOutcome.RE_ADMIT
                                and gate.enforced):
                conn.rollback()
                return False
            marker.update({"probe": probe, "resumed_at": now})
            # §8 writes cea_requeue into context, but a broker-signed claim
            # binds that context. Its decision is already in the receipt
            # lifecycle; keep this task's signed payload unchanged.
            conn.execute("UPDATE tasks SET status='pending', claim_source='', context=?, error_info=? "
                         "WHERE task_id=? AND status='blocked'",
                         (row["context"], json.dumps(error_info), task_id))
            self._append_exec_event_on(conn, task_id, "codex_quota_resumed", now,
                                       probe=probe)
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _park_gemini_if_held(self, conn, task_id, task_type, *agents,
                             context: object = None) -> bool:
        """Check inside admission and claim transactions, including HTTP and MCP pulls."""
        gemini_agents = [a for a in agents if is_gemini_family(a)]
        if (task_type not in pool_signal.GATED_TASK_TYPES
                or not gemini_agents
                or pool_signal.is_exempt_project(self.queue_project)):
            return False
        model = pool_signal.resolve_gemini_task_model(context, agent=gemini_agents[0])
        signal = pool_signal.read_pool_signal(
            state_dir=os.path.dirname(os.path.abspath(self.db_path)),
            pool=pool_signal.GEMINI_POOL, gemini_model=model)
        if signal["rule"] == pool_signal.OPEN:
            return False
        self._park_pool_hold_on(conn, task_id, time.time(), signal["rule"],
                                signal["code"], signal["reason"], signal["pool"])
        return True

    def _park_pool_hold_on(self, conn, task_id, now, rule, code, reason, pool):
        conn.execute(
            "UPDATE tasks SET status='waiting_pool', claim_source='' "
            "WHERE task_id=? AND status IN ('pending', 'in_progress')", (task_id,))
        self._append_exec_event_on(conn, task_id, "pool_hold_parked", now,
                                   rule=rule, code=code, reason=reason, pool=pool)

    def park_pool_hold(self, task_id: str, *, reason: str, rule: str = "hold",
                       code: str = "POOL_HOLD", pool: str = "claude",
                       now: Optional[float] = None) -> bool:
        """Park an implement/fix row as ``waiting_pool`` under a Quota
        pool hold or an UNKNOWN signal (#1033). Not needs_human, not failed:
        the row resumes on its own on a fresh valid open. A claimed row is returned through the
        §8 re-admission gate first, like :meth:`requeue`.
        """
        now = time.time() if now is None else now
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, lease_owner FROM tasks WHERE task_id=?",
                (task_id,)).fetchone()
            if row is None or row["status"] not in ("pending", "in_progress"):
                conn.rollback()
                return False
            unspawned = bool(row["lease_owner"]
                             and str(row["lease_owner"]).endswith(":pending"))
            if row["status"] == "in_progress":
                requeued, gate = self.requeue_through_gate(
                    conn, task_id, path="queue.park_pool_hold", reason="pool_hold")
                if not requeued or (gate is not None and gate.enforced
                                    and gate.outcome is _CeaOutcome.RE_ADMIT):
                    if unspawned:
                        self._append_exec_event_on(
                            conn, task_id, "dispatch_unspawned", now,
                            launch_state="not_launched", provider_launched=False,
                            rule=rule, code=code, reason=reason, pool=pool)
                    conn.commit()   # keep the refusal's runtime event
                    return False
                end_fields = (
                    {"launch_state": "not_launched", "provider_launched": False,
                     "reason": "pool_hold"}
                    if unspawned else {}
                )
                self._record_end_on(conn, task_id, now, "requeued", posted=False, **end_fields)
            self._park_pool_hold_on(conn, task_id, now, rule, code, reason, pool)
            conn.commit()
            if row["status"] == "pending" and rule == pool_signal.HOLD:
                self.reroute_stale_provider_bindings(pool, (), parked_task_id=task_id)
            return True
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def resume_pool_hold(self, task_id: str, *, rule: str, reason: str = "",
                         now: Optional[float] = None) -> bool:
        """Return one ``waiting_pool`` row to pending, exactly once (#1033).
        The status predicate is the claim; STOP keeps the row parked."""
        now = time.time() if now is None else now
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            if self._stop_active_in_txn(conn):
                conn.rollback()
                return False
            cur = conn.execute(
                "UPDATE tasks SET status='pending', claim_source='' "
                "WHERE task_id=? AND status='waiting_pool'", (task_id,))
            if cur.rowcount != 1:
                conn.rollback()
                return False
            self._append_exec_event_on(conn, task_id, "pool_hold_resumed", now,
                                       rule=rule, reason=reason)
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def waiting_pool_rows_by_park_code(self, code: str) -> List[TaskRequest]:
        """``waiting_pool`` rows whose latest ``pool_hold_parked`` event carries
        ``code`` (#1037), oldest first. The park code tells the #1033 pool
        sweep and the #1037 review cap which parked rows are theirs: a row
        parked under one must not be resumed by the other."""
        conn = self._connect()
        try:
            rows = self._task_rows(
                conn, "AS t WHERE t.status='waiting_pool' "
                "AND t.quarantine_field='' AND ("
                "SELECT json_extract(e.fields, '$.code') FROM task_exec_events e "
                "WHERE e.task_id=t.task_id AND e.event='pool_hold_parked' "
                "ORDER BY e.event_id DESC LIMIT 1) = ? "
                "ORDER BY t.created_at ASC, t.rowid ASC", (code,)).fetchall()
            return [self._task_from_row(r) for r in rows]
        finally:
            conn.close()

    _POOL_GRANT_USES_SQL = (
        "SELECT COUNT(*) FROM task_exec_events WHERE event='pool_grant_used' "
        "AND json_extract(fields, '$.grant_id')=?")

    def count_pool_grant_uses(self, grant_id: str) -> int:
        """``pool_grant_used`` events recorded for one Quota grant (#1047)."""
        conn = self._connect()
        try:
            return int(conn.execute(self._POOL_GRANT_USES_SQL, (grant_id,)).fetchone()[0])
        finally:
            conn.close()

    def record_pool_grant_use(self, task_id: str, grant: dict, *,
                              now: Optional[float] = None) -> Optional[int]:
        """Spend one dispatch of ``grant`` on ``task_id`` (#1047): append one
        ``pool_grant_used`` event and return the use number, or ``None`` when
        the grant has expired or reached its cap. Count and insert share one
        write lock, so two dispatchers cannot both take the last use."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            used = int(conn.execute(self._POOL_GRANT_USES_SQL,
                                    (grant["grant_id"],)).fetchone()[0])
            # The grant can expire while waiting for the writer or counting uses.
            now = time.time() if now is None else now
            if grant["expires_at"] <= now or used >= grant["max_dispatches"]:
                conn.rollback()
                return None
            # Direct insert: ``task_id`` is also a field of this event.
            conn.execute(
                "INSERT INTO task_exec_events (task_id, event, at, fields) "
                "VALUES (?, 'pool_grant_used', ?, ?)",
                (task_id, now, json.dumps({
                    "grant_id": grant["grant_id"], "authority_ref": grant["authority_ref"],
                    "pool": grant["pool"], "task_id": task_id, "used": used + 1,
                    "max": grant["max_dispatches"]}, sort_keys=True)))
            conn.commit()
            return used + 1
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def requeue_dispatcher_claim(self, task_id: str, *,
                                 unstarted_before: Optional[float] = None,
                                 reason: Optional[str] = None) -> bool:
        """Recover a dispatcher claim; optionally require an old, unstarted attempt.

        The optional check runs under the same write lock as the requeue so a
        concurrent dispatch cannot gain a lease between selection and recovery.
        """
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, claim_source, last_activity_at, last_heartbeat_at, dispatched_at, "
                "lease_owner, lease_expires_at FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if row is None or row["status"] != "in_progress" or row["claim_source"] != "dispatcher":
                conn.execute("ROLLBACK")
                return False
            if unstarted_before is not None:
                claimed_at = row["last_activity_at"] or 0.0
                dispatched = conn.execute(
                    "SELECT 1 FROM task_exec_events WHERE task_id=? AND event='dispatched' "
                    "AND at>=? LIMIT 1", (task_id, claimed_at)).fetchone()
                if (not claimed_at or claimed_at > unstarted_before or
                        (row["last_heartbeat_at"] or 0.0) > unstarted_before or
                        row["lease_owner"] is not None or
                        row["lease_expires_at"] is not None or
                        (row["dispatched_at"] or 0.0) >= claimed_at or dispatched):
                    conn.execute("ROLLBACK")
                    return False
            admitted, _gate = self.requeue_through_gate(
                conn, task_id, path="queue.requeue_dispatcher_claim")
            if not admitted:
                conn.execute("COMMIT")
                return False
            conn.execute(
                "UPDATE tasks SET status = 'pending', claim_source = '' "
                "WHERE task_id = ? AND status = 'in_progress' "
                "AND claim_source = 'dispatcher'",
                (task_id,),
            )
            end_fields = {"reason": reason} if reason else {}
            self._record_end_on(conn, task_id, time.time(), "requeued", posted=False, **end_fields)
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def get_task_claim_source(self, task_id: str) -> str:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT claim_source FROM tasks WHERE task_id = ?", (task_id,),
            ).fetchone()
            return row["claim_source"] if row else ""
        finally:
            conn.close()

    def cancel(self, task_id: str, *, reason: str = CANCEL_REASON_ATTEMPT,
               expected_status: Optional[str] = None,
               stale_before: Optional[float] = None,
               expected_head_sha: Optional[str] = None) -> bool:
        return self.cancel_with_binding(task_id, reason=reason,
                                        expected_status=expected_status,
                                        stale_before=stale_before,
                                        expected_head_sha=expected_head_sha)[0]

    def has_replacement_admission(self, task_id: str, source_id: str) -> bool:
        """Replacement authority lives on the lineage root, outside task context."""
        with contextlib.closing(self._connect()) as conn:
            return conn.execute(
                "SELECT 1 FROM task_exec_events WHERE event='lineage_extra_round_admitted' "
                "AND json_extract(fields, '$.admitted_task_id')=? "
                "AND json_extract(fields, '$.replaces_task_id')=? "
                "AND json_extract(fields, '$.replacement_kind') IN ('named_post_spawn', 'void_predispatch') "
                "LIMIT 1", (task_id, source_id),
            ).fetchone() is not None

    def _extra_round_release_evidence_on(self, conn, task_id, *, backfill=False):
        """Read complete persisted pre-dispatch evidence under the cancel lock.

        Receipt history is append-only, starts at ISSUED/attempt 1 and must
        reach QUEUED with contiguous versions. NULL execution snapshots alone
        are not proof: legacy tasks without that history are ineligible.
        """
        row = conn.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        eligible = ("cancelled",) if backfill else ("pending", "queued", pool_signal.WAITING_POOL_STATUS)
        if row is None or row["status"] not in eligible:
            return None
        if backfill and row["project"] != "agent_crew":
            return None
        if any(row[k] is not None for k, _ in _EXEC_STATE_COLUMN_TYPES):
            return None
        if row["push_at"] or row["dispatch_pane_id"] or row["claim_source"] or row["last_activity_at"]:
            return None
        events = conn.execute(
            "SELECT event_id, task_id, fields FROM task_exec_events "
            "WHERE event='lineage_extra_round_admitted' "
            "AND json_extract(fields, '$.admitted_task_id')=?", (task_id,)).fetchall()
        if len(events) != 1:
            return None
        event = events[0]
        admission = json.loads(event["fields"])
        # A replacement consumes the release once; cancelling it cannot grant
        # another replacement, even if it too never dispatched.
        if admission.get("replaces_admission_event_id") is not None:
            return None
        if conn.execute(
                "SELECT 1 FROM task_exec_events WHERE event='lineage_extra_round_released' "
                "AND json_extract(fields, '$.admission_event_id')=?", (event["event_id"],)).fetchone():
            return None
        if conn.execute(
                "SELECT 1 FROM task_exec_events WHERE task_id=? AND event IN "
                "('claimed','dispatched','pushed','started','heartbeat','requeued','completed','failed','timed_out')",
                (task_id,)).fetchone():
            return None
        if not row["receipt_id"]:
            return None
        history = conn.execute(
            "SELECT * FROM authorization_receipts WHERE task_id=? ORDER BY row_id", (task_id,)).fetchall()
        receipts = [r for r in history if r["receipt_id"] == row["receipt_id"]]
        # #1365: the lineage gate issues a receipt before it refuses, so each
        # refused enqueue under this task_id leaves one ISSUED receipt that never
        # moved. Only that exact shape is ignored; any other foreign receipt
        # (queued, nonced, dispatched) means a used attempt and vetoes release.
        stale = [r for r in history if r["receipt_id"] != row["receipt_id"]]
        stale_ids = {r["receipt_id"] for r in stale}
        if len(stale_ids) != len(stale) or any(
                r["state"] != "ISSUED" or r["seq"] != 0 or r["attempt"] != 1
                or json.loads(r["dispatch_nonces"]) != [] for r in stale):
            return None
        if any(conn.execute("SELECT 1 FROM dispatch_nonces WHERE receipt_id=?",
                            (rid,)).fetchone() for rid in stale_ids):
            return None
        if not receipts:
            return None
        allowed = {"ISSUED", "QUEUED"} | ({"REVOKED"} if backfill else set())
        if (receipts[0]["state"] != "ISSUED" or receipts[0]["seq"] != 0
                or not any(r["state"] == "QUEUED" for r in receipts)
                or any(r["receipt_id"] != row["receipt_id"] or r["attempt"] != 1
                       or r["state"] not in allowed or r["seq"] != i
                       or json.loads(r["dispatch_nonces"]) != []
                       for i, r in enumerate(receipts))):
            return None
        if conn.execute("SELECT 1 FROM dispatch_nonces WHERE receipt_id=?",
                        (row["receipt_id"],)).fetchone():
            return None
        if backfill and receipts[-1]["state"] != "REVOKED":
            return None
        if backfill and not conn.execute(
                "SELECT 1 FROM task_exec_events WHERE task_id=? AND event='cancelled' "
                "AND json_extract(fields, '$.prior_status') IN ('pending','queued',?)",
                (task_id, pool_signal.WAITING_POOL_STATUS)).fetchone():
            return None
        return event["task_id"], {
            "admission_event_id": event["event_id"], "admission": admission,
            "evidence_version": 1, "receipt_id": row["receipt_id"],
            "receipt_seq": receipts[-1]["seq"], "backfill": backfill,
        }

    def cancel_with_binding(self, task_id: str, *, reason: str = CANCEL_REASON_ATTEMPT,
                            expected_status: Optional[str] = None,
                            stale_before: Optional[float] = None,
                            expected_head_sha: Optional[str] = None,
                            release_backfill: bool = False,
                            ) -> tuple[bool, Optional[str], str]:
        """Cancel a task. Dependent tasks (prev_task_id points to task_id) are marked
        'orphaned' rather than cancelled — operators can manually cancel them if desired.

        This is the *only* authoritative way a task becomes ``cancelled``: the
        status, the receipt revocation, every outstanding dispatch nonce and the
        ``task_exec`` end event commit together. Anything that cancels with a raw
        ``UPDATE tasks SET status = 'cancelled'`` leaves a live receipt and a
        spendable nonce behind (r2 review of 4a49338, finding 1).

        ``reason`` names *why* — it lands in the end event and in the receipt
        transition note, never in a timestamp column. ``expected_status``, when
        given, makes this a CAS: the cancel is skipped if the row moved on since
        the caller selected it, so a task that finished between a stale-lease
        scan and its expiry is not cancelled retroactively.

        ``stale_before``, when given, extends that CAS to liveness: the cancel
        is skipped unless both ``last_activity_at`` and ``last_heartbeat_at``
        are still older than it. A worker that heartbeats between a stale scan
        and the expiry is alive, not stale (#885 r0 review).

        ⛔Cancellation applies to *active* rows only. A row already in
          :data:`TERMINAL_TASK_STATUSES` is refused — no status write, no receipt
          REVOKED transition, no nonce spent, no end event, no dependents
          orphaned — because a completed attempt cannot be retroactively revoked
          and its legitimate successors cannot be orphaned by a late DELETE
          (r4 review of c8ce45f). The check reads and refuses inside the same
          ``BEGIN IMMEDIATE`` as the write, so it is a CAS, not check-then-act.

        Returns ``(cancelled, prior_status, dispatch_pane_id)``. ``cancelled`` is
        True when this call cancelled the row, False when it refused — a refusal
        is a complete no-op, so the caller can read the refusing status
        afterwards (terminal is final; it cannot have moved again).
        ``prior_status`` is None for an unknown id; ``dispatch_pane_id`` is the
        server-recorded pane the task was pushed to (#336), read under the same
        write lock so a caller signalling that pane never trusts task context.
        """
        conn = self._connect()
        try:
            lineage = lineage_shadow.prepare(conn, self.db_path, task_id)
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, receipt_id, dispatch_pane_id, last_activity_at, "
                "last_heartbeat_at, context FROM tasks WHERE task_id = ?",
                (task_id,)).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                return False, None, ""
            status = row["status"]
            pane = row["dispatch_pane_id"] or ""
            if expected_status is not None and status != expected_status:
                conn.execute("ROLLBACK")
                return False, status, pane
            if expected_head_sha is not None:
                context = json.loads(row["context"] or "{}")
                head = context.get("expected_head_sha") or context.get("reviewed_sha")
                if not isinstance(head, str) or head.lower() != expected_head_sha.lower():
                    conn.execute("ROLLBACK")
                    return False, status, pane
            if stale_before is not None and (
                    (row["last_activity_at"] or 0) >= stale_before
                    or (row["last_heartbeat_at"] or 0) >= stale_before):
                conn.execute("ROLLBACK")
                return False, status, pane
            # The release repair uses this same writer and lock. It preserves
            # the cancelled task, revocation, nonce spend and end, and admits
            # only rows whose full pre-dispatch evidence passes (#1365).
            if release_backfill:
                evidence = self._extra_round_release_evidence_on(conn, task_id, backfill=True)
                if evidence is None:
                    conn.rollback()
                    return False, status, pane
                self._append_exec_event_on(conn, evidence[0], "lineage_extra_round_released",
                                           time.time(), **evidence[1])
                conn.commit()
                return True, status, pane
            if status in TERMINAL_TASK_STATUSES:
                conn.execute("ROLLBACK")
                return False, status, pane
            release = self._extra_round_release_evidence_on(conn, task_id)
            if not _task_state.transition(conn, task_id, "cancel", (status,)):
                # Unreachable under BEGIN IMMEDIATE (the status was just read);
                # keep the refusal row and change nothing else.
                conn.commit()
                return False, status, pane
            # Revocation is append-only.  Spending every outstanding nonce makes
            # a copied task block unusable even if its worker ignores cancellation.
            receipt_id = row["receipt_id"]
            if receipt_id:
                _cea_store.revoke_nonces_for_receipt(conn, receipt_id)
                receipt = _cea_store.current_receipt(conn, receipt_id)
                if receipt and receipt.get("state") not in _cea_store.TERMINAL_STATES:
                    self._cea_transition_in_txn(
                        conn, self.cea_engine(), receipt_id, "REVOKED",
                        note=f"cancel({reason}): active attempt authorization revoked")
            self._record_end_on(conn, task_id, time.time(), "cancelled", posted=False,
                                prior_status=status, reason=reason, strict=True)
            lineage_shadow.store(conn, task_id, lineage, time.time())
            if release is not None:
                revoked = _cea_store.current_receipt(conn, release[1]["receipt_id"])
                if revoked is None or revoked.get("state") != "REVOKED":
                    raise RuntimeError("release requires committed receipt revocation")
                self._append_exec_event_on(conn, release[0], "lineage_extra_round_released",
                                           time.time(), **release[1])
            if reason.startswith("superseded_by_union:"):
                union_id = reason.split(":", 1)[1]
                conn.execute(
                    "UPDATE tasks SET context=json_set(context, '$.cancel_reason', ?) WHERE task_id=?",
                    (reason, task_id))
                self._append_exec_event_on(
                    conn, task_id, "union_superseded", time.time(),
                    union_test_task_id=union_id, reason=reason)
            # Mark pending dependents as orphaned (not cancelled) so the operator
            # can see them and decide whether to cancel or reassign.
            for dependent in conn.execute(
                    "SELECT task_id FROM tasks WHERE status IN ('pending', 'in_progress') "
                    "AND json_extract(context, '$.prev_task_id') = ?",
                    (task_id,)).fetchall():
                _task_state.transition(conn, dependent[0], "orphan_dependent",
                                       ("pending", "in_progress"))
            conn.commit()
            return True, status, pane
        finally:
            conn.close()

    def record_worker_orphaned(self, task_id: str, *, pid: Optional[int] = None,
                               reason: str = "", outcome: str = "") -> None:
        """Record that an ended task's worker was left running unsignalled.

        The task itself stays ``cancelled`` — what is ORPHANED here is the child
        process, not the row. Append-only and non-raising: this exists so an
        operator can find a process nobody killed, and failing to write the note
        must not turn into a second incident on the cancel path.
        """
        def _write_once() -> None:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                self._append_exec_event_on(conn, task_id, self.WORKER_ORPHANED_EVENT,
                                           time.time(), state="ORPHANED", pid=pid,
                                           reason=reason or None, outcome=outcome or None)
                conn.execute("COMMIT")
            except Exception:
                with contextlib.suppress(Exception):
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

        try:
            retry_on_sqlite_lock(_write_once)
        except Exception:
            logger.exception("exec-state: orphan record failed task_id=%s pid=%s", task_id, pid)

    def record_exec_event(self, task_id: str, event: str, *, at: Optional[float] = None,
                          **fields) -> None:
        """Append one event to a task's exec history without touching its row.

        For provenance a reconciler owes an operator but no snapshot column
        holds (#1036: which sibling reply a chatgpt review adopted). Append-only
        and non-raising, like :meth:`record_worker_orphaned`: the note must never
        become a second incident on the path that writes it.
        """
        event_at = time.time() if at is None else float(at)

        def _write_once() -> None:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                self._append_exec_event_on(conn, task_id, event, event_at, **fields)
                conn.execute("COMMIT")
            except Exception:
                with contextlib.suppress(Exception):
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

        try:
            retry_on_sqlite_lock(_write_once)
        except Exception:
            logger.exception("exec-state: %s record failed task_id=%s", event, task_id)

    def expire_stale(self, older_than_seconds: float = 600.0, *,
                     on_cancelled: Optional[Callable[[str], None]] = None,
                     dry_run: bool = False) -> List[str]:
        """Preview or cancel in_progress tasks with no recent activity.

        A task is stale only when both ``last_activity_at`` and
        ``last_heartbeat_at`` are older than the cutoff: dispatcher workers
        report liveness through heartbeats alone (#885).

        ``dry_run=True`` returns the selected IDs without changing any row.
        The caller may scope a subsequent cancellation to these IDs.

        ⛔Every expiry goes through :meth:`cancel`, one task per transaction, and
          never a bulk ``UPDATE ... SET status = 'cancelled'``. The bulk UPDATE
          this used to do produced a row that *said* cancelled while the receipt
          stayed un-revoked, the attempt's dispatch nonce stayed spendable (so a
          copied task block still worked), and no ``task_exec`` end event was
          written at all — the three things cancel exists to guarantee
          (r2 review of 4a49338, finding 1).

        ``on_cancelled`` is the caller's worker-termination hook, invoked once
        per task *after* that task's cancel has committed — the same I-A-then-I-B
        ordering the HTTP DELETE uses. A hook that raises is logged and does not
        abort the sweep: the authoritative cancel already committed.
        """
        cutoff = time.time() - older_than_seconds
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT task_id FROM tasks WHERE status = 'in_progress' "
                "AND last_activity_at < ? AND COALESCE(last_heartbeat_at, 0) < ?",
                (cutoff, cutoff),
            ).fetchall()
            candidates = [r["task_id"] for r in rows]
        finally:
            conn.close()
        if dry_run:
            return candidates
        cancelled: List[str] = []
        for task_id in candidates:
            try:
                # CAS on in_progress and on staleness: a task that posted its
                # result, or heartbeated, between the scan and here is not stale.
                if not self.cancel(task_id, reason=CANCEL_REASON_STALE_LEASE,
                                   expected_status="in_progress",
                                   stale_before=cutoff):
                    continue
            except Exception:
                logger.exception("expire_stale: cancel failed task_id=%s", task_id)
                continue
            cancelled.append(task_id)
            if on_cancelled is not None:
                try:
                    on_cancelled(task_id)
                except Exception:
                    logger.exception("expire_stale: worker termination hook failed task_id=%s",
                                     task_id)
        return cancelled

    def list_in_progress_activity(self) -> List[dict]:
        """`in_progress` task 의 (id, type, last_activity_at, context) 목록.

        ⭐orphan 판정용이다. `expire_stale` 은 **취소**를 하고 이 함수는 **보여주기만**
          한다 — 전역 스윕 전에 "무엇이 몇 건 지워지는가" 를 먼저 볼 수 있어야 한다
          (2026-09-23: 단건을 치우려다 라이브 3건을 같이 취소한 사고).
        """
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT task_id, task_type, last_activity_at, created_at, context, claim_source "
                "FROM tasks WHERE status = 'in_progress' "
                "ORDER BY last_activity_at ASC"
            ).fetchall()
            out: List[dict] = []
            for r in rows:
                try:
                    ctx = json.loads(r["context"]) if r["context"] else {}
                except Exception:
                    ctx = {}
                out.append({
                    "task_id": r["task_id"],
                    "task_type": r["task_type"],
                    "last_activity_at": float(r["last_activity_at"] or 0.0),
                    "created_at": float(r["created_at"] or 0.0),
                    "context": ctx if isinstance(ctx, dict) else {},
                    "claim_source": r["claim_source"],
                })
            return out
        finally:
            conn.close()

    def reset_stale_to_pending(self, older_than_seconds: float = 600.0) -> List[str]:
        """Reset in_progress tasks idle > ``older_than_seconds`` back to pending.

        Idle means neither ``last_activity_at`` nor ``last_heartbeat_at`` moved
        within the window. A reset ends the claim and lease and writes a
        ``requeued`` event, like :meth:`requeue` (#885).

        Unlike ``expire_stale`` (which cancels them), this returns the tasks to
        the queue so they can be picked up again. Used by ``crew recover
        --reset-stale`` (#155).
        """
        cutoff = time.time() - older_than_seconds
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                "SELECT task_id FROM tasks WHERE status = 'in_progress' "
                "AND last_activity_at < ? AND COALESCE(last_heartbeat_at, 0) < ?",
                (cutoff, cutoff),
            ).fetchall()
            # §8 again, and per row: one stale task whose receipt cannot be
            # re-admitted must not keep the others in_progress, and must not be
            # returned as if it had been reset either.
            task_ids = []
            for r in rows:
                requeued, _gate = self.requeue_through_gate(
                    conn, r["task_id"], path="queue.reset_stale_to_pending",
                    reason=f"idle > {older_than_seconds:.0f}s")
                if requeued:
                    task_ids.append(r["task_id"])
            now = time.time()
            for task_id in task_ids:
                conn.execute(
                    "UPDATE tasks SET status = 'pending', claim_source = '', "
                    "last_activity_at = ? WHERE task_id = ?",
                    (now, task_id),
                )
                # Same end-of-claim record as requeue(): clear the lease and
                # log the requeue (#885).
                self._record_end_on(conn, task_id, now, "requeued", posted=False)
            conn.execute("COMMIT")
            return task_ids
        except Exception:
            with contextlib.suppress(Exception):
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def list_orphaned(self) -> List[TaskRequest]:
        """Return all tasks with status='orphaned'."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM tasks WHERE status = 'orphaned' ORDER BY priority ASC, created_at ASC"
            ).fetchall()
            return [
                TaskRequest(
                    task_id=r["task_id"],
                    task_type=r["task_type"],
                    description=r["description"],
                    branch=r["branch"],
                    priority=r["priority"],
                    context=json.loads(r["context"]),
                    project=r["project"] if r["project"] else "",
                )
                for r in rows
            ]
        finally:
            conn.close()

    def has_in_progress(self, task_type: str) -> bool:
        """Return True if any task of the given type is in_progress.
        Used by push-model server to decide if a role is busy."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT 1 FROM tasks WHERE status = 'in_progress' AND quarantine_field='' "
                "AND task_type = ? LIMIT 1",
                (task_type,),
            ).fetchone()
            return row is not None
        finally:
            conn.close()

    def get_dispatched_at(self, task_id: str) -> float:
        """#499 r0 HIGH: when ``record_dispatch`` last stamped this task, or
        ``0.0`` if it was never dispatched (or does not exist). Used to age
        out a ``claude_cloud`` dispatch that GitHub can never confirm (no PR,
        no branch) instead of leaving it in_progress forever."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT dispatched_at FROM tasks WHERE task_id = ?", (task_id,),
            ).fetchone()
            return float(row["dispatched_at"] or 0.0) if row else 0.0
        finally:
            conn.close()

    def count_in_progress_by_dispatch_channel(self, channel: str) -> int:
        """#496: how many in_progress tasks were handed out over ``channel``
        (the same vocabulary as ``record_dispatch`` — ``tmux_pane``,
        ``claude_p``, ``codex_exec``, ``gemini_cli``, ``api``, and now
        ``claude_cloud``). Used to enforce a per-channel concurrency ceiling
        without a new scheduler: the caller checks this before dequeuing."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM tasks "
                "WHERE status = 'in_progress' AND dispatch_channel = ?",
                (channel,),
            ).fetchone()
            return int(row["n"]) if row else 0
        finally:
            conn.close()

    def count_cloud_reviews_started_since(self, since: float) -> int:
        """Count durable cloud review launches, including shadow sessions."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM task_attribution "
                "WHERE agent='claude_cloud' AND task_type='review' "
                "AND task_id NOT LIKE 'cloud-shadow:%' "
                "AND provider_session_id<>'' AND started_at>=?", (since,)
            ).fetchone()
            shadow = conn.execute(
                "SELECT COUNT(*) AS n FROM tasks WHERE task_type='review' "
                "AND (json_extract(context, '$.cloud_shadow_launch_reserved_at') IS NOT NULL "
                "OR json_extract(context, '$.cloud_shadow_session_id') IS NOT NULL) "
                "AND CAST(COALESCE(json_extract(context, '$.cloud_shadow_launched_at'), "
                "json_extract(context, '$.cloud_shadow_launch_reserved_at')) AS REAL)>=?",
                (since,),
            ).fetchone()
            return (int(row["n"]) if row else 0) + (int(shadow["n"]) if shadow else 0)
        finally:
            conn.close()

    def cloud_usd_spend_since(self, since: float) -> tuple[float, int]:
        """#989: one cloud budget for every role (implement, review, shadow).

        Returns ``(measured_usd, unknown_sessions)``. A session whose cost is
        still NULL (in flight, overlapping, or no fresh reading) is counted,
        not summed as 0; the caller charges it at an estimate. A measured
        ``cloud_usd`` replaces that estimate for its row. Rows for tasks that
        failed closed before any launch carry ``NOT_LAUNCHED`` and cost nothing.
        """
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT COALESCE(SUM(cloud_usd), 0) AS usd, "
                "COALESCE(SUM(CASE WHEN cloud_usd IS NULL THEN 1 ELSE 0 END), 0) AS unknown "
                "FROM task_attribution WHERE agent='claude_cloud' AND started_at>=? "
                "AND COALESCE(cloud_cost_status, '')<>'NOT_LAUNCHED'",
                (since,),
            ).fetchone()
            return float(row["usd"]), int(row["unknown"])
        finally:
            conn.close()

    def count_cloud_implements_started_since(self, since: float) -> int:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM task_attribution "
                "WHERE agent='claude_cloud' AND role='implementer' "
                "AND provider_session_id<>'' AND started_at>=?", (since,),
            ).fetchone()
            return int(row["n"])
        finally:
            conn.close()

    def record_cloud_cost(self, task_id: str, before: Optional[float],
                          after: Optional[float], usd: Optional[float],
                          *, status: Optional[str] = None,
                          overlaps: Optional[list[str]] = None) -> None:
        conn = self._connect()
        try:
            conn.execute(
                "UPDATE task_attribution SET cloud_credit_used_before=?, "
                "cloud_credit_used_after=?, cloud_usd=?, cloud_cost_status=?, "
                "cloud_cost_overlaps=?, updated_at=? WHERE task_id=?",
                (before, after, usd, status,
                 json.dumps(overlaps) if overlaps is not None else None,
                 time.time(), task_id),
            )
            conn.commit()
        finally:
            conn.close()

    def list_in_progress_by_dispatch_channel(self, channel: str) -> List[TaskRequest]:
        """#496: in_progress tasks dispatched over ``channel``, for a
        completion-reconciliation pass (there is no live callback channel
        for a cloud session — see ``claude_cloud.reconcile_cloud_dispatch``)."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM tasks WHERE status = 'in_progress' AND dispatch_channel = ? "
                "ORDER BY priority ASC, created_at ASC",
                (channel,),
            ).fetchall()
            return [
                TaskRequest(
                    task_id=r["task_id"], task_type=r["task_type"], description=r["description"],
                    branch=r["branch"], priority=r["priority"], context=json.loads(r["context"]),
                    project=r["project"] if r["project"] else "", status=r["status"],
                    summary=r["summary"] or "", verdict=r["verdict"],
                    findings=json.loads(r["findings"]) if r["findings"] else [],
                    pr_number=r["pr_number"],
                    error_info=json.loads(r["error_info"]) if r["error_info"] else None,
                    status_changed_at=(r["status_changed_at"]
                                       if "status_changed_at" in r.keys() else 0.0),
                )
                for r in rows
            ]
        finally:
            conn.close()

    def has_discuss_in_progress_for_agent(self, agent: str) -> bool:
        """Per-agent busy check for discuss tasks. Needed because discuss tasks
        fan out to different panes (one per agent) and the coarse `has_in_progress`
        would falsely mark a pane busy when a sibling panelist is mid-reply."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT task_id, context FROM tasks WHERE status = 'in_progress' AND task_type = 'discuss'"
            ).fetchall()
            for r in rows:
                ctx = _stored_context(r["context"], r["task_id"])
                if ctx.get("agent") == agent:
                    return True
            return False
        finally:
            conn.close()

    def dequeue_discuss_for_agent(
        self, agent: str, *, claimed_via: str = "",
        claim_source: str = "", skip_deferred: bool = False,
    ) -> Optional[TaskRequest]:
        """Atomic pending→in_progress for the oldest pending discuss task whose
        context.agent matches `agent`. Context is stored as JSON, so filtering
        happens in Python under BEGIN IMMEDIATE to keep the read+update atomic."""
        if is_agy_claude(agent):
            return None
        # #311/#314 STOP 전파: STOP 활성이면 discuss task도 시작하지 않는다.
        if self._stop_active_precheck():
            return None
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            # #314 §2: discuss claim도 dequeue와 동일하게 임계구역 내부에서 runtime_stop 재확인(TOCTOU 제거).
            if self._stop_active_in_txn(conn):
                conn.execute("ROLLBACK")
                return None
            rows = conn.execute(
                """
                SELECT * FROM tasks
                WHERE status = 'pending' AND task_type = 'discuss'
                ORDER BY priority ASC, created_at ASC
                """
            ).fetchall()
            chosen = None
            for row in rows:
                try:
                    ctx = json.loads(row["context"]) if row["context"] else {}
                except Exception:
                    continue
                if ((skip_deferred or ctx.get("push_refusal_reason") in _CLAIMANT_DEFERRALS)
                        and float(ctx.get("push_not_before") or 0) > time.time()):
                    continue            # Pane push or provider-capacity backoff — see dequeue()
                if ctx.get("agent") == agent:
                    chosen = row
                    break
            if chosen is None:
                conn.execute("ROLLBACK")
                return None
            # ── P2 CLAIM, same call site as `dequeue` ────────────────────
            # ⛔This used to flip the row directly. A discuss task admitted
            #   through the engine was therefore claimed with its receipt still
            #   QUEUED, and under `enforce` a receipt the validator would have
            #   refused was claimed anyway — a live second claim path around the
            #   gate (codex review of 8993bdb, P1).
            claimed, _claim_gate = self.claim_through_gate(
                conn, chosen["task_id"], agent=agent, role="discuss",
                claimed_via=claim_source or claimed_via)
            if not claimed:
                conn.execute("ROLLBACK")
                return None
            conn.execute("COMMIT")
            return TaskRequest(
                task_id=chosen["task_id"],
                task_type=chosen["task_type"],
                description=chosen["description"],
                branch=chosen["branch"],
                priority=chosen["priority"],
                context=json.loads(chosen["context"]),
                project=chosen["project"] if chosen["project"] else "",
            )
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    @staticmethod
    def _task_rows(conn, clause: str, params=()):
        """Read-only task projection. Callers supply constant clauses and bound values.

        Keep invalid JSON intact for the existing malformed-row checks. Writers
        must read the original columns so context patches preserve the map.
        """
        return conn.execute(
            "SELECT task_id, task_type, description, branch, priority, status, project, "
            "summary, verdict, findings, pr_number, status_changed_at, created_at, quarantine_field, "
            "CASE WHEN json_valid(context) THEN json_remove(context, '$.script_test.head.node_outcomes') "
            "ELSE context END AS context, "
            "CASE WHEN json_valid(error_info) THEN json_remove(error_info, '$.script_test.head.node_outcomes') "
            "ELSE error_info END AS error_info FROM tasks " + clause, params)

    def design_rebuild_prior_prs(self, task_id: str) -> set:
        """PRs a design rebuild row's lineage had before it (#1515)."""
        from agent_crew.lineage_human_gate import design_rebuild_prior_prs
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute("SELECT project FROM tasks WHERE task_id=?", (task_id,)).fetchone()
            return (design_rebuild_prior_prs(conn, project=row["project"], task_id=task_id)
                    if row is not None else set())

    def get_task_context(self, task_id: str, *, compact: bool = False) -> dict:
        """Return stored context, optionally excluding the per-node test map."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT CASE WHEN ? AND json_valid(context) THEN "
                "json_remove(context, '$.script_test.head.node_outcomes') "
                "ELSE context END AS context FROM tasks WHERE task_id = ?",
                (compact, task_id),
            ).fetchone()
            if row is None:
                return {}
            return _stored_context(row["context"], task_id)
        finally:
            conn.close()

    def list_all_with_status(self) -> List[dict]:
        """Return all tasks as raw dicts including the status and project fields."""
        conn = self._connect()
        try:
            rows = self._task_rows(conn, "ORDER BY priority ASC, created_at ASC").fetchall()
            return [
                {
                    "task_id": r["task_id"],
                    "task_type": r["task_type"],
                    "description": r["description"],
                    "branch": r["branch"],
                    "priority": r["priority"],
                    "context": json.loads(r["context"]) if r["context"] else {},
                    "status": r["status"],
                    "project": r["project"] if r["project"] else "",
                    "error_info": json.loads(r["error_info"]) if r["error_info"] else None,
                }
                for r in rows
            ]
        finally:
            conn.close()

    @staticmethod
    def _task_from_row(r: sqlite3.Row, *, include_findings: bool = True) -> TaskRequest:
        """Use one mapping for list and primary-key task reads."""
        if r["quarantine_field"]:
            raise MalformedStoredRow(
                f"quarantined {r['quarantine_field']} for task {r['task_id']}")
        return TaskRequest(
            task_id=r["task_id"],
            task_type=r["task_type"],
            description=r["description"],
            branch=r["branch"],
            priority=r["priority"],
            context=_stored_context(r["context"], r["task_id"]),
            project=r["project"] if r["project"] else "",
            status=r["status"],
            # #213: result fields are part of both list and single-task reads.
            summary=r["summary"] or "",
            verdict=r["verdict"],
            findings=_stored_findings(r["findings"], r["task_id"]) if include_findings else [],
            pr_number=r["pr_number"],
            error_info=json.loads(r["error_info"]) if r["error_info"] else None,
            status_changed_at=(r["status_changed_at"]
                               if "status_changed_at" in r.keys() else 0.0),
        )

    def get_task(self, task_id: str, *, compact: bool = False,
                 include_findings: bool = True) -> Optional[TaskRequest]:
        """Exact diagnostics preserve all stored evidence and quarantine errors."""
        conn = self._connect()
        try:
            if compact:
                row = self._task_rows(conn, "WHERE task_id = ?", (task_id,)).fetchone()
            else:
                row = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            return self._task_from_row(row, include_findings=include_findings) if row is not None else None
        finally:
            conn.close()

    def get_eligible_task(self, task_id: str) -> Optional[TaskRequest]:
        """Primary-key equivalent of a list_tasks entry, excluding quarantine."""
        conn = self._connect()
        try:
            row = self._task_rows(
                conn, "WHERE task_id = ? AND quarantine_field=''", (task_id,)).fetchone()
            return self._task_from_row(row) if row is not None else None
        finally:
            conn.close()

    def quarantined_task_fields(self) -> list[tuple[str, str]]:
        """Typed migration markers for coordinator notices and audit."""
        conn = self._connect()
        try:
            return [(row[0], row[1]) for row in conn.execute(
                "SELECT task_id, quarantine_field FROM tasks WHERE quarantine_field<>''")]
        finally:
            conn.close()

    def quarantine_field(self, task_id: str) -> str:
        conn = self._connect()
        try:
            row = conn.execute("SELECT quarantine_field FROM tasks WHERE task_id=?",
                               (task_id,)).fetchone()
            return row[0] if row else ""
        finally:
            conn.close()

    def record_post_review_outcome(self, review_task_id: str, event: str, **fields) -> bool:
        """Record why an approved review gets no test row; False if it already is (#1329).

        ``fields['union_task_id']`` is part of the identity: a second union may
        cover the review after the first one failed. The check, the STOP gate
        (as for the row this replaces) and the write share one transaction.
        Raises on failure, so the caller reports a lost cascade as today.
        """
        def _write_once() -> bool:
            with contextlib.closing(self._connect()) as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    if self._stop_active_in_txn(
                            conn, point=_cea_validator.ValidationPoint.ENQUEUE):
                        raise PausedError(
                            f"{event} blocked by runtime STOP (task_id={review_task_id})")
                    known = conn.execute(
                        "SELECT 1 FROM task_exec_events WHERE task_id=? AND event=? "
                        "AND json_extract(fields, '$.union_task_id') IS ?",
                        (review_task_id, event, fields.get("union_task_id"))).fetchone()
                    if known is None:
                        self._append_exec_event_on(
                            conn, review_task_id, event, time.time(), **fields)
                    conn.commit()
                    return known is None
                except Exception:
                    conn.rollback()
                    raise

        return retry_on_sqlite_lock(_write_once)

    def list_exec_events(self, event: str, *, without: str = "") -> List[dict]:
        """Every event of one name, oldest first, through the index on the name.

        ``without`` leaves out tasks that also have an event of that name.
        """
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT e.task_id, e.at, e.fields FROM task_exec_events e WHERE e.event=? "
                "AND NOT EXISTS (SELECT 1 FROM task_exec_events c "
                "WHERE c.task_id=e.task_id AND c.event=?) ORDER BY e.event_id",
                (event, without)).fetchall()
        return [{**json.loads(row["fields"] or "{}"), "task_id": row["task_id"], "at": row["at"]}
                for row in rows]

    def union_test_ids(self) -> List[str]:
        """Pending, running and passed test rows that declare constituents, newest first."""
        with contextlib.closing(self._connect()) as conn:
            return [row[0] for row in conn.execute(
                "SELECT task_id FROM tasks WHERE task_type='test' "
                "AND status IN ('pending', 'in_progress', 'completed') AND quarantine_field='' "
                "AND CASE WHEN json_valid(context) THEN "
                "json_array_length(context, '$.constituent_prs') END > 0 ORDER BY rowid DESC")]

    def has_successor(self, task_id: str) -> bool:
        """Check direct lineage edges without loading the task table.

        A review whose test is owed to a batch, or covered by a union test that
        has not failed, is finished too (#1329): a recovery pass must not
        create the row after all.
        """
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT 1 FROM tasks WHERE json_valid(context) AND "
                "(json_extract(context, '$.prev_task_id') = ? OR "
                "json_extract(context, '$.original_task_id') = ?) LIMIT 1",
                (task_id, task_id),
            ).fetchone()
            if row is not None:
                return True
            outcomes = conn.execute(
                "SELECT json_extract(fields, '$.union_task_id') FROM task_exec_events "
                "WHERE task_id=? AND event IN ('awaiting_batch', 'covered_by_union')",
                (task_id,)).fetchall()
        finally:
            conn.close()
        from agent_crew.union_tests import is_lost
        return any(union_id is None or not is_lost(self, union_id) for (union_id,) in outcomes)

    @staticmethod
    def _has_live_successor_on(conn, task_id: str) -> bool:
        row = conn.execute(
            "WITH RECURSIVE succ(tid) AS ("
            "  SELECT task_id FROM tasks WHERE json_valid(context) AND ("
            "    json_extract(context, '$.prev_task_id') = ? OR "
            "    json_extract(context, '$.original_task_id') = ? OR "
            "    json_extract(context, '$.retry_of') = ? OR "
            "    json_extract(context, '$.fallback_of') = ? OR "
            "    json_extract(context, '$.fallback_from_task_id') = ?"
            "  ) "
            "  UNION "
            "  SELECT t.task_id FROM tasks t JOIN succ s ON json_valid(t.context) AND ("
            "    json_extract(t.context, '$.prev_task_id') = s.tid OR "
            "    json_extract(t.context, '$.original_task_id') = s.tid OR "
            "    json_extract(t.context, '$.retry_of') = s.tid OR "
            "    json_extract(t.context, '$.fallback_of') = s.tid OR "
            "    json_extract(t.context, '$.fallback_from_task_id') = s.tid"
            "  )"
            ") "
            "SELECT 1 FROM tasks t JOIN succ s ON t.task_id = s.tid "
            "WHERE t.status IN ('pending', 'in_progress', 'waiting_pool') "
            "OR (t.status = 'blocked' AND t.error_info LIKE '%\"codex_quota_hold\"%') "
            "LIMIT 1",
            (task_id, task_id, task_id, task_id, task_id),
        ).fetchone()
        return row is not None

    def has_live_successor(self, task_id: str) -> bool:
        """Return True when any descendant of task_id is still live (#1441)."""
        conn = self._connect()
        try:
            return self._has_live_successor_on(conn, task_id)
        finally:
            conn.close()

    @staticmethod
    def _notice_pr_identity(pr_number, ctx: dict) -> tuple[str, int | None] | None:
        """Reject ambiguous evidence. A PR-less parent can still inherit a child's PR."""
        repo = ctx.get("repo")
        if not isinstance(repo, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
            return None
        merge = ctx.get("suppressed_merge", {})
        if not isinstance(merge, dict):
            return None
        merge_repo = merge.get("repo", repo)
        if not isinstance(merge_repo, str) or merge_repo.casefold() != repo.casefold():
            return None
        pr = None
        for raw in (pr_number, ctx.get("pr_number"), merge.get("pr_number")):
            if raw is None:
                continue
            value = _normalize_pr_number(raw) if isinstance(raw, (int, str)) else None
            if value is None or (pr is not None and value != pr):
                return None
            pr = value
        return repo.casefold(), pr

    @staticmethod
    def _task_row_pr_merged_on(conn, repo: str, pr: int, ctx: dict, error_info) -> bool:
        receipt = conn.execute(
            "SELECT state, merge_repo FROM external_op WHERE op_key=? AND pr_number=?",
            (f"merge:pr:{pr}", pr),
        ).fetchone()
        if (receipt and receipt["state"] == "done"
                and (receipt["merge_repo"] or "").casefold() == repo):
            return True
        if str(ctx.get("pr_state") or "").strip().lower() == "merged":
            return True
        if (str(ctx.get("lineage_terminal_reason") or "").strip() == "successor_refused: pr_merged"
                or str(ctx.get("cascade_outcome") or "").strip() == "successor_refused: pr_merged"):
            return True
        return isinstance(error_info, dict) and str(error_info.get("reason") or "").strip() == "pr_merged"

    def _lineage_pr_is_merged_on(self, conn, task: TaskRequest) -> bool:
        """Only compatible descendants can prove a merge for this task."""
        identity = self._notice_pr_identity(task.pr_number, task.context)
        if identity is None:
            return False
        repo, pr = identity
        if pr and self._task_row_pr_merged_on(conn, repo, pr, task.context, task.error_info):
            return True
        rows = conn.execute(
            "WITH RECURSIVE lin(tid) AS ("
            "  SELECT ? "
            "  UNION "
            "  SELECT t.task_id FROM tasks t JOIN lin s ON json_valid(t.context) AND ("
            "    json_extract(t.context, '$.prev_task_id') = s.tid OR "
            "    json_extract(t.context, '$.original_task_id') = s.tid OR "
            "    json_extract(t.context, '$.retry_of') = s.tid OR "
            "    json_extract(t.context, '$.fallback_of') = s.tid OR "
            "    json_extract(t.context, '$.fallback_from_task_id') = s.tid"
            "  )"
            ") "
            "SELECT t.pr_number, t.context, t.error_info "
            "FROM tasks t JOIN lin s ON t.task_id = s.tid WHERE t.task_id != ?",
            (task.task_id, task.task_id),
        )
        merged = False
        for row in rows:
            ctx = self._row_context(row)
            child = self._notice_pr_identity(row["pr_number"], ctx)
            if child is None or child[0] != repo:
                return False
            child_pr = child[1]
            if child_pr is None:
                continue
            if pr is not None and child_pr != pr:
                return False
            pr = child_pr
            try:
                info = json.loads(row["error_info"] or "null")
            except (TypeError, ValueError):
                return False
            merged = merged or self._task_row_pr_merged_on(conn, repo, pr, ctx, info)
        return merged

    def lineage_pr_is_merged(self, task_id: str) -> bool:
        task = self.get_task(task_id, compact=True)
        with contextlib.closing(self._connect()) as conn:
            return task is not None and self._lineage_pr_is_merged_on(conn, task)

    def _lineage_notice_state_on(self, conn, task: TaskRequest, kind: str) -> str | None:
        if notice_policy.requires_lineage_wake(self, task, kind):
            return None
        if self._lineage_pr_is_merged_on(conn, task):
            return "merged_pr"
        if self._has_live_successor_on(conn, task.task_id):
            return "live_successor"
        return None

    def lineage_notice_state(self, task: TaskRequest, kind: str) -> str | None:
        """One suppression decision for the emitter and watchdog recovery."""
        with contextlib.closing(self._connect()) as conn:
            return self._lineage_notice_state_on(conn, task, kind)

    def latest_completed_review_for_pr(self, pr_number: int) -> Optional[TaskRequest]:
        """Read only the latest completed review for a PR, tolerating legacy rows.

        The context fallback covers reviews whose PR number was carried only
        in context. Malformed historical context must not break merge checks.
        """
        conn = self._connect()
        try:
            row = self._task_rows(
                conn, "WHERE task_type='review' AND status='completed' "
                "AND (pr_number=? OR CAST(CASE WHEN json_valid(context) "
                "THEN json_extract(context, '$.pr_number') END AS TEXT)=?) "
                "ORDER BY COALESCE(NULLIF(status_changed_at, 0), last_activity_at, created_at) "
                "DESC, rowid DESC LIMIT 1",
                (pr_number, str(pr_number)),
            ).fetchone()
            return self._task_from_row(row) if row is not None else None
        finally:
            conn.close()

    def list_fallback_tasks_for_original(self, task_id: str) -> List[TaskRequest]:
        """Read fallback candidates for one original without decoding every task."""
        conn = self._connect()
        try:
            rows = self._task_rows(
                conn, "WHERE task_id LIKE 'fallback-%' "
                "AND json_extract(context, '$.original_task_id') = ? "
                "ORDER BY priority ASC, created_at ASC",
                (task_id,),
            ).fetchall()
            return [self._task_from_row(row) for row in rows]
        finally:
            conn.close()

    def iter_script_test_results(self, project: str, head_sha: str) -> Iterator[tuple[str, dict]]:
        """Read compact results from crew script dispatches, newest first.

        Context is supplied at enqueue and can contain a script_test object.
        Only the result persisted on completion is evidence of a run.
        """
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT task_id, error_info FROM tasks "
                "WHERE task_type='test' AND status='completed' AND quarantine_field='' "
                "AND project=? AND dispatch_agent='script' AND dispatch_target='script_tester' "
                "AND CASE WHEN json_valid(error_info) THEN "
                "json_extract(error_info, '$.script_test.head_sha') END = ? "
                "ORDER BY rowid DESC", (project, head_sha))
            for row in rows:
                yield row["task_id"], json.loads(row["error_info"])["script_test"]

    def list_test_tasks_for_pr(self, pr_number: int, review_id: Optional[str] = None,
                               head_sha: Optional[str] = None) -> List[TaskRequest]:
        """Match evidence in list order, including legacy expected_head_sha rows."""
        conn = self._connect()
        try:
            rows = self._task_rows(
                conn, "WHERE task_type='test' AND quarantine_field='' AND json_valid(context) "
                "AND json_extract(context, '$.pr_number') = ? "
                "AND (? IS NULL OR json_extract(context, '$.prev_task_id') = ?) "
                "AND (? IS NULL OR json_extract(context, '$.reviewed_sha') = ? "
                "OR (coalesce(json_extract(context, '$.reviewed_sha'), '') IN ('', 0, '[]', '{}') "
                "AND json_extract(context, '$.expected_head_sha') = ?)) "
                "ORDER BY priority, created_at, rowid",
                (pr_number, review_id, review_id, head_sha, head_sha, head_sha))
            return [self._task_from_row(row) for row in rows]
        finally:
            conn.close()

    def list_tasks(self, status: str = "", limit: Optional[int] = None) -> List[TaskRequest]:
        return self.list_task_views(lambda task: task, status=status, limit=limit)

    def list_task_views(
        self, project_row: Callable[[TaskRequest], _TaskView], *,
        status: str = "", limit: Optional[int] = None,
    ) -> List[_TaskView]:
        """Select newest rows first, then sort only projected values for display."""
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive")
        conn = self._connect()
        try:
            if status and limit is not None:
                cursor = self._task_rows(
                    conn, "WHERE quarantine_field='' AND status = ? "
                    "ORDER BY rowid DESC LIMIT ?",
                    (status, limit),
                )
            elif status:
                cursor = self._task_rows(
                    conn, "WHERE quarantine_field='' AND status = ?",
                    (status,),
                )
            elif limit is not None:
                cursor = self._task_rows(
                    conn, "WHERE quarantine_field='' "
                    "ORDER BY rowid DESC LIMIT ?",
                    (limit,),
                )
            else:
                cursor = self._task_rows(
                    conn, "WHERE quarantine_field=''"
                )
            # Sorting SELECT * in SQLite spools the full payload before projection.
            rows = [
                (row["priority"], row["created_at"], project_row(self._task_from_row(row)))
                for row in cursor
            ]
        finally:
            conn.close()
        rows.sort(key=lambda item: item[:2])
        return [item[2] for item in rows]

    def list_tasks_for_lineage(self, root_task_id: str) -> List[TaskRequest]:
        """Read a lineage without decoding unrelated historical task rows."""
        conn = self._connect()
        try:
            rows = self._task_rows(
                conn, "WHERE quarantine_field='' AND task_id IN ("
                "WITH RECURSIVE lineage(task_id) AS ("
                "SELECT task_id FROM tasks WHERE task_id=? OR "
                "(json_valid(context) AND "
                "json_extract(context, '$.lineage_root_task_id')=?) "
                "UNION "
                "SELECT t.task_id FROM tasks t JOIN lineage l "
                "ON json_valid(t.context) AND "
                "json_extract(t.context, '$.prev_task_id')=l.task_id "
                ") SELECT task_id FROM lineage)",
                (root_task_id, root_task_id),
            ).fetchall()
            return [self._task_from_row(row) for row in rows]
        finally:
            conn.close()

    def list_tasks_with_context_key_prefix(self, prefix: str) -> List[TaskRequest]:
        """Tasks whose stored context JSON has a key starting with ``prefix``,
        in ``list_tasks`` order.

        A substring prefilter, so it may return a few extra rows (a value that
        happens to contain the quoted prefix); callers still check the keys they
        need. What it never does is load and sort every row: on a periodic tick,
        ``list_tasks()`` sorted the whole table through a temp file each time and
        held the read lock for seconds (#830).
        """
        conn = self._connect()
        try:
            if prefix == "cloud_":
                # SQLite needs the literal LIKE to recognize the partial index.
                rows = self._task_rows(
                    conn, "WHERE quarantine_field='' AND context LIKE '%\"cloud\\_%' ESCAPE '\\' "
                    "ORDER BY priority ASC, created_at ASC, rowid DESC",
                ).fetchall()
            else:
                escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                rows = self._task_rows(
                    conn, "WHERE quarantine_field='' AND context LIKE ? ESCAPE '\\' "
                    "ORDER BY priority ASC, created_at ASC",
                    (f'%"{escaped}%',),
                ).fetchall()
            return [self._task_from_row(r) for r in rows]
        finally:
            conn.close()

    def create_gate(self, gate: GateRequest) -> str:
        conn = self._connect()
        try:
            conn.execute(
                "INSERT INTO gates (id, type, message, kind, target_task_id, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (gate.id, gate.type, gate.message, gate.kind, gate.target_task_id,
                 "pending", gate.created_at),
            )
            conn.commit()
        finally:
            conn.close()
        return gate.id

    def resolve_gate(self, gate_id: str, approved: bool) -> None:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT status FROM gates WHERE id = ?", (gate_id,)).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                raise ValueError(f"Gate not found: {gate_id!r}")
            if row["status"] in ("approved", "rejected"):
                conn.execute("ROLLBACK")
                raise ValueError(f"Gate {gate_id!r} is already resolved (status={row['status']!r})")
            new_status = "approved" if approved else "rejected"
            conn.execute("UPDATE gates SET status = ? WHERE id = ?", (new_status, gate_id))
            conn.execute("COMMIT")
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def list_gates(self, status: str = "") -> List[GateRequest]:
        conn = self._connect()
        try:
            if status:
                rows = conn.execute(
                    "SELECT * FROM gates WHERE status = ? ORDER BY created_at ASC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM gates ORDER BY created_at ASC").fetchall()
            return [
                GateRequest(
                    id=r["id"],
                    type=r["type"],
                    message=r["message"],
                    kind=r["kind"],
                    target_task_id=r["target_task_id"],
                    status=r["status"],
                    created_at=r["created_at"],
                )
                for r in rows
            ]
        finally:
            conn.close()

    def get_result(self, task_id: str, *, compact: bool = False) -> Optional[TaskResult]:
        """Return a terminal result, preserving historical error evidence by default."""
        conn = self._connect()
        try:
            if compact:
                row = self._task_rows(conn, "WHERE task_id = ?", (task_id,)).fetchone()
            else:
                # Only result refs come from context. Never decode its node map here.
                row = conn.execute(
                    "SELECT task_id, status, summary, verdict, findings, pr_number, error_info, "
                    "CASE WHEN json_valid(context) THEN json_remove(context, '$.script_test.head.node_outcomes') "
                    "ELSE context END AS context FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            # ⛔`blocked` is terminal and belongs here. A task that was never
            #   dispatched will never POST, so omitting it left a waiting
            #   client polling a result that could not arrive until its own
            #   timeout fired — the opposite of what suppressing the dispatch
            #   is for (SEV-0 §11 canary).
            if row is None or row["status"] not in (
                "completed", "failed", "needs_human", "blocked"):
                return None
            context = json.loads(row["context"] or "{}")
            return TaskResult(
                task_id=row["task_id"],
                status=row["status"],
                summary=row["summary"] or "",
                verdict=row["verdict"],
                findings=json.loads(row["findings"]) if row["findings"] else [],
                pr_number=row["pr_number"],
                error_info=json.loads(row["error_info"]) if row["error_info"] else None,
                branch=context.get(RESULT_BRANCH_CONTEXT_KEY) or "",
                commit=context.get(RESULT_COMMIT_CONTEXT_KEY) or "",
            )
        finally:
            conn.close()

    def save_checkpoint(self, task_id: str, checkpoint_num: int, state_snapshot: dict) -> str:
        """Save a checkpoint for a task. Returns checkpoint_id."""
        checkpoint_id = f"ckpt-{task_id}-{checkpoint_num}"
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO checkpoints
                (checkpoint_id, task_id, checkpoint_num, timestamp, state_snapshot, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    checkpoint_id,
                    task_id,
                    checkpoint_num,
                    time.time(),
                    json.dumps(state_snapshot),
                    time.time(),
                ),
            )
            conn.commit()
            return checkpoint_id
        finally:
            conn.close()

    def get_checkpoint(self, task_id: str, checkpoint_num: int) -> Optional[dict]:
        """Retrieve a specific checkpoint for a task."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT state_snapshot FROM checkpoints WHERE task_id = ? AND checkpoint_num = ?",
                (task_id, checkpoint_num),
            ).fetchone()
            if row is None:
                return None
            return json.loads(row["state_snapshot"])
        finally:
            conn.close()

    def get_latest_checkpoint(self, task_id: str) -> Optional[tuple]:
        """Retrieve the latest checkpoint for a task. Returns (checkpoint_num, state_snapshot)."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT checkpoint_num, state_snapshot FROM checkpoints WHERE task_id = ? ORDER BY checkpoint_num DESC LIMIT 1",
                (task_id,),
            ).fetchone()
            if row is None:
                return None
            return (row["checkpoint_num"], json.loads(row["state_snapshot"]))
        finally:
            conn.close()

    def get_task_status(self, task_id: str) -> Optional[str]:
        """Return the current DB status of a task, or None if not found (#159)."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT status FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            return row["status"] if row else None
        finally:
            conn.close()

    def get_task_status_and_lease(self, task_id: str) -> tuple[Optional[str], Optional[str]]:
        """Read status and dispatch ownership from the same snapshot."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT status, lease_owner FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            return (row["status"], row["lease_owner"]) if row else (None, None)
        finally:
            conn.close()

    def get_dispatch_target(self, task_id: str) -> str:
        """Return the recorded dispatch target (``%N`` / ``pid:N``), or ''."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT dispatch_target FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            return (row["dispatch_target"] or "") if row else ""
        finally:
            conn.close()

    def get_dispatch_attempt(self, task_id: str) -> tuple[Optional[int], str]:
        """Return ``(dispatch_attempt, dispatch_agent)``; ``(None, '')`` if never dispatched."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT dispatch_attempt, dispatch_agent FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            if row is None:
                return None, ""
            return row["dispatch_attempt"], row["dispatch_agent"] or ""
        finally:
            conn.close()

    def pane_has_other_active_task(self, pane_id: str, task_id: str) -> bool:
        """Refuse an interrupt when a pane is also bound to another active task."""
        conn = self._connect()
        try:
            return conn.execute(
                "SELECT 1 FROM tasks WHERE dispatch_pane_id = ? AND task_id != ? "
                "AND status = 'in_progress' LIMIT 1", (pane_id, task_id),
            ).fetchone() is not None
        finally:
            conn.close()

    def bump_activity(self, task_id: str, ts: Optional[float] = None) -> None:
        """Refresh last_activity_at for a task. Called by the watchdog whenever
        the agent's pane is observed busy, so the timeout/reminder clocks
        restart from the most recent sign of life."""
        if ts is None:
            ts = time.time()
        conn = self._connect()
        try:
            conn.execute(
                "UPDATE tasks SET last_activity_at = ? WHERE task_id = ? AND status = 'in_progress'",
                (ts, task_id),
            )
            conn.commit()
        finally:
            conn.close()

    def set_claimed_branch(self, task_id: str, branch: str) -> bool:
        """Name the output branch of a claimed task (#890).

        Claude Cloud derives a branch for an implement queued on its base
        branch; reconciliation finds the PR through ``tasks.branch``.
        """
        conn = self._connect()
        try:
            cur = conn.execute(
                "UPDATE tasks SET branch = ? WHERE task_id = ? AND status = 'in_progress'",
                (branch, task_id),
            )
            conn.commit()
            return cur.rowcount == 1
        finally:
            conn.close()

    def set_push_at(self, task_id: str, ts: Optional[float] = None,
                    pane_id: str = "") -> None:
        """Record when push_fn was called for a task (bug #152).
        The watchdog uses push_at as the start of the idle clock so dispatch-queue
        wait time is excluded from the idle measurement. The pane is stored in a
        server-owned column so cancellation never trusts task-supplied context."""
        if ts is None:
            ts = time.time()

        def _write_once() -> None:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "UPDATE tasks SET push_at = ?, dispatch_pane_id = ? "
                    "WHERE task_id = ? AND status = 'in_progress'",
                    (ts, pane_id, task_id),
                )
                if cur.rowcount:
                    try:
                        self._append_exec_event_on(conn, task_id, "pushed", ts)
                    except Exception as exc:
                        logger.exception("exec-state: push record failed task_id=%s", task_id)
                        if is_sqlite_locked_error(exc):
                            raise
                conn.commit()
            except Exception:
                with contextlib.suppress(Exception):
                    conn.rollback()
                raise
            finally:
                conn.close()

        retry_on_sqlite_lock(_write_once)

    def _reset_push_at(self, task_id: str) -> None:
        """Force push_at back to 0 (test helper — simulates MCP-dequeued tasks)."""
        conn = self._connect()
        try:
            conn.execute("UPDATE tasks SET push_at = 0 WHERE task_id = ?", (task_id,))
            conn.commit()
        finally:
            conn.close()

    def list_in_progress_with_activity(self) -> List[dict]:
        """Return dicts with the fields the watchdog needs to make timeout
        decisions, including dispatcher claim provenance."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT task_id, task_type, context, last_activity_at, last_heartbeat_at, "
                "push_at, project, claim_source, dispatched_at, dispatch_agent, "
                "dispatch_target, dispatch_pane_id, lease_owner, lease_expires_at "
                "FROM tasks WHERE status = 'in_progress' AND quarantine_field=''"
            ).fetchall()
            return [
                {
                    "task_id": r["task_id"],
                    "task_type": r["task_type"],
                    "context": json.loads(r["context"]) if r["context"] else {},
                    "last_activity_at": r["last_activity_at"] or 0.0,
                    "last_heartbeat_at": r["last_heartbeat_at"] or 0.0,
                    "push_at": r["push_at"] or 0.0,
                    "project": r["project"] if r["project"] else "",
                    "claim_source": r["claim_source"] or "",
                    "dispatched_at": r["dispatched_at"] or 0.0,
                    "dispatch_agent": r["dispatch_agent"] or "",
                    "dispatch_target": r["dispatch_target"] or "",
                    "dispatch_pane_id": r["dispatch_pane_id"] or "",
                    "lease_owner": r["lease_owner"],
                    "lease_expires_at": r["lease_expires_at"],
                }
                for r in rows
            ]
        finally:
            conn.close()

    def later_dispatcher_tasks_same_role(self, task_id: str) -> List[dict]:
        """List launched successors on the same dispatcher role and agent."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT newer.task_id, newer.task_type, newer.context "
                "FROM tasks AS older JOIN tasks AS newer "
                "ON newer.task_type=older.task_type "
                "AND newer.dispatch_agent=older.dispatch_agent "
                "WHERE older.task_id=? AND older.claim_source='dispatcher' "
                "AND older.dispatch_agent IS NOT NULL "
                "AND newer.claim_source='dispatcher' "
                # A re-claimed row retains its previous dispatched_at. Compare
                # against the current claim too, so an intervening dispatch
                # cannot supersede an active retry before record_dispatch.
                "AND newer.dispatched_at>MAX(COALESCE(older.dispatched_at,0), "
                "COALESCE(older.last_activity_at,0)) "
                "AND newer.dispatch_target LIKE 'pid:%' "
                "ORDER BY newer.dispatched_at ASC", (task_id,)
            ).fetchall()
            return [{"task_id": row["task_id"], "task_type": row["task_type"],
                     "context": json.loads(row["context"] or "{}")}
                    for row in rows]
        finally:
            conn.close()

    def record_attribution(
        self,
        task_id: str,
        project: str = "",
        agent: str = "",
        role: str = "",
        task_type: str = "",
        worktree_path: str = "",
        repo_url: str = "",
        git_branch: str = "",
        status: str = "pending",
        # #202: durable context identity + lineage. All optional/backward
        # compatible — existing callers that only pass the fields above
        # keep working, and new rows without them default to empty/0.
        model: str = "",
        context_id: str = "",
        provider_session_id: Optional[str] = "",
        context_policy: str = "",
        context_generation: int = 0,
        session_task_index: int = 0,
        previous_task_id: str = "",
        retry_of: str = "",
        fallback_of: str = "",
        started_at: float = 0.0,
    ) -> None:
        """Upsert a durable attribution record so quota systems can map token
        usage back to the project even after worktrees are torn down.

        #204: ``started_at`` is deliberately NOT in the ON CONFLICT UPDATE
        clause. A transient-error retry (#199/#205) re-dispatches the *same*
        task_id — sometimes several times — which calls this method again
        for that task_id. If started_at were overwritten on every call, each
        retry would silently erase the original first-attempt start time,
        making it impossible to distinguish real queue/retry wait time from
        execution time. The first INSERT sets it (to the caller's value, or
        `now` if the caller didn't have one — dispatch time, not queue-
        creation time); every subsequent UPSERT for that task_id leaves the
        column untouched.
        """
        codex_logs_path = (
            os.path.join(worktree_path, ".codex_local", "logs_2.sqlite")
            if agent == "codex" and worktree_path
            else ""
        )
        now = time.time()
        conn = self._connect()
        try:
            # Snapshot the coordinator authority beside the worker receipt.  The
            # worker fields above remain worker-only; a successor can therefore
            # distinguish "who dispatched" from "who executed" without prose.
            coordinator = self._coordinator_state_on(conn)
            try:
                task_row = conn.execute(
                    "SELECT context FROM tasks WHERE task_id=?", (task_id,)
                ).fetchone()
                task_context = json.loads(task_row["context"] or "{}") if task_row else {}
                declaration = _normalize_risk_declaration(
                    task_context.get("risk_declaration") if isinstance(task_context, dict) else None
                )
            except Exception as exc:
                if is_sqlite_locked_error(exc):
                    raise
                # Attribution remains a dispatch receipt if the optional
                # declaration payload is malformed or cannot be read.
                logger.exception("risk declaration attribution read failed for %s", task_id)
                declaration = _unknown_risk_declaration()
            conn.execute(
                """
                INSERT INTO task_attribution
                    (task_id, project, agent, role, task_type, worktree_path,
                     codex_logs_path, repo_url, git_branch, created_at, updated_at, status,
                     schema_version, model, context_id, provider_session_id, context_policy,
                     context_generation, session_task_index, previous_task_id, retry_of,
                     fallback_of, started_at, coordinator_id, coordinator_generation,
                     coordinator_provider, coordinator_model, coordinator_provider_session_id,
                     coordinator_checkpoint_ref, safety_or_live_change,
                     broad_architecture_change, bounded_routine_fix, human_gate_required,
                     risk_declaration_source, risk_declaration_confidence)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    status=excluded.status, updated_at=excluded.updated_at,
                    model=excluded.model, context_id=excluded.context_id,
                    provider_session_id=excluded.provider_session_id,
                    context_policy=excluded.context_policy,
                    context_generation=excluded.context_generation,
                    session_task_index=excluded.session_task_index,
                    previous_task_id=excluded.previous_task_id,
                    retry_of=excluded.retry_of, fallback_of=excluded.fallback_of,
                    coordinator_id=excluded.coordinator_id,
                    coordinator_generation=excluded.coordinator_generation,
                    coordinator_provider=excluded.coordinator_provider,
                    coordinator_model=excluded.coordinator_model,
                    coordinator_provider_session_id=excluded.coordinator_provider_session_id,
                    coordinator_checkpoint_ref=excluded.coordinator_checkpoint_ref,
                    safety_or_live_change=excluded.safety_or_live_change,
                    broad_architecture_change=excluded.broad_architecture_change,
                    bounded_routine_fix=excluded.bounded_routine_fix,
                    human_gate_required=excluded.human_gate_required,
                    risk_declaration_source=excluded.risk_declaration_source,
                    risk_declaration_confidence=excluded.risk_declaration_confidence
                """,
                (task_id, project, agent, role, task_type, worktree_path,
                 codex_logs_path, repo_url, git_branch, now, now, status,
                 CONTEXT_SCHEMA_VERSION, model, context_id, provider_session_id,
                 context_policy, context_generation, session_task_index,
                 previous_task_id, retry_of, fallback_of, started_at or now,
                 coordinator["coordinator_id"], coordinator["coordinator_generation"],
                 coordinator["provider"], coordinator["model"], coordinator["provider_session_id"],
                 coordinator["checkpoint_ref"],
                 *(None if declaration[field] is None else int(declaration[field])
                   for field in RISK_DECLARATION_FIELDS),
                 declaration["declaration_source"], declaration["confidence"]),
            )
            conn.commit()
        finally:
            conn.close()

    def record_test_economics(
        self,
        task_id: str,
        *,
        effective_test_scope: str = "",
        test_scope_source: str = "",
        test_scope_hash: str = "",
        selected_test_files: list[str] | None = None,
        selection_hash: str | None = None,
        scope_fallback: str | None = None,
        lock_wait_seconds: float = 0.0,
        lock_defer_count: int = 0,
    ) -> None:
        """Attach the tester treatment and scheduler delay to an attribution row (#278).

        After PR #275 two tasks with the same task_type, role, provider, project
        and context can cost radically different amounts depending on the
        resolved scope. Without this, quota-core cannot tell a real saving from
        a change in the diff mix, and the only alternative — parsing the
        tester's free-text summary — would make a measurement contract depend
        on agent prose.

        ⛔Written only for dispatches that actually resolved a scope. A row this
          was never called for keeps NULL in all five columns, which is the
          honest reading: unknown treatment, not "targeted".
        """
        conn = self._connect()
        try:
            conn.execute(
                """
                UPDATE task_attribution
                SET effective_test_scope=?, test_scope_source=?, test_scope_hash=?,
                    selected_test_files=?, selection_hash=?, scope_fallback=?,
                    lock_wait_seconds=?, lock_defer_count=?, updated_at=?
                WHERE task_id=?
                """,
                (effective_test_scope, test_scope_source, test_scope_hash,
                 json.dumps(selected_test_files) if selected_test_files is not None else None,
                 selection_hash, scope_fallback, float(lock_wait_seconds), int(lock_defer_count), time.time(), task_id),
            )
            conn.commit()
        finally:
            conn.close()

    def note_test_lock_defer(self, task_id: str) -> tuple:
        """Count one lock deferral for ``task_id``; return ``(count, first_at)``.

        The lock is non-blocking, so a contended test task is requeued and
        retried on the next tick — the wait is spread across N separate
        dispatch attempts rather than spent inside one. Reconstructing it later
        therefore needs the FIRST deferral's timestamp, which has to outlive the
        attempt that observed it: it lives in the task's own context so it
        survives a dispatcher restart and joins by task_id like everything else.

        ⛔Read-modify-write under BEGIN IMMEDIATE. Two dispatchers can contend
          for the same worktree — that is the situation being measured — and a
          check-then-act increment would lose one of their counts.
        """
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT context FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            if row is None:
                conn.rollback()
                return (0, 0.0)
            try:
                context = json.loads(row["context"] or "{}")
            except Exception:
                context = {}
            if not isinstance(context, dict):
                context = {}
            count = context.get("test_lock_defer_count")
            count = (count if isinstance(count, int) else 0) + 1
            first = context.get("test_lock_first_deferred_at")
            if not isinstance(first, (int, float)) or first <= 0:
                first = time.time()
            context["test_lock_defer_count"] = count
            context["test_lock_first_deferred_at"] = first
            conn.execute("UPDATE tasks SET context = ? WHERE task_id = ?",
                         (json.dumps(context), task_id))
            conn.commit()
            return (count, float(first))
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def update_attribution_status(self, task_id: str, status: str) -> None:
        """Update the status field of an existing attribution record."""
        conn = self._connect()
        try:
            conn.execute(
                "UPDATE task_attribution SET status=?, updated_at=? WHERE task_id=?",
                (status, time.time(), task_id),
            )
            conn.commit()
        finally:
            conn.close()

    def update_attribution_outcome(self, task_id: str, outcome: str) -> None:
        """Record the final outcome + completion timestamp for a task's
        attribution row (#202). Called once a task reaches a terminal state,
        regardless of whether that happened via the agent's own result POST
        or an internal dispatcher failure path — both funnel through
        ``submit_result`` below."""
        now = time.time()
        conn = self._connect()
        try:
            conn.execute(
                "UPDATE task_attribution SET outcome=?, completed_at=?, updated_at=? WHERE task_id=?",
                (outcome, now, now, task_id),
            )
            conn.commit()
        finally:
            conn.close()

    def get_or_create_context(
        self,
        project: str,
        agent: str,
        worktree_path: str,
        role: str = "",
        task_id: str = "",
        force_reset: bool = False,
    ) -> dict:
        """Resolve the durable context identity for ``(project, agent,
        worktree_path)`` (#202).

        A context is scoped by agent+worktree, NOT role — see module-level
        design note in ``context_identity.py``. Mints a new ``context_id``
        (and bumps ``context_generation``) when no row exists yet for this
        key, or when ``force_reset=True`` (caller made an explicit
        ``context_reset`` request). Otherwise reuses the existing
        ``context_id`` and increments ``session_task_index``.

        Returns a dict: ``context_key, context_id, context_generation,
        session_task_index, context_policy`` (``"fresh"`` or ``"resume"``),
        ``previous_task_id``, ``provider_session_id``.
        """
        context_key = f"{project}::{agent}::{worktree_path}"
        now = time.time()
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM context_state WHERE context_key = ?", (context_key,)
            ).fetchone()
            if row is None or force_reset:
                context_id = str(uuid.uuid4())
                generation = (row["context_generation"] + 1) if row else 1
                session_task_index = 1
                policy = "fresh"
                previous_task_id = row["last_task_id"] if row else None
                provider_session_id = None
                conn.execute(
                    """
                    INSERT INTO context_state
                        (context_key, project, role, agent, worktree_path, context_id,
                         context_generation, session_task_index, provider_session_id,
                         last_task_id, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(context_key) DO UPDATE SET
                        role=excluded.role, context_id=excluded.context_id,
                        context_generation=excluded.context_generation,
                        session_task_index=excluded.session_task_index,
                        provider_session_id=excluded.provider_session_id,
                        last_task_id=excluded.last_task_id, updated_at=excluded.updated_at
                    """,
                    (context_key, project, role, agent, worktree_path, context_id,
                     generation, session_task_index, provider_session_id,
                     task_id, now, now),
                )
            else:
                context_id = row["context_id"]
                generation = row["context_generation"]
                session_task_index = row["session_task_index"] + 1
                policy = "resume"
                previous_task_id = row["last_task_id"]
                provider_session_id = row["provider_session_id"]
                conn.execute(
                    """
                    UPDATE context_state
                    SET role=?, session_task_index=?, last_task_id=?, updated_at=?
                    WHERE context_key=?
                    """,
                    (role, session_task_index, task_id, now, context_key),
                )
            conn.commit()
            return {
                "context_key": context_key,
                "context_id": context_id,
                "context_generation": generation,
                "session_task_index": session_task_index,
                "context_policy": policy,
                "previous_task_id": previous_task_id,
                "provider_session_id": provider_session_id,
            }
        finally:
            conn.close()

    def peek_context_identity(self, project: str, agent: str,
                              worktree_path: str) -> dict:
        """The recorded context identity for this triple, or ``{}`` (#297).

        A read with no side effects, like its `provider_session_id` sibling
        below and for the same reason: `get_or_create_context` mints an id,
        bumps the generation and increments the task index, so it cannot be
        used to ASK a question. An auto-clear needs to name the context it is
        clearing before anything has decided what the next one will be.

        ``{}`` when no context has been recorded yet — never a fabricated id.
        """
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT context_id, context_generation, provider_session_id "
                "FROM context_state WHERE project=? AND agent=? AND worktree_path=?",
                (project, agent, worktree_path)).fetchone()
            if row is None:
                return {}
            return {
                "context_id": row["context_id"] or "",
                "context_generation": row["context_generation"] or 0,
                "provider_session_id": row["provider_session_id"] or "",
            }
        finally:
            conn.close()

    def peek_context_provider_session_id(self, project: str, agent: str,
                                         worktree_path: str) -> str:
        """The provider session recorded for this context, WITHOUT minting one.

        `get_or_create_context` has side effects — it mints an id, bumps the
        generation, increments the task index — so it cannot be used to ask a
        question before the answer is needed. #260's cap decision has to know
        which provider session a resume would use BEFORE it decides whether to
        force a reset, and this is that read.
        """
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT provider_session_id FROM context_state "
                "WHERE project=? AND agent=? AND worktree_path=?",
                (project, agent, worktree_path)).fetchone()
            return (row["provider_session_id"] or "") if row else ""
        except Exception:  # noqa: BLE001 — a peek never breaks a dispatch
            return ""
        finally:
            conn.close()

    def peek_context_last_task_id(self, project: str, agent: str,
                                  worktree_path: str) -> str:
        """Read the previous task for a context without minting or advancing it."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT last_task_id FROM context_state "
                "WHERE project=? AND agent=? AND worktree_path=?",
                (project, agent, worktree_path),
            ).fetchone()
            return (row["last_task_id"] or "") if row else ""
        finally:
            conn.close()

    def task_lineage_root_id(self, task_id: str) -> str:
        """The lineage a task belongs to (#1004): its recorded
        ``lineage_root_task_id``, else the task itself. A task row that no
        longer exists is its own lineage, so it never matches another one."""
        root = self.get_task_context(task_id, compact=True).get("lineage_root_task_id")
        return root if isinstance(root, str) and root else task_id

    def update_context_provider_session_id(self, context_key: str, provider_session_id: str) -> None:
        """Record a provider-native session id observed for this context
        (#202) — e.g. parsed from claude's stream-json output. Best-effort;
        left null when the provider doesn't expose one reliably."""
        conn = self._connect()
        try:
            conn.execute(
                "UPDATE context_state SET provider_session_id=?, updated_at=? WHERE context_key=?",
                (provider_session_id, time.time(), context_key),
            )
            conn.commit()
        finally:
            conn.close()

    def update_attribution_provider_session_id(self, task_id: str, provider_session_id: str) -> None:
        """Attach a newly observed fresh provider session to its dispatch receipt."""
        conn = self._connect()
        try:
            conn.execute(
                "UPDATE task_attribution SET provider_session_id=?, updated_at=? WHERE task_id=?",
                (provider_session_id, time.time(), task_id),
            )
            conn.commit()
        finally:
            conn.close()

    def get_attribution(self, task_id: str) -> Optional[dict]:
        """Return the durable attribution row for ``task_id`` (#202), or
        None if no attribution was ever recorded for it. Used to correlate
        an internal dispatcher failure back to its project/role/agent/
        context_id when emitting a ``task_failed`` lifecycle event."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM task_attribution WHERE task_id = ?", (task_id,)
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    #: When a completed task's verdict landed. ``status_changed_at`` moves only
    #: on a real status transition (#265), so for a completed review it is the
    #: moment the verdict was recorded. Rows written before that column existed
    #: carry its ``DEFAULT 0``, hence ``NULLIF`` before the legacy fallback.
    _VERDICT_AT_SQL = "COALESCE(NULLIF(status_changed_at, 0), last_activity_at, created_at)"

    def standing_request_changes_review(
        self, *, pr_number: Optional[int] = None, branch: str = "",
        reviewed_sha: str = "", exclude_task_id: str = "",
    ) -> Optional[dict]:
        """The most recent VERDICT-BEARING review of this exact commit, if any.

        "Stands" means latest, not merely present: an ``approve`` recorded
        after a ``request_changes`` on the identical commit supersedes it, and
        returning the older row would let the canary suppress a re-review whose
        premise had already been withdrawn. So the newest completed review with
        a real verdict wins, and the caller decides what that verdict means.

        Reviews that failed, timed out or were themselves suppressed carry no
        verdict and are skipped — they produced no judgement to supersede
        anything with.

        ⛔"Latest" is the *verdict* time, not the claim time. Ordering by
          ``last_activity_at`` ordered the rows by when each reviewer was
          dispatched, which is not when it answered: claim A then B on the same
          commit, then have B answer ``request_changes`` before A answers
          ``approve``, and the row claimed later wins even though its verdict is
          the older one — the withdrawn premise suppresses the next review
          anyway. ``status_changed_at`` is stamped when the status actually
          moves (#265), i.e. when the verdict landed, so that is the ordering
          key. Rows predating that column store 0, so they fall back to
          ``last_activity_at`` rather than sorting to the bottom; ``created_at``
          breaks exact ties.
        """
        if not reviewed_sha:
            return None
        if pr_number is None and not branch:
            return None
        conn = self._connect()
        try:
            if pr_number is not None:
                rows = conn.execute(
                    "SELECT task_id, verdict, findings, pr_number, branch, context, summary, "
                    "       status, last_activity_at, created_at, status_changed_at, result_posted_at "
                    "FROM tasks WHERE task_type='review' AND status='completed' "
                    "  AND pr_number=? AND task_id<>? "
                    f"ORDER BY {self._VERDICT_AT_SQL} DESC, created_at DESC",
                    (int(pr_number), exclude_task_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT task_id, verdict, findings, pr_number, branch, context, summary, "
                    "       status, last_activity_at, created_at, status_changed_at, result_posted_at "
                    "FROM tasks WHERE task_type='review' AND status='completed' "
                    "  AND branch=? AND pr_number IS NULL AND task_id<>? "
                    f"ORDER BY {self._VERDICT_AT_SQL} DESC, created_at DESC",
                    (branch, exclude_task_id),
                ).fetchall()
        finally:
            conn.close()
        for row in rows:
            if (row["verdict"] or "") not in ("approve", "request_changes"):
                continue
            # ⛔A suppressed review now completes carrying the verdict it
            #   reused (SEV-0 §11 item B), so it passes the verdict filter — but
            #   it ran no reviewer and made no judgement of its own. Returning
            #   it would make `standing_review_task_id` point at a task nobody
            #   reviewed, and each suppression would re-attribute the next one
            #   a hop further from the review that actually spoke.
            if (row["summary"] or "") == _CANARY_SUPPRESSED_REASON:
                continue
            ctx = _stored_context(row["context"], row["task_id"])
            if (ctx.get("reviewed_sha") or "") != reviewed_sha:
                continue
            findings = _stored_findings(row["findings"], row["task_id"])
            return {"task_id": row["task_id"], "verdict": row["verdict"],
                    "status": row["status"], "pr_number": row["pr_number"],
                    "branch": row["branch"], "reviewed_sha": reviewed_sha,
                    # The findings themselves, not only their count: a
                    # suppression has to reproduce this verdict in full, and a
                    # count cannot be handed to a fix agent.
                    "findings": findings,
                    "findings_count": len(findings),
                    # When the verdict was posted; #1029 evidence must be newer.
                    "result_posted_at": row["result_posted_at"]}
        return None

    def settle_unused_task_receipt(self, task_id: str, *, note: str) -> Optional[str]:
        """Drive a never-executed task's receipt to a TERMINAL state. Returns it.

        ``submit_result`` ends a receipt at ``CONSUMED``, which §3 reaches only
        from ``CLAIMED``/``RUNNING`` — i.e. from a task an executor actually
        ran. A canary-suppressed review never reaches either: it is decided at
        dispatch time, so its receipt is still ``QUEUED`` when the result is
        written, the ``CONSUMED`` transition is refused, and the authorization
        sits open forever against a task that is already terminal.

        ``REVOKED`` is the honest name for what happened — the authorization to
        spend a reviewer was withdrawn, not used up. ``SUPERSEDED`` would claim
        another admission replaced this one, and none did.

        Best-effort like every other lifecycle write (a history row must not
        roll back recorded work), and a no-op on a receipt that is already
        terminal, so a repeated call cannot rewrite how a receipt ended.
        """
        receipt_id = self.task_receipt_id(task_id)
        if not receipt_id:
            return None
        def _settle_once() -> Optional[str]:
            conn = self._connect()
            try:
                receipt = _cea_store.current_receipt(conn, receipt_id)
                state = (receipt or {}).get("state")
                if state in _cea_store.TERMINAL_STATES:
                    return state
                conn.execute("BEGIN IMMEDIATE")
                self._cea_transition_in_txn(conn, self.cea_engine(), receipt_id,
                                            "REVOKED", note=note)
                conn.commit()
                return ((_cea_store.current_receipt(conn, receipt_id) or {}).get("state"))
            except Exception:
                with contextlib.suppress(Exception):
                    conn.rollback()
                raise
            finally:
                conn.close()

        try:
            return retry_on_sqlite_lock(_settle_once)
        except Exception:
            logger.warning("cea: receipt %s for %s could not be settled",
                           receipt_id, task_id, exc_info=True)
            return None

    def task_receipt_id(self, task_id: str) -> Optional[str]:
        """The task's §3 authorization receipt id, or None if it has none."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT receipt_id FROM tasks WHERE task_id=?", (task_id,)
            ).fetchone()
        finally:
            conn.close()
        return (row["receipt_id"] if row is not None else None) or None

    def record_tokenomics_canary_receipt(
        self, task_id: str, *, decision_source: str, recommendation: dict,
        applied: bool, counterfactual: str, reason: str,
        cea_receipt_id: Optional[str] = None,
        preserve_applied: bool = False,
    ) -> None:
        """Persist one canary evaluation. Never raises into the dispatcher.

        Upsert, because the enqueue path already wrote this task's row: the
        canary adds a dispatch-time observation to it rather than competing
        with it for the primary key.
        """
        now = time.time()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """INSERT OR IGNORE INTO tokenomics_shadow_receipts
                   (task_id, decision_source, policy_version, recommendation_json,
                    actual_execution_json, created_at, updated_at)
                   VALUES (?, 'baseline', NULL, NULL, ?, ?, ?)""",
                (task_id, json.dumps({"cascade": "baseline", "task_type": "review"}), now, now),
            )
            self._append_canary_history_in_txn(
                conn, task_id, at=now, decision_source=decision_source,
                recommendation=recommendation, applied=applied,
                counterfactual=counterfactual, reason=reason,
                cea_receipt_id=cea_receipt_id,
            )
            conn.execute(
                """UPDATE tokenomics_shadow_receipts
                   SET canary_decision_source=?, canary_recommendation_json=?,
                       canary_applied=?, canary_counterfactual=?, canary_reason=?,
                       canary_cea_receipt_id=?, canary_resolved_at=?, updated_at=?,
                       quality_actual_action=?
                   WHERE task_id=? AND (?=0 OR canary_applied IS NULL OR canary_applied=0 OR ?=1)""",
                (decision_source, json.dumps(recommendation), int(bool(applied)),
                 counterfactual or None, reason, cea_receipt_id, now, now,
                 (recommendation.get("kind") or "round_cap") if applied else "baseline", task_id,
                 int(bool(preserve_applied)), int(bool(applied))),
            )
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _append_canary_history_in_txn(
        conn: sqlite3.Connection, task_id: str, *, at: float,
        decision_source: str, recommendation: dict, applied: bool,
        counterfactual: str | dict, reason: str,
        cea_receipt_id: Optional[str],
    ) -> None:
        """Append one canary observation without leaving the caller's transaction."""
        row = conn.execute(
            "SELECT evidence_json FROM tokenomics_shadow_receipts WHERE task_id=?",
            (task_id,),
        ).fetchone()
        if row is None:
            return
        try:
            evidence = json.loads(row["evidence_json"] or "{}")
        except (TypeError, ValueError):
            evidence = {}
        if not isinstance(evidence, dict):
            evidence = {}
        history = evidence.get("canary_history")
        history = list(history) if isinstance(history, list) else []
        # Pending observations store JSON text in the receipt column for the
        # compare-and-set replay. Keep history typed consistently with settled
        # observations, while preserving free-form legacy counterfactuals.
        if isinstance(counterfactual, str):
            try:
                parsed_counterfactual = json.loads(counterfactual)
            except (TypeError, ValueError):
                parsed_counterfactual = None
            if isinstance(parsed_counterfactual, dict):
                counterfactual = parsed_counterfactual
        history.append({
            "at": at, "decision_source": decision_source,
            "recommendation": recommendation, "applied": bool(applied),
            "counterfactual": counterfactual, "reason": reason,
            "cea_receipt_id": cea_receipt_id,
        })
        evidence["canary_history"] = history
        conn.execute(
            "UPDATE tokenomics_shadow_receipts SET evidence_json=?, updated_at=? "
            "WHERE task_id=?", (json.dumps(evidence), at, task_id),
        )

    def pending_rounds_cap_reresolutions(self) -> list[dict]:
        """Return pending switch-off observations and switch-on cascades."""
        conn = self._connect()
        try:
            # Preserve table scan order across the four indexed reasons.
            rows = conn.execute(
                "SELECT task_id, canary_counterfactual FROM tokenomics_shadow_receipts "
                "WHERE canary_reason IN ('switch_off:pending_reresolve', "
                "'switch_on:pending_reresolve', 'switch_on:fresh_reresolved', "
                "'contract_wait_timeout') AND canary_applied=0 ORDER BY rowid"
            ).fetchall()
            pending = []
            for row in rows:
                try:
                    state = json.loads(row["canary_counterfactual"] or "null")
                except (TypeError, ValueError):
                    continue
                if isinstance(state, dict) and (state.get("pending_reresolve")
                                                or state.get("cascade_pending")):
                    pending.append(dict(row))
            return pending
        finally:
            conn.close()

    def resolve_pending_rounds_cap(
        self, task_id: str, *, expected_counterfactual: str,
        decision_source: str, recommendation: dict, counterfactual: dict,
        reason: str,
    ) -> bool:
        """Settle a pending shadow receipt once, without touching an applied cap."""
        conn = self._connect()
        try:
            now = time.time()
            conn.execute("BEGIN IMMEDIATE")
            changed = conn.execute(
                """UPDATE tokenomics_shadow_receipts
                   SET canary_decision_source=?, canary_recommendation_json=?,
                       canary_counterfactual=?, canary_reason=?,
                       canary_resolved_at=?, updated_at=?
                   WHERE task_id=? AND canary_applied=0
                     AND canary_reason IN ('switch_off:pending_reresolve',
                                           'switch_on:pending_reresolve')
                     AND canary_counterfactual=?""",
                (decision_source, json.dumps(recommendation), json.dumps(counterfactual),
                 reason, now, now, task_id, expected_counterfactual),
            ).rowcount
            if changed == 1:
                self._append_canary_history_in_txn(
                    conn, task_id, at=now, decision_source=decision_source,
                    recommendation=recommendation, applied=False,
                    counterfactual=counterfactual, reason=reason, cea_receipt_id=None,
                )
            conn.commit()
            return changed == 1
        finally:
            conn.close()

    def mark_rounds_cap_cascade_complete(
        self, task_id: str, expected_counterfactual: str,
    ) -> bool:
        """Close a settled switch-on cascade after its idempotent replay."""
        try:
            counterfactual = json.loads(expected_counterfactual)
        except (TypeError, ValueError):
            return False
        if not isinstance(counterfactual, dict) or not counterfactual.get("cascade_pending"):
            return False
        counterfactual["cascade_pending"] = False
        conn = self._connect()
        try:
            changed = conn.execute(
                "UPDATE tokenomics_shadow_receipts SET canary_counterfactual=?, updated_at=? "
                "WHERE task_id=? AND canary_counterfactual=? AND canary_applied=0",
                (json.dumps(counterfactual), time.time(), task_id, expected_counterfactual),
            ).rowcount
            conn.commit()
            return changed == 1
        finally:
            conn.close()

    def note_rounds_cap_cascade_attempt(
        self, task_id: str, expected_counterfactual: str, *, max_attempts: int,
    ) -> bool:
        """Bound failed cascade replays using the durable receipt state.

        Returns True only when this attempt exhausts the replay budget.
        """
        try:
            counterfactual = json.loads(expected_counterfactual)
        except (TypeError, ValueError):
            return False
        if not isinstance(counterfactual, dict) or not counterfactual.get("cascade_pending"):
            return False
        attempts = int(counterfactual.get("cascade_attempts") or 0) + 1
        counterfactual["cascade_attempts"] = attempts
        exhausted = attempts >= max_attempts
        if exhausted:
            counterfactual["cascade_pending"] = False
            counterfactual["cascade_replay_exhausted"] = True
        conn = self._connect()
        try:
            changed = conn.execute(
                "UPDATE tokenomics_shadow_receipts SET canary_counterfactual=?, updated_at=? "
                "WHERE task_id=? AND canary_counterfactual=? AND canary_applied=0",
                (json.dumps(counterfactual), time.time(), task_id, expected_counterfactual),
            ).rowcount
            conn.commit()
            return changed == 1 and exhausted
        finally:
            conn.close()

    def hold_tokenomics_canary_fix(
        self, review_task: TaskRequest, *, receipt_task_id: str, fix_round: int,
        recommendation: dict, counterfactual: dict,
    ) -> str:
        """Atomically record a held CEA fix intent and the applied canary receipt.

        The proposed fix has no task row. Replayed review results reuse the
        receipt already linked to the pinned lineage root observation.
        """
        from agent_crew.cea.engine import AuthorizationEngine
        from agent_crew.pipeline import fix_task_id

        now = time.time()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT canary_applied, canary_cea_receipt_id "
                "FROM tokenomics_shadow_receipts WHERE task_id=?",
                (receipt_task_id,),
            ).fetchone()
            if row and row["canary_applied"] == 1 and row["canary_cea_receipt_id"]:
                conn.commit()
                return row["canary_cea_receipt_id"]
            context = dict(review_task.context or {})
            context["prev_task_id"] = review_task.task_id
            context["fix_round"] = fix_round
            proposed = TaskRequest(
                task_id=fix_task_id(review_task.task_id, fix_round),
                task_type="implement", description="Canary cap held fix",
                branch=review_task.branch, context=context,
                project=review_task.project or self.declared_project or "",
            )
            if conn.execute("SELECT 1 FROM tasks WHERE task_id=?",
                            (proposed.task_id,)).fetchone():
                raise TaskAlreadyExistsError(proposed.task_id, "already enqueued")
            scope = self._admission_project(proposed)
            engine = AuthorizationEngine(config=self.cea_config(scope))
            intent = intent_for_task(proposed, context=context, queue_identity=scope)
            auth = engine.hold_canary_fix(
                conn, intent, _cea_in_process_caller(_CeaProvenance.CASCADE))
            receipt_id = auth.receipt_id
            engine.transition(conn, receipt_id, "HELD",
                              note="D-11832: await human decision at canary cap")
            conn.execute(
                """INSERT OR IGNORE INTO tokenomics_shadow_receipts
                   (task_id, decision_source, actual_execution_json, created_at, updated_at)
                   VALUES (?, 'baseline', ?, ?, ?)""",
                (receipt_task_id, json.dumps({"cascade": "baseline", "task_type": "implement"}), now, now),
            )
            conn.execute(
                """UPDATE tokenomics_shadow_receipts
                   SET canary_decision_source='quota_core_contract',
                       canary_recommendation_json=?, canary_applied=1,
                       canary_counterfactual=?, canary_reason='round_cap_reached',
                       canary_cea_receipt_id=?, canary_resolved_at=?, updated_at=?,
                       quality_actual_action='round_cap'
                   WHERE task_id=?""",
                (json.dumps(recommendation), json.dumps(counterfactual),
                 receipt_id, now, now, receipt_task_id),
            )
            self._append_canary_history_in_txn(
                conn, receipt_task_id, at=now, decision_source="quota_core_contract",
                recommendation=recommendation, applied=True,
                counterfactual=counterfactual, reason="round_cap_reached",
                cea_receipt_id=receipt_id,
            )
            conn.commit()
            return receipt_id
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _promote_tokenomics_canary_receipt_in_txn(
        self, conn, task_id: str, *, decision_source: str, recommendation: dict,
        counterfactual: str, reason: str, cea_receipt_id: Optional[str], now: float,
    ) -> None:
        """Write the applied canary evidence on the caller's transaction."""
        conn.execute(
            """UPDATE tokenomics_shadow_receipts
               SET canary_decision_source=?, canary_recommendation_json=?,
                   canary_applied=1, canary_counterfactual=?, canary_reason=?,
                   canary_cea_receipt_id=?, canary_resolved_at=?, updated_at=?,
                   quality_actual_action=?
               WHERE task_id=?""",
            (decision_source, json.dumps(recommendation), counterfactual or None,
             reason, cea_receipt_id, now, now,
             recommendation.get("kind") or "round_cap", task_id),
        )
        self._append_canary_history_in_txn(
            conn, task_id, at=now, decision_source=decision_source,
            recommendation=recommendation, applied=True,
            counterfactual=counterfactual, reason=reason,
            cea_receipt_id=cea_receipt_id,
        )

    def suppress_review_atomically(
        self, task_id: str, result: TaskResult, *, decision_source: str,
        recommendation: dict, counterfactual: str, reason: str,
    ) -> bool:
        """Commit canary evidence with the ordinary result transaction.

        ``submit_result`` owns result telemetry, the result gate, completion
        shadow refresh, and the durable cascade outbox.  Its hook places the
        applied canary evidence in that same transaction rather than creating
        a parallel, incomplete terminal-write path.
        """
        def _promote(conn, _result_gate, now) -> None:
            row = conn.execute(
                "SELECT status, receipt_id FROM tasks WHERE task_id=?", (task_id,)
            ).fetchone()
            if row is None or row["status"] != result.status:
                raise RuntimeError("suppressed result was not written")
            receipt_id = row["receipt_id"] or None
            # Suppression withdraws, rather than spends, reviewer authority.
            # Lifecycle history is intentionally best-effort: remote or
            # terminal receipts cannot veto the already-authorized result.
            if receipt_id:
                receipt = _cea_store.current_receipt(conn, receipt_id)
                if (receipt or {}).get("state") not in _cea_store.TERMINAL_STATES:
                    self._cea_transition_in_txn(
                        conn, self.cea_engine(), receipt_id, "REVOKED",
                        note="canary suppression: reviewer invocation withdrawn",
                    )
            self._promote_tokenomics_canary_receipt_in_txn(
                conn, task_id, decision_source=decision_source,
                recommendation=recommendation, counterfactual=counterfactual,
                reason=reason, cea_receipt_id=receipt_id, now=now,
            )
        try:
            retry_on_sqlite_lock(
                self.submit_result, task_id, result, before_commit=_promote,
                consume_receipt=False, expected_status="in_progress")
            return True
        except Exception:
            logger.exception("tokenomics canary: atomic suppression failed for %s", task_id)
            return False

    def record_shadow_rounds_vs_cap(
        self, task_id: str, *, recommended: Optional[int], actual_cap: int,
    ) -> None:
        """Note the contract's recommended round budget beside the cap in force.

        EGD Step 2 is *recorded, not enforced*: by the time this runs the
        cascade has already taken ``actual_cap`` from
        ``CascadeContract.fix_round_cap``, and writing the pair down cannot
        move it. ``recommended is None`` means the contract said nothing —
        an absent observation, never a cap of zero.

        Merges into the enqueue-time receipt rather than inserting its own:
        the row already exists by the time the cascade cites it, and a second
        writer competing for the same primary key would be the bug, not the
        record. No row at all leaves nothing to annotate.
        """
        now = time.time()
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT actual_execution_json FROM tokenomics_shadow_receipts WHERE task_id=?",
                (task_id,),
            ).fetchone()
            if row is None:
                return
            try:
                actual = json.loads(row["actual_execution_json"])
            except (TypeError, ValueError):
                actual = None
            if not isinstance(actual, dict):
                actual = {}
            actual["shadow_rounds_vs_cap"] = {
                "recommended": recommended, "actual_cap": actual_cap,
            }
            conn.execute(
                """UPDATE tokenomics_shadow_receipts
                   SET actual_execution_json=?, updated_at=? WHERE task_id=?""",
                (json.dumps(actual), now, task_id),
            )
            conn.commit()
        finally:
            conn.close()

    def get_tokenomics_shadow_receipt(self, task_id: str) -> Optional[dict]:
        """Return the main-branch shadow decision receipt for one task, if any."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM tokenomics_shadow_receipts WHERE task_id=?", (task_id,)
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def token_cost_summary(self) -> dict:
        """Observed task_attribution token cost, grouped by issue.

        NULL means unreported: it is counted separately and never converted to
        zero. ``reasoning_tokens`` is intentionally excluded from total because
        providers report it as a component of output on some transports.
        """
        conn = self._connect()
        try:
            rows = conn.execute("""
                SELECT a.task_id, a.uncached_input_tokens, a.cache_write_tokens,
                       a.cache_read_tokens, a.output_tokens, t.context
                FROM tasks t LEFT JOIN task_attribution a ON t.task_id=a.task_id
            """).fetchall()
        finally:
            conn.close()
        total = 0
        observed = 0
        by_issue: dict = {}
        for row in rows:
            parts = (row["uncached_input_tokens"], row["cache_write_tokens"],
                     row["cache_read_tokens"], row["output_tokens"])
            # A partial provider response is still an observed lower-bound; a
            # wholly NULL row remains explicitly unobserved.
            known = [int(v) for v in parts if v is not None]
            if known:
                observed += 1
                task_total = sum(known)
                total += task_total
            else:
                task_total = None
            try:
                context = json.loads(row["context"] or "{}")
            except (TypeError, ValueError):
                context = {}
            issue = context.get("issue") if isinstance(context, dict) else None
            if issue is not None:
                bucket = by_issue.setdefault(str(issue), {"observed_tasks": 0,
                                                          "unobserved_tasks": 0,
                                                          "total_tokens": 0})
                if task_total is None:
                    bucket["unobserved_tasks"] += 1
                else:
                    bucket["observed_tasks"] += 1
                    bucket["total_tokens"] += task_total
        return {"observed_tasks": observed, "unobserved_tasks": len(rows) - observed,
                "total_tokens": total, "by_issue": by_issue}

    def annotate_error_info(self, task_id: str, extra: dict, *,
                            cascade_outcome: Optional[str] = None,
                            require_status: Optional[str] = None) -> bool:
        """Merge ``extra`` into a task's error_info without touching its status.

        #482: records where a failed/orphaned task's uncommitted work was
        stashed, next to the reason it ended. Cascade failures also commit their
        current outcome here; historical refusal/cap evidence stays untouched.

        #1378: with ``require_status`` the merge happens only while the row is
        still in that status, checked in the same transaction, so a result
        that lands concurrently is never stamped. Returns whether it merged.
        """
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT error_info, status FROM tasks WHERE task_id = ?",
                               (task_id,)).fetchone()
            if row is None or (require_status is not None
                               and row["status"] != require_status):
                conn.execute("ROLLBACK")
                return False
            try:
                info = json.loads(row["error_info"]) if row["error_info"] else {}
            except (TypeError, ValueError):
                info = {}
            if not isinstance(info, dict):
                info = {"previous": info}
            info.update(extra)
            conn.execute("UPDATE tasks SET error_info = ? WHERE task_id = ?",
                         (json.dumps(info), task_id))
            if cascade_outcome is not None:
                conn.execute(
                    "UPDATE tasks SET context=json_patch(context, ?) WHERE task_id=?",
                    (json.dumps({"cascade_outcome": cascade_outcome}), task_id))
            conn.execute("COMMIT")
            return True
        except Exception:
            with contextlib.suppress(Exception):
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def force_fail(self, task_id: str, summary: str, error_info: Optional[dict] = None) -> Optional[str]:
        """Mark an in_progress task as failed (used by the watchdog when a pane
        has been silent past the timeout). Returns the task_type so callers can
        push the next task to the now-idle role, or None if the row wasn't
        in_progress (e.g. result arrived just before the watchdog tick)."""
        conn = self._connect()
        try:
            lineage = lineage_shadow.prepare(conn, self.db_path, task_id)
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT task_type, status FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if row is None or row["status"] != "in_progress":
                conn.execute("ROLLBACK")
                return None
            conn.execute(
                "UPDATE tasks SET status = 'failed', summary = ?, error_info = ? WHERE task_id = ?",
                (summary, json.dumps(error_info) if error_info is not None else None, task_id),
            )
            now = time.time()
            reason = error_info.get("reason") if isinstance(error_info, dict) else None
            # #887: close the attribution the way submit_result does, or the
            # row stays in_progress next to a failed task.
            conn.execute(
                "UPDATE task_attribution SET status='failed', outcome=?, completed_at=?, "
                "updated_at=? WHERE task_id=?",
                (f"failed:{reason}" if reason else "failed", now, now, task_id),
            )
            # G12: a watchdog timeout ends the lease without a result.
            self._record_end_on(
                conn, task_id, now, "force_failed", posted=False,
                from_status=row["status"], reason=reason)
            lineage_shadow.store(conn, task_id, lineage, now)
            conn.execute("COMMIT")
            return row["task_type"]
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def force_fail_pending(self, task_id: str, summary: str, error_info: Optional[dict] = None) -> Optional[str]:
        """Mark a pending task as failed (#145 — MCP no-client auto-fail).

        Like force_fail but operates on pending tasks rather than in_progress ones.
        Returns the task_type, or None if the row isn't pending.
        """
        conn = self._connect()
        try:
            lineage = lineage_shadow.prepare(conn, self.db_path, task_id)
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT task_type, status FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if row is None or row["status"] != "pending":
                conn.execute("ROLLBACK")
                return None
            conn.execute(
                "UPDATE tasks SET status = 'failed', summary = ?, error_info = ? WHERE task_id = ?",
                (summary, json.dumps(error_info) if error_info is not None else None, task_id),
            )
            # G12: a watchdog timeout ends the lease without a result.
            self._record_end_on(
                conn, task_id, time.time(), "force_failed", posted=False,
                from_status=row["status"],
                reason=error_info.get("reason") if isinstance(error_info, dict) else None)
            lineage_shadow.store(conn, task_id, lineage, time.time())
            conn.execute("COMMIT")
            return row["task_type"]
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def list_stale_pending(self, older_than_seconds: float, now: float) -> List[dict]:
        """Return pending tasks whose created_at is more than older_than_seconds ago.

        Used by the watchdog (#136) to re-dispatch tasks that were enqueued but
        never picked up (e.g. pane was busy or push was missed).
        """
        cutoff = now - older_than_seconds
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT task_id, task_type, context, created_at FROM tasks "
                "WHERE status = 'pending' AND created_at < ?",
                (cutoff,),
            ).fetchall()
            return [
                {
                    "task_id": r["task_id"],
                    "task_type": r["task_type"],
                    "context": json.loads(r["context"]) if r["context"] else {},
                    "created_at": r["created_at"],
                }
                for r in rows
            ]
        finally:
            conn.close()

    def list_checkpoints(self, task_id: str) -> List[dict]:
        """List all checkpoints for a task."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT checkpoint_num, timestamp FROM checkpoints WHERE task_id = ? ORDER BY checkpoint_num ASC",
                (task_id,),
            ).fetchall()
            return [
                {
                    "checkpoint_num": r["checkpoint_num"],
                    "timestamp": r["timestamp"],
                }
                for r in rows
            ]
        finally:
            conn.close()
