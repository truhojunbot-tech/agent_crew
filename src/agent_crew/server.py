import asyncio
import concurrent.futures
import contextlib
import contextvars
import dataclasses
import datetime
import errno
import json
import logging
import math
import os
import random
import re
import shlex
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import hashlib
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Callable, Literal, Optional, Sequence
from urllib.parse import quote

from fastapi import Body, FastAPI, Header, HTTPException, Query, Request, Response
from pydantic import BaseModel

from agent_crew import instructions
from agent_crew.cea.input_providers.budget import QuotaBudgetProvider
from agent_crew.port_validation import require_project_port
from agent_crew.refusal_log import RefusalLog
from agent_crew import claude_transcript as _claude_transcript
from agent_crew.anomaly import check_wrong_repo
from agent_crew import context_pack as _cpack
from agent_crew.memory import (
    MemoryItem,
    MemoryProvider,
    MemoryRequest,
    MemoryResult,
    NullMemoryProvider,
    shadow_retrieve_bounded,
    shadow_telemetry,
)
from agent_crew import memory_ingest as _memory_ingest
from agent_crew.memory_capture import capture_result_best_effort, capture_merge_best_effort, project_refusals, task_lineage
from agent_crew.memory_runtime import (CHECKPOINT_RETENTION_ENV,
                                       SHADOW_MEMORY_DEFAULT_TIMEOUT_SECONDS,
                                       SHADOW_RETRIEVAL_MAX_ROWS,
                                       SQLiteMemoryStorage, MemoryScope,
                                       dispatch_memory_block, memory_enabled,
                                       prune_checkpoint_revisions)
from agent_crew.context_identity import (
    append_attribution_jsonl,
    detect_context_compaction,
    extract_claude_session_id,
    record_context_event,
)
from agent_crew.discuss_artifacts import MISSING_WARNING as DISCUSS_ARTIFACT_MISSING, capture_discuss_result
from agent_crew.failure_kind import FailureKind, failure_kind, provider_failure_from_log
from agent_crew import tokenomics_canary as _canary
from agent_crew.github import get_repo, _repo_slug
from agent_crew.task_context import TASK_CONTEXT_KEYS
from agent_crew.notify import DeliveryOutcome, conflict_telegram_outcome
from agent_crew.loop import _resolve_verdict, handle_test_result
from agent_crew.pipeline import (
    requeue_review_at_head as _pipeline_requeue_review_at_head,
    auto_enqueue_fix as _pipeline_auto_enqueue_fix,
    auto_enqueue_review as _pipeline_auto_enqueue_review,
    auto_enqueue_test as _pipeline_auto_enqueue_test,
    reresolve_pending_rounds_caps as _pipeline_reresolve_pending_rounds_caps,
    auto_fallback_failed_task as _pipeline_auto_fallback_failed_task,
    successor_context as _successor_context,
    MAX_TASK_RETRIES,
    hold_mismatched_pr_result,
    MISSING_IMPLEMENT_REF_DETAIL,
    artifact_gate_applies,
    declared_artifact_kind,
    no_artifact_result, dispatch_base_absent_hold,
    verify_task_artifact,
    rebase_restore_before_commit, RebaseRestoreError,
    resume_tier3_gate as _resume_tier3_gate,
    review_publication_decision,
    _ancestor_tasks_by_id,
    _lineage_root_task_id,
    fix_task_id,
    stale_review_task_id,
    verify_implement_artifact,
    git_fetch_origin,
    resolve_rebase_floor_sha,
)
from agent_crew import provenance as _prov
from agent_crew.process_cleanup import (
    kill_session, script_suite_db_hash, script_suite_marker, stop_script_suites,
)
from agent_crew.protocol import (
    DefaultPriority, GateRequest, TaskRequest, TaskResult, RESULT_BRANCH_CONTEXT_KEY,
    RESULT_COMMIT_CONTEXT_KEY, normalize_pr_number,
)
from agent_crew.queue import (AdmissionRefused, CompletedReviewRejected, DuplicateReviewError,
                              DuplicateReviewResult, InvalidReviewResult, InvalidRiskTierError,
                              PausedError, ResultBeforeCommit,
                              LateResultRejected,
                              ParkedResultRejected,
                              TaskAlreadyExistsError,
                              is_sqlite_locked_error, merge_receipt_stop,
                              retry_on_sqlite_lock,
                              PoolRoute, TaskQueue, WorkIntentTargetConflict, QUEUE_SCHEMA_VERSION,
                              _CEA_SYSTEM_SUCCESSOR_PROVENANCE,
                              task_issue_number, validate_http_root_risk, validate_local_inputs,
                              claim_lease_seconds,
                              _ROLE_TO_TYPE, _TYPE_TO_ROLE,
                              RequestSqliteTiming, request_sqlite_timing)
from agent_crew.queue import CANCEL_REASON_ATTEMPT as _CANCEL_REASON_ATTEMPT
from agent_crew.queue import CANCEL_REASON_STALE_LEASE as _CANCEL_REASON_STALE_LEASE
from agent_crew.queue import CONFLICT_REBASE_NOTICE_PREFIX, INDEPENDENT_REVIEW_UNAVAILABLE
from agent_crew import claude_cloud as _claude_cloud
from agent_crew import chatgpt_review as _chatgpt_review
from agent_crew import script_tester as _script_tester
from agent_crew import pool_signal as _pool_signal
from agent_crew import notice_policy as _notice_policy
from agent_crew import post_review as _post_review
from agent_crew import contract_emit as _contract_emit
from agent_crew.cea import wiring as cea_wiring
from agent_crew.fallback import load_fallback_chains
from agent_crew.role_mapping import (
    AGY_CLAUDE_AGENT, AGY_CLAUDE_ROLE_REFUSAL, EXPLICIT_SOURCE, LEGACY_AGENT_TO_ROLE, ROLE_BOUND_PROVIDERS,
    GEMINI_ATHENA_ONLY, TASK_TYPE_TO_ROLE, RoleResolutionError, anonymous_pull_refusal,
    gemini_athena_only_refusal, gemini_context_refusal, gemini_implementer_binding_refusal,
    PANE_PROVIDERS, default_role_mapping, effective_role_mapping, is_agy_claude,
    is_agy_runner, is_gemini_family, pane_provider,
    provider_family, provider_pin_refusal, resolve_agent_role,
    provider_task_types, role_policy, role_policy_refusal,
)
from agent_crew.risk_tier import risk_declaration as _risk_declaration
from agent_crew.script_test_selection import unreadable_test_command as _unreadable_test_command
from agent_crew.testing_policy import (
    STATE_SCOPE_FILE as _STATE_SCOPE_FILE,
    _base as _state_base,
    effective_scope as _effective_scope,
    load_scope as _load_test_scope,
    scope_fingerprint as _scope_fingerprint,
    test_stage_lock,
    TestStageLockUnavailable,
)
from agent_crew.telemetry_response import response_log_telemetry
from agent_crew.worktree_default_branch import remote_default_branch
from agent_crew.union_tests import InvalidConstituentsError

TASK_LIST_DEFAULT_LIMIT = 200
TASK_LIST_MAX_LIMIT = 500
TASK_LIST_CONTEXT_BYTES = 8192
TASK_LIST_ROW_BYTES = 16 * 1024
_TASK_LIST_CONTEXT_KEYS = (
    "pr_number", "issue", "prev_task_id", "lineage_root_task_id",
    "reviewed_sha", "head_sha", "cloud_shadow_session_id",
    "implementer_agent", "agent_override", "repo", "agent",
)


def _list_json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _task_list_context(task_id: str, context: dict) -> dict:
    def fits(value: dict) -> bool:
        return len(_list_json(value)) <= TASK_LIST_CONTEXT_BYTES

    if fits(context):
        return context
    preview = {"_truncated": True, "_detail": f"/tasks/{quote(task_id, safe='')}"}
    if not fits(preview):
        preview.pop("_detail")
    # An oversized poller value must not bypass the cap or crowd out later keys.
    for key in _TASK_LIST_CONTEXT_KEYS:
        if key in context and fits({**preview, key: context[key]}):
            preview[key] = context[key]
    return preview


def _task_list_row(task: TaskRequest) -> bytes:
    """Keep small previews intact. Omit largest fields first and name each omission."""
    row = vars(task).copy()
    row["context"] = _task_list_context(task.task_id, task.context)
    encoded = _list_json(row)
    if len(encoded) <= TASK_LIST_ROW_BYTES:
        return encoded

    row["_detail"] = f"/tasks/{quote(task.task_id, safe='')}"
    row["_truncated_fields"] = []
    empty = {"description": "", "summary": "", "findings": [], "error_info": None}
    for key in sorted(empty, key=lambda k: len(_list_json(row[k])), reverse=True):
        if row[key] == empty[key]:
            continue
        row[key] = empty[key]
        row["_truncated_fields"].append(key)
        encoded = _list_json(row)
        if len(encoded) <= TASK_LIST_ROW_BYTES:
            return encoded
    # Never return a partial set of rows or silently clip an identity.
    raise HTTPException(status_code=413, detail="Task identity exceeds list row budget")


logger = logging.getLogger(__name__)
_unclaimed_lock_notices: set[tuple[str, str, str]] = set()
_unclaimed_lock_notices_guard = threading.Lock()


def coordinator_notice_sink() -> str:
    """Report the configured delivery route without exposing the command."""
    raw = os.getenv("AGENT_CREW_COORDINATOR_NOTICE_CMD", "")
    if raw.strip():
        try:
            if shlex.split(raw):
                return "cmd"
        except ValueError:
            pass
    return "telegram" if os.getenv("TELEGRAM_CHAT_ID", "").strip() else "none"


def _command_notice_outcome(message: str) -> DeliveryOutcome:
    try:
        argv = shlex.split(os.getenv("AGENT_CREW_COORDINATOR_NOTICE_CMD", ""))
    except ValueError:
        logger.warning("invalid coordinator notice command")
        return DeliveryOutcome.NOT_SENT
    if not argv:
        return DeliveryOutcome.NOT_SENT
    try:
        result = subprocess.run(argv, input=message, text=True,
                                timeout=15, capture_output=True)
    except (FileNotFoundError, PermissionError, NotADirectoryError):
        # The executable could not start.
        return DeliveryOutcome.NOT_SENT
    except (ValueError, OSError, subprocess.TimeoutExpired):
        logger.warning("coordinator notice command outcome unknown")
        return DeliveryOutcome.AMBIGUOUS
    if result.returncode == 0:
        return DeliveryOutcome.CONFIRMED
    logger.warning("coordinator notice command exited with rc=%s", result.returncode)
    return DeliveryOutcome.AMBIGUOUS


def _deliver_conflict_notice(message: str, notify_fn) -> DeliveryOutcome:
    """Never try a second sink if the first may have accepted the message."""
    try:
        if notify_fn is not None:
            result = notify_fn(message)
            if isinstance(result, DeliveryOutcome):
                return result
            if result is True:
                return DeliveryOutcome.CONFIRMED
            # A boolean False from a custom sink does not prove non-delivery.
            return DeliveryOutcome.AMBIGUOUS
        outcome = _command_notice_outcome(message)
        if outcome is DeliveryOutcome.NOT_SENT:
            return conflict_telegram_outcome(message)
        return outcome
    except Exception:
        # Even a connection refusal can come from a post-write receipt lookup.
        return DeliveryOutcome.AMBIGUOUS


def _deliver_coordinator_notice(message: str) -> bool:
    """Other notice kinds retain the existing best-effort fallback."""
    if _command_notice_outcome(message) is DeliveryOutcome.CONFIRMED:
        return True
    from agent_crew.notify import notify_console, notify_telegram
    delivered = bool(notify_telegram(message))
    if not delivered:
        notify_console(message)
    return delivered


_notice_inflight: set[tuple[str, str, str]] = set()
_notice_inflight_guard = threading.Lock()


def _ack_conflict_notice(queue: TaskQueue, task_id: str, kind: str) -> None:
    """The send succeeded. Only its acknowledgement may be retried."""
    for attempt in range(2):
        try:
            queue.finish_coordinator_notice(task_id, kind, delivered=True)
            return
        except Exception:
            logger.exception("conflict notice ack failed task=%s kind=%s attempt=%s",
                             task_id, kind, attempt + 1)
    # Leave acknowledgement work for the watchdog. Even if storage is
    # unavailable for this marker, the original claim still prevents resend.
    queue.defer_conflict_notice_ack(task_id, kind)


def coordinator_notice_once(queue: TaskQueue, task_id: str, kind: str,
                            detail: str = "", notify_fn=None, *,
                            fallback_on_claim_lock: bool = False) -> None:
    key = (str(queue._db_path), task_id, kind)
    with _notice_inflight_guard:
        if key in _notice_inflight:
            return
        _notice_inflight.add(key)
    try:
        _coordinator_notice_once(queue, task_id, kind, detail, notify_fn,
                                 fallback_on_claim_lock=fallback_on_claim_lock)
    finally:
        with _notice_inflight_guard:
            _notice_inflight.discard(key)


_NOTICE_ACTIONABLE_ONLY_ENV = "AGENT_CREW_NOTICE_ACTIONABLE_ONLY"

# #1441: single classification table for coordinator notice kinds.
# - "actionable": post to blackboard with a one-line fix: hint.
# - "state": record task_exec_events coordinator_notice with posted=false and
#   log to server log; do not post.
# - "lineage_end": actionable only when the lineage ended unmerged with no live
#   successor; otherwise state.
# Unknown new kinds fail open to "actionable".
COORDINATOR_NOTICE_CLASS: dict[str, str] = {
    "successor_refused": "actionable",
    "same_base_publication_blocked": "actionable",
    "merge_test_pass_missing": "actionable",
    "chatgpt_review_missing_pinned_pr_or_sha": "actionable",
    _chatgpt_review.EVIDENCE_NOTICE: "actionable",
    _chatgpt_review.NO_VERDICT_NOTICE: "actionable",
    "dispatcher_idle_timeout": "actionable",
    "dispatcher_timeout": "actionable",
    "cascade_enqueue_locked_review": "actionable",
    "test_command_unreadable": "actionable",
    "lineage_end": "lineage_end",
    "pool_hold_parked": "state",
    "chatgpt_review_reposted": "state",
    "superseded_by_union": "state",
    "awaiting_batch_overdue": "actionable",
    "batch_switch_pending": "actionable",
    "union_coverage_lost": "actionable",
}


#: #1329: this notice is about state.json, so it has no task row. Its lease key
#: is this fixed id plus the hash of the command.
TEST_COMMAND_NOTICE_ID = "config:test_command"
TEST_COMMAND_NOTICE = "test_command_unreadable"


def _notice_actionable_only() -> bool:
    """Default 1 (post only actionable kinds); 0 restores posting every kind."""
    return os.getenv(_NOTICE_ACTIONABLE_ONLY_ENV, "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


def _classify_coordinator_notice(
    queue: TaskQueue, task, notice_kind: str, *, lineage_end: bool,
) -> tuple[str, Optional[str]]:
    """Return ``('actionable'|'state', state_reason_or_none)`` (#1441)."""
    lookup = "lineage_end" if lineage_end else notice_kind
    kind_class = COORDINATOR_NOTICE_CLASS.get(lookup, "actionable")
    if kind_class == "state":
        return "state", notice_kind
    if kind_class == "lineage_end" and task is not None:
        reason = queue.lineage_notice_state(task, notice_kind)
        if reason:
            return "state", reason
    return "actionable", None


def _extract_notice_reason(refusal_reason: Optional[str], detail: str, task) -> str:
    if refusal_reason:
        return refusal_reason.strip()
    match = re.search(r"\b(?:refusal_reason|reason_code)=([^\s]+)", detail)
    if match and match.group(1) not in ("other", ""):
        return match.group(1)
    token = detail.strip().split(None, 1)[0] if detail.strip() else ""
    if token in ("base_changed", "head_changed", "receipt_missing",
                 "receipt_boundary_unavailable", "pr_closed", "pr_merged"):
        return token
    info = getattr(task, "error_info", None)
    if isinstance(info, dict):
        reason = str(info.get("reason") or "").strip()
        if reason:
            return reason
    return ""


def _fix_rounds_ladder_hint(reason: str, ctx: dict) -> str:
    if ctx.get("design_reconciliation") or ctx.get("grant_kind") == "design_round":
        return "next ladder rung: corrective_round+model_escalation"
    if reason == "fix_grant_exhausted" or ctx.get("fix_round_grant"):
        return "next ladder rung: design round or corrective_round+model_escalation"
    return "next ladder rung: x1 grant (or design round / corrective_round+model_escalation)"


def _coordinator_notice_fix_hint(
    notice_kind: str,
    *,
    refusal_reason: Optional[str] = None,
    detail: str = "",
    task=None,
    ctx: Optional[dict] = None,
) -> str:
    """Derive a one-line fix hint from the notice kind and reason code (#1441)."""
    ctx = ctx if isinstance(ctx, dict) else {}
    reason = _extract_notice_reason(refusal_reason, detail, task)

    if reason in ("fix_rounds_exhausted", "fix_budget_exhausted", "fix_grant_exhausted"):
        return _fix_rounds_ladder_hint(reason, ctx)
    if reason == "base_changed" or (
            notice_kind in ("same_base_publication_blocked", "merge_test_pass_missing")
            and "base_changed" in detail):
        return "update-branch + delta review"
    if reason == "head_changed" or (
            notice_kind in ("same_base_publication_blocked", "merge_test_pass_missing")
            and "head_changed" in detail):
        return "re-review current PR head and re-run test"

    if notice_kind == "same_base_publication_blocked":
        return "update-branch + re-run script test on current base"
    if notice_kind == "merge_test_pass_missing":
        return "re-run script test on reviewed PR head"
    if notice_kind == "chatgpt_review_missing_pinned_pr_or_sha":
        return "re-enqueue review with explicit pr_number and reviewed_sha"
    if notice_kind in ("dispatcher_idle_timeout", "dispatcher_timeout"):
        return "inspect pane/log and retry or narrow task scope"
    if notice_kind.startswith("cascade_enqueue_locked_"):
        return "enqueue missing successor once queue lock clears"
    if notice_kind == "no_pr_for_review_exhausted":
        return "push branch, open PR, and enqueue review with pr_number"
    if notice_kind == TEST_COMMAND_NOTICE:
        return "remove or replace that word in test_command in state.json"
    if notice_kind == "awaiting_batch_overdue":
        return "land these PRs in a batch or enqueue a test row by hand"
    if notice_kind == "batch_switch_pending":
        return "cancel the rows the batch will cover or let them run"
    if notice_kind == "union_coverage_lost":
        return "enqueue a test row for each PR or a new union test"
    if notice_kind == "malformed_stored_row":
        return "inspect quarantined task row and repair or cancel"

    if notice_kind == "successor_refused":
        if reason == "default_branch":
            return "push changes to a feature branch and re-enqueue"
        if reason == "no_branch_no_pr":
            return "push branch, open PR, and enqueue review with pr_number"
        if reason in ("pr_closed", "pr_merged"):
            return "verify PR state and close or re-target lineage"
        if reason == "pr_unknown":
            return "verify GitHub PR state and re-enqueue successor"
        if reason in ("stale_finding", "no_actionable_findings"):
            return "inspect review findings and enqueue explicit follow-up if needed"
        if reason.startswith("HUMAN_GATE:"):
            return "obtain owner approval before enqueueing successor"
        if reason == "owner_gate:runtime_STOP":
            return "wait for owner resume then replay suppressed cascade"
        if reason in ("owner_gate:canary_HELD", "canary_pending_reresolve"):
            return "check tokenomics canary state and re-admit when open"
        if reason == "cross_project":
            return "re-enqueue on the target project queue"
        if reason == "integration_wait_expired":
            return "re-enqueue successor after integration wait clears"
        if reason.startswith("admission:"):
            return "resolve admission gate refusal and re-enqueue with required evidence"
        return "inspect refusal reason and enqueue successor or close lineage"

    if notice_kind == "lineage_end" or notice_kind.startswith("lineage_end:"):
        if reason == "cascade_enqueue_failed":
            return "inspect cascade enqueue error and enqueue missing successor"
        if reason == "no_artifact":
            return "verify pushed commit/PR and re-submit or re-enqueue"
        if "test_not_run_provider=true" in detail:
            return "check test runner/provider failure and re-run test"
        status = getattr(task, "status", None)
        if status == "needs_human":
            return "inspect needs_human reason and unblock or re-enqueue"
        if status == "failed":
            return "inspect failure reason and retry or re-scope task"
        if status == "cancelled":
            return "confirm cancellation or re-enqueue replacement task"
        if status == "completed":
            return "review completed output and merge or close lineage"
        return "inspect lineage leaf and take next coordinator action"

    return "inspect task and take next coordinator action"


def _coordinator_notice_once(queue: TaskQueue, task_id: str, kind: str,
                            detail: str = "", notify_fn=None, *,
                            fallback_on_claim_lock: bool = False) -> None:
    """Deliver one durable coordinator notice across HTTP and MCP transports."""
    claimed = False
    task = None
    message = ""
    emergency_key = (str(queue._db_path), task_id, kind)
    if fallback_on_claim_lock:
        with _unclaimed_lock_notices_guard:
            if emergency_key in _unclaimed_lock_notices:
                return
    try:
        kind, recovered_reason = queue.recovered_refusal_notice(task_id, kind)
        saved = queue.coordinator_notice_detail(task_id, kind)
        if saved is not None:
            detail = saved
        elif kind == "successor_refused" and detail == "delivery retry":
            if recovered_reason is None:
                return  # Await proven typed replay; unresolved is terminal.
            detail = recovered_reason
        elif detail == "delivery retry" and (kind == "lineage_end" or kind.startswith("lineage_end:")):
            notify_lineage_end(queue, task_id, notify_fn=notify_fn, retry_kind=kind)
            return
        quarantine_field = (queue.quarantine_field(task_id)
                            if kind == "malformed_stored_row" else "")
        # Work-intent notices resolve the intent first: an ordinary task may
        # carry the same id text (Codex PR 1452 r4 P1-4).
        intent = (queue.get_work_intent(task_id[len("work-intent:"):])
                  if not quarantine_field and kind.startswith("work_intent")
                  and task_id.startswith("work-intent:") else None)
        config_notice = (task_id == TEST_COMMAND_NOTICE_ID
                         and kind.startswith(TEST_COMMAND_NOTICE + ":"))
        task = (None if quarantine_field or intent is not None or config_notice
                else queue.get_task(task_id))
        if task is None and intent is None and not quarantine_field and not config_notice:
            return
        ctx = task.context if task is not None and isinstance(task.context, dict) else {}
        # Internal lease keys distinguish outcomes. The external kind is a
        # stable coordinator routing contract; keep reasons in the body.
        notice_kind = kind
        if kind.startswith((_chatgpt_review.EDITED_REPLY_NOTICE + ":",
                            _chatgpt_review.EVIDENCE_NOTICE + ":")):
            # Each comment has its own lease, including on delivery retry.
            notice_kind = kind.partition(":")[0]
        elif kind.startswith(_notice_policy.MERGE_RECHECK_FAILED + ":"):
            notice_kind = _notice_policy.MERGE_RECHECK_FAILED
        elif config_notice:
            notice_kind = TEST_COMMAND_NOTICE
        refusal_reason = (kind[len("successor_refused:"):]
                          if kind.startswith("successor_refused:") else
                          recovered_reason[len("successor_refused: "):]
                          if recovered_reason else None)
        if refusal_reason:
            notice_kind = "successor_refused"
            if refusal_reason == "no_pr_for_review_exhausted":
                notice_kind = "no_pr_for_review_exhausted"
            elif (refusal_reason == "fix_rounds_exhausted" and task is not None
                  and task.task_type == "test"):
                notice_kind = "lineage_end"
                if saved is None:
                    detail = (_lineage_end_task_detail(queue, task)
                              + " refusal_reason=fix_rounds_exhausted")
        lineage_end = notice_kind == "lineage_end" or notice_kind.startswith("lineage_end:")
        detail_limit = (800 if lineage_end else
                        _post_review.LIST_LIMIT if notice_kind in _post_review.LIST_KINDS else 300)
        safe_detail = detail.split("\npane_tail:", 1)[0].replace("\n", " ")[:detail_limit]
        notice_class, state_reason = _classify_coordinator_notice(
            queue, task, notice_kind, lineage_end=lineage_end)
        if notice_class == "state" and _notice_actionable_only():
            if queue.claim_coordinator_notice(
                task_id, kind, detail=safe_detail, posted=False,
                state_reason=state_reason,
            ):
                logger.info(
                    "coordinator notice suppressed (state=%s) task=%s kind=%s %s",
                    state_reason or notice_kind, task_id, notice_kind, safe_detail,
                )
            return
        fix_suffix = ""
        if notice_class == "actionable":
            fix_hint = _coordinator_notice_fix_hint(
                notice_kind, refusal_reason=refusal_reason,
                detail=safe_detail, task=task, ctx=ctx,
            )
            fix_suffix = f" fix: {fix_hint}"
        if quarantine_field:
            message = (f"agent_crew coordinator notice: task={task_id} "
                       f"kind=malformed_stored_row field={quarantine_field}{fix_suffix}")
        elif lineage_end:
            # C3: lineage ends allow only typed fields, including the repo
            # routing key; branch/session context stays out of this body.
            message = f"agent_crew coordinator notice: kind=lineage_end {safe_detail}{fix_suffix}"
        else:
            base = (f"agent_crew coordinator notice: task={task_id} kind={notice_kind} "
                    f"branch={task.branch if task else ''} repo={intent['repo'] if intent else ctx.get('repo') or ''} "
                    f"session_url={ctx.get('cloud_session_url') or ''} {safe_detail}")
            budget = max(0, 1000 - len(fix_suffix))
            message = f"{base[:budget]}{fix_suffix}"[:1000]
        if not queue.claim_coordinator_notice(task_id, kind, detail=safe_detail):
            return
        if kind.startswith(CONFLICT_REBASE_NOTICE_PREFIX):
            # Never release this claim through the generic exception handler.
            # A failed disposition write leaves the lease for reconciliation.
            outcome = _deliver_conflict_notice(message, notify_fn)
            if outcome is DeliveryOutcome.CONFIRMED:
                _ack_conflict_notice(queue, task_id, kind)
            elif outcome is DeliveryOutcome.NOT_SENT:
                queue.finish_coordinator_notice(task_id, kind, delivered=False)
            else:
                queue.record_unresolved_conflict_notice(task_id, kind)
            return
        claimed = True
        # Owner 20988/20996: decide code-checkable states here, wake only on
        # the first (item, reason), and carry the evidence (notice_policy).
        decision = None
        if not quarantine_field:
            message, decision = _notice_policy.annotate(
                queue, task, task_id, notice_kind, message, safe_detail,
                limit=1000,
                repo=ctx.get('repo') if task is not None else None)
        if notify_fn is not None:
            delivered = bool(notify_fn(message))
        else:
            delivered = _deliver_coordinator_notice(message)
        if delivered:
            _notice_policy.record_wake(queue, task_id, decision)
        retryable = queue.finish_coordinator_notice(task_id, kind, delivered=delivered)
        claimed = False
        if not delivered:
            logger.warning("coordinator notice delivery failed task=%s kind=%s; %s",
                           task_id, kind, "retryable" if retryable else "gave up")
    except Exception as exc:
        logger.exception("coordinator notice failed task=%s kind=%s", task_id, kind)
        if not claimed and kind.startswith(CONFLICT_REBASE_NOTICE_PREFIX):
            # Replay consults the durable claim before attempting any send.
            raise
        if (fallback_on_claim_lock and not claimed
                and isinstance(exc, sqlite3.OperationalError)
                and "locked" in str(exc).lower()):
            # The notice claim shares the busy tasks DB with the failed enqueue.
            # Deliver the emergency alert without that claim, once per process.
            with _unclaimed_lock_notices_guard:
                first = emergency_key not in _unclaimed_lock_notices
                if first:
                    _unclaimed_lock_notices.add(emergency_key)
            if first:
                if not message:
                    safe_detail = detail.split("\npane_tail:", 1)[0].replace("\n", " ")[:300]
                    fix_suffix = f" fix: {_coordinator_notice_fix_hint(kind, detail=safe_detail)}"
                    base = f"agent_crew coordinator notice: task={task_id} kind={kind} {safe_detail}"
                    message = f"{base[:max(0, 1000 - len(fix_suffix))]}{fix_suffix}"[:1000]
                try:
                    if notify_fn is not None:
                        delivered = bool(notify_fn(message))
                    else:
                        delivered = _deliver_coordinator_notice(message)
                    if not delivered:
                        with _unclaimed_lock_notices_guard:
                            _unclaimed_lock_notices.discard(emergency_key)
                except Exception:
                    with _unclaimed_lock_notices_guard:
                        _unclaimed_lock_notices.discard(emergency_key)
                    logger.exception("unclaimed lock notice failed task=%s kind=%s", task_id, kind)
        if claimed:
            try:
                queue.finish_coordinator_notice(task_id, kind, delivered=False)
            except Exception:
                logger.exception("coordinator notice release failed task=%s kind=%s",
                                 task_id, kind)
#: #892: POST /tasks enqueue attempts on "database is locked" before a 503.
#: Each attempt already waits out the connection's 10 s busy_timeout.
_ENQUEUE_LOCK_ATTEMPTS = 3
_ENQUEUE_LOCK_RETRY_AFTER = "2"

_DEFAULT_GEMINI_MODEL = _pool_signal.DEFAULT_GEMINI_MODEL
_DEFAULT_AGY_CLAUDE_MODEL = "Claude Opus 5.5 (High)"
_KNOWN_AGY_CLAUDE_MODELS = frozenset({
    "Claude Opus 5.5 (High)",
    "Claude Opus 5.5 (Medium)",
    "Claude Opus 5.5 (Low)",
    "Claude Sonnet 5.5 (High)",
    "Claude Sonnet 5.5 (Medium)",
    "Claude Sonnet 5.5 (Low)",
})


def _resolve_gemini_model(ctx: object = None,
                          agent: object = _pool_signal.GEMINI_POOL) -> str:
    """Use authorized task escalation > explicit provider pin > headless Gemini default."""
    resolved = _pool_signal.resolve_gemini_task_model(ctx, agent=agent)
    return resolved if resolved is not None else _DEFAULT_GEMINI_MODEL


def _resolve_codex_model() -> str:
    """The explicit crew-wide Codex pin, or empty: an unpinned model stays unknown."""
    return os.getenv("AGENT_CREW_CODEX_MODEL", "").strip()


def _task_model_escalation(ctx, agent) -> str:
    """#1216: the model an RCA-backed escalation pins for THIS dispatch only.

    ``context.model_escalation`` maps a provider family to a model. Admission
    only accepts it next to an RCA whose corrective strategy names the model,
    and successors never inherit it, so it cannot leak into the worktree's
    later tasks the way a crew-wide pin would.
    """
    escalation = ctx.get("model_escalation") if isinstance(ctx, dict) else None
    if not isinstance(escalation, dict):
        return ""
    model = escalation.get(provider_family(agent))
    return model.strip() if isinstance(model, str) else ""


def _resolve_agy_claude_model() -> str:
    """Use the explicit agy-claude pin or default; refuse unknown models."""
    model = os.getenv("AGENT_CREW_AGY_CLAUDE_MODEL", "").strip() or _DEFAULT_AGY_CLAUDE_MODEL
    if model not in _KNOWN_AGY_CLAUDE_MODELS:
        raise ValueError(
            f"unknown AGENT_CREW_AGY_CLAUDE_MODEL {model!r}; "
            f"known models: {sorted(_KNOWN_AGY_CLAUDE_MODELS)}"
        )
    return model


def _resolve_claude_model(worktree: str) -> str:
    """Read the live crew pin; Claude also reads this worktree's local settings."""
    env_pin = os.getenv("AGENT_CREW_CLAUDE_MODEL", "").strip()
    if env_pin:
        return env_pin
    settings_path = os.path.join(worktree, ".claude", "settings.local.json")
    try:
        with open(settings_path, encoding="utf-8") as settings_file:
            settings = json.load(settings_file)
    except FileNotFoundError:
        return ""
    except (OSError, ValueError) as exc:
        logger.warning("dispatcher: cannot read Claude model pin from %s: %s",
                       settings_path, exc)
        return ""
    model = settings.get("model") if isinstance(settings, dict) else None
    return model.strip() if isinstance(model, str) else ""


logging.basicConfig(
    level=logging.DEBUG,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    stream=sys.stderr,
)


class ResolveBody(BaseModel):
    status: Literal["approved", "rejected"]


def _pane_alive_for_push(pane_id: str) -> bool:
    """Return True if the tmux pane exists and can receive a push.

    Uses ``tmux list-panes -t <pane_id>`` which exits non-zero if the pane is
    gone (session killed, window closed, pane closed after crash).
    """
    r = subprocess.run(
        ["tmux", "list-panes", "-t", pane_id],
        capture_output=True, timeout=1,
    )
    return r.returncode == 0


def _resolve_tmux_pane_target(target: str) -> str:
    """Resolve a send-keys target to tmux's canonical ``%pane_id`` form."""
    if re.fullmatch(r"%\d+", target or ""):
        return target
    result = subprocess.run(
        ["tmux", "display-message", "-t", target, "-p", "#{pane_id}"],
        capture_output=True, text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def _recorded_pane_ids(
    state_path: Optional[str], pane_map: Optional[dict],
) -> tuple[set[str], bool, str]:
    """Load durable pane ownership, including why a fallback was needed."""
    if state_path:
        try:
            with open(state_path) as state_file:
                state = json.load(state_file)
            pane_ids = state.get("pane_ids") if isinstance(state, dict) else None
            if isinstance(pane_ids, list):
                owned = {pane_id for pane_id in pane_ids if isinstance(pane_id, str) and pane_id}
                state_map = state.get("pane_map", {}) if isinstance(state, dict) else {}
                if isinstance(state_map, dict):
                    owned.update(v for v in state_map.values() if isinstance(v, str) and v)
                return owned, True, ""
        except (OSError, json.JSONDecodeError):
            reason = "state_unreadable"
        else:
            reason = "pane_ids_missing"
        return ({pane_id for pane_id in (pane_map or {}).values()
                 if isinstance(pane_id, str) and pane_id}, False, reason)
    # Embedded callers without a project state have no wider project boundary;
    # keep their explicit pane map as the ownership declaration. Crew servers
    # always pass state_path and therefore take the durable branch above.
    return ({pane_id for pane_id in (pane_map or {}).values()
             if isinstance(pane_id, str) and pane_id}, False, "state_path_missing")


def cancel_task_with_signal(
    queue: TaskQueue, task_id: str, *, state_path: Optional[str],
    pane_map: Optional[dict], events_path: str,
    reason: str = _CANCEL_REASON_ATTEMPT,
    expected_status: Optional[str] = None,
    out_of_process: bool = False,
    script_group_out: Optional[list[tuple[int, int]]] = None,
) -> dict:
    """Cancel in the DB and signal only its server-recorded, project-owned pane.

    ``out_of_process`` is the CLI's DB-direct fallback (#1044): the crew server
    is down, so a ``pid:`` worker — which only the server can signal — is
    reported ``server_owned_worker_not_signalled`` rather than ``unreachable``.

    G12 I-A then #336's pane interrupt: the authoritative cancel (status,
    receipt REVOKED, nonces spent, end event) commits in
    ``TaskQueue.cancel_with_binding`` *before* any pane is signalled. A row
    that is already terminal is refused there as a complete no-op and nothing
    is signalled — ``cancelled`` is False and ``status`` names the refusing
    status. An unknown id raises ValueError.
    """
    cancelled, prior_status, bound_pane = queue.cancel_with_binding(
        task_id, reason=reason, expected_status=expected_status,
        script_group_out=script_group_out)
    if prior_status is None:
        raise ValueError(f"Task not found: {task_id!r}")
    if not cancelled:
        return {"status": prior_status, "cancelled": False, "reason": "NOT_ACTIVE",
                "worker_reachable": False, "cancel_signal_outcome": "not_active",
                "pane_exit_observed": False}
    try:
        _claude_cloud.record_terminal_cloud_cost(queue, task_id)
    except Exception:
        logger.exception("cloud cost recording failed for cancelled task=%s", task_id)
    outcome = "not_running"
    reachable = False
    pane_exit_observed = False
    if prior_status == "in_progress":
        outcome = "unreachable"
        if out_of_process and not bound_pane:
            try:
                target = queue.get_dispatch_target(task_id)
            except Exception:
                target = ""
            if target.startswith("pid:"):
                outcome = "server_owned_worker_not_signalled"
        if bound_pane:
            owned_panes, _, _ = _recorded_pane_ids(state_path, pane_map)
            can_signal = (re.fullmatch(r"%\d+", bound_pane)
                          and bound_pane in owned_panes
                          and not queue.pane_has_other_active_task(bound_pane, task_id))
            try:
                pane_alive = bool(can_signal and _pane_alive_for_push(bound_pane))
            except (OSError, subprocess.TimeoutExpired):
                pane_alive = False
            if pane_alive:
                try:
                    sent = subprocess.run(
                        ["tmux", "send-keys", "-t", bound_pane, "C-c"],
                        capture_output=True, timeout=2,
                    )
                    reachable = sent.returncode == 0
                    outcome = "ack_timeout" if reachable else "send_failed"
                    if reachable:
                        deadline = time.monotonic() + 0.5
                        while True:
                            try:
                                still_alive = _pane_alive_for_push(bound_pane)
                            except (OSError, subprocess.TimeoutExpired):
                                break
                            if not still_alive:
                                pane_exit_observed = True
                                outcome = "pane_exited"
                                break
                            if time.monotonic() >= deadline:
                                break
                            time.sleep(min(0.1, deadline - time.monotonic()))
                except (OSError, subprocess.TimeoutExpired):
                    outcome = "send_failed"
        try:
            record_context_event(
                events_path, "cancel_signalled", task_id=task_id,
                pane_id=bound_pane or None, outcome=outcome,
                worker_reachable=reachable,
                pane_exit_observed=pane_exit_observed,
            )
        except Exception:
            logger.exception("cancel_signalled event failed for task=%s", task_id)
    return {"status": "cancelled", "cancelled": True, "worker_reachable": reachable,
            "cancel_signal_outcome": outcome,
            "pane_exit_observed": pane_exit_observed}


# Per-pane snapshot of the previous capture, keyed by pane_id. Used by the
# default pane-busy probe to decide "did anything change since the last
# tick?". Tests inject their own busy_fn so this dict is only touched by the
# default path; pollution between tests is handled by `_reset_pane_busy_cache`.
_PANE_BUSY_LAST: dict[str, str] = {}


def _reset_pane_busy_cache() -> None:
    """Clear the per-pane diff cache. Test-only entry point."""
    _PANE_BUSY_LAST.clear()


_WORKTREE_SYNC_DISABLED = os.getenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "").lower() in (
    "1", "true", "yes",
)


# #875: per-agent worktree slots. `{"claude": 2}` lets two claude tasks run at
# once, each in its own checkout; unset (or invalid) is one slot per agent —
# exactly the pre-#875 dispatcher.
_AGENT_SLOTS_PARSED: dict[str, dict[str, int]] = {}


def _parse_agent_slots(raw: str) -> Optional[dict[str, int]]:
    """JSON object of agent -> int >= 1, keys stripped and lowercased; else None."""
    try:
        parsed = json.loads(raw)
    except ValueError:
        return None
    if isinstance(parsed, dict) and all(
            isinstance(k, str) and k.strip() and type(v) is int and v >= 1
            for k, v in parsed.items()):
        return {k.strip().lower(): v for k, v in parsed.items()}
    return None


# #1144: AGENT_CREW_AGENT_SLOTS_FILE makes the slot counts reloadable without a
# restart. The dispatcher asks every tick, so the file is re-parsed only when
# its (mtime_ns, size) changes; a bad file falls back to the env value instead
# of silently downgrading to one slot per agent.
_AGENT_SLOTS_FILE_CACHE: dict[str, tuple[tuple, Optional[dict[str, int]]]] = {}
_AGENT_SLOTS_FILE_WARNED: set[tuple] = set()
_AGENT_SLOTS_EFFECTIVE: dict[str, tuple[str, str]] = {}


def _read_agent_slots_file(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def _agent_slot_counts_from_file(path: str) -> Optional[dict[str, int]]:
    """Counts from `path`, or None (missing/unreadable/invalid; warned once per content)."""
    try:
        st = os.stat(path)
        sig: tuple = (path, st.st_mtime_ns, st.st_size)
    except OSError as exc:
        sig, err = (path, None, None), f"cannot stat: {exc.strerror or exc}"
    else:
        cached = _AGENT_SLOTS_FILE_CACHE.get(path)
        if cached is not None and cached[0] == sig:
            return cached[1]
        try:
            counts = _parse_agent_slots(_read_agent_slots_file(path))
            err = "not a JSON object of agent -> int >= 1"
        except (OSError, UnicodeDecodeError) as exc:
            counts, err = None, f"unreadable: {exc}"
        _AGENT_SLOTS_FILE_CACHE[path] = (sig, counts)
        if counts is not None:
            return counts
    if sig not in _AGENT_SLOTS_FILE_WARNED:
        _AGENT_SLOTS_FILE_WARNED.add(sig)
        logger.warning(
            "AGENT_CREW_AGENT_SLOTS_FILE=%r is %s; using AGENT_CREW_AGENT_SLOTS (#1144)",
            path, err)
    return None


def _agent_slot_counts() -> dict[str, int]:
    """Slot counts: a valid AGENT_CREW_AGENT_SLOTS_FILE wins, else the env value."""
    env_counts = _agent_slot_counts_from_env()
    path = os.getenv("AGENT_CREW_AGENT_SLOTS_FILE", "").strip()
    if not path:
        return env_counts
    try:
        file_counts = _agent_slot_counts_from_file(path)
    except Exception as exc:   # never raise into the dispatcher loop
        key = (path, "error", repr(exc))
        if key not in _AGENT_SLOTS_FILE_WARNED:
            _AGENT_SLOTS_FILE_WARNED.add(key)
            logger.warning("AGENT_CREW_AGENT_SLOTS_FILE=%r: unexpected error; using "
                           "AGENT_CREW_AGENT_SLOTS (#1144)", path, exc_info=True)
        file_counts = None
    source, counts = ("env", env_counts) if file_counts is None else ("file", file_counts)
    effective = (source, json.dumps(counts, sort_keys=True))
    if _AGENT_SLOTS_EFFECTIVE.get(path) != effective:
        _AGENT_SLOTS_EFFECTIVE[path] = effective
        logger.info("agent_slots source=%s counts=%s", *effective)
    return counts


def _agent_slot_counts_from_env() -> dict[str, int]:
    """Parse AGENT_CREW_AGENT_SLOTS; invalid → {} (1 for every agent), logged once."""
    raw = os.getenv("AGENT_CREW_AGENT_SLOTS", "").strip()
    if not raw:
        return {}
    cached = _AGENT_SLOTS_PARSED.get(raw)
    if cached is not None:
        return cached
    counts = _parse_agent_slots(raw)
    if counts is None:
        logger.warning(
            "AGENT_CREW_AGENT_SLOTS=%r is not a JSON object of agent -> int >= 1; "
            "using 1 slot for every agent (#875)", raw)
        counts = {}
    _AGENT_SLOTS_PARSED[raw] = counts
    return counts


def _agent_slot_key(agent: str, slot: int) -> str:
    """Execution-slot lease key. Slot 1 keeps the bare agent name."""
    return agent if slot == 1 else f"{agent}-{slot}"


def _agent_slot_worktree(base: str, slot: int) -> str:
    """Slot 1 is the existing worktree; slot k>1 is `<base>-<k>` beside it."""
    return base if slot == 1 else f"{base.rstrip(os.sep)}-{slot}"


def _git_out(path: str, *args: str) -> Optional[str]:
    try:
        proc = subprocess.run(["git", "-C", path, *args],
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 else None


def _is_linked_worktree_of(base: str, path: str) -> bool:
    """True only if `path` is a linked worktree registered in slot 1's repository.

    `.git` existing proves nothing: a stale clone or an unrelated checkout can
    sit at `<base>-<k>`, and dispatching there runs the task in the wrong tree
    (review of PR #878). Same common git dir + listed by `git worktree list`
    on the base is what makes a reused slot equivalent to a freshly added one.
    """
    real = os.path.realpath(path)
    if real == os.path.realpath(base):
        logger.error("dispatcher: slot path %s is the slot-1 worktree itself", path)
        return False
    common = [_git_out(p, "rev-parse", "--path-format=absolute", "--git-common-dir")
              for p in (base, path)]
    top = _git_out(path, "rev-parse", "--show-toplevel")
    listed = _git_out(base, "worktree", "list", "--porcelain")
    if None in common or top is None or listed is None:
        logger.error("dispatcher: could not inspect existing slot path %s", path)
        return False
    registered = {os.path.realpath(line[len("worktree "):])
                  for line in listed.splitlines() if line.startswith("worktree ")}
    if (os.path.realpath(common[0].strip()) != os.path.realpath(common[1].strip())
            or os.path.realpath(top.strip()) != real or real not in registered):
        logger.error("dispatcher: slot path %s is not a worktree of %s's repository; "
                     "refusing to dispatch there (#875)", path, base)
        return False
    return True


def _ensure_slot_worktree(base: str, path: str) -> bool:
    """Create a slot worktree from the slot-1 repository on first use (#875).

    Detached on purpose: the per-task prepare step checks out the task's ref,
    and a named branch here would be one more shared ref to collide on (#280).
    Protocol files are left to `_ensure_role_protocol` at dispatch.
    """
    if os.path.exists(os.path.join(path, ".git")):
        return _is_linked_worktree_of(base, path)
    if os.path.exists(path):
        logger.error("dispatcher: slot path %s exists but is not a git worktree", path)
        return False
    try:
        proc = subprocess.run(
            ["git", "-C", base, "worktree", "add", "--detach", path],
            capture_output=True, text=True, timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        logger.exception("dispatcher: could not create slot worktree %s from %s", path, base)
        return False
    if proc.returncode != 0:
        logger.error("dispatcher: git worktree add %s failed: %s", path,
                     (proc.stderr or proc.stdout or "").strip())
        return False
    logger.info("dispatcher: created slot worktree %s from %s (#875)", path, base)
    return True


def _ensure_role_protocol(
    role: str, worktree_path: str, project: str, port_file: str, *, agent: str, port: int = 0,
    base_branch: str = "",
) -> bool:
    """Ensure the role's worker contract survived worktree synchronisation (#353)."""
    relative = instructions.AGENT_FILES.get(agent, instructions.ROLE_FILES.get(role))
    if not relative:
        logger.error("dispatcher: no protocol file is defined for role=%s", role)
        return False
    expected = os.path.join(worktree_path, relative)
    existed = os.path.isfile(expected)
    try:
        # Production setup writes this first.  Keep recovery/test dispatches
        # self-contained: regenerating a protocol needs a port file, and the
        # server already owns the authoritative bound port.
        if not os.path.exists(port_file):
            require_project_port(port, project)
            # Concurrent workers may all recover the same bound port. Publish
            # only after close so instructions.write never reads an empty file.
            fd, staged = tempfile.mkstemp(dir=os.path.dirname(port_file), prefix=".port-")
            try:
                with os.fdopen(fd, "w", encoding="ascii") as f:
                    f.write(f"{port}\n")
                os.replace(staged, port_file)
            except BaseException:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(staged)
                raise
        created = instructions.write(
            role, worktree_path, project, port_file, agent=agent, delivery="dispatcher",
            base_branch=base_branch,
        )
    except Exception:
        logger.exception("dispatcher: could not regenerate protocol for role=%s worktree=%s",
                         role, worktree_path)
        return existed
    if not os.path.isfile(created):
        logger.error("dispatcher: protocol write returned missing path %s", created)
        return existed
    if not existed:
        logger.warning("dispatcher: regenerated missing %s protocol at %s (#353)", role, created)
    return True


def _required_context_recalled_observation(pack) -> Optional[bool]:
    """Map Context Pack's existing state to quota-core's nullable evidence (#342)."""
    # No pack (or a healthy pack with no recalled items) provides no positive
    # retrieval observation: unknown, never false.  A built degraded pack
    # denotes observed incomplete/failed retrieval.
    if pack is None:
        return None
    if bool(pack.degraded):
        return False
    return True if getattr(pack, "items", ()) else None


def _lineage_recall_observation(storage, db_path: str, project: str,
                                predecessor_task_ids: tuple[str, ...]) -> Optional[bool]:
    """Read predecessor decision keys directly from the project memory store."""
    if not predecessor_task_ids:
        return None
    if storage is None:
        return None
    try:
        for task_id in predecessor_task_ids:
            if not storage.has_active_task_decision(project, task_id):
                return False
        return True
    except Exception:
        logger.exception("dispatcher: exact lineage recall lookup failed for project=%s", project)
        return None


def _resolve_pr_head_branch(pr_number: int, cwd: Optional[str] = None) -> Optional[str]:
    """Return the head ref name for a GitHub PR, or None on failure.

    ⛔Runs `gh` inside `cwd` — normally the worktree being prepared. Without
      it, `gh` resolves the repository from the SERVER process's working
      directory, which is the instance directory and not a checkout at all.
      It then answers about some other repository (or nothing), this function
      returns None, and the caller silently falls back to the task's base
      branch — so a reviewer asked to review a PR reads `main` instead and
      reports findings about code the PR does not contain. That is not
      hypothetical: it produced three consecutive "PR #251 is unchanged"
      reviews of a branch whose fix was already pushed.
    """
    try:
        r = subprocess.run(
            ["gh", "pr", "view", str(pr_number), "--json", "headRefName",
             "-q", ".headRefName"],
            capture_output=True, text=True, timeout=15, cwd=cwd or None,
        )
        if r.returncode == 0:
            branch = r.stdout.strip()
            if branch:
                return branch
        logger.warning(
            f"_resolve_pr_head_branch: gh could not resolve PR #{pr_number} "
            f"(cwd={cwd or os.getcwd()!r}): {(r.stderr or r.stdout).strip()[:200]}"
        )
    except Exception as e:  # noqa: BLE001
        logger.warning(f"_resolve_pr_head_branch: PR #{pr_number} lookup failed: {e}")
    return None


#: Branch names agent_crew generates itself, and may therefore force-move.
_OWNED_TASK_BRANCH_RE = re.compile(r"\Aagent/[^/]{1,12}\Z")
_OWNED_SETUP_BRANCH_RE = re.compile(
    r"\Aagent/[^/]+/(?:claude|codex|gemini|implementer|reviewer|tester)\Z"
)
_OWNED_REVIEW_OR_TEST_BRANCH_RE = re.compile(r"\A(?:review|test)/[0-9a-f]{8}\Z")


def _agent_crew_owns_branch(branch: str) -> bool:
    """May agent_crew force-move this ref?

    ⛔The dispatcher's worktrees are `git worktree add` off the caller's clone,
      so `refs/heads/*` is ONE namespace shared with every sibling worktree and
      with the clone itself — only the branch a worktree currently has checked
      out is exclusive to it. `git checkout -B <name>` moves that shared ref for
      everybody.

      #280 measured the consequence: a `crew discuss --branch fix/…` round runs
      as `implementer`, hit `checkout -B fix/… origin/main`, and reset a
      developer's branch to main's tip three times inside one session — in a
      clone the dispatcher was never pointed at, while they were committing to
      it. Nothing was lost only because they had pushed first.

      So: only names agent_crew itself generates are safe to force-move.
      Anything else — `main`, a feature branch, anything a human named — gets a
      detached checkout, which touches no ref at all.
    """
    name = (branch or "").strip()
    return (
        bool(_OWNED_TASK_BRANCH_RE.match(name))
        or bool(_OWNED_SETUP_BRANCH_RE.match(name))
        or bool(_OWNED_REVIEW_OR_TEST_BRANCH_RE.match(name))
    )


def _branch_ref(worktree_path: str, ref: str) -> str:
    """Return ``ref``'s commit SHA, or ``""`` when it does not resolve."""
    result = subprocess.run(
        ["git", "-C", worktree_path, "rev-parse", "--verify", f"{ref}^{{commit}}"],
        capture_output=True, text=True, timeout=30,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def _is_ancestor(worktree_path: str, older: str, newer: str) -> bool:
    """Whether ``older`` is reachable from ``newer``."""
    return subprocess.run(
        ["git", "-C", worktree_path, "merge-base", "--is-ancestor", older, newer],
        capture_output=True, text=True, timeout=30,
    ).returncode == 0


def _owned_branch_reset_is_safe(worktree_path: str, branch: str, main_branch: str) -> tuple[bool, str]:
    """Whether resetting an owned ref cannot discard a local-only commit."""
    local = _branch_ref(worktree_path, f"refs/heads/{branch}")
    if not local:
        return True, ""
    remote = _branch_ref(worktree_path, f"refs/remotes/origin/{branch}")
    comparison = remote or _branch_ref(worktree_path, f"refs/remotes/origin/{main_branch}")
    return (bool(comparison) and _is_ancestor(worktree_path, local, comparison), local)


def _checkout_detached(worktree_path: str, refs, *, what: str) -> bool:
    """Detach HEAD at the first of ``refs`` that resolves. True if one did.

    Detached because owning a branch here is the hazard itself: a worktree
    sitting ON a branch can move that shared ref later, by its own reset or by
    the agent's. Detached HEAD gives the task the same content with no ref to
    move.
    """
    tried = []
    for ref in refs:
        if not ref or ref in tried:
            continue
        tried.append(ref)
        r = subprocess.run(
            ["git", "-C", worktree_path, "checkout", "--detach", ref],
            capture_output=True, text=True, timeout=30,
        )
        if r.returncode == 0:
            logger.info(
                f"_prepare_worktree_for_task: {what} detached at {ref} — "
                f"agent_crew does not own that branch name, so the ref is left "
                f"where it is (#280). Push with `git push origin HEAD:refs/heads/<branch>`."
            )
            return True
        logger.warning(
            f"_prepare_worktree_for_task: {what} detach at {ref} failed: "
            f"{r.stderr.strip()}"
        )
    return False


#: A full git object id — 40 hex for sha1 repos, 64 for sha256. Deliberately not
#: a prefix match: abbreviations are ambiguous by construction, and no real pin
#: is one (`reviewed_sha` is written from `rev-parse HEAD`, which is always full).
_OBJECT_ID_RE = re.compile(r"\A[0-9a-fA-F]{40}(?:[0-9a-fA-F]{24})?\Z")


def _object_id_or_empty(value) -> str:
    """``value`` as a commit id, or ``""`` if it does not look like one.

    ⛔Shape-check BEFORE probing, because probing is not validation.
      `git rev-parse --verify <x>^{commit}` resolves any revision expression —
      `origin/main`, `HEAD~1`, a tag, `@` — so an unrestricted `reviewed_sha` of
      `origin/main` would resolve, short-circuit the PR-head lookup, and
      silently prepare AND attribute a PR review to main (review of PR #287).

      Not a security boundary: `rev-parse` is not a shell, so nothing here is
      injectable. The damage is misattribution, which is precisely what the
      whole `reviewed_sha` contract exists to prevent.
    """
    if not isinstance(value, str):
        return ""
    candidate = value.strip()
    return candidate if _OBJECT_ID_RE.match(candidate) else ""


class WorktreePrepRefused(RuntimeError):
    #: Reason recorded on the task when this refusal stops a dispatch. It lives
    #: on the class so it travels with the category — both handlers used to
    #: hardcode `pr_head_unresolved`, so an unhealable worktree sent an operator
    #: looking for a PR that was never the problem, and a third refusal reason
    #: would have inherited the wrong label by default (review of PR #298).
    reason = "worktree_prep_refused"

    """Prep refused to hand this worktree to an agent.

    The shared base both push paths catch. A refusal means the worktree is not
    in a state where a dispatch could be trusted — the agent would produce work
    about something other than what it was asked about, and nothing downstream
    would say so.
    """


class WorktreeUnhealthy(WorktreePrepRefused):
    """The worktree's own HEAD does not resolve and could not be healed (#296)."""

    reason = "worktree_unhealthy"


class WorktreeFetchFailed(WorktreePrepRefused):
    """The declared implementer base could not be refreshed from origin."""

    reason = "prep_fetch_failed"


class WorktreeTargetUnresolved(WorktreePrepRefused):
    """The task named a PR whose head could not be resolved (#289).

    ⛔Raised instead of falling back to `task.branch`. For a PR task that branch
      is the BASE branch — usually `main` — so the fallback produced a review of
      main that satisfied every identity guard: HEAD matched `reviewed_sha`, and
      `reviewed_sha` was a real commit. Nothing downstream could tell it from a
      real review, and its cost was attributed to a valid SHA under the wrong
      artifact. #250/#251 is the same class with production precedent.

      The asymmetry decides it: a deferred review is recoverable, a confident
      review of the wrong tree is not.
    """

    reason = "pr_head_unresolved"

    def __init__(self, message: str, *, reason: Optional[str] = None) -> None:
        super().__init__(message)
        if reason is not None:
            self.reason = reason


def _remote_default_branch(worktree_path: str) -> str:
    """Resolve this worktree's origin default, preserving prep refusal semantics."""
    branch = remote_default_branch(worktree_path)
    if branch:
        return branch

    # Best-effort prep has always tolerated paths that are not Git worktrees.
    # A real worktree with no resolvable origin base must still refuse (#555).
    is_worktree = subprocess.run(
        ["git", "-C", worktree_path, "rev-parse", "--is-inside-work-tree"],
        capture_output=True, text=True, timeout=30,
    )
    if is_worktree.returncode != 0 or is_worktree.stdout.strip() != "true":
        return "main"

    raise WorktreeTargetUnresolved(
        f"worktree {worktree_path}: no resolvable remote default branch; "
        "origin/HEAD is not a resolvable symbolic ref, and neither "
        "origin/main nor origin/master resolves (#555)",
        reason="worktree_base_unresolved",
    )


def _unborn_head_ref(worktree_path: str) -> str:
    """The branch HEAD points at when that branch does not exist yet (#296).

    ``""`` unless the worktree is in exactly the reported shape: `rev-parse
    HEAD` fails, HEAD *is* a symbolic ref, and the branch it names does not
    resolve. That conjunction is what an interrupted ref update leaves behind.

    ⛔Deliberately narrow. "HEAD does not resolve" alone covers a directory that
      is not a repository, a git that is not installed, a transient failure —
      none of which this heals, and treating them as the same condition would
      make prep refuse in situations it has always survived. Precision about
      the failure mode is what lets the repair be safe.
    """
    def _git(*args, timeout=15):
        try:
            return subprocess.run(["git", "-C", worktree_path, *args],
                                  capture_output=True, text=True, timeout=timeout)
        except Exception:  # noqa: BLE001
            return None

    head = _git("rev-parse", "HEAD")
    if head is None or head.returncode == 0:
        return ""
    symbolic = _git("symbolic-ref", "-q", "HEAD")
    ref = symbolic.stdout.strip() if symbolic is not None and symbolic.returncode == 0 else ""
    if not ref:
        return ""
    existing = _git("rev-parse", "--verify", "-q", ref)
    if existing is not None and existing.returncode == 0 and existing.stdout.strip():
        # The ref resolves, so HEAD is broken for some other reason — a dangling
        # object, say. Not the unborn shape, and `update-ref` here would
        # force-move a live ref in the shared namespace (#280).
        return ""
    return ref


def _worktree_is_healthy(worktree_path: str) -> bool:
    """Does this worktree's HEAD resolve? (#296)

    The cheapest possible question, asked before anything else touches the
    directory. An interrupted ref update can leave HEAD pointing at a branch
    that was never created — an "unborn HEAD" — with the whole tree staged, and
    `stash`/`fetch`/`checkout` all behave differently against that.
    """
    try:
        r = subprocess.run(
            ["git", "-C", worktree_path, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=15,
        )
    except Exception:  # noqa: BLE001
        return False
    return r.returncode == 0 and bool(r.stdout.strip())


def _heal_unborn_head(worktree_path: str, main_branch: str, ref: str = "",
                      *, what: str) -> bool:
    """Bring an unborn HEAD back into existence. True if the worktree is usable.

    The recipe is `update-ref` then `reset --mixed`, validated on the live
    worktrees before #296 was filed:

    ⛔NEVER `checkout -B` or `reset --hard`. On an unborn HEAD with everything
      staged those are precisely the two commands that discard the staged
      content, and in a worktree broken by an interrupted task that content may
      be the only record of what it had done. `--mixed` unstages and leaves
      every file where it is.

    ⛔`update-ref` only ever CREATES here. The ref is read first and the heal is
      abandoned if it already resolves: writing a ref that exists would be a
      force-move in the namespace shared with the caller's clone and every
      sibling worktree, which is the thing #280 exists to stop.
    """
    if not ref:
        head_ref = subprocess.run(
            ["git", "-C", worktree_path, "symbolic-ref", "-q", "HEAD"],
            capture_output=True, text=True, timeout=15,
        )
        ref = head_ref.stdout.strip() if head_ref.returncode == 0 else ""
    if not ref:
        logger.error(
            f"{what}: HEAD does not resolve and is not a symbolic ref either — "
            f"this is not the unborn-HEAD shape #296 heals, and guessing at a "
            f"repair could destroy state. Refusing."
        )
        return False

    existing = subprocess.run(
        ["git", "-C", worktree_path, "rev-parse", "--verify", "-q", ref],
        capture_output=True, text=True, timeout=15,
    )
    if existing.returncode == 0 and existing.stdout.strip():
        logger.error(
            f"{what}: {ref} already resolves, so HEAD is broken for some other "
            f"reason. Refusing rather than force-moving a live ref (#280)."
        )
        return False

    target = subprocess.run(
        ["git", "-C", worktree_path, "rev-parse", "--verify",
         f"origin/{main_branch}^{{commit}}"],
        capture_output=True, text=True, timeout=30,
    )
    sha = target.stdout.strip() if target.returncode == 0 else ""
    if not sha:
        logger.error(
            f"{what}: cannot resolve origin/{main_branch} to heal {ref}. Refusing."
        )
        return False

    # Forensics BEFORE the repair: an interrupted task's staged content is the
    # only trace of what it had done, and #296 asks that it never be discarded
    # without a record of what it was.
    staged = subprocess.run(
        ["git", "-C", worktree_path, "diff", "--cached", "--name-only"],
        capture_output=True, text=True, timeout=30,
    )
    names = [n for n in (staged.stdout or "").splitlines() if n.strip()]
    logger.warning(
        f"{what}: HEAD does not resolve — {ref} is unborn, with {len(names)} "
        f"staged path(s). This is the interrupted-ref-update shape from #296. "
        f"Healing by creating {ref} at origin/{main_branch} ({sha[:12]}) and "
        f"unstaging with `reset --mixed`; no file is deleted. First staged "
        f"paths: {names[:5]}"
    )

    # ⛔Compare-and-swap, not check-then-write. The pre-check above is a fast,
    #   clearer diagnostic; it is NOT what makes this safe. `update-ref --stdin`
    #   with `create` verifies non-existence as part of the same operation, so a
    #   sibling worktree creating this branch between the check and the write
    #   loses nothing — the create fails and we refuse. A plain
    #   `update-ref <ref> <sha>` would overwrite whatever landed in that window,
    #   which is the shared-namespace force-move #280 forbids, reached by a race
    #   instead of by intent (review of PR #298).
    create = subprocess.run(
        ["git", "-C", worktree_path, "update-ref", "--stdin", "-z"],
        input=f"create {ref}\x00{sha}\x00", capture_output=True, text=True,
        timeout=60,
    )
    if create.returncode != 0:
        logger.error(
            f"{what}: could not create {ref} atomically — another worktree may "
            f"have created it first. Refusing rather than overwriting it (#280): "
            f"{create.stderr.strip()}"
        )
        return False
    reset = subprocess.run(
        ["git", "-C", worktree_path, "reset", "--mixed"],
        capture_output=True, text=True, timeout=60,
    )
    if reset.returncode != 0:
        logger.error(f"{what}: heal step 'reset' failed: {reset.stderr.strip()}")
        return False

    healed = _worktree_is_healthy(worktree_path)
    logger.warning(
        f"{what}: heal {'succeeded' if healed else 'FAILED'} — HEAD now "
        f"{'resolves' if healed else 'still does not resolve'} (#296)."
    )
    return healed


def _prepare_worktree_for_task(
    worktree_path: str,
    task_id: str,
    task_branch: str,
    role: str,
    task_context: Optional[dict] = None,
    task_type: str = "",
) -> str:
    """Sync worktree to origin and checkout the right branch before task dispatch.

    - All roles: stash local changes, fetch origin (catches stale worktrees that
      missed weeks of merged PRs, #141).
    - implementer: checkout a fresh branch per task from the task's configured
      base so each
      impl task starts clean and pushes to its own PR branch (#140).
    - reviewer/tester: checkout the task's PR branch from origin so reviews
      run against the actual changed code, not stale main (#141, #186).
      When task_context carries pr_number, the actual PR head ref is resolved
      via `gh pr view` so the worktree tracks the real PR branch rather than
      the base branch stored in task.branch.

    A fetch failure refuses implementer dispatch; other survivable prep errors
    may use a verified caller base or the worktree HEAD. Reviewers and testers
    cannot substitute the worktree HEAD for the PR revision; they may only use
    their own recorded pin, verified
    as the detached HEAD (#824). The delivery paths refuse to launch without a
    base.
    """
    try:
        prepared = _prepare_worktree_for_task_inner(
            worktree_path, task_id, task_branch, role,
            task_context=task_context or {}, task_type=task_type) or ""
        if isinstance(task_context, dict):
            if prepared:
                task_context.pop("prep_error", None)
                task_context.pop("prep_error_base_source", None)
            else:
                # review-98317bcb: an empty re-preparation proves nothing. A
                # prior failed preparation stays visible, and its old HEAD /
                # caller fallback no longer describes this worktree, so only
                # the fallback source is dropped. Without this the recorder
                # read the previously recorded fallback SHA back as a "caller"
                # base after the worktree had moved on.
                task_context.pop("prep_error_base_source", None)
        return prepared
    except WorktreePrepRefused:
        # A failed fetch is a typed refusal. An implementer must not start
        # from the shared worktree's unrelated HEAD (#900).
        raise
    except Exception as exc:
        logger.exception(
            f"_prepare_worktree_for_task: unexpected error for {role} "
            f"task_id={task_id} — checking dispatch base"
        )
        context = task_context if isinstance(task_context, dict) else {}
        context["prep_error"] = type(exc).__name__
        context.pop("prep_error_base_source", None)
        if role == "implementer":
            caller_base = _object_id_or_empty(context.get("worktree_base_sha"))
            if caller_base:
                try:
                    if _branch_ref(worktree_path, caller_base).lower() == caller_base.lower():
                        context["prep_error_base_source"] = "caller"
                        return caller_base
                except Exception:
                    logger.exception("_prepare_worktree_for_task: caller base lookup failed")
            head = _object_id_or_empty(_worktree_head(worktree_path))
            if head:
                context["prep_error_base_source"] = "head"
            return head
        # #824: a reviewer/tester that already carries its pin (the approving
        # review's `reviewed_sha`, or a requeue's `expected_head_sha`) does not
        # need the failed fetch — the commit is usually already in the shared
        # object store. Detach at exactly that commit; anything less returns
        # "" and the delivery paths refuse, as before. Returning "" here while a
        # pin existed recorded `reviewed_sha: null` over it, and the tester
        # refused a task block that no longer named its revision.
        pin = (_object_id_or_empty(context.get("expected_head_sha"))
               or _object_id_or_empty(context.get("reviewed_sha")))
        if pin:
            try:
                if (_branch_ref(worktree_path, pin).lower() == pin.lower()
                        and _checkout_detached(worktree_path, [pin],
                                               what=f"{role} {task_id} pin after prep error")
                        and _worktree_head(worktree_path).lower() == pin.lower()):
                    context["prep_error_base_source"] = "caller"
                    return pin
            except Exception:
                logger.exception("_prepare_worktree_for_task: pin recovery failed")
        return ""


#: #896: prep failures that are infrastructure, not the task. Retried
#: ``AGENT_CREW_PREP_TRANSIENT_RETRIES`` times (default 1) after a backoff.
_PREP_TRANSIENT_ERRORS = frozenset({"TimeoutExpired"})
_PREP_TRANSIENT_RETRIES = int(os.environ.get("AGENT_CREW_PREP_TRANSIENT_RETRIES", "1"))
_PREP_RETRY_BACKOFF_S = float(os.environ.get("AGENT_CREW_PREP_RETRY_BACKOFF_S", "60"))


def _worktree_head(worktree_path: str) -> str:
    """The commit a worktree currently sits on, or "" if it cannot be read."""
    try:
        r = subprocess.run(["git", "-C", worktree_path, "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=15)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:  # noqa: BLE001
        return ""


# agent_crew's own per-role protocol files. The post-task reset keeps them and
# re-writes them, so they are not provider work and never warrant a stash
# (same exclusions as `cli._sync_worktrees_to_main`).
_WIP_STASH_EXCLUDES = (
    ":(exclude).claude/CLAUDE.md", ":(exclude)AGENTS.md", ":(exclude)GEMINI.md",
    ":(exclude).gemini/settings.json",
)


def _stash_dirty_worktree(worktree_path: str, task_id: str) -> Optional[str]:
    """#482: save uncommitted provider work before a destructive reset.

    A failed task (e.g. codex hitting its usage limit right before `git
    commit`) used to lose its finished-but-uncommitted change to the
    `checkout .` / `clean -fd` that follows. Same `git stash push -u` as the
    pre-dispatch prep, but named after the task so it can be found and
    resumed. Returns the stash commit SHA, "" for a confirmed clean tree,
    or None when status/stash could not be verified. A failed stash must
    never permit the destructive reset.
    """
    pathspec = ["--", ".", *_WIP_STASH_EXCLUDES]
    try:
        status = subprocess.run(
            ["git", "-C", worktree_path, "status", "--porcelain", *pathspec],
            capture_output=True, text=True, timeout=30,
        )
        if status.returncode != 0:
            logger.warning("could not inspect worktree %s for task=%s: %s",
                           worktree_path, task_id, status.stderr.strip())
            return None
        if not status.stdout.strip():
            return ""
        before = subprocess.run(
            ["git", "-C", worktree_path, "rev-parse", "-q", "--verify", "refs/stash"],
            capture_output=True, text=True, timeout=15,
        ).stdout.strip()
        push = subprocess.run(
            ["git", "-C", worktree_path, "stash", "push", "-u",
             "-m", f"agent_crew wip {task_id}", *pathspec],
            capture_output=True, text=True, timeout=30,
        )
        after = subprocess.run(
            ["git", "-C", worktree_path, "rev-parse", "-q", "--verify", "refs/stash"],
            capture_output=True, text=True, timeout=15,
        ).stdout.strip()
        ignored_warning_only = ("ignored" in (push.stderr or "").lower()
                                and not re.search(r"(?im)^\s*(?:fatal|error):", push.stderr or ""))
        if not after or after == before or (push.returncode != 0 and not ignored_warning_only):
            logger.warning("stash of dirty worktree %s for task=%s failed: %s",
                           worktree_path, task_id, push.stderr.strip())
            return None
        if push.returncode != 0:
            # Git can save the stash before failing to remove an ignored path.
            # Clear only paths that were included in the stash, then verify.
            for command in (
                ["git", "-C", worktree_path, "restore", "--source=HEAD",
                 "--staged", "--worktree", *pathspec],
                ["git", "-C", worktree_path, "clean", "-fd", *pathspec],
            ):
                cleanup = subprocess.run(command, capture_output=True, text=True, timeout=30)
                if cleanup.returncode != 0:
                    logger.warning("could not clear stashed worktree %s for task=%s: %s",
                                   worktree_path, task_id, cleanup.stderr.strip())
                    return None
            remaining = subprocess.run(
                ["git", "-C", worktree_path, "status", "--porcelain", *pathspec],
                capture_output=True, text=True, timeout=30,
            )
            if remaining.returncode != 0 or remaining.stdout.strip():
                logger.warning("stashed worktree %s remains dirty for task=%s",
                               worktree_path, task_id)
                return None
        logger.warning("preserved uncommitted work of task=%s in %s as stash %s",
                       task_id, worktree_path, after)
        return after
    except Exception:  # noqa: BLE001
        logger.exception("stash of dirty worktree %s for task=%s failed",
                         worktree_path, task_id)
        return None


class WipRestoreConflict(RuntimeError):
    def __init__(self, sha: str, message: str):
        self.sha = sha
        super().__init__(message)


def _restore_task_wip(queue: TaskQueue, task: TaskRequest, worktree_path: str) -> str:
    """Restore #482's saved work after preparation, before spending a provider round."""
    current = queue.get_task(task.task_id) or task
    info = current.error_info if isinstance(current.error_info, dict) else {}
    sha = info.get("wip_stash")
    context = current.context if isinstance(current.context, dict) else {}
    restored_from = None
    if not sha:
        source_id = context.get("retry_of")
        if not isinstance(source_id, str) or not source_id:
            # Ordinary HTTP tasks can name a source without passing the lineage gate.
            source_id = context.get("replaces_task_id")
            if (not isinstance(source_id, str) or not source_id
                    or not queue.has_replacement_admission(task.task_id, source_id)):
                return ""
        if source_id == task.task_id:
            return ""
        source = queue.get_task(source_id)
        source_info = source.error_info if source and isinstance(source.error_info, dict) else {}
        sha = source_info.get("wip_stash")
        if not sha or source_info.get("wip_restored") == sha:
            return ""
        restored_from = source_id
    if info.get("wip_restored") == sha:
        return sha

    try:
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{40,64}", sha):
            raise ValueError("invalid stash object id")
        for args in (("cat-file", "-e", f"{sha}^{{commit}}"),
                     ("stash", "apply", "--index", sha)):
            result = subprocess.run(["git", "-C", worktree_path, *args],
                                    capture_output=True, text=True, timeout=30)
            if result.returncode != 0:
                raise RuntimeError(result.stderr.strip() or result.stdout.strip() or
                                   f"git {args[0]} failed")
        queue.annotate_error_info(task.task_id, {"wip_restored": sha})
        task.error_info = {**info, "wip_restored": sha}
        event_fields = {"wip_stash": sha}
        if restored_from:
            event_fields["source_task_id"] = restored_from
        queue.record_exec_event(task.task_id, "wip_restored", **event_fields)
        logger.info("restored WIP stash %s for task=%s in %s", sha, task.task_id, worktree_path)
        return sha
    except Exception as exc:
        for args in (("reset", "--hard", "HEAD"), ("clean", "-fd")):
            try:
                cleanup = subprocess.run(["git", "-C", worktree_path, *args],
                                         capture_output=True, text=True, timeout=30)
                if cleanup.returncode != 0:
                    logger.error("WIP restore cleanup failed task=%s: %s", task.task_id,
                                 cleanup.stderr.strip())
            except Exception:
                logger.exception("WIP restore cleanup failed task=%s", task.task_id)
        raise WipRestoreConflict(str(sha), str(exc)) from exc


def _prepare_worktree_for_task_inner(
    worktree_path: str,
    task_id: str,
    task_branch: str,
    role: str,
    task_context: Optional[dict] = None,
    task_type: str = "",
) -> None:
    """Inner (may raise). Wrapped by _prepare_worktree_for_task."""
    if task_context is None:
        task_context = {}
    # Keep the historical provisional base through HEAD recovery and fetch.
    # Discover the remote default only if the selected path actually needs a
    # base; review PR-head and pinned paths must keep their own error order.
    main_branch = str(task_context.get("base_branch") or "").strip()
    if not main_branch:
        main_branch = os.getenv("AGENT_CREW_MAIN_BRANCH", "").strip()
    discover_default = not main_branch
    main_branch = main_branch or "main"
    # #296: is this worktree even usable? Asked before any mutating git call,
    # because an interrupted ref update can leave HEAD pointing at a branch that
    # was never created, and `stash`/`fetch`/`checkout` all behave differently
    # against an unborn HEAD. Reported live: three role worktrees in that state
    # with 4,000+ files staged each, and nothing detected it.
    _unborn = _unborn_head_ref(worktree_path)
    if _unborn:
        # Healing creates the missing branch ref, so its starting commit must
        # use the resolved base even when a later checkout needs no base.
        if discover_default:
            main_branch = _remote_default_branch(worktree_path)
        _what = f"_prepare_worktree_for_task: {role} {task_id}"
        if not _heal_unborn_head(worktree_path, main_branch, _unborn, what=_what):
            raise WorktreeUnhealthy(
                f"{role} {task_id}: worktree {worktree_path} has no resolvable "
                f"HEAD and could not be healed. Refusing to dispatch into it "
                f"(#296)."
            )

    # Stash any leftover uncommitted changes so checkout doesn't fail.
    # timeout=30: git commands here are plain local operations that should
    # be near-instant. Without a timeout, a stuck git process (e.g. one
    # blocked in uninterruptible disk I/O — observed live on alpha_engine
    # 2026-08-27 during host-level swap pressure, where a fetch got stuck
    # in D-state) runs synchronously inside this async dispatch path and
    # freezes the entire event loop — including unrelated HTTP requests
    # like /health — for as long as the git process stays stuck, which a
    # signal-based timeout can't even interrupt once a process is truly in
    # D-state. This can't fix that specific case (nothing userspace can),
    # but it bounds every OTHER local git op here so one slow/stuck call
    # fails that single task instead of being able to hang indefinitely.
    for attempt in range(3):
        _pre_stash = subprocess.run(
            ["git", "-C", worktree_path, "stash", "push", "-u",
             "-m", f"agent_crew pre-{task_id[:8]}"],
            capture_output=True, text=True, timeout=30,
        )
        if _pre_stash.returncode == 0:
            break
        stderr = _pre_stash.stderr or ""
        logger.warning("pre-dispatch stash failed task=%s returncode=%s stderr=%s",
                       task_id, _pre_stash.returncode, stderr[:500])
        if attempt == 2 or not re.search(
            r"Unable to create ['\"].*?\.lock['\"]|cannot lock ref",
            stderr, re.IGNORECASE,
        ):
            break
        time.sleep((0.5, 1.5)[attempt])
    if _pre_stash.returncode != 0:
        # Some callers use a directory that has not been initialized as a Git
        # worktree yet. Only a real repository can contain work that a later
        # checkout would destroy after a failed stash.
        _is_repo = subprocess.run(
            ["git", "-C", worktree_path, "rev-parse", "--is-inside-work-tree"],
            capture_output=True, text=True, timeout=30,
        )
        if _is_repo.returncode == 0 and _is_repo.stdout.strip() == "true":
            raise WorktreeUnhealthy(
                f"{role} {task_id}: cannot stash worktree {worktree_path}; "
                "manual recovery required before dispatch"
            )
    # Fetch only the declared base. Task/PR branch fetches follow once their
    # names are known; a fresh implement branch does not exist on origin yet.
    fetch = git_fetch_origin(worktree_path, main_branch)

    if role == "implementer":
        # Fresh branch per task from the configured base (#140/#353). Use task.branch when
        # set (crew run --branch), otherwise derive from task_id.
        branch = task_branch if task_branch else f"agent/{task_id[:12]}"
        # #397: task.branch names the output PR branch, not the input base.
        # Once prepared, the recorded SHA pins a second preparation of the same
        # task even if origin/main advances between push and dispatch.
        pinned_base = _object_id_or_empty(task_context.get("worktree_base_sha"))
        # #595: a continuing PR/fix task compares its result with the branch
        # head at dispatch. Fresh implement tasks still start at their declared
        # base even if somebody already pushed their output branch (#280).
        # The cascade sets both lineage fields when it creates a fix task.
        continuing_branch = bool(task_context.get("pr_number")) or bool(
            task_context.get("prev_task_id") and task_context.get("fix_round"))
        if continuing_branch or task_context.get("crew_run_branch"):
            branch_fetch = git_fetch_origin(worktree_path, branch)
            # A task may name a new output branch that has not been pushed.
            # In that case prep uses the declared base, never an old ref.
            if (continuing_branch and branch_fetch.returncode != 0 and not pinned_base
                    and "couldn't find remote ref" not in (branch_fetch.stderr or "")):
                raise WorktreeFetchFailed(
                    f"implementer {task_id}: could not fetch origin/{branch}: "
                    f"{branch_fetch.stderr.strip()}"
                )
        remote_branch = (_branch_ref(worktree_path, f"refs/remotes/origin/{branch}")
                         if task_type in ("", "implement") and continuing_branch
                         and branch_fetch.returncode == 0 else "")
        branch_start = ""
        if task_context.get("crew_run_branch"):
            # The caller's existing branch supplies its own content. Only a
            # new branch needs the default base (#555).
            local = _branch_ref(worktree_path, f"refs/heads/{branch}")
            remote = _branch_ref(worktree_path, f"refs/remotes/origin/{branch}")
            if local and remote and not _is_ancestor(worktree_path, local, remote):
                branch_start = local
            else:
                branch_start = remote or local
        if discover_default and not pinned_base and not branch_start and not remote_branch:
            discovered = _remote_default_branch(worktree_path)
            if discovered != main_branch:
                main_branch = discovered
                fetch = git_fetch_origin(worktree_path, main_branch)
        # A pinned commit or freshly fetched PR branch is already a proven
        # base. A failed main fetch matters only when checkout needs main.
        if (fetch.returncode != 0 and not pinned_base and not remote_branch
                and not branch_start
                and (_pre_stash.returncode == 0 or
                     (_is_repo.returncode == 0 and _is_repo.stdout.strip() == "true"))):
            raise WorktreeFetchFailed(
                f"implementer {task_id}: could not fetch origin/{main_branch}: "
                f"{fetch.stderr.strip()}"
            )
        base_ref = pinned_base or remote_branch or f"origin/{main_branch}"
        base_sha = _branch_ref(worktree_path, base_ref)
        checkout_base = base_sha or base_ref
        if task_context.get("crew_run_branch"):
            # A foreground run pins the requested branch's CONTENT, not its
            # shared local ref. Preserve local-only commits; otherwise use the
            # remote tip. A new branch starts at the declared base. Only our
            # generated branch names may be checked out with -B (#280); a
            # caller-supplied context flag never grants shared-ref ownership.
            start = branch_start
            if not start:
                start = base_sha or _branch_ref(worktree_path, f"origin/{main_branch}")
            if not start:
                raise WorktreeTargetUnresolved(
                    f"implementer {task_id}: neither origin/{branch} nor declared "
                    f"base origin/{main_branch} resolves; refusing to use main"
                )
            if _agent_crew_owns_branch(branch):
                r = subprocess.run(
                    ["git", "-C", worktree_path, "checkout", "-B", branch, start],
                    capture_output=True, text=True, timeout=30,
                )
                if r.returncode != 0:
                    raise WorktreeTargetUnresolved(
                        f"implementer {task_id}: could not check out {branch}: {r.stderr.strip()}"
                    )
            elif not _checkout_detached(
                worktree_path, [start], what=f"implementer {task_id} preserving {branch}",
            ):
                raise WorktreeTargetUnresolved(
                    f"implementer {task_id}: could not detach at {start} for {branch}"
                )
            return _worktree_head(worktree_path)
        elif not _agent_crew_owns_branch(branch):
            # #280: preserve somebody else's ref. The task still starts from
            # its declared base, even when its output branch already exists.
            checkout_ok = _checkout_detached(
                worktree_path,
                [checkout_base],
                what=f"implementer {task_id}",
            )
        else:
            reset_is_safe, local_sha = _owned_branch_reset_is_safe(
                worktree_path, branch, main_branch)
            if not reset_is_safe:
                logger.warning(
                    f"_prepare_worktree_for_task: refusing to reset owned branch {branch} "
                    f"at local-only commit {local_sha}; detaching at declared base instead (#300)"
                )
                checkout_ok = _checkout_detached(
                    worktree_path,
                    [checkout_base],
                    what=f"implementer {task_id} preserving {branch}",
                )
            else:
                r = subprocess.run(
                    ["git", "-C", worktree_path, "checkout", "-B", branch,
                     checkout_base],
                    capture_output=True, text=True, timeout=30,
                )
                checkout_ok = r.returncode == 0
                if not checkout_ok:
                    logger.warning(
                        f"_prepare_worktree_for_task: implementer checkout {branch} "
                        f"from {checkout_base} failed: {r.stderr.strip()}"
                    )
        # #358: the selected base must be the commit actually checked out.
        # The old shared HEAD cannot stand in for an unresolved base (#397).
        return (base_sha if checkout_ok
                and _worktree_head(worktree_path) == base_sha else "")
    else:
        # ⛔The roles have different input commits: an implementer starts from
        # the declared base so a prior PR head cannot become its dispatch base
        # (#397). A reviewer or tester must see the PR head's code, not that
        # base, or it would judge/test a change it never checked out (#286).
        # Reviewer/tester: checkout the PR branch from origin (#141, #186).
        # task.branch holds the base branch (e.g. main), not the PR head.
        # Resolve the actual PR head ref from pr_number when available so
        # the worktree always mirrors the real PR, not a stale base branch.
        pr_branch = task_branch  # fallback: base branch from task.branch
        pr_number = task_context.get("pr_number")
        # ⛔Skip the PR-head lookup when the task is already pinned. It is the
        #   only network call in prep, its answer would be discarded, and — worse
        #   — a failure would log "THIS MAY NOT BE THE PR'S CODE" about a task
        #   that is about to be prepared at exactly the commit it names. A
        #   misleading error is not free (#286 review).
        # #304 review (P1): `expected_head_sha` is the immutable head a requeued
        # review was CREATED for, and it outranks everything — including the
        # PR's current branch, which by definition may have moved again between
        # requeue and dispatch. Before this it had no production reader at all:
        # it was written onto the requeued task and prep consulted only
        # `reviewed_sha`, so the requeue resolved the moving branch and could
        # land on a third commit. That is the very substitution #304 exists to
        # prevent, reintroduced by its own remedy.
        _expected_head = _object_id_or_empty(task_context.get("expected_head_sha"))
        _pinned_sha = _expected_head or _object_id_or_empty(
            task_context.get("reviewed_sha"))
        if _expected_head:
            probe = subprocess.run(
                ["git", "-C", worktree_path, "rev-parse", "--verify",
                 f"{_expected_head}^{{commit}}"],
                capture_output=True, text=True, timeout=30,
            )
            if probe.returncode != 0 or not probe.stdout.strip():
                # ⛔Refuse, never fall back. #289's rule: a reviewer that cannot
                #   find its target stops rather than reviewing something else —
                #   and here "something else" is precisely the moved head this
                #   task was created to get away from.
                raise WorktreeTargetUnresolved(
                    f"{role} {task_id} expects head {_expected_head[:12]}, which "
                    f"does not resolve in this repository. Refusing to fall back "
                    f"to the PR's current branch: this review exists because that "
                    f"head moved (#304). Fetch the commit or requeue."
                )
        if pr_number and not _pinned_sha:
            resolved = _resolve_pr_head_branch(int(pr_number), cwd=worktree_path)
            if resolved:
                pr_branch = resolved
                logger.info(
                    f"_prepare_worktree_for_task: resolved PR #{pr_number} "
                    f"head → {pr_branch!r} for {role} {task_id}"
                )
            else:
                # ⛔REFUSE, not warn. This used to log "THIS MAY NOT BE THE PR'S
                #   CODE; treat any finding from this task as suspect" and carry
                #   on — which says plainly that logging was never the fix. The
                #   worktree is left exactly where it is (#289).
                raise WorktreeTargetUnresolved(
                    f"{role} {task_id} names PR #{pr_number} but its head could "
                    f"not be resolved, and there is no valid reviewed_sha pin. "
                    f"Refusing to fall back to task.branch={task_branch!r}, which "
                    f"for a PR task is the base branch (#289)."
                )

        if pr_branch and pr_branch != main_branch:
            branch_fetch = git_fetch_origin(worktree_path, pr_branch)
            if (branch_fetch.returncode != 0 and not _pinned_sha
                    and not (task_type == "discuss" and "couldn't find remote ref"
                             in (branch_fetch.stderr or ""))):
                raise WorktreeTargetUnresolved(
                    f"{role} {task_id}: could not fetch origin/{pr_branch}: "
                    f"{branch_fetch.stderr.strip()}"
                )

        if discover_default and not pr_branch and not _pinned_sha:
            main_branch = _remote_default_branch(worktree_path)
        target_ref = f"origin/{pr_branch}" if pr_branch else f"origin/{main_branch}"
        # #286: resolve to an exact object FIRST, then detach at it. Two
        # reasons, and the second is the one #286 is about:
        #
        #   * a symbolic ref keeps moving. `reviewed_sha` is read from this
        #     worktree straight after and becomes the revision key every
        #     downstream guard and cost record uses (#253), so what we check out
        #     has to be immutable at the moment we name it;
        #   * detached rather than `-B <local_branch>`: reviewer and tester
        #     never commit, so a branch buys them nothing and costs the
        #     guarantee. It also removes the last reviewer/tester write to the
        #     shared `refs/heads/*` namespace (#280) — the two constraints point
        #     the same way.
        # #286 review (P1): an existing `reviewed_sha` on the task outranks the
        # current PR ref, and is tried first.
        #
        # ⛔Prep runs more than once for a task — `_try_push_next` prepares and
        #   records the pin, then `_dispatch_task` prepares again — and without
        #   this the second run re-resolved the branch and overwrote the pin. A
        #   review queued at A and dispatched after the head moved to B silently
        #   reviewed and recorded B, destroying the durable commit identity the
        #   stale-review gate reads (#253). The property is idempotence:
        #   preparing the same task twice lands on the same commit, whatever the
        #   remote did in between.
        #
        # ⛔Reviewer/tester only. A fix task carries the `reviewed_sha` of the
        #   review it answers, so pinning the implementer to it would check out
        #   the code being fixed instead of the branch to fix it on.
        _pin = _pinned_sha
        _candidates = ([_pin] if _pin else []) + [target_ref, f"origin/{main_branch}"]
        _resolved = ""
        _resolved_from = ""
        for _ref in _candidates:
            probe = subprocess.run(
                ["git", "-C", worktree_path, "rev-parse", "--verify", f"{_ref}^{{commit}}"],
                capture_output=True, text=True, timeout=30,
            )
            if probe.returncode == 0 and probe.stdout.strip():
                _resolved = probe.stdout.strip()
                _resolved_from = _ref
                if _pin and _ref == _pin:
                    logger.info(
                        f"_prepare_worktree_for_task: {role} {task_id} honouring "
                        f"the recorded pin {_resolved[:12]} rather than re-resolving "
                        f"{target_ref} — preparing twice must not move the task (#286)."
                    )
                elif _ref != target_ref:
                    logger.warning(
                        f"_prepare_worktree_for_task: {role} could not resolve "
                        f"{target_ref}, fell back to {_ref} ({_resolved[:12]})"
                    )
                elif _pin:
                    # ⛔Loud: the task said it was about a commit this repo
                    #   cannot resolve (a force-push, or a SHA from elsewhere).
                    #   Preparing anyway is right — stranding the task helps
                    #   nobody — but the recorded identity is about to change,
                    #   and that must not happen quietly.
                    logger.warning(
                        f"_prepare_worktree_for_task: {role} {task_id} was pinned to "
                        f"{_pin[:12]}, which does not resolve here; prepared at "
                        f"{_resolved[:12]} from {target_ref} instead. The task's "
                        f"reviewed_sha will change (#286)."
                    )
                break
        # #301: REFUSE rather than review main under another branch's name.
        # ⛔The fallback below is `origin/<main>`, which always resolves — so a
        #   task naming a branch this repo does not have is silently prepared at
        #   main and reviewed, with the findings reported under that task's name.
        #   The warning above says so and nothing reads it.
        #
        # ⚠️Found while investigating #301, NOT the cause of it. That incident's
        #   four `exit_1` reviews were codex usage-limit exhaustion
        #   (`dispatch_reviewer.log`), and #301 was closed as an inaccurate
        #   diagnosis. This remains a real defect on its own merits — #289
        #   already refused exactly this for an unresolvable PR head — but it was
        #   latent there, not causal.
        #
        #   This is #289's rule reaching the case it did not name: a reviewer
        #   that cannot find its target must stop, not review something else.
        #   A resolved pin still wins (#286) — it IS the target, already known.
        _main_ref = f"origin/{main_branch}"
        # A discuss panel may name the caller's local branch. Use it when it
        # resolves, but allow the already-probed default base when it does not.
        # Review/test tasks still require their named target (#301/#289).
        if (_resolved and _resolved_from == _main_ref and target_ref != _main_ref
                and task_type != "discuss"):
            raise WorktreeTargetUnresolved(
                f"{role} {task_id} names branch {target_ref!r}, which does not "
                f"resolve in this repository. Refusing to fall back to "
                f"{_main_ref} — a review prepared at main is a review of the "
                f"wrong code, reported under this task's name (#301). If the "
                f"branch lives in another repo, the task is on the wrong queue."
            )
        if not _resolved:
            logger.error(
                f"_prepare_worktree_for_task: {role} {task_id} could not resolve "
                f"{target_ref} or origin/{main_branch} to a commit — the worktree "
                f"is left where it was and reviewed_sha will describe THAT, not "
                f"the PR (#286)."
            )
        else:
            r = subprocess.run(
                ["git", "-C", worktree_path, "checkout", "--detach", _resolved],
                capture_output=True, text=True, timeout=30,
            )
            if r.returncode != 0:
                logger.error(
                    f"_prepare_worktree_for_task: {role} detach at {_resolved[:12]} "
                    f"failed: {r.stderr.strip()}"
                )
            else:
                logger.info(
                    f"_prepare_worktree_for_task: {role} {task_id} detached at "
                    f"{_resolved[:12]} from {target_ref} — pinned, so the agent "
                    f"must not re-fetch (#286)."
                )
    # #253: report the commit this worktree was actually prepared at, so a
    # finding can be attributed to a STATE rather than to a wall-clock moment.
    # Without it nothing downstream can tell "this review is about the current
    # head" from "this review is about three commits ago", and a fix task gets
    # created for work that already exists.
    return _worktree_head(worktree_path)


def _expire_stale_supports_dry_run(queue) -> bool:
    """Does this queue's ``expire_stale`` accept ``dry_run``? Probed, not assumed."""
    import inspect
    try:
        return "dry_run" in inspect.signature(queue.expire_stale).parameters
    except (TypeError, ValueError):
        return False

class _DispatchSlot:
    """A dispatch that has been decided, whose child may not exist yet.

    The registry entry exists from before ``record_dispatch`` commits until the
    dispatch is over, so the two sides of the handoff always meet: a cancel
    either finds ``proc`` and signals it, or sets ``cancel_requested`` for the
    dispatcher to act on the moment the child appears.  ``pid`` delegates so the
    slot reads like the process it stands in for.
    """

    __slots__ = ("task_id", "proc", "cancel_requested", "cancel_reason")

    def __init__(self, task_id: str):
        self.task_id = task_id
        self.proc = None
        self.cancel_requested = False
        self.cancel_reason = ""

    @property
    def pid(self):
        return getattr(self.proc, "pid", None)

    @property
    def returncode(self):
        return getattr(self.proc, "returncode", None)

    def __repr__(self) -> str:                    # pragma: no cover - diagnostics
        return (f"_DispatchSlot(task_id={self.task_id!r}, pid={self.pid!r}, "
                f"cancel_requested={self.cancel_requested!r})")


def _review_result_is_actionable(result) -> bool:
    """A completed rejection needs findings that an implementer can act on."""
    # ⛔#5676: a completed review used to be "actionable" on status alone, so a
    #   `request_changes` with nothing to change still enqueued a fix. A fix
    #   round needs something to fix.
    return bool(result.findings or [])


# Tags that mean "retryable in the next few minutes" (server-side load-shed).
#: Statuses a task can hold when a result still arrives afterwards. Both mean
#: "the dispatcher stopped watching", not "the work is over" (#265).
# #314 §4 P0(replay side-effect boundary): replay는 **durable cascade transition(successor enqueue)만**
# 재실행해야 한다. replay가 전체 submit_result를 다시 돌리면 non-idempotent side effect가 중복된다:
#   · PR review comment(gh, receipt 없음) · fallback escalation gate + telegram · queue push(_try_push_next/
#     _try_push_discuss가 다른 pending task를 claim/start). successor enqueue는 stable id로 멱등하지만
# 이 side effect들은 아니다. replay 동안 이 ContextVar를 True로 세우고, 각 side effect가 확인해 skip한다.
# (억제됐다 replay되는 result의 comment/escalation은 loss 가능하나, 리뷰어 판정상 duplication보다 허용됨.)
_REPLAYING = contextvars.ContextVar("agent_crew_replaying", default=False)

_LATE_RESULT_STATUSES = frozenset({"failed"})
# #314 §5: merge 자동 재시도 상한. 이 횟수 이상 실패(conflict/gh 실패 등)면 자동 재시도 중단 →
# escalation 대상(무한 재시도 금지). 비가역 상태(closed)는 횟수와 무관하게 즉시 재시도 안 함.
_MAX_MERGE_ATTEMPTS = 3


class _MergeBookkeepingError(RuntimeError):
    """#1277: an auto-merge bookkeeping step failed after its lock retries."""


class _LockRetryingQueue:
    """#1277: a TaskQueue view whose every method retries on SQLite lock.

    Handed to the merge-path helpers (review/test evidence
    lookups) whose own queue reads and writes would otherwise raise
    ``database is locked`` straight out of ``_auto_merge_pr``.
    """

    def __init__(self, queue: TaskQueue):
        self._queue = queue

    def __getattr__(self, name: str):
        attr = getattr(self._queue, name)
        if not callable(attr):
            return attr
        return lambda *args, **kwargs: retry_on_sqlite_lock(attr, *args, **kwargs)

def _capacity_cooldown_s(refusal: int) -> float:
    """Cooldown before the ``refusal``-th capacity requeue (1-based) (#581).

    ``base * 2**(n-1)`` — 2 → 4 → 8 min — with ±jitter so a fleet of refused
    tasks does not stampede back together, capped at 15 min.
    """
    def _f(name: str, default: float) -> float:
        try:
            return float(os.getenv(name, default))
        except ValueError:
            return default
    base = _f("AGENT_CREW_CAPACITY_BACKOFF_S", 120.0)
    cap = _f("AGENT_CREW_CAPACITY_BACKOFF_CAP_S", 900.0)
    jitter = _f("AGENT_CREW_CAPACITY_JITTER", 0.2)
    raw = min(cap, base * (2 ** min(max(refusal, 1) - 1, 30)))
    return max(0.0, min(cap, raw * random.uniform(1 - jitter, 1 + jitter)))


def _codex_quota_cache() -> dict:
    """Read only the cache's timestamp, account fingerprint, and pooled headroom."""
    root = os.getenv("AGENT_CREW_CEA_QUOTA_CACHE_DIR", "").strip()
    if not root:
        return {}
    try:
        with open(os.path.join(root, "codex_monitor", "quota_cache.json"),
                  encoding="utf-8") as stream:
            cache = json.load(stream)
        pooled = cache.get("pace") if isinstance(cache, dict) else None
        if not isinstance(pooled, dict):
            pooled = cache.get("pooled") if isinstance(cache, dict) else None
        return {"fetched_at": cache.get("fetched_at"),
                "account_fingerprint": cache.get("account_fingerprint"),
                "base_remaining_pct": (pooled or {}).get("base_remaining_pct")}
    except (OSError, ValueError, TypeError):
        return {}


def _codex_quota_ready(marker: dict, cache: dict, now: float) -> bool:
    reset_at = marker.get("reset_at")
    if isinstance(reset_at, (int, float)) and now >= reset_at:
        return True
    fetched = cache.get("fetched_at")
    remaining = cache.get("base_remaining_pct")
    current = cache.get("account_fingerprint")
    previous = marker.get("account_fingerprint")
    fresh = isinstance(fetched, (int, float)) and fetched > marker.get("failed_at", now)
    changed_account = (isinstance(current, str) and bool(current)
                       and isinstance(previous, str) and bool(previous) and current != previous)
    if fresh and changed_account:
        return True
    # CLI exhaustion is authoritative for this account until its reset.
    if isinstance(reset_at, (int, float)) and now < reset_at:
        return False
    return (fresh and isinstance(remaining, (int, float))
            and not isinstance(remaining, bool) and remaining > 0)


#: G12 / D6 `dispatch_channel` for a dispatcher subprocess, by agent.
_DISPATCH_CHANNEL = {"claude": "claude_p", "codex": "codex_exec", "gemini": "gemini_cli"}

#: Seconds between process-alive heartbeats for a dispatcher subprocess (G12).
_HEARTBEAT_INTERVAL_S = float(os.getenv("AGENT_CREW_HEARTBEAT_INTERVAL", "30"))
_BIND_REAP_TIMEOUT_S = float(os.getenv("AGENT_CREW_BIND_REAP_TIMEOUT", "5.0"))


def _dispatch_timeout_for_role(role: str, task_context: Optional[dict] = None) -> float:
    """Absolute dispatch cap; output silence has a separate idle limit.

    The per-task context override takes precedence and is capped at one hour.
    Existing generic and implementer environment overrides remain supported;
    reviewers can also set ``AGENT_CREW_DISPATCH_TIMEOUT_REVIEWER``.
    """
    if isinstance(task_context, dict):
        value = task_context.get("dispatch_timeout_s")
        if not isinstance(value, bool):
            try:
                task_timeout = float(value)
            except (TypeError, ValueError, OverflowError):
                pass
            else:
                if math.isfinite(task_timeout) and task_timeout > 0:
                    return min(task_timeout, 3600.0)
    default = "900" if role == "tester" else "3600"
    if role in ("implementer", "reviewer"):
        env_value = os.getenv(f"AGENT_CREW_DISPATCH_TIMEOUT_{role.upper()}")
        if env_value is not None:
            return float(env_value)
    return float(os.getenv("AGENT_CREW_DISPATCH_TIMEOUT", default))


def _dispatch_idle_timeout() -> float:
    """Seconds without dispatch output before stopping the subprocess."""
    try:
        value = float(os.getenv("AGENT_CREW_DISPATCH_IDLE_TIMEOUT", "600"))
    except (ValueError, OverflowError):
        return 600.0
    return value if math.isfinite(value) and value > 0 else 600.0


# Linux caps any single argv string (including its trailing NUL byte) at
# MAX_ARG_STRLEN = PAGE_SIZE * 32 = 128 KiB (131072 bytes → 131071 payload
# bytes max). Refuse any spawn whose argv crosses this limit with a typed
# reason rather than letting execve raise an untyped OSError(E2BIG) (#1282).
_MAX_ARGV_ELEMENT_BYTES = 128 * 1024 - 1


def _oversized_argv_element(
    cmd: Sequence[str], *, limit: Optional[int] = None,
) -> Optional[tuple[int, int]]:
    """Return ``(size, limit)`` when any argv element exceeds the OS limit."""
    effective_limit = _MAX_ARGV_ELEMENT_BYTES if limit is None else int(limit)
    oversized = 0
    for arg in cmd:
        size = len(os.fsencode(arg))
        if size > effective_limit and size > oversized:
            oversized = size
    return (oversized, effective_limit) if oversized else None


def _write_dispatch_prompt_file(state_dir: str, task_id: str, data: bytes) -> str:
    """Write a dispatch prompt to a 0600 file under the state dir (#1026).

    The file becomes the child's stdin, so delivery no longer depends on the
    event loop writing a pipe before the CLI gives up waiting. The caller
    removes it once the child has exited.
    """
    prompt_dir = os.path.join(state_dir, "dispatch_prompts")
    os.makedirs(prompt_dir, mode=0o700, exist_ok=True)
    safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", task_id)[:64]
    fd, path = tempfile.mkstemp(prefix=f"{safe_id}.", suffix=".prompt", dir=prompt_dir)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(path)
        raise
    return path


def _open_dispatch_log_handles(log_path: str):
    """Open the child's append handle and a read handle on the same inode (#1524)."""
    append_f = open(log_path, "ab")
    try:
        try:
            return append_f, open(f"/proc/self/fd/{append_f.fileno()}", "rb")
        except FileNotFoundError:
            return append_f, open(log_path, "rb")
    except Exception:
        append_f.close()
        raise


async def _wait_for_dispatch_activity(
    proc, log_handle, initial_offset: int, *, hard_timeout_s: float,
    idle_timeout_s: float, on_progress, input_data: Optional[bytes] = None,
    on_truncate=None,
) -> tuple[Optional[str], float]:
    """Wait for a child while observing growth on its dispatch log handle (#1524).

    The caller wrote its task marker before ``initial_offset``. Progress is read
    via ``os.fstat`` on the open file handle rather than the path; a size above
    or below ``offset`` (in-place truncation) is progress and updates ``offset``.
    Return the fired limit and the age of the last output; a clean exit returns
    no limit.
    """
    started = last_output = time.monotonic()
    offset = initial_offset
    stdin_closed = False

    async def feed_stdin():
        nonlocal stdin_closed
        try:
            proc.stdin.write(input_data)
            await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            # A CLI may exit before consuming input; its exit/log handling below
            # remains authoritative, just as with asyncio.Process.communicate.
            pass
        except RuntimeError:
            # #1026: the loop stalled past the child's stdin wait, so the
            # transport closed before the write — the prompt never arrived.
            stdin_closed = True
        except asyncio.CancelledError:
            # Discard buffered input on timeout; closing alone would wait for
            # a child that is not reading before the caller can kill it.
            proc.stdin.transport.abort()
            raise
        finally:
            proc.stdin.close()
            with contextlib.suppress(BrokenPipeError, ConnectionResetError, RuntimeError):
                await proc.stdin.wait_closed()

    owned_handle = None
    if isinstance(log_handle, (str, os.PathLike)):
        with contextlib.suppress(OSError):
            owned_handle = open(log_handle, "rb")
        log_handle = owned_handle
    # Feed concurrently so backpressure cannot bypass the existing kill limits.
    input_task = (asyncio.create_task(feed_stdin())
                  if input_data is not None and getattr(proc, "stdin", None) is not None
                  else None)
    wait_task = asyncio.create_task(proc.wait())
    try:
        fd = log_handle.fileno() if log_handle is not None else None
        while True:
            now = time.monotonic()
            try:
                size = os.fstat(fd).st_size if fd is not None else offset
            except OSError:
                size = offset
            if size != offset:
                if size < offset and on_truncate is not None:
                    on_truncate(size)
                offset = size
                last_output = now
                on_progress()
            if wait_task.done():
                await wait_task
                if input_task is not None:
                    # Bounded: a grandchild may still hold the pipe open.
                    await asyncio.wait({input_task}, timeout=1.0)
                return ("stdin_closed_before_write" if stdin_closed else None,
                        now - last_output)
            if now - started >= hard_timeout_s:
                return "dispatcher_timeout", now - last_output
            if now - last_output >= idle_timeout_s:
                return "dispatcher_idle_timeout", now - last_output
            delay = min(_HEARTBEAT_INTERVAL_S, hard_timeout_s - (now - started),
                        idle_timeout_s - (now - last_output))
            await asyncio.wait({wait_task}, timeout=max(delay, 0.001))
    finally:
        if owned_handle is not None:
            with contextlib.suppress(OSError):
                owned_handle.close()
        if input_task is not None:
            if not input_task.done():
                input_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await input_task
        if not wait_task.done():
            wait_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await wait_task


def _record_exit_response_telemetry(queue: TaskQueue, task_id: str,
                                    agent: str, task_log_tail: str,
                                    *, project: str = "") -> None:
    """Refresh usage after the child exits, preserving an earlier Codex receipt."""
    telemetry = response_log_telemetry(agent, task_log_tail)
    if agent == "codex":
        if all(getattr(telemetry, field) is None for field in (
            "uncached_input_tokens", "cache_write_tokens", "cache_read_tokens",
            "output_tokens", "reasoning_tokens", "context_window_tokens",
        )):
            return
        queue.record_task_telemetry(task_id, telemetry, only_missing=True)
    else:
        queue.record_task_telemetry(task_id, telemetry)
    if project:
        try:
            _contract_emit.schedule_emit(project)
        except Exception:
            logger.exception("quota contract emit scheduling failed for task=%s", task_id)


#: Cap on the Claude Code session the worker resumes with `--continue` (#260).
#: 0 disables.
#:
#: ⛔#236/#238 bounded the agy store and nothing else, but `--continue` was
#:   unconditional for claude and `resume --last` unconditional for codex, so
#:   those sessions never rotated at all. Measured 2026-09-03: every crew
#:   worktree had exactly ONE session file since 2026-08-21, alpha_engine's at
#:   290 MB, and quota-ops sat above 900k cached tokens on 81 of 1095 turns.
#:   The file size is the store, not the context window — Claude Code compacts
#:   internally — but a store that never rotates is the thing that keeps the
#:   window pinned near its ceiling, and it is the signal we can actually see
#:   from outside the CLI.
CLAUDE_CONTEXT_MAX_MB = float(os.getenv("AGENT_CREW_CLAUDE_CONTEXT_MAX_MB", "64"))

#: Cap on the CONTEXT WINDOW a resumed Claude session re-reads each turn, in
#: tokens. **0 = off, and that default is deliberate** (#284).
#:
#: ⛔File size and window size are close to uncorrelated. Measured across every
#:   claude worktree on this host, 2026-09-10:
#:
#:       project              MB      window
#:       agent_council      0.13      62,025
#:       halla              0.97     231,590
#:       quota-core         3.61     575,398
#:       quota-ops          9.33     606,702
#:       agent_crew        17.18     517,710
#:       alpha_engine      32.53     363,824
#:
#:   quota-ops carries a LARGER window than alpha_engine from a file a third
#:   the size, and not one of the seven is near the 64 MB byte cap while four
#:   re-bill over 350k tokens every turn. Claude Code compacts the store
#:   internally, so bytes stop tracking the window that actually gets billed.
#:
#: ⛔Off by default because choosing the number is provider-economics policy,
#:   which belongs to the quota layer, not to the dispatcher. A 400k default
#:   would reset three of seven worktrees on their next dispatch, and
#:   alpha_engine was already back at 363k shortly after a rotation — so a low
#:   cap would thrash rather than protect. The measurement is recorded either
#:   way (see `claude_context_exceeds_cap`), so the decision has data.
CLAUDE_CONTEXT_MAX_TOKENS = int(os.getenv("AGENT_CREW_CLAUDE_CONTEXT_MAX_TOKENS", "0"))

#: How many rollout files `codex_session_for_cwd` will read before giving up.
#: Codex's store is date-partitioned and unbounded — 9,894 sessions on this
#: host — so the search walks newest-first and stops early. A miss returns "",
#: which the dispatcher treats as "no binding" and therefore as fresh.
CODEX_SESSION_SCAN_LIMIT = int(os.getenv("AGENT_CREW_CODEX_SESSION_SCAN", "400"))


def _codex_home(home=None):
    import pathlib

    return pathlib.Path(home) if home else pathlib.Path.home() / ".codex"


#: Cap on the codex rollout a worker resumes (#260 review). 0 disables.
#:
#: ⛔This became measurable only once #262 bound a resume to ONE session by id.
#:   While `resume --last` was global there was no per-worktree file to size,
#:   and that limitation was documented — the reviewer correctly spotted that
#:   the binding made it stale. Measured 2026-09-06 across 9,894 rollouts:
#:   median 48 KB, p99 0.4 MB, and alpha_engine's codex worktree holding
#:   356.6 / 180.6 / 130.3 / 114.7 MB files. 64 MB sits ~160x above p99, so it
#:   cannot fire on ordinary work and does catch those.
CODEX_CONTEXT_MAX_MB = float(os.getenv("AGENT_CREW_CODEX_CONTEXT_MAX_MB", "64"))


def _codex_context_cap_mb(state_path=None) -> float:
    """Resolve launch override, durable project setting, then built-in default."""
    override = os.environ.get("AGENT_CREW_CODEX_CONTEXT_MAX_MB")
    if override is not None:
        return float(override)
    if state_path:
        try:
            with open(state_path) as state_file:
                value = json.load(state_file).get("codex_context_max_mb")
            if value is not None:
                return float(value)
        except (OSError, ValueError, TypeError, AttributeError):
            logger.warning("Invalid Codex context cap in %s; using default", state_path)
    return 64.0


def codex_session_for_cwd(cwd: str, *, home=None, limit=None) -> str:
    """The newest Codex session id recorded for ``cwd``, or ``""``."""
    return _codex_session_and_path(cwd, home=home, limit=limit)[0]


def codex_session_size(cwd: str, *, home=None, limit=None) -> tuple:
    """``(bytes, session_id)`` for the rollout a codex resume would replay.

    The rollout file IS the conversation `codex exec resume <id>` replays, so
    its size is the same measurement `agy_conversation_size` and
    `claude_session_size` make for the other two providers.
    """
    session, path = _codex_session_and_path(cwd, home=home, limit=limit)
    if not session or path is None:
        return (0, "")
    try:
        return (path.stat().st_size, session)
    except OSError:
        return (0, session)


def codex_rollout_path(session_id: str, *, home=None, limit=None):
    """The rollout file for a specific session id, or ``None``.

    Filenames end in the session id, so this is a bounded newest-first walk of
    the same date hierarchy — no read of file contents needed.
    """
    if not session_id:
        return None
    budget = CODEX_SESSION_SCAN_LIMIT if limit is None else limit
    try:
        root = _codex_home(home) / "sessions"
        if not root.is_dir():
            return None
        seen = 0
        for day in _codex_day_dirs(root):
            for path in sorted(day.glob(f"rollout-*{session_id}.jsonl"), reverse=True):
                return path
            seen += 1
            if seen >= budget:
                return None
    except Exception:  # noqa: BLE001
        return None
    return None


def codex_session_size_for_id(session_id: str, *, home=None) -> int:
    """Bytes of the rollout a resume of ``session_id`` would replay."""
    path = codex_rollout_path(session_id, home=home)
    if path is None:
        return 0
    try:
        return path.stat().st_size
    except OSError:
        return 0


def codex_latest_compaction_summary(session_id: str, *, home=None) -> str:
    """Read the latest plain-text summary from Codex's own rollout.

    A compacted record may contain only encrypted replacement history. In that
    case there is no portable summary to seed, so the caller uses its durable
    checkpoint alone. Never use unrelated user messages as a substitute.
    """
    path = codex_rollout_path(session_id, home=home)
    if path is None:
        return ""
    summary = ""
    try:
        with path.open(errors="replace") as rollout:
            for line in rollout:
                if '"compacted"' not in line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if record.get("type") != "compacted":
                    continue
                payload = record.get("payload") or {}
                if not isinstance(payload, dict):
                    continue
                message = payload.get("message")
                candidate = message if isinstance(message, str) else ""
                if not candidate and isinstance(message, dict):
                    candidate = "\n".join(
                        part.get("text", "") for part in message.get("content", [])
                        if isinstance(part, dict) and isinstance(part.get("text"), str))
                if not candidate:
                    for item in reversed(payload.get("replacement_history") or []):
                        if (isinstance(item, dict) and item.get("type") == "compaction"
                                and isinstance(item.get("text"), str)):
                            candidate = item["text"]
                            break
                summary = candidate.strip()
    except OSError:
        return ""
    return summary[:40000]


def codex_thread_id_from_output(output: str) -> str:
    """Read the session ID emitted by ``codex exec --json``."""
    for line in output.splitlines():
        if '"thread.started"' not in line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "thread.started":
            return str(event.get("thread_id") or "")
    return ""


def _codex_session_mode(state_path: str | None) -> str:
    if not state_path:
        return ""
    try:
        with open(state_path) as state_file:
            value = json.load(state_file).get("codex_session_mode")
        return value if value == "renew_rehydrate" else ""
    except (OSError, ValueError, TypeError, AttributeError):
        return ""


def codex_context_exceeds_cap(cwd: str, max_mb=None, *, home=None,
                              session_id: str = "") -> tuple:
    """Is the rollout a codex resume would replay past the cap (#260 review)?

    Mirrors the agy and claude pairs so all three providers trip the same
    downstream path — a forced fresh context, with nothing on disk deleted.
    """
    cap = CODEX_CONTEXT_MAX_MB if max_mb is None else max_mb
    if session_id:
        # ⛔Measure the session that will ACTUALLY be resumed. The dispatcher
        #   prefers the durable `provider_session_id` over "newest for this
        #   cwd", so measuring the newest could clear an oversized stored
        #   session, or reset a perfectly good one because an unrelated newer
        #   rollout happened to be large (#260 review). The measured file and
        #   the resumed file have to be the same file.
        size, session = codex_session_size_for_id(session_id, home=home), session_id
    else:
        size, session = codex_session_size(cwd, home=home)
    # Codex has no token-window reading here. The rollout-size cap is the
    # explicit fallback signal for deciding whether to resume this session.
    info = {"bytes": size, "conversation_id": session, "cap_mb": cap,
            "provider": "codex", "context_tokens": None,
            "tripped_by": "rollout_size_fallback",
            "reason": "token_unavailable_rollout_size_fallback"}
    if not cap or cap <= 0 or not size:
        return (False, info)
    return (size > cap * 1048576, info)


def _codex_day_dirs(root):
    """Yield codex's day directories newest-first, descending lazily.

    The store is `sessions/YYYY/MM/DD/`. A generator rather than a list so the
    caller can stop after the first directory that satisfies it — which is the
    common case, and the difference between listing three directories and
    walking the entire store.

    Falls back to yielding a level that has no subdirectories, so a flat or
    differently-shaped store still resolves rather than silently returning
    nothing.
    """
    def _subdirs(path):
        try:
            return sorted((d for d in path.iterdir() if d.is_dir()), reverse=True)
        except OSError:
            return []

    years = _subdirs(root)
    if not years:
        yield root
        return
    for year in years:
        months = _subdirs(year)
        if not months:
            yield year
            continue
        for month in months:
            days = _subdirs(month)
            if not days:
                yield month
                continue
            for day in days:
                yield day


def _codex_session_and_path(cwd: str, *, home=None, limit=None) -> tuple:
    """The newest Codex session id recorded for ``cwd``, or ``""``.

    ⛔`codex exec resume --last` is GLOBAL. Codex keys its rollout store by
      date, not by working directory, so "the most recent recorded session" is
      whatever ran last anywhere on the host. Measured 2026-09-04: 9,894
      sessions across many directories, the newest belonging to
      `worktrees/alpha_engine/codex` while this project's newest was two days
      older — so a resume dispatched for agent_crew would have attached
      alpha_engine's provider state while telemetry still reported agent_crew's
      logical context (#262). The task would still have succeeded, which is what
      made it invisible.

      Each rollout's first record is a `session_meta` carrying `cwd` and `id` —
      the per-worktree binding the CLI does not expose directly — and
      `codex exec resume <SESSION_ID>` targets it exactly.
    """
    import json as _json

    budget = CODEX_SESSION_SCAN_LIMIT if limit is None else limit
    try:
        root = _codex_home(home) / "sessions"
        if not root.is_dir() or not cwd:
            return ("", None)
        # ⛔Descend the date hierarchy lazily. `rglob("*")` materialises the
        #   WHOLE store before any budget applies — 9,894 sessions plus their
        #   directories on this host — so an unresolved lookup paid a full-tree
        #   traversal on every dispatch and every post-run capture, with the
        #   read budget bounding only the file reads that followed (review of
        #   PR #266). Filenames embed an ISO timestamp and the tree is
        #   YYYY/MM/DD, so sorting each level descending reaches the newest
        #   sessions after listing three directories.
        # ⛔Read as we descend, and stop at the first match. Collecting the
        #   budget's worth of paths BEFORE reading any of them meant a hit still
        #   walked far enough to gather 400 candidates — so the newest session,
        #   which is usually the first file in the newest directory, cost a
        #   descent through months of history anyway.
        read = 0
        for day in _codex_day_dirs(root):
            for path in sorted(day.glob("rollout-*.jsonl"), reverse=True):
                if read >= budget:
                    return ("", None)
                read += 1
                try:
                    with open(path, errors="replace") as fh:
                        first = fh.readline()
                    meta = (_json.loads(first) or {}).get("payload") or {}
                except Exception:  # noqa: BLE001
                    continue
                if meta.get("cwd") == cwd and meta.get("id"):
                    return (str(meta["id"]), path)
    except Exception:  # noqa: BLE001 — resolution must never break a dispatch
        return ("", None)
    return ("", None)


def _claude_home(home=None):
    return _claude_transcript.claude_home(home)


def claude_task_start_boundary(cwd: str, *, provider_session_id: str = "") -> dict:
    """Return the durable append boundary for a Claude task at dispatch.

    A resumed Claude session is an append-only JSONL file, so its exact byte
    size is the boundary between the prior task and this one. A fresh session
    has no known transcript identity yet; retaining an empty identity makes
    that unobservable state explicit instead of reading an unrelated session.
    """
    if not provider_session_id:
        return {
            "session_id": "",
            "offset": 0,
            "fresh_session_paths": _claude_transcript.claude_session_paths(
                cwd, home=_claude_home()),
        }
    path = _claude_transcript.claude_session_path(
        cwd, home=_claude_home(), session_id=provider_session_id)
    if path is None:
        return {"session_id": provider_session_id, "offset": 0}
    try:
        return {"session_id": path.stem, "offset": path.stat().st_size}
    except OSError:
        return {"session_id": path.stem, "offset": 0}


def claude_session_size(cwd: str, *, home=None) -> tuple:
    """``(bytes, session_id)`` for the Claude Code session bound to ``cwd``.

    Claude Code keys its transcripts by working directory, with `/`, `.` and
    `_` all folded to `-`:

        /home/u/.agent_crew/worktrees/quota-ops/claude
        → ~/.claude/projects/-home-u--agent-crew-worktrees-quota-ops-claude/

    The session `--continue` resumes is the most recently written `.jsonl` in
    that directory. ``(0, "")`` when anything is missing or unreadable —
    sizing must never break a dispatch.
    """
    return _claude_transcript.claude_session_size(cwd, home=_claude_home(home))


def _usage_context_tokens(usage) -> Optional[int]:
    """The window a turn re-read — cached + freshly cached + new input.

    ``None`` when there was nothing to read, ``0`` when the fields are present
    and sum to zero. ⛔The distinction is the whole point of the signature
    (review of PR #285): returning a bare `0` for both let the caller skip a
    genuine zero-token turn and report an OLDER, larger window as current,
    which with a token cap configured forces a context reset on the strength of
    a window that is no longer there.

    ⛔`output_tokens` is excluded, and does not count as "something to read"
      either. It is what the turn produced, not what it re-reads on the next
      one; including it would inflate the number the cap is compared against,
      and treating it as a measurement would make an output-only block look
      like a zero window.
    """
    return _claude_transcript.usage_context_tokens(usage)


def claude_context_tokens(cwd: str, *, home=None) -> tuple:
    """``(tokens, session_id)`` for the window `--continue` would resume (#284).

    Reads the LAST turn that carries a `message.usage` block. That number —
    `cache_read_input_tokens` plus the rest of the input side — is what gets
    re-billed on every subsequent turn, and it is the cost #260's byte cap
    cannot see: quota-ops sat at 601,674 tokens from a 9.33 MB file.

    ⛔Walks backwards from EOF in chunks rather than scanning the file. This
      runs on every dispatch, against stores that reached 365 MB on this host
      (#269); a full scan would move that cost into the dispatch path.

    ⛔``None`` means UNKNOWN — no store, nothing readable, or no usage block in
      the tail. ``0`` means measured and genuinely empty. #288 needs these
      apart: they are different facts, and a cohort that cannot tell an
      unmeasurable session from an empty one is wrong in a way nobody can
      detect afterwards. Sizing still never breaks a dispatch; it just says so
      now instead of returning a number it never took.
    """
    return _claude_transcript.claude_context_tokens(cwd, home=_claude_home(home))


def claude_context_exceeds_cap(cwd: str, max_mb=None, *, home=None,
                               max_tokens=None) -> tuple:
    """Is the Claude Code session `--continue` would resume past the cap (#260)?

    Returns ``(over, info)`` for a forced fresh Claude context, with
    nothing on disk deleted or mutated.
    """
    cap = CLAUDE_CONTEXT_MAX_MB if max_mb is None else max_mb
    token_cap = CLAUDE_CONTEXT_MAX_TOKENS if max_tokens is None else max_tokens
    size, session = claude_session_size(cwd, home=home)
    tokens, _ = claude_context_tokens(cwd, home=home)
    # ⛔The window is recorded whether or not a token cap is set. #284 exists
    #   because nobody could see this number; shipping the cap without the
    #   measurement would leave the same blind spot for whoever has to choose
    #   the threshold.
    info = {"bytes": size, "conversation_id": session, "cap_mb": cap,
            "context_tokens": tokens, "cap_tokens": token_cap,
            "tripped_by": "", "provider": "claude"}
    over_bytes = bool(cap and cap > 0 and size and size > cap * 1048576)
    # `tokens is not None` states the intent; it is NOT load-bearing here, and
    # mutation testing says so — swapping it for truthiness kills no test,
    # because `None` and `0` are both falsy and both correctly mean "not over".
    # Kept because the guard becomes real the moment the comparison gains a
    # lower bound or an `>=`, and because the distinction is the whole point of
    # #288 one line away in `info`. Recorded rather than dressed up as a fix.
    over_tokens = bool(token_cap and token_cap > 0 and tokens is not None
                       and tokens > token_cap)
    if over_bytes:
        info["tripped_by"] = "bytes"
    elif over_tokens:
        info["tripped_by"] = "tokens"
    return (over_bytes or over_tokens, info)


def _agy_home(home=None):
    import pathlib as _p
    return _p.Path(home) if home is not None else _p.Path.home() / ".gemini"


def agy_conversation_size(cwd: str, *, home=None) -> tuple:
    """``(bytes, conversation_id)`` for the agy conversation bound to ``cwd``.

    agy keeps a plain ``{cwd: conversation_id}`` map in
    ``antigravity-cli/cache/last_conversations.json``; that is the join key
    between a worktree and the conversation just created by agy.

    Sums the ``.db`` plus its ``-wal``/``-shm`` siblings. Missing data is an
    empty session; unreadable data raises to the caller.
    """
    import json as _json
    cache = _agy_home(home) / "antigravity-cli" / "cache" / "last_conversations.json"
    if not cache.exists():
        return (0, "")
    conv = (_json.loads(cache.read_text()) or {}).get(cwd) or ""
    if not conv:
        return (0, "")
    d = _agy_home(home) / "antigravity-cli" / "conversations"
    total = 0
    for suffix in ("", "-wal", "-shm"):
        f = d / f"{conv}.db{suffix}"
        if f.exists():
            total += f.stat().st_size
    return (total, conv)


def _cap_gemini_session_size(cwd: str, max_mb: int = 50) -> None:
    """Archive gemini-cli session files larger than ``max_mb`` for ``cwd``.

    Without this, ``gemini -p --resume latest`` will silently re-load a
    multi-hundred-MB session jsonl on every dispatch and blow past gemini's
    1M input-token limit, causing every tester task to fail with
    `DONE (0 turns)` before the agent ever sees the prompt. Once at the cap
    the file is moved to ``chats/_archive/`` (reversible) and gemini starts
    a fresh session on the next launch.
    """
    import pathlib
    try:
        projects_path = pathlib.Path.home() / ".gemini" / "projects.json"
        if not projects_path.exists():
            return
        with open(projects_path) as f:
            projects = json.load(f).get("projects", {})
        cwd_real = os.path.realpath(cwd)
        project_dir = projects.get(cwd) or projects.get(cwd_real)
        if not project_dir:
            return
        chats_dir = pathlib.Path.home() / ".gemini" / "tmp" / project_dir / "chats"
        if not chats_dir.is_dir():
            return
        archive_dir = chats_dir / "_archive"
        threshold = max_mb * 1024 * 1024
        for sess in chats_dir.glob("session-*.jsonl"):
            try:
                size = sess.stat().st_size
            except OSError:
                continue
            if size <= threshold:
                continue
            try:
                archive_dir.mkdir(exist_ok=True)
                sess.rename(archive_dir / sess.name)
                logger.warning(
                    f"_cap_gemini_session_size: archived {sess.name} "
                    f"({size // (1024 * 1024)}MB > {max_mb}MB cap) "
                    f"from {chats_dir}"
                )
            except OSError:
                logger.exception(
                    f"_cap_gemini_session_size: failed to archive {sess}"
                )
    except Exception:
        logger.exception("_cap_gemini_session_size: unexpected error")


def _rotate_log_if_oversized(path: str, max_mb: int, keep: int = 3) -> None:
    """Rotate ``path`` to ``path.1`` (and shift older files up) when it
    exceeds ``max_mb``. Keeps at most ``keep`` numbered rotations on disk;
    the oldest is dropped.

    Cheap to call per dispatch — os.stat is O(1); rotation only fires when
    the threshold is actually crossed (#193). Best-effort: silently skips
    on errors so a rotation hiccup doesn't take down the dispatcher.
    """
    try:
        size = os.path.getsize(path)
    except OSError:
        return
    if size <= max_mb * 1024 * 1024:
        return
    try:
        # Slide path.(keep-1) → drop; path.(keep-2) → path.(keep-1); ...
        oldest = f"{path}.{keep}"
        if os.path.exists(oldest):
            os.remove(oldest)
        for i in range(keep - 1, 0, -1):
            src = f"{path}.{i}"
            dst = f"{path}.{i + 1}"
            if os.path.exists(src):
                os.rename(src, dst)
        os.rename(path, f"{path}.1")
        logger.info(
            "log rotation: %s (%dMB > %dMB cap) → %s.1",
            path, size // (1024 * 1024), max_mb, path,
        )
    except OSError:
        logger.exception("log rotation failed for %s", path)


def _load_worktree_map(state_path: Optional[str]) -> dict[str, str]:
    """Derive {role: worktree_path} from state.json.

    Prefers the explicit ``roles`` list (new schema, supports same agent on
    multiple roles like claude implementer + claude reviewer). Falls back to
    the legacy ``worktrees: {agent: path}`` map with hardcoded role mapping
    when ``roles`` is absent.
    """
    if not state_path or not os.path.exists(state_path):
        logger.warning(f"_load_worktree_map: state_path={state_path!r} missing → worktree_map={{}}")
        return {}
    try:
        with open(state_path) as f:
            state = json.load(f)
        # New schema: ``roles`` stores existing worktrees.  A later explicit
        # provider assignment may re-key those worktrees by provider.
        roles_list = state.get("roles")
        if roles_list:
            by_role = {
                r["role"]: r["worktree"]
                for r in roles_list
                if isinstance(r, dict) and r.get("role") and r.get("worktree")
            }
            mapping, source = effective_role_mapping(state, project=state.get("project", "unknown"))
            if source == EXPLICIT_SOURCE:
                by_agent = {
                    r.get("agent"): r.get("worktree")
                    for r in roles_list
                    if isinstance(r, dict) and r.get("agent") and r.get("worktree")
                }
                worktrees = state.get("worktrees", {})
                if isinstance(worktrees, dict):
                    by_agent.update({agent: path for agent, path in worktrees.items() if agent and path})
                result = {}
                for role, agent in mapping.items():
                    path = by_agent.get(agent) or by_agent.get(pane_provider(agent))
                    if path:
                        result[role] = path
                    elif agent not in (_claude_cloud.CLOUD_PROVIDER_NAME,
                                       _chatgpt_review.PROVIDER_NAME,
                                       _script_tester.SCRIPT_TESTER):
                        # Cloud and script roles need no local worktree.
                        logger.warning(
                            "_load_worktree_map: explicit role %s uses agent %s with no worktree; omitting role",
                            role, agent,
                        )
            else:
                result = {role: path for role, path in by_role.items()
                          if role != "tester" or mapping["tester"] != _script_tester.SCRIPT_TESTER}
            logger.info(f"_load_worktree_map: state_path={state_path!r} (roles) → worktree_map={result}")
            return result
        # Legacy schema: agent-keyed worktrees + default role mapping.
        worktrees = state.get("worktrees", {})
        if not isinstance(worktrees, dict):
            worktrees = {}
        result = {}
        mapping, source = effective_role_mapping(state, project=state.get("project", "unknown"))
        if source == EXPLICIT_SOURCE:
            for role, agent in mapping.items():
                path = worktrees.get(agent) or worktrees.get(pane_provider(agent))
                if path:
                    result[role] = path
                elif agent not in (_claude_cloud.CLOUD_PROVIDER_NAME,
                                   _chatgpt_review.PROVIDER_NAME,
                                   _script_tester.SCRIPT_TESTER):
                    logger.warning(
                        "_load_worktree_map: explicit role %s uses agent %s with no worktree; omitting role",
                        role, agent,
                    )
        else:
            for agent, path in worktrees.items():
                try:
                    role = resolve_agent_role(agent)
                except RoleResolutionError:
                    continue
                if role and path and not (role == "tester" and
                                          mapping["tester"] == _script_tester.SCRIPT_TESTER):
                    result[role] = path
        logger.info(f"_load_worktree_map: state_path={state_path!r} (legacy) → worktree_map={result}")
        return result
    except Exception:
        logger.exception("_load_worktree_map: failed to read state.json")
        return {}


def _load_discuss_worktrees(state_path: Optional[str]) -> dict[str, str]:
    """Resolve each provider's own checkout, independent of role assignment."""
    if not state_path or not os.path.exists(state_path):
        return {}
    try:
        with open(state_path) as file:
            state = json.load(file)
        worktrees = state.get("worktrees") or {}
        result = {agent: path for agent, path in worktrees.items()
                  if isinstance(agent, str) and isinstance(path, str) and path}
        by_agent: dict[str, set[str]] = {}
        for entry in state.get("roles") or []:
            if isinstance(entry, dict) and entry.get("agent") and entry.get("worktree"):
                by_agent.setdefault(entry["agent"], set()).add(entry["worktree"])
        for agent, paths in by_agent.items():
            if agent not in result and len(paths) == 1:
                result[agent] = next(iter(paths))
        return result
    except (OSError, ValueError, AttributeError, TypeError):
        logger.exception("_load_discuss_worktrees: failed to read %s", state_path)
        return {}


def _load_role_to_agent_with_source(state_path: Optional[str]) -> tuple[dict[str, str], str]:
    """Load the effective provider-neutral mapping and its source label."""
    if not state_path:
        return effective_role_mapping(None)
    load_fallback_chains(state_path)
    try:
        with open(state_path) as f:
            state = json.load(f)
        return effective_role_mapping(state, project=state.get("project", "unknown"))
    except RoleResolutionError:
        raise
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise RoleResolutionError("unreadable_state", str(state_path)) from exc


def _load_role_to_agent(state_path: Optional[str]) -> dict[str, str]:
    """Load the effective mapping, retaining the older helper shape."""
    return _load_role_to_agent_with_source(state_path)[0]


#: Foreground commands that indicate an old pane claim has exited.
_DEAD_PANE_COMMANDS = {"bash", "sh", "zsh", "fish", "dash"}


def _pane_liveness(pane_id: str) -> str:
    """``alive`` | ``dead`` | ``unknown`` for the process in ``pane_id`` (#231).

    Silence is not death. A pane running a full test suite produces no
    capture changes for minutes; process liveness is used only when expiring
    a pre-existing dispatcher claim with an associated pane.
    Conservative by design — anything that is not a shell counts as alive,
    because a wrong "dead" verdict costs real work.
    """
    try:
        r = subprocess.run(
            ["tmux", "display-message", "-t", pane_id, "-p",
             "#{pane_current_command}"],
            capture_output=True, text=True, timeout=3,
        )
    except Exception:
        return "unknown"
    if r.returncode != 0:
        return "unknown"
    cmd = r.stdout.strip()
    if not cmd:
        return "unknown"
    return "dead" if cmd in _DEAD_PANE_COMMANDS else "alive"




def _roles_for_agent(agent: str, role_to_agent=None) -> list:
    """Every role the live configuration assigns to ``agent`` (#292/#299).

    One lookup, shared by the worktree resolver and the auto-clear event.
    ⛔Two copies of "which role is this agent" would drift, and the drift would
      be invisible until one of them described a deployment that does not
      exist — which is exactly how both of these got the static default wrong.
    """
    mapping = default_role_mapping() if role_to_agent is None else role_to_agent
    return [r for r, a in mapping.items() if a == agent]


def _agent_role(agent: str, role_to_agent=None) -> str:
    """The single role ``agent`` holds, or ``""`` (#299).

    ⛔Ambiguity is reported as absence, not resolved by picking one. When a
      provider holds several roles there is no single answer, and naming one in
      an audit record would be a guess dressed as a fact. The worktree resolver
      makes the same call for the same reason.
    """
    roles = _roles_for_agent(agent, role_to_agent)
    return roles[0] if len(roles) == 1 else ""


def _agent_worktree(worktree_map, agent: str, role: str = "",
                    *, role_to_agent=None) -> str:
    """The worktree ``agent`` actually works in, or ``""`` (#292 review).

    ``worktree_map`` is keyed by role in role-based mode and by agent
    otherwise, so both spellings are handled — but only ever for THIS agent.

    ⛔Resolved through the LIVE ``role_to_agent`` mapping, not a static default.
      state.json supports custom assignments and the same provider on several
      roles, and the first version used the hardcoded
      `{claude: implementer, ...}` — so `(map, "claude", "reviewer")` returned
      the IMPLEMENTER worktree and the `role` argument did nothing. A configured
      Claude reviewer was therefore sized by the implementer's transcript and
      could be `/clear`ed on it (round-2 review of PR #293).

    ⛔Role identity is preserved when one provider holds several roles: the
      target role wins if the agent actually holds it. When it does not — an
      `agent_override` pointing at a provider whose roles are all different —
      a single role is unambiguous and used, but several is not, and the answer
      is ``""``. Guessing between two worktrees is how this whole class of bug
      arises; unknown reads downstream as "do not clear".

    ⛔Never falls back to the task's own role worktree either. With
      `agent_override` the pane belongs to one provider while
      `worktree_map[role]` belongs to another, and handing back the role's
      worktree would measure a directory the target agent does not own.
    """
    if not worktree_map or not agent:
        return ""
    direct = worktree_map.get(agent)
    if direct:
        return direct
    pane_key = pane_provider(agent)
    if pane_key and worktree_map.get(pane_key):
        return worktree_map[pane_key]
    roles = _roles_for_agent(agent, role_to_agent)
    if role and role in roles and worktree_map.get(role):
        return worktree_map[role]
    if len(roles) == 1 and worktree_map.get(roles[0]):
        return worktree_map[roles[0]]
    return ""










# Per-task-type guard prefixes inserted at the top of the description we
# push to agents (Issue #110 phase 4-b). The task description is the
# message the agent's LLM reads first, so a clear directive here cuts
# off the "I'm a project developer, I'll just modify code" failure mode
# that hit alpha_engine #801–#805 even when the system prompt would
# have told the agent otherwise.
_TASK_TYPE_GUARDS: dict[str, str] = {
    "review": (
        "[REVIEW ONLY — do NOT modify or push code. Read the PR diff via "
        "`gh pr diff <pr_number>`, evaluate against the 3-layer checklist, "
        "and report verdict via `submit_result`.]"
    ),
    "test": (
        "[VERIFY ONLY — do NOT modify code, do NOT push, do NOT open or "
        "force-push a PR. Run the test suite in a clean checkout against "
        "the implementer's PR head and report pass/fail via `submit_result`.]"
    ),
}


def _guard_description(task: TaskRequest) -> str:
    """Prepend the task-type guard prefix to ``task.description`` if any.

    Implement and discuss tasks are returned unchanged. Review/test get
    a hard-coded prefix block — short, all-caps, in the language the
    agent's LLM is most likely to anchor on. Idempotent: if the
    description already starts with the guard, no double-prefix.
    """
    guard = _TASK_TYPE_GUARDS.get(task.task_type)
    if not guard:
        return task.description
    if task.description.startswith(guard):
        return task.description
    return f"{guard}\n\n{task.description}"


def _adr001_project(crew_project: str) -> str:
    """Resolve operator-declared crew to ADR-001 project aliases."""
    raw = os.getenv("AGENT_CREW_MEMORY_PROJECT_ALIASES", "").strip()
    if not raw:
        return crew_project
    try:
        aliases = json.loads(raw)
    except (TypeError, ValueError):
        logger.warning("AGENT_CREW_MEMORY_PROJECT_ALIASES is not valid JSON")
        return crew_project
    if not isinstance(aliases, dict):
        logger.warning("AGENT_CREW_MEMORY_PROJECT_ALIASES must be an object")
        return crew_project
    exact = aliases.get(crew_project)
    if isinstance(exact, str) and exact:
        return exact
    for prefix, target in aliases.items():
        if (isinstance(prefix, str) and prefix.endswith("*")
                and crew_project.startswith(prefix[:-1])
                and isinstance(target, str) and target):
            return target
    return crew_project


def _format_task_message(task: TaskRequest, port: int,
                         nonce: Optional[str] = None, *, project: str = "") -> str:
    """The block a worker receives — and, when one was minted, its dispatch nonce.

    ADR P4/§2.2: the nonce is single-use, presented once at ``/start`` for a
    go/no-go and once with the result under ``executor_binding``. Handing it to
    the worker is what makes EXECUTE_START and RESULT *gates* rather than
    helpers: ``record_dispatch`` minted one from the first day of step 2c, every
    caller dropped it on the floor, and so under ``enforce`` every result was
    refused for ``NONCE_MISSING`` while under ``shadow`` the gate recorded a
    proof nobody had presented (codex cross-repo review of ``8993bdb``, P1 #2).

    ``nonce=None`` reproduces the pre-2b block byte for byte. That is the honest
    shape for a task with no receipt, and for a runtime whose engine minted
    nothing: a block that told the worker to present a nonce it was never given
    would just move the lie one hop downstream.
    """
    ctx = json.dumps(task.context, ensure_ascii=False)
    identity_header = f"-H 'X-Agent-Crew-Project: {project}' " if project else ""
    description = _guard_description(task)
    commit_contract = (
        task.task_type == "implement"
        and (task.context or {}).get("artifact_kind") in (None, "", "commit")
    )
    result_body = (f"{{\"task_id\":\"{task.task_id}\",\"status\":\"completed\","
                   f"\"summary\":\"...\",\"findings\":[]")
    if commit_contract:
        result_body += (',"branch":"<branch-name>",'
                        '"commit":"<full-commit-sha>","pr_number":null')
    start_step = ""
    if nonce:
        result_body += f',"executor_binding":{{"nonce":"{nonce}"}}'
        start_step = (
            f"FIRST, before any work, ask for the go/no-go — the nonce is single-use "
            f"and this call spends it:\n"
            f"curl -s -X POST http://127.0.0.1:{port}/tasks/{task.task_id}/start "
            f"{identity_header}"
            f"-H 'Content-Type: application/json' "
            f"-d '{{\"nonce\":\"{nonce}\"}}'\n"
            f"It answers {{\"go\": true|false}}. Decide ONLY on the go field. "
            f"go:true means start the work, even if outcome/reason show BLOCK with "
            f"enforced:false (shadow observation). On go:false, STOP.\n"
        )
    result_body += "}"
    result_instruction = (
        "Do the work described above, then POST result:\n"
        "implement results without branch+commit (or pr_number) are held as "
        "no_artifact; resend with them\n"
        if commit_contract else
        "Do the work described above, then POST result: "
    )
    if task.task_type == "discuss":
        # #1025: worktree files are wiped before the next dispatch.
        result_instruction = (
            "Put the full answer in findings; worktree files are not kept.\n"
            + result_instruction)
    return (
        f"=== AGENT_CREW TASK ===\n"
        f"task_id: {task.task_id}\n"
        f"task_type: {task.task_type}\n"
        f"branch: {task.branch}\n"
        f"priority: {task.priority}\n"
        + (f"dispatch_nonce: {nonce}\n" if nonce else "")
        + f"context: {ctx}\n"
        f"description: {description}\n"
        f"=== END TASK ===\n"
        + start_step
        + result_instruction
        + f"curl -s -X POST http://127.0.0.1:{port}/tasks/{task.task_id}/result "
        f"{identity_header}"
        f"-H 'Content-Type: application/json' "
        f"-d '{result_body}'"
    )


def worker_environment(server_env, worktree: str) -> dict[str, str]:
    """Build a provider environment without server-only memory controls.

    The server may capture into a live shadow DB, but a worker running pytest
    must not pass that DB path to its own in-test server (#430).
    """
    claude_session_keys = {
        "CLAUDECODE", "CLAUDE_CODE_CHILD_SESSION", "CLAUDE_CODE_ENTRYPOINT",
        "CLAUDE_CODE_EXECPATH", "CLAUDE_CODE_MESSAGING_SOCKET",
        "CLAUDE_CODE_MESSAGING_TOKEN", "CLAUDE_CODE_SESSION_ATTENDED",
        "CLAUDE_CODE_SESSION_ID", "CLAUDE_PID", "CLAUDE_SESSION_NAME",
    }
    child = {
        key: value for key, value in server_env.items()
        if not key.startswith(("AGENT_CREW_SHADOW_MEMORY_", "AGENT_CREW_ADR001_"))
        and key not in ({"PYTHONPATH", "PYTHONHOME"} | claude_session_keys)
    }
    child["TELEGRAM_STATE_DIR"] = os.path.join(worktree, ".telegram")
    return child


_LINEAGE_TASK_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,255}\Z")
# Fixed terminal reason codes written by the dispatcher, cloud worker, script
# tester, and artifact gate. Dynamic provider messages and exit codes are other.
_LINEAGE_REASON_CODES = frozenset({
    "agent_failed", "capacity", "config_error", "provider_limit", "timeout",
    "test_failure", "transient", "no_artifact", "watchdog_timeout",
    "watchdog_script_test_timeout", "orphan_lease_expired",
    "worktree_prep_refused", "worktree_unhealthy", "prep_fetch_failed",
    "pr_head_unresolved",
    "worktree_base_unresolved", "prepared_base_not_recorded",
    "wip_restore_conflict", "missing_role_protocol", "no_worktree",
    "pane_target_unresolvable", "pane_not_owned", "dispatch_exception",
    "dispatcher_exception", "script_test_exception", "transient_max_retries",
    "transient_requeue_failed", "stdin_closed_before_write", "prompt_too_large_for_argv",
    "provider_capacity_requeue_failed", "codex_quota_park_failed",
    "provider_error", "provider_test_not_run", "no_result_submitted",
    "cloud_submit_timeout", "cloud_launch_interactive_prompt",
    "codex_quota_exhausted", "script_test_timeout",
    "script_test_merge_conflict", "host_suite_contended",
    "script_test_rerun_unjudged", "script_test_new_failures", "script_test_ci_red",
    "ci_infra_unavailable", "script_test_ci_infra_unavailable",
    "cascade_enqueue_failed",
    "guard_unavailable",
    "test_stage_lock_unavailable",
    "context_probe_unavailable",
})


def _lineage_end_detail(*, task_id, lineage_head, task_type, status,
                        pr_number, issue, reason, provider_not_run: bool, repo=None,
                        rebase_source=None, replacement=None) -> str:
    """Render the sole allowlist of values permitted in a lineage-end notice."""
    def valid_id(value) -> str:
        # An unsupported identity must not alias a real task named "invalid".
        # Empty typed fields remain non-binding in the coordinator consumer.
        return value if isinstance(value, str) and _LINEAGE_TASK_ID_RE.fullmatch(value) else ""

    pr = normalize_pr_number(pr_number)
    repo = (repo if isinstance(repo, str)
            and re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) else "")
    issue_number = issue if isinstance(issue, int) and not isinstance(issue, bool) and issue > 0 else None
    reason_code = ("none" if reason in (None, "") else
                   reason if isinstance(reason, str) and reason in _LINEAGE_REASON_CODES
                   else "other")
    change = ""
    if rebase_source != replacement and all(
            isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{40}", sha)
            for sha in (rebase_source, replacement)):
        change = f"head_replaced={rebase_source}->{replacement} reviewed=false "
        if status in ("failed", "needs_human"):
            change += "restored=true "
    return (f"task_id={valid_id(task_id)} repo={repo} {change}lineage_head={valid_id(lineage_head)} "
            f"task_type={task_type if task_type in {'implement', 'review', 'test', 'discuss'} else 'invalid'} "
            f"status={status if status in {'completed', 'needs_human', 'failed', 'cancelled'} else 'invalid'} "
            f"pr_number={pr or ''} issue={issue_number or ''} "
            f"reason_code={reason_code} "
            f"test_not_run_provider={str(bool(provider_not_run)).lower()}")


def _lineage_end_task_detail(queue: TaskQueue, task, *, retry_kind=None) -> str:
    """Render the shared allowlisted lineage-end routing payload."""
    task_id = task.task_id
    ctx = task.context if isinstance(task.context, dict) else {}
    root = str(ctx.get("lineage_root_task_id") or task_id)
    root_task = queue.get_eligible_task(root) if root != task_id else task
    if root == task_id:
        seen = {task_id}
        current = task
        while True:
            parent_id = (current.context or {}).get("prev_task_id")
            if not isinstance(parent_id, str) or parent_id in seen:
                break
            parent = queue.get_eligible_task(parent_id)
            if parent is None:
                root = parent_id
                break
            seen.add(parent_id)
            root = parent_id
            current = parent
        root_task = current
    info = task.error_info if isinstance(task.error_info, dict) else {}
    root_ctx = (root_task.context if root_task is not None
                and isinstance(root_task.context, dict) else {})
    provider_not_run = (task.task_type == "test" and task.status == "failed"
                        and info.get("final")
                        and handle_test_result(TaskResult(
                            task_id=task_id, status="failed", summary=task.summary,
                            error_info=info)) == "not_run")
    issue = (ctx.get("issue") or ctx.get("issue_number")
             or root_ctx.get("issue") or root_ctx.get("issue_number") or "")
    source = replacement = None
    if declared_artifact_kind(task) == "rebase":
        source = ctx.get("rebase_source_sha") or ctx.get("worktree_base_sha")
        replacement = (ctx.get(RESULT_COMMIT_CONTEXT_KEY) if task.status == "completed"
                       else ctx.get("rebase_restored_from"))
    return _lineage_end_detail(
        task_id=task_id, lineage_head=root, task_type=task.task_type,
        rebase_source=source, replacement=replacement,
        status=task.status, pr_number=task.pr_number or ctx.get("pr_number"),
        repo=ctx.get("repo") or root_ctx.get("repo"),
        issue=issue, reason=("cascade_enqueue_failed" if retry_kind is not None
                            and retry_kind.startswith("lineage_end:cascade_enqueue_failed:")
                            else info.get("reason")), provider_not_run=provider_not_run)


def notify_lineage_end(queue: TaskQueue, task_id: str, *,
                       continuation: bool = False, notify_fn=None, retry_kind=None) -> None:
    """Notify once after the cascade has had its chance to create a successor."""
    if continuation:
        return
    task = queue.get_task(task_id, compact=True)
    if task is None or task.status not in ("completed", "needs_human", "failed", "cancelled"):
        return
    ctx = task.context if isinstance(task.context, dict) else {}
    # #914 already claimed a durable notice for this refused successor.
    # Sending lineage_end as well would wake the coordinator twice for one end.
    # A historical refusal remains admission evidence, but does not describe
    # a different failure after an authorized resume. Old rows have no outcome.
    outcome = ctx.get("cascade_outcome", ctx.get("lineage_terminal_reason"))
    if retry_kind is not None and retry_kind.startswith("lineage_end:"):
        outcome = retry_kind[len("lineage_end:"):]
    if retry_kind is None and str(outcome or "").startswith("successor_refused:"):
        return
    kind = (f"lineage_end:{outcome}" if isinstance(outcome, str)
            and outcome.startswith("cascade_enqueue_failed:") else "lineage_end")
    # A normal continuation needs no end notice. An unresolved decision
    # still needs its own wake, even if a successor was already inserted.
    if (retry_kind is None and queue.has_successor(task_id)
            and not _notice_policy.requires_lineage_wake(queue, task, kind)):
        return
    detail = _lineage_end_task_detail(queue, task, retry_kind=retry_kind)
    if retry_kind is not None:
        _coordinator_notice_once(queue, task_id, retry_kind, detail, notify_fn)
    else:
        coordinator_notice_once(queue, task_id, kind, detail, notify_fn)


def _task_context_default_branch(repo: str) -> str:
    """Resolve the named repository's default for public task admission."""
    from agent_crew.pipeline import _repo_default_branch
    return _repo_default_branch(repo)


def _task_context_open_pr(branch: str, repo: str) -> Optional[int]:
    """Look up an open PR by branch; errors stay distinct from no open PR."""
    result = subprocess.run(
        ["gh", "pr", "list", "--repo", repo, "--head", branch,
         "--state", "open", "--json", "number", "--limit", "1"],
        capture_output=True, text=True, timeout=10,
    )
    if result.returncode != 0:
        raise RuntimeError("open PR lookup failed")
    rows = json.loads(result.stdout or "[]")
    return int(rows[0]["number"]) if rows else None


async def _memory_ingest_loop(
    storage,
    *,
    idle_interval: float,
    backfill_max_duty: float,
    backfill_max_sleep: float,
    clock: Optional[Callable[[], float]] = None,
    sleep: Optional[Callable[[float], object]] = None,
    maintain_kwargs: Optional[dict] = None,
    max_ticks: Optional[int] = None,
    on_tick: Optional[Callable[[int, dict], None]] = None,
) -> None:
    """Poll live-change checks at idle_interval while duty-pacing bulk catch-up (#1431)."""
    now_fn = clock or (
        storage._budget_clock().clock if hasattr(storage, "_budget_clock") else time.monotonic
    )
    sleep_fn = sleep or asyncio.sleep
    extra_kwargs = dict(maintain_kwargs or {})
    next_bulk_at = 0.0
    error_backoff = 0.0
    ticks = 0
    while max_ticks is None or ticks < max_ticks:
        ticks += 1
        allow_bulk = now_fn() >= next_bulk_at
        result: dict = {}
        try:
            started = now_fn()
            result = await asyncio.to_thread(
                storage.maintain_vectors,
                allow_bulk=allow_bulk,
                **extra_kwargs,
            )
            finished = now_fn()
            elapsed = max(0.0, finished - started)
            action = result.get("action")
            status = result.get("status", "")
            if action == "backoff" or status in ("LOCKED", "STAGING_FULL"):
                error_backoff = (
                    idle_interval
                    if error_backoff <= 0.0
                    else min(backfill_max_sleep, error_backoff * 2.0)
                )
                next_bulk_at = max(next_bulk_at, finished + error_backoff)
            elif result.get("bulk_worked"):
                error_backoff = 0.0
                paced = elapsed * (1.0 - backfill_max_duty) / backfill_max_duty
                cooldown = min(backfill_max_sleep, max(idle_interval, paced))
                next_bulk_at = finished + cooldown
            elif result.get("worked") and result.get("in_progress"):
                error_backoff = 0.0
                paced = elapsed * (1.0 - backfill_max_duty) / backfill_max_duty
                cooldown = min(backfill_max_sleep, max(idle_interval, paced))
                next_bulk_at = max(next_bulk_at, finished + cooldown)
            elif not result.get("in_progress"):
                error_backoff = 0.0
                next_bulk_at = 0.0
        except (OSError, ValueError, sqlite3.Error):
            logger.exception("hybrid memory maintenance failed")
            error_backoff = (
                idle_interval
                if error_backoff <= 0.0
                else min(backfill_max_sleep, error_backoff * 2.0)
            )
            next_bulk_at = now_fn() + error_backoff
        if on_tick is not None:
            on_tick(ticks, result)
        if max_ticks is not None and ticks >= max_ticks:
            break
        await sleep_fn(idle_interval)


class _CrewApp(FastAPI):
    """Observe the wire response outside Starlette's error and validation handlers."""

    def __init__(self, db_path: str, **kwargs):
        super().__init__(**kwargs)
        self._refusals = RefusalLog(db_path)

    async def __call__(self, scope, receive, send) -> None:
        if (scope["type"] != "http" or scope["method"] != "POST"
                or scope["path"] not in ("/tasks", "/work-intents/admit")
                or os.getenv("AGENT_CREW_REFUSAL_LOG") == "0"):
            return await super().__call__(scope, receive, send)

        # Keep references to the wire chunks. Only a refusal needs a second decode.
        request, response = [], []
        status = None

        async def observe_request():
            message = await receive()
            if message["type"] == "http.request":
                request.append(message.get("body", b""))
            return message

        async def observe_response(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            elif message["type"] == "http.response.body" and status != 201:
                response.append(message.get("body", b""))
                if not message.get("more_body", False):
                    try:
                        await asyncio.to_thread(self._refusals.record, scope["path"], status,
                                                request, response)
                    except Exception as exc:
                        logger.warning("could not write admission refusal log (%s)", type(exc).__name__)
            await send(message)

        await super().__call__(scope, observe_request, observe_response)


def create_app(
    db_path: str,
    pane_map: Optional[dict] = None,
    port: int = 0,
    push_fn: Optional[Callable[[str, str], None]] = None,
    project: Optional[str] = None,
    pane_busy_fn: Optional[Callable[[str], bool]] = None,
    pane_liveness_fn=None,
    alive_timeout_multiplier: Optional[float] = None,
    watchdog_interval: Optional[float] = None,
    reminder_seconds: Optional[float] = None,
    timeout_seconds: Optional[float] = None,
    watchdog_disabled: Optional[bool] = None,
    anomaly_interval: Optional[float] = None,
    anomaly_disabled: Optional[bool] = None,
    state_path: Optional[str] = None,
    fallback_disabled: Optional[bool] = None,
    worktree_map: Optional[dict] = None,
    memory_provider: Optional[MemoryProvider] = None,
    shadow_memory_enabled: Optional[bool] = None,
    shadow_memory_timeout_seconds: Optional[float] = None,
    identity_required: Optional[bool] = None,
    coordinator_notify_fn: Optional[Callable[[str], bool | DeliveryOutcome]] = None,
) -> FastAPI:
    """
    pane_map is retained for monitoring older pane claims during upgrade.
    port: the HTTP port the server is listening on (embedded in task push messages so
    agents know where to POST results). Defaults to 0 (messages will say port 0).
    project: optional project name used to guard against cross-project review routing.
    pane_busy_fn: optional probe for older pane claims during upgrade.
    watchdog_interval: seconds between watchdog ticks. Falls back to env
        ``AGENT_CREW_WATCHDOG_INTERVAL`` then 30s.
    reminder_seconds: idle threshold (seconds) before pushing a reminder.
        Falls back to env ``AGENT_CREW_REMINDER_SECONDS`` then 300s.
    timeout_seconds: idle threshold (seconds) before auto-failing the task.
        Falls back to env ``AGENT_CREW_TIMEOUT_SECONDS`` then 900s.
    watchdog_disabled: skip the background loop entirely (tests). Falls back
        to env ``AGENT_CREW_WATCHDOG_DISABLED``.
    anomaly_interval: seconds between wrong-repo anomaly sweeps (Issue #80).
        Falls back to env ``AGENT_CREW_ANOMALY_INTERVAL`` then 600s.
    anomaly_disabled: skip the anomaly sweep entirely. Falls back to
        ``AGENT_CREW_ANOMALY_DISABLED`` (or auto-disabled when no
        ``AGENT_CREW_GH_USERNAME`` is configured).
    state_path: path to the per-project state.json — used by the anomaly
        sweep to auto-detect the expected repo allow-list.
    worktree_map: {role: worktree_path} — when provided the server prepares
        each worktree (fetch + branch checkout) before dispatching a task to
        it. Falls back to _load_worktree_map(state_path) if omitted.
    memory_provider: optional project-local historical-memory provider. Its
        retrieval is shadow telemetry only and can never alter dispatch. When
        omitted, AGENT_CREW_SHADOW_MEMORY_DB selects an existing SQLite memory
        file; an absent or unusable file falls back to NullMemoryProvider.
    shadow_memory_enabled: explicit opt-in for shadow retrieval. Disabled by
        default, so even an injected provider receives zero calls until enabled.
    coordinator_notify_fn: boolean notice callback. For conflict refusals it
        may also return DeliveryOutcome. Only an explicit NOT_SENT proves the
        callback did not write the message and permits retry.
    """
    logger.info("Context Pack effective enabled=%s (AGENT_CREW_CONTEXT_PACK=%r)",
                _cpack.enabled(), os.environ.get("AGENT_CREW_CONTEXT_PACK"))
    if identity_required is None:
        identity_required = bool(os.getenv("AGENT_CREW_PROJECT"))
    _codex_cap_mb = _codex_context_cap_mb(state_path)
    _codex_mode = _codex_session_mode(state_path)
    logger.info("Codex context cap effective=%s MB", _codex_cap_mb)
    if memory_enabled():
        # Live ADR-001 dispatch reads SQLiteMemoryStorage directly below.
        # Do not also install the legacy RuntimeMemoryProvider shadow seam.
        _memory_provider = memory_provider or NullMemoryProvider()
    elif memory_provider is not None:
        _memory_provider = memory_provider
    else:
        shadow_db = os.getenv("AGENT_CREW_SHADOW_MEMORY_DB", "").strip()
        if shadow_db and os.path.isfile(os.path.expanduser(shadow_db)):
            from agent_crew.memory_runtime import RuntimeMemoryProvider
            try:
                _memory_provider = RuntimeMemoryProvider(
                    SQLiteMemoryStorage(os.path.expanduser(shadow_db)))
            except (OSError, ValueError, sqlite3.Error) as exc:
                logger.warning("AGENT_CREW_SHADOW_MEMORY_DB is unusable: %s", exc)
                _memory_provider = NullMemoryProvider()
        else:
            if shadow_db:
                logger.warning("AGENT_CREW_SHADOW_MEMORY_DB does not name an existing file: %s", shadow_db)
            _memory_provider = NullMemoryProvider()
    _ranked_memory = None
    _ranked_startup_fallback_count = 0
    memory_db = (os.getenv("AGENT_CREW_MEMORY_DB") or
                 os.getenv("AGENT_CREW_SHADOW_MEMORY_DB") or "").strip()
    if os.getenv("AGENT_CREW_MEMORY_BACKEND", "").strip().lower() == "hybrid":
        from agent_crew.memory_hybrid import HybridMemoryStorage, StorageRole, backup_daily
        if memory_db and os.path.isfile(os.path.expanduser(memory_db)):
            try:
                _ranked_memory = HybridMemoryStorage(os.path.expanduser(memory_db), role=StorageRole.SERVING)
            except (OSError, ValueError, sqlite3.Error) as exc:
                logger.warning("hybrid memory unavailable: %s", exc)
                _ranked_startup_fallback_count += 1

    def _ranked_timeout_response(scope, marker, response_state):
        """Return only effective head rows when the ranked worker times out."""
        _ranked_memory._record_fallback(marker)
        with _ranked_memory._vector_pin(_ranked_memory._budget_clock().clock() + .001) as pin:
            vector_denial = _ranked_memory._denial(pin)
        # The storage wrapper reserves time for a bounded effectiveness rejoin.
        # Once the HTTP deadline expires, never start another SQLite operation.
        snapshot = response_state.get('head_fallback')
        rows, verification, standing_trimmed = (json.loads(snapshot) if snapshot is not None
                                                else ([], 'unverified', 0))
        rendered = json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()
        return {"contract": "v6", "status": "PARTIAL", "reason": "deadline",
                "as_of": None, "omitted": [], "standing_overflow": [],
                "head": rows, "middle": [], "mode": "fallback",
                "head_verification": verification,
                "vector_unavailable": vector_denial or response_state.get("vector_unavailable") or "VECTOR_BUDGET_EXCEEDED",
                "vector_used": False,
                "pending_vectors": response_state.get("pending", 0),
                "latency_ms": 300.0, "trimmed_bytes": 0,
                "standing_trimmed": standing_trimmed,
                "model_id": _ranked_memory.model_id,
                "head_hash": hashlib.sha256(rendered).hexdigest(),
                "head_bytes": len(rendered), "superseded_served": 0}
    if shadow_memory_enabled is None:
        shadow_memory_enabled = os.getenv("AGENT_CREW_SHADOW_MEMORY_ENABLED", "").lower() in (
            "1", "true", "yes",
        )
    if shadow_memory_timeout_seconds is None:
        try:
            shadow_memory_timeout_seconds = float(
                os.getenv("AGENT_CREW_SHADOW_MEMORY_TIMEOUT_SECONDS",
                          str(SHADOW_MEMORY_DEFAULT_TIMEOUT_SECONDS)))
        except ValueError:
            shadow_memory_timeout_seconds = SHADOW_MEMORY_DEFAULT_TIMEOUT_SECONDS

    _state_worktree_map = worktree_map is None
    if worktree_map is None:
        worktree_map = _load_worktree_map(state_path) if not _WORKTREE_SYNC_DISABLED else {}
    if watchdog_interval is None:
        watchdog_interval = float(os.getenv("AGENT_CREW_WATCHDOG_INTERVAL", "30"))
    if reminder_seconds is None:
        reminder_seconds = float(os.getenv("AGENT_CREW_REMINDER_SECONDS", "300"))
    if timeout_seconds is None:
        timeout_seconds = float(os.getenv("AGENT_CREW_TIMEOUT_SECONDS", "900"))
    if pane_liveness_fn is None:
        pane_liveness_fn = _pane_liveness
    if alive_timeout_multiplier is None:
        # #231: how much longer a *demonstrably running* agent may stay quiet
        # before the watchdog reaps it. A leash, not an exemption — this
        # watchdog is the only bound on a pane-based task.
        alive_timeout_multiplier = float(
            os.getenv("AGENT_CREW_ALIVE_TIMEOUT_MULTIPLIER", "3")
        )
    if watchdog_disabled is None:
        watchdog_disabled = os.getenv("AGENT_CREW_WATCHDOG_DISABLED", "").lower() in (
            "1", "true", "yes",
        )
    if anomaly_interval is None:
        anomaly_interval = float(os.getenv("AGENT_CREW_ANOMALY_INTERVAL", "600"))
    if anomaly_disabled is None:
        anomaly_disabled = os.getenv("AGENT_CREW_ANOMALY_DISABLED", "").lower() in (
            "1", "true", "yes",
        )
    if fallback_disabled is None:
        fallback_disabled = os.getenv("AGENT_CREW_FALLBACK_DISABLED", "").lower() in (
            "1", "true", "yes",
        )

    # Keep the legacy delivery setting for HTTP pull compatibility. Task
    # delivery itself is owned by the dispatcher and MCP claim paths.
    _delivery_raw = os.getenv("AGENT_CREW_DELIVERY", "both").strip().lower()
    if _delivery_raw not in ("push", "mcp", "both"):
        _delivery_raw = "both"
    _push_enabled = _delivery_raw in ("push", "both")

    _dispatcher_enabled = os.getenv("AGENT_CREW_DISPATCHER", "0").lower() not in ("0", "false", "no")
    # Only dispatcher subprocesses live here.  Pane workers cannot be killed
    # by PID safely, so cancellation still revokes their authorization first.
    #
    # Values are either a spawned process (what a test injects directly) or a
    # `_DispatchSlot` reservation for a dispatch whose child does not exist yet.
    _active_dispatch_processes: dict[str, object] = {}
    #: Guards the registry *and* the cancel/spawn handoff it mediates.  Cancel
    #: arrives on a FastAPI threadpool thread while the dispatcher runs on the
    #: event loop, so "look up the process, decide, act" has to be one atomic
    #: step for both of them.  Nothing awaits while holding it.
    _active_dispatch_lock = threading.Lock()
    #: Pending SIGTERM→SIGKILL escalation timers, keyed by task_id.  Kept
    #: addressable so they can be cancelled when the process exits on its own
    #: (and by tests in teardown).  A bare ``threading.Timer`` holding a real
    #: ``os.killpg`` is a live weapon: with a stubbed process whose
    #: ``returncode`` never flips, it fired after the test had torn its
    #: monkeypatching down and signalled whatever the kernel had since
    #: recycled that pid to (review of 720ac76).
    _cancel_kill_timers: dict[str, threading.Timer] = {}
    #: Grace period between SIGTERM and SIGKILL on cancel.  Env-tunable so
    #: tests can drive the escalation without a real two-second sleep.
    _cancel_kill_grace = float(os.getenv("AGENT_CREW_CANCEL_KILL_GRACE", "2.0"))

    def _cancel_pending_kill(task_id: str) -> None:
        """Defuse a scheduled SIGKILL for ``task_id`` (process already gone)."""
        timer = _cancel_kill_timers.pop(task_id, None)
        if timer is not None:
            timer.cancel()

    def _reserve_dispatch_slot(task_id: str) -> "_DispatchSlot":
        """Claim the registry entry for a dispatch that is about to be decided.

        ⛔Must happen BEFORE `record_dispatch` commits.  That commit is what
          makes the attempt visible to a cancel, and the child does not exist
          until several statements later; in that window the DELETE used to find
          `None`, answer `pane_worker_not_killable` and kill nothing, after which
          the dispatcher registered the child and awaited it as a live worker for
          an already-cancelled task (r2 review of 4a49338, finding 2).  With the
          reservation in place the cancel has something to find, and the
          dispatcher's post-spawn re-check under the same lock does the killing.
        """
        slot = _DispatchSlot(task_id)
        with _active_dispatch_lock:
            _active_dispatch_processes[task_id] = slot
        return slot

    def _release_dispatch_slot(task_id: str, slot: "_DispatchSlot") -> None:
        """Drop ``slot`` from the registry — only if it is still the one there,
        so a later dispatch's entry is never popped by an earlier one's cleanup.
        """
        with _active_dispatch_lock:
            if _active_dispatch_processes.get(task_id) is slot:
                _active_dispatch_processes.pop(task_id, None)

    def _drop_unspawned_reservation(task_id: str) -> None:
        """Backstop for the dispatch teardown: a reservation whose child never
        came into existence (prep raised between the reservation and the spawn)
        must not outlive the dispatch, or every later cancel for this task is
        answered `worker_not_spawned_yet` by a slot nobody will ever fill.  A
        spawned process is left alone — the dispatch's own `finally` owns that.
        """
        with _active_dispatch_lock:
            entry = _active_dispatch_processes.get(task_id)
            if isinstance(entry, _DispatchSlot) and entry.proc is None:
                _active_dispatch_processes.pop(task_id, None)

    async def _claim_spawned_child(task_id: str, slot: "_DispatchSlot", proc) -> bool:
        """Publish ``proc`` into its reserved slot and answer: was it already
        cancelled?  True means the child has been stopped (or recorded ORPHANED)
        and the caller must NOT await it as a live worker.

        Both halves of the decision happen under one lock acquisition, so a
        cancel either sees the process (and signals it itself) or sets the flag
        this reads — never neither.  The DB status is re-read as well, because a
        cancel that committed before the slot existed left no flag to see.
        """
        with _active_dispatch_lock:
            slot.proc = proc
            cancelled = slot.cancel_requested
            reason = slot.cancel_reason or _CANCEL_REASON_ATTEMPT
        if not cancelled:
            try:
                cancelled = q().get_task_status(task_id) == "cancelled"
            except Exception:
                logger.exception("dispatch: cancel re-check failed task=%s", task_id)
                cancelled = False
            reason = _CANCEL_REASON_ATTEMPT
        if not cancelled:
            return False
        outcome = _terminate_worker(task_id, proc)
        logger.warning("dispatch: task=%s was cancelled during handoff — worker %s pid=%s",
                       task_id, outcome, getattr(proc, "pid", None))
        if outcome in ("sigterm_sent", "already_exited"):
            # Reaping, not awaiting a live worker: no result, timeout or failure
            # handling runs off this wait.  It outlasts the SIGKILL escalation on
            # purpose, so the only way past it is a child that survived SIGKILL —
            # which is then honestly recorded as ORPHANED rather than forgotten.
            with contextlib.suppress(Exception):
                await asyncio.wait_for(proc.wait(), timeout=_cancel_kill_grace + 5.0)
            if getattr(proc, "returncode", None) is None:
                _record_orphaned_worker(task_id, proc, reason=reason,
                                        outcome="survived_termination")
        else:
            _record_orphaned_worker(task_id, proc, reason=reason, outcome=outcome)
        return True

    def _record_orphaned_worker(task_id: str, proc, *, reason: str, outcome: str) -> None:
        """Note a still-running child we could not signal, with its pid."""
        with contextlib.suppress(Exception):
            q().record_worker_orphaned(task_id, pid=getattr(proc, "pid", None),
                                       reason=reason, outcome=outcome)

    def _stop_worker_for_ended_task(task_id: str, *, reason: str) -> str:
        """I-B for a task whose authoritative end has already committed.

        One code path for the HTTP DELETE and for a stale-lease expiry, so the
        two cannot drift: a child we own is signalled, a child that cannot be
        signalled is recorded ORPHANED with its pid, and a dispatch that has
        been decided but not yet spawned is handed to the dispatcher's own
        post-spawn re-check instead of being reported as "nothing to kill".
        """
        with _active_dispatch_lock:
            entry = _active_dispatch_processes.get(task_id)
            if entry is not None:
                _stopped_entries[task_id] = entry
            if isinstance(entry, _DispatchSlot):
                entry.cancel_requested = True
                entry.cancel_reason = reason
                proc = entry.proc
                if proc is None:
                    return "worker_not_spawned_yet"
            else:
                proc = entry
        outcome = _terminate_worker(task_id, proc)
        if proc is not None and outcome not in ("sigterm_sent", "already_exited"):
            _record_orphaned_worker(task_id, proc, reason=reason, outcome=outcome)
        return outcome

    #: #1044: registry entry each task's worker was last stopped for, so the
    #: dispatcher sweep signals an externally-ended worker once, not every tick.
    #: Keyed by entry identity: a later dispatch of the same id is a new entry.
    _stopped_entries: dict[str, object] = {}
    #: First tick a non-cancelled terminal row was seen with a live slot.
    _external_terminal_seen: dict[str, float] = {}
    #: A worker that just POSTed its own result is exiting by itself; only a
    #: cancel is acted on at once, other terminal states after this grace.
    _external_terminal_grace = float(
        os.getenv("AGENT_CREW_EXTERNAL_TERMINAL_GRACE", "30"))

    def _stop_externally_terminated_workers() -> dict[str, str]:
        """#1044: stop workers whose row another process moved to terminal.

        ``crew task cancel`` and other out-of-process writers commit the end in
        the DB without reaching this server, which is the only process that can
        signal a ``pid:`` worker.  Each tick checks the active slots' rows and
        hands a terminal one to ``_stop_worker_for_ended_task`` exactly once.
        """
        from agent_crew.queue import TERMINAL_TASK_STATUSES
        with _active_dispatch_lock:
            entries = dict(_active_dispatch_processes)
        for tid in [t for t in _stopped_entries if entries.get(t) is not _stopped_entries[t]]:
            _stopped_entries.pop(tid, None)
        for tid in [t for t in _external_terminal_seen if t not in entries]:
            _external_terminal_seen.pop(tid, None)
        stopped: dict[str, str] = {}
        for tid, entry in entries.items():
            if _stopped_entries.get(tid) is entry:
                continue
            proc = entry.proc if isinstance(entry, _DispatchSlot) else entry
            if proc is not None and getattr(proc, "returncode", None) is not None:
                continue
            status = q().get_task_status(tid)
            if status not in TERMINAL_TASK_STATUSES:
                _external_terminal_seen.pop(tid, None)
                continue
            if status != "cancelled":
                first = _external_terminal_seen.setdefault(tid, time.monotonic())
                if time.monotonic() - first < _external_terminal_grace:
                    continue
            with _active_dispatch_lock:
                if _active_dispatch_processes.get(tid) is not entry:
                    continue
            _external_terminal_seen.pop(tid, None)
            outcome = _stop_worker_for_ended_task(tid, reason="external_terminal")
            stopped[tid] = outcome
            logger.warning("dispatcher: task=%s is %s outside this server — worker %s pid=%s",
                           tid, status, outcome, getattr(proc, "pid", None))
        return stopped

    def _terminate_worker(task_id: str, proc) -> str:
        """Stop the worker for an already-cancelled task.  Returns the state
        to report, naming what actually happened rather than guessing.

        Only dispatcher subprocesses are ours to signal; a pane worker has no
        PID we own, so for it the authoritative cancel is the entire remedy.
        """
        if isinstance(proc, _DispatchSlot):
            proc = proc.proc
        if proc is None:
            return "pane_worker_not_killable"
        if getattr(proc, "returncode", None) is not None:
            return "already_exited"
        try:
            # The subprocess owns a session, so this reaches its helpers too.
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            logger.warning("cancel: worker process group unavailable task=%s pid=%s",
                           task_id, getattr(proc, "pid", None))
            return "process_group_unavailable"

        def _kill_if_still_alive() -> None:
            _cancel_kill_timers.pop(task_id, None)
            if getattr(proc, "returncode", None) is None:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGKILL)
                    session_killed = kill_session(proc.pid, signal.SIGKILL)
                    logger.warning("worker cleanup: task=%s session_killed=%s",
                                   task_id, session_killed)

        _cancel_pending_kill(task_id)
        timer = threading.Timer(_cancel_kill_grace, _kill_if_still_alive)
        timer.daemon = True
        _cancel_kill_timers[task_id] = timer
        timer.start()
        return "sigterm_sent"

    state: dict = {}
    reminded_task_ids: set[str] = set()
    watchdog_expiry_counts: dict[str, int] = {}
    #: G_DT: tmux pushes refused because the pane runs no agent, by verdict.
    delivery_guard_refusals: dict[str, int] = {}
    _script_test_lock = threading.Lock()
    _script_waiters: dict[str, threading.Event] = {}
    _script_suite_db_hash = script_suite_db_hash(db_path)
    _orphan_script_lock = threading.Lock()
    _unstopped_script_orphans: set[str] = set()
    _startup_stop_blocked_logged: set[str] = set()

    def _recover_orphaned_script_suites(*, only_tasks: Optional[set[str]] = None) -> dict:
        """Stop suites carrying this DB's marker; clear and requeue only once gone."""
        tq = state.get("queue")
        if tq is None:
            return {"stopped": [], "alive": [], "requeued": []}
        if not _script_tester.cancel_kill_enabled():
            if only_tasks is not None:
                return {"stopped": [], "alive": [], "requeued": []}
            requeued = []
            for o in tq.list_script_suite_orphans():
                tid = o["task_id"]
                if o["script_pgid"] is not None:
                    tq.clear_script_group(tid)
                if o["status"] == "in_progress" and (
                    o["script_pgid"] is not None or (o["lease_owner"] and (
                        o["claim_source"] == "script_tester" or o["suite_enqueued_at"] is not None))
                ):
                    tq.requeue(tid, reason="server_restart_script_orphan")
                    requeued.append(tid)
            return {"stopped": [], "alive": [], "requeued": requeued}

        previously_blocked = set(_unstopped_script_orphans)
        if only_tasks is not None:
            target_tasks: Optional[set[str]] = {t for t in only_tasks if t not in _script_waiters}
            if not target_tasks:
                return {"stopped": [], "alive": [], "requeued": []}
        else:
            target_tasks = None

        report = stop_script_suites(
            _script_suite_db_hash,
            _script_tester._script_kill_grace(),
            only_tasks=target_tasks,
        )
        alive_tasks: dict[str, list[int]] = {}
        stopped_tasks: dict[str, list[int]] = {}
        for tid, info in report.items():
            if tid in _script_waiters:
                continue
            if info["alive"]:
                alive_tasks[tid] = info["alive"]
            else:
                stopped_tasks[tid] = info["pids"]

        checked_scope = (
            target_tasks if target_tasks is not None
            else set(_unstopped_script_orphans) | set(report)
        )
        for tid in checked_scope:
            if tid in alive_tasks:
                _unstopped_script_orphans.add(tid)
            else:
                _unstopped_script_orphans.discard(tid)
                _startup_stop_blocked_logged.discard(tid)

        for tid, alive_pids in alive_tasks.items():
            if tid not in _startup_stop_blocked_logged:
                if tq.get_task(tid) is not None:
                    tq.record_exec_event(
                        tid, "script_suite_startup_stop",
                        outcome="still_alive", pids=alive_pids,
                    )
                _startup_stop_blocked_logged.add(tid)
        for tid, pids in stopped_tasks.items():
            if tq.get_task(tid) is not None:
                tq.record_exec_event(
                    tid, "script_suite_startup_stop",
                    outcome="stopped", pids=pids,
                )

        requeued = []
        handled_tids: set[str] = set()
        for o in tq.list_script_suite_orphans():
            tid = o["task_id"]
            if tid in _script_waiters:
                continue
            if only_tasks is not None and tid not in only_tasks:
                continue
            if tid in alive_tasks or tid in _unstopped_script_orphans:
                continue
            handled_tids.add(tid)
            if o["script_pgid"] is not None:
                tq.clear_script_group(tid)
            if o["status"] == "in_progress" and (
                o["script_pgid"] is not None
                or tid in stopped_tasks
                or tid in previously_blocked
                or (o["lease_owner"] and (
                    o["claim_source"] == "script_tester" or o["suite_enqueued_at"] is not None))
            ):
                tq.requeue(tid, reason="server_restart_script_orphan")
                requeued.append(tid)

        for tid in stopped_tasks:
            if tid not in handled_tids and tq.get_task(tid) is not None:
                tq.clear_script_group(tid)

        return {
            "stopped": sorted(stopped_tasks),
            "alive": sorted(alive_tasks),
            "requeued": requeued,
        }

    def _retry_unstopped_script_suites() -> None:
        if not _unstopped_script_orphans:
            return
        if not _orphan_script_lock.acquire(blocking=False):
            return
        try:
            targets = set(_unstopped_script_orphans)
            if targets:
                _recover_orphaned_script_suites(only_tasks=targets)
        finally:
            _orphan_script_lock.release()

    def _requeue_orphans() -> None:
        """On startup, reset this dispatcher's in-progress claims to pending.

        Pull and push workers can share the queue in ``both`` delivery mode.
        Their claims are not ours to reset when this process restarts.
        """
        tq = state["queue"]
        orphans = [
            task for task in tq.list_tasks(status="in_progress")
            if tq.get_task_claim_source(task.task_id) == "dispatcher"
            and task.task_id not in _unstopped_script_orphans
        ]
        if not orphans:
            return
        logger.info(f"dispatcher: re-queuing {len(orphans)} orphaned in_progress task(s)")
        for task in orphans:
            role = task.context.get("role", "")
            wt = worktree_map.get(role) if worktree_map else None
            if wt and os.path.isdir(wt):
                # #482: an orphan's uncommitted work is saved, not discarded.
                _wip = _stash_dirty_worktree(wt, task.task_id)
                if _wip is None:
                    logger.error("dispatcher: stash failed for orphan %s in %s; "
                                 "manual recovery required; refusing reset and requeue",
                                 task.task_id, wt)
                    tq.force_fail(task.task_id, "worktree stash failed; manual recovery required", {
                        "reason": "wip_stash_failed", "wip_stash_error": "manual_recovery_required",
                        "wip_worktree": wt,
                    })
                    continue
                if _wip:
                    try:
                        retry_on_sqlite_lock(
                            tq.annotate_error_info, task.task_id, {
                                "wip_stash": _wip, "wip_worktree": wt})
                    except Exception:
                        logger.exception(f"dispatcher: could not record stash for {task.task_id}")
                try:
                    subprocess.run(
                        ["git", "checkout", "."],
                        cwd=wt, capture_output=True,
                    )
                    subprocess.run(
                        ["git", "clean", "-fd"],
                        cwd=wt, capture_output=True,
                    )
                    logger.info(f"dispatcher: cleaned worktree {wt} for task {task.task_id}")
                except Exception:
                    logger.exception(f"dispatcher: failed to clean worktree {wt}")
            tq.requeue(task.task_id)
            logger.info(f"dispatcher: re-queued task {task.task_id} (role={role})")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # ADR P1/P7 — construct the CEA inputs here, in the process that decides.
        # Before this, production built `TaskQueue(db_path)` with no providers at
        # all: every input reported unavailable, every receipt was BLOCK, and the
        # P6 loosening verifier had no production call site, so a signed snapshot
        # on disk could not restore ACTIVE through this server no matter what it
        # said. `install_from_env` never raises and never loosens by itself — an
        # input it cannot read stays UNAVAILABLE, which P7 turns into a recorded
        # BLOCK inside the engine rather than an exception out here.
        #
        # The schema-creating construction happens first and on purpose: the P6
        # runtime row the runtime provider reads lives in that database, so
        # wiring before it exists would leave the runtime slot UNAVAILABLE for
        # the whole life of a first-ever start.
        TaskQueue(db_path)
        _cea_wiring = cea_wiring.install_from_env(
            db_path=db_path, project=project, logger=logger)
        state["cea_wiring"] = _cea_wiring
        state["queue"] = TaskQueue(db_path, cea_providers=_cea_wiring.providers)
        state["queue"].pool_route = _pool_route
        state["queue"].review_providers = _independent_review_providers
        if coordinator_notice_sink() == "none":
            logger.error("coordinator notice sink is none; stalled lineages cannot notify a coordinator")
        for task_id, field in state["queue"].quarantined_task_fields():
            coordinator_notice_once(state["queue"], task_id, "malformed_stored_row",
                                    f"field={field}", coordinator_notify_fn)
        # #248: stamp the build into the durable event stream at startup, so a
        # production before/after cohort can be cut on the PROCESS boundary
        # instead of on a GitHub merge time. #247 showed those are not the same
        # boundary and that assuming they are attributes pre-fix behaviour to a
        # fix that never ran.
        try:
            _ident = _server_identity()
            _snap = _prov.snapshot(project=_ident["project"], port=_ident["port"])
            logger.info("build provenance: %s", _prov.summary_line(_snap))
            record_context_event(
                _context_events_path, "build_provenance",
                project=_ident["project"], db_path=_ident["db_path"],
                commit=_snap["commit"],
                ref=_snap["ref"], dirty=_snap["dirty"],
                code_fingerprint=_snap["code_fingerprint"],
                package_version=_snap["package_version"],
                started_at=_snap["started_at"], pid=_snap["pid"],
                source_root=_snap["source_root"], port=_ident["port"],
            )
        except Exception:
            logger.exception("build provenance record failed — continuing")
        try:
            await asyncio.to_thread(state["queue"].backfill_not_run_refusals)
        except Exception:
            logger.exception("HOLD: test_not_run refusal recovery failed")
        # A result may have committed under STOP just before a swap. Drain its
        # existing outbox on the first unpaused boot, before dispatch begins.
        try:
            await asyncio.to_thread(replay_suppressed)
        except Exception:
            logger.exception("outbox replay at startup failed — rows remain recoverable")

        try:
            await asyncio.to_thread(_recover_orphaned_script_suites)
        except Exception:
            logger.exception("startup script suite recovery failed — continuing")
        background_tasks: list[asyncio.Task] = []
        if memory_db and os.getenv(CHECKPOINT_RETENTION_ENV):
            async def checkpoint_retention():
                try:
                    await asyncio.to_thread(prune_checkpoint_revisions, memory_db)
                except (OSError, sqlite3.Error):
                    logger.exception("checkpoint retention failed")
            background_tasks.append(asyncio.create_task(checkpoint_retention()))
        ingest_config = os.getenv("AGENT_CREW_MEMORY_INGEST_CONFIG", "").strip()
        if ingest_config:
            try:
                interval = _memory_ingest.load_config(ingest_config).get("interval_seconds", 900)
                background_tasks.append(asyncio.create_task(
                    _memory_ingest.periodic_ingest(
                        ingest_config, interval,
                        own_project=_server_identity()["project"])))
            except Exception:
                logger.exception("memory ingest schedule configuration invalid")
        if _ranked_memory is not None:
            async def memory_backup():
                try:
                    await asyncio.to_thread(backup_daily, _ranked_memory.path)
                except (OSError, sqlite3.Error):
                    logger.exception("hybrid memory backup failed")
            async def memory_ingest():
                def _env_float(name: str, default: float) -> float:
                    try:
                        return float(os.getenv(name, str(default)))
                    except ValueError:
                        return default

                idle_interval = max(0.05, _env_float("AGENT_CREW_MEMORY_INGEST_INTERVAL", 1.0))
                backfill_max_duty = min(
                    0.5,
                    max(0.01, _env_float("AGENT_CREW_MEMORY_BACKFILL_MAX_DUTY", 0.10)),
                )
                backfill_max_sleep = max(
                    idle_interval,
                    _env_float("AGENT_CREW_MEMORY_BACKFILL_MAX_SLEEP", 15.0),
                )
                await _memory_ingest_loop(
                    _ranked_memory,
                    idle_interval=idle_interval,
                    backfill_max_duty=backfill_max_duty,
                    backfill_max_sleep=backfill_max_sleep,
                )
            background_tasks.append(asyncio.create_task(memory_ingest()))
            # A daily full-file backup must not delay binding the listener.
            background_tasks.append(asyncio.create_task(memory_backup()))
        if _dispatcher_enabled or not watchdog_disabled:
            # A slow GitHub read must not hold up dispatch, startup, or the
            # heartbeat watchdog. One sweep at a time in either delivery mode.
            background_tasks.append(asyncio.create_task(_review_comment_loop()))
        if _dispatcher_enabled:
            await asyncio.to_thread(_requeue_orphans)
            background_tasks.append(asyncio.create_task(_dispatcher_loop()))
            # #705: #690's dispatcher reap was never scheduled in this mode;
            # the old else branch ran it only for pane delivery.
            if not watchdog_disabled:
                background_tasks.append(asyncio.create_task(_watchdog_loop()))
        else:
            if not watchdog_disabled:
                background_tasks.append(asyncio.create_task(_watchdog_loop()))
            if not anomaly_disabled:
                background_tasks.append(asyncio.create_task(_anomaly_loop()))
        try:
            yield
        finally:
            for task in background_tasks:
                task.cancel()
            for task in background_tasks:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
            if _ranked_memory is not None:
                await asyncio.to_thread(_ranked_memory.close)

    app = _CrewApp(db_path, lifespan=lifespan)

    try:
        slow_request_ms = max(0.0, float(os.getenv("AGENT_CREW_SLOW_REQUEST_MS", "2000")))
    except ValueError:
        slow_request_ms = 2000.0

    @app.middleware("http")
    async def log_slow_request(request: Request, call_next):
        if slow_request_ms == 0:
            return await call_next(request)
        timing = RequestSqliteTiming()
        token = request_sqlite_timing.set(timing)
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            total_ms = (time.perf_counter() - started) * 1000
            request_sqlite_timing.reset(token)
            if total_ms >= slow_request_ms:
                route = request.scope.get("route")
                path_template = getattr(route, "path", "<unmatched>")
                logger.warning(
                    "slow request method=%s path=%s status=%s total_ms=%.1f "
                    "lock_wait_ms=%.1f lock_hold_ms=%.1f "
                    "lock_hold_max_ms=%.1f lock_txn_count=%d",
                    request.method, path_template, status, total_ms,
                    timing.lock_wait_seconds * 1000, timing.lock_hold_seconds * 1000,
                    timing.lock_hold_max_seconds * 1000, timing.lock_txn_count,
                )

    # #314 §3/§4: 라이브 cascade 도중 successor enqueue 시점에 STOP이 authoritative가 돼 enqueue가
    # PausedError로 원자 거부되면 — 부모 result는 이미 cascade_outbox에 result_json과 함께 원자
    # 저장돼 있으므로(§3), 부모 outbox를 'pending'으로 reopen한다. 재개 후 executor(replay)가 저장된
    # result로 전체 cascade를 멱등 재실행 → 거부됐던 successor까지 복구된다. (리뷰어가 지적한
    # 'PausedError가 result 없이 억제 기록 → replay 스킵'을, result-carrying outbox reopen으로 해결.)
    from fastapi.responses import JSONResponse as _JSONResponse
    from agent_crew.queue import PausedError as _PausedError

    from agent_crew.lineage_human_gate import LineageHumanGateError

    @app.exception_handler(LineageHumanGateError)
    async def lineage_human_gate_handler(request, exc):
        detail = {
            "error": exc.code, "reason": exc.reason,
            "blocking_task_id": exc.blocking_task_id,
            "admitted_task_id": exc.admitted_task_id,
        }
        if getattr(exc, "next_admissible", None) is not None:
            detail["next_admissible"] = exc.next_admissible
        return _JSONResponse(status_code=409, content={"detail": detail})

    @app.exception_handler(_PausedError)
    async def _paused_error_handler(request, exc):  # noqa: ANN001
        try:
            _m = re.search(r"/tasks/([^/]+)/result", str(request.url.path))
            _parent = _m.group(1) if _m else None
            if _parent:
                _reopened = retry_on_sqlite_lock(state["queue"].outbox_reopen, _parent)
                logger.warning(f"[PAUSE-SUPPRESSED] enqueue race 차단: {exc} "
                               f"(parent={_parent}, outbox_reopened={_reopened}, path={request.url.path})")
            else:
                logger.warning(f"[PAUSE-SUPPRESSED] enqueue race 차단(파싱불가): {exc} (path={request.url.path})")
        except Exception:
            logger.exception("PausedError 핸들러 outbox reopen 실패(그래도 억제)")
        return _JSONResponse(status_code=200, content={
            "status": "ok", "suppressed_by_pause": True, "cascade_suppressed": True,
            "detail": "runtime STOP: execution-producing mutation atomically refused"})

    # SEV-0 CEA s4f (FOLD-IN 5a): a refused admission is an answer, not a crash.
    # Without this handler `POST /tasks` had no `except AdmissionRefused` (only
    # TaskAlreadyExistsError -> 409) and no app-level handler, so every enforced
    # refusal left as a 500 with a traceback — indistinguishable, to a client,
    # from the server being broken. An app-level handler rather than a try/except
    # in one route on purpose: AdmissionRefused is raised at three call sites
    # (enqueue/claim/result), and a per-route catch would give the same refusal a
    # different shape depending on which door it arrived at, which is exactly the
    # ingress-equivalence property (§12.1 I1) the ADR asks us to preserve.
    from agent_crew.queue import AdmissionRefused as _AdmissionRefused
    from agent_crew.cea.refusal_http import refusal_payload as _refusal_payload

    @app.exception_handler(_AdmissionRefused)
    async def _admission_refused_handler(request, exc):  # noqa: ANN001
        status, body = _refusal_payload(exc)
        logger.warning("admission refused at %s: %s -> HTTP %s (receipt=%s, path=%s)",
                       body["point"], body["reason"], status, body["receipt_id"],
                       request.url.path)
        return _JSONResponse(status_code=status, content=body)

    def q() -> TaskQueue:
        return state["queue"]

    def _coordinator_notice(task_id: str, kind: str, detail: str = "") -> None:
        """Wake the coordinator once after confirmed delivery."""
        coordinator_notice_once(q(), task_id, kind, detail, coordinator_notify_fn)

    def _review_implementer_agent(task: TaskRequest) -> Optional[str]:
        context = task.context if isinstance(task.context, dict) else {}
        implementer = None
        parent_id = context.get("prev_task_id")
        seen = {task.task_id}
        while not implementer and isinstance(parent_id, str) and parent_id not in seen:
            seen.add(parent_id)
            parent = q().get_task(parent_id)
            if parent is None:
                break
            parent_context = parent.context if isinstance(parent.context, dict) else {}
            if parent.task_type == "implement":
                attribution = q().get_attribution(parent_id) or {}
                implementer = attribution.get("agent") or parent_context.get("agent_override")
            parent_id = parent_context.get("prev_task_id")
        implementer = implementer or context.get("implementer_agent")
        return implementer if isinstance(implementer, str) and implementer else None

    def _refuse_self_review(task: TaskRequest, agent: str) -> bool:
        if task.task_type != "review":
            return False
        implementer = _review_implementer_agent(task)
        if not implementer or provider_family(implementer) != provider_family(agent):
            return False
        reason = f"reviewer_matches_implementer: {agent}"
        logger.error("dispatcher: refusing review task=%s — %s", task.task_id, reason)
        _fail_if_active(task.task_id, reason, status="needs_human",
                        details={"implementer_agent": implementer,
                                 "reviewer_agent": agent})
        return True

    def _refuse_role_policy(task: TaskRequest, agent: str) -> bool:
        """Leave a task the role policy forbids un-run, as needs_human (#889)."""
        role = TASK_TYPE_TO_ROLE.get(task.task_type)
        reason = role_policy_refusal(role, agent, _server_identity()["project"])
        if reason is None:
            return False
        logger.error("dispatcher: refusing task=%s — %s", task.task_id, reason)
        _fail_if_active(task.task_id, reason, status="needs_human",
                        details={"role": role, "agent": agent})
        return True

    def _refuse_gemini_outside_athena(task: TaskRequest, *agents: Optional[str]) -> bool:
        """#924b backstop: fail a task bound for gemini outside Athena, unrun."""
        # #1171: the dispatch target and agent_override run this stored task,
        # so they are judged with its own task_type; the rest of the context
        # (panels, chains, role_agents) stays Athena-only.
        project = _server_identity()["project"]
        detail = (gemini_athena_only_refusal(project, [a for a in agents if a],
                                             task_type=task.task_type)
                  or gemini_context_refusal(project, task.context,
                                            task_type=task.task_type))
        if detail is None:
            return False
        logger.error("dispatcher: refusing task=%s — %s: %s",
                     task.task_id, GEMINI_ATHENA_ONLY, detail)
        _fail_if_active(task.task_id, GEMINI_ATHENA_ONLY, details={"detail": detail},
                        kind=FailureKind.CONFIG_ERROR.value)
        return True

    def _lineage_end_notice(task_id: str, *, continuation: bool = False) -> None:
        notify_lineage_end(q(), task_id, continuation=continuation,
                           notify_fn=coordinator_notify_fn)

    app.state.coordinator_notice = _coordinator_notice

    _cloud_disabled_warned: set[str] = set()

    def _notice_cloud_disabled_role(role: str, task_type: str) -> None:
        """#919: a role mapped to claude_cloud with cloud dispatch disabled
        never claims its tasks. Warn and notify once per pending task."""
        for task in q().list_tasks("pending"):
            if task.task_type != task_type or task.task_id in _cloud_disabled_warned:
                continue
            _cloud_disabled_warned.add(task.task_id)
            detail = (f"role={role} is mapped to {_claude_cloud.CLOUD_PROVIDER_NAME} but "
                      "AGENT_CREW_CLOUD_ENABLED is not set on this server; task stays pending")
            logger.warning("dispatcher: cloud_disabled_role task=%s %s", task.task_id, detail)
            _coordinator_notice(task.task_id, "cloud_disabled_role", detail)

    def _reconcile_cloud_and_notify() -> None:
        outcomes = _claude_cloud.reconcile_all_cloud_tasks(
            q(), submit_review_result_fn=lambda task_id, result: submit_result(
                task_id, result, x_agent_crew_project=_server_identity()["project"]))
        for outcome in outcomes:
            if outcome.action == "needs_decision":
                _coordinator_notice(outcome.task_id, "cloud_needs_decision", outcome.detail)
            elif outcome.action == "requeued":
                # The prior cloud session can still be running even though its
                # slot was released. The durable notice includes its URL from
                # task context and the deterministic retry id from detail.
                _coordinator_notice(outcome.task_id, "cloud_stale_requeued", outcome.detail)

    def _reconcile_chatgpt_reviews() -> None:
        """#1000: chatgpt reviews wait on a GitHub thread, not a pane. Each
        row throttles its own reads to AGENT_CREW_CHATGPT_REVIEW_POLL_S."""
        _chatgpt_review.reconcile_chatgpt_reviews(
            q(), submit_review_result_fn=lambda task_id, result, *, before_commit=None: submit_result(
                task_id, result, x_agent_crew_project=_server_identity()["project"],
                before_commit=before_commit))

    def _resume_codex_quota_holds() -> list[str]:
        """Release one probe, then its cohort only after successful completion."""
        rows = q().codex_quota_holds()
        now = time.time()
        cache = _codex_quota_cache()
        ready = [row for row in rows if row["status"] == "blocked"
                 and _codex_quota_ready(row["marker"], cache, now)]
        if not ready:
            return []
        probes = q().codex_quota_probes(
            since=min(row["marker"].get("failed_at", now) for row in ready))
        holds_by_id = {row["task_id"]: row for row in rows}
        for probe in probes:
            if probe["reparked"]:
                hold = holds_by_id.get(probe["task_id"])
                if hold and not _codex_quota_ready(hold["marker"], cache, now):
                    return []
                continue
            resumed_at = probe["marker"].get("resumed_at") or 0
            dispatched_at = probe["dispatched_at"] or 0
            if (dispatched_at >= resumed_at and resumed_at
                    and str(probe.get("dispatch_target") or "").startswith("pid:")
                    and probe["status"] == "completed"):
                cohort = [row for row in ready
                          if row["marker"].get("failed_at", now) <= resumed_at]
                released = []
                for row in cohort:
                    if q().resume_codex_quota(row["task_id"], probe=False, now=now):
                        released.append(row["task_id"])
                return released
            if probe["status"] in ("pending", "in_progress"):
                return []
        first = ready[0]
        return ([first["task_id"]] if q().resume_codex_quota(
            first["task_id"], probe=True, now=now) else [])

    app.state.resume_codex_quota_holds = _resume_codex_quota_holds

    def _pool_of(task: TaskRequest) -> Optional[str]:
        """#1033: the provider pool this row's implement/fix round spends
        on a non-Athena project, else None."""
        if task.task_type not in _pool_signal.GATED_TASK_TYPES:
            return None
        # The exemption is the trusted server identity only: task.project is
        # task payload and must not lift a non-Athena hold (review-impl-1033b-r0).
        if _pool_signal.is_exempt_project(_server_identity()["project"]):
            return None
        ctx = task.context if isinstance(task.context, dict) else {}
        if is_gemini_family(ctx.get("agent_override")):
            return _pool_signal.GEMINI_POOL
        agent, _wt = _resolve_dispatch_target(
            task, _TYPE_TO_ROLE.get(task.task_type, "implementer"))
        return _pool_signal.round_pool(task.task_type, agent)

    def _pool_grant_for(task: TaskRequest, pool: str, signal: dict) -> Optional[dict]:
        """#1047: the Quota grant that lets this gated round through a
        verified explicit hold, else ``None`` (never on UNKNOWN or an invalid
        ``admissions_effective``). Matched on the server identity (never ``task.project``),
        the round's pool, the row id, (``include_lineage``) its lineage
        root or its context issue (#1506), expiry and the ``pool_grant_used``
        count. Any failure is no grant: the hold stays in force."""
        if not _pool_signal.grant_may_apply(signal):
            return None
        try:
            grants = _pool_signal.load_pool_grants()
            if not grants:
                return None
            ctx = task.context if isinstance(task.context, dict) else {}
            root = ctx.get("lineage_root_task_id")
            return _pool_signal.match_pool_grant(
                grants, project=_server_identity()["project"], pool=pool,
                task_id=task.task_id,
                lineage_root=root if isinstance(root, str) and root else None,
                uses=q().count_pool_grant_uses,
                issue_ref=_pool_signal.issue_ref(ctx.get("repo"), task_issue_number(task)))
        except Exception:
            logger.exception("pool grant lookup failed for %s; no grant", task.task_id)
            return None

    def _park_for_pool(task: TaskRequest, signal: dict) -> Optional[str]:
        """Return the park outcome after any immediate reroute."""
        code = signal.get("code") or (
            _pool_signal.UNKNOWN_REASON if signal["rule"] == _pool_signal.UNKNOWN else "POOL_HOLD")
        if not q().park_pool_hold(task.task_id, reason=signal["reason"],
                                  rule=signal["rule"], code=code,
                                  pool=signal.get("pool") or _pool_signal.CLAUDE_POOL):
            return None
        status = q().get_task_status(task.task_id)
        if status != _pool_signal.WAITING_POOL_STATUS:
            return status if status == "pending" else None
        logger.info("pool signal %s: parked %s as %s — %s", signal["rule"], task.task_id,
                    _pool_signal.WAITING_POOL_STATUS, signal["reason"])
        _coordinator_notice(task.task_id, "pool_hold_parked",
                            f"reason={signal['reason']}")
        return status

    _pool_state_dir = os.path.dirname(db_path)

    def _read_pool_signal(pool: str = _pool_signal.CLAUDE_POOL, *,
                          task: Optional[TaskRequest] = None,
                          agent: Optional[str] = None,
                          gemini_model: object = _pool_signal.GEMINI_MODEL_UNSET) -> dict:
        """Fresh read per gate decision; the last valid state is per project
        and per pool."""
        if pool == _pool_signal.GEMINI_POOL:
            if gemini_model is _pool_signal.GEMINI_MODEL_UNSET and task is not None:
                gemini_model = _pool_signal.resolve_gemini_task_model(
                    task.context, agent=agent or _pool_signal.GEMINI_POOL)
            signal = _pool_signal.read_pool_signal(
                state_dir=_pool_state_dir, pool=pool, gemini_model=gemini_model)
        else:
            signal = _pool_signal.read_pool_signal(state_dir=_pool_state_dir, pool=pool)
        signal.setdefault("pool", pool)
        return signal

    def _pool_route(task: TaskRequest, source: str) -> Optional[PoolRoute]:
        """Choose an admitted local override and preserve independent review (#1301)."""
        project = _server_identity()["project"]
        _refresh_role_map()
        if (_ROLE_MAP_REFUSAL or _pool_signal.is_exempt_project(project)
                or _pool_of(task) != source):
            return None
        held = _read_pool_signal(source, task=task)
        if (held["rule"] != _pool_signal.HOLD or held.get("invalid")
                or _pool_grant_for(task, source, held)):
            return None
        allowed_families = q().family_bound_reroute_families(task)
        if allowed_families is not None and not (allowed_families - {provider_family(source)}):
            return None

        # A legacy ungated Codex or last-valid Claude signal isn't an
        # admissions_effective decision. Gemini has its own model window.
        readings = {source: held}
        opened, granted = set(), set()
        for pool in (*_pool_signal.POOLS, _pool_signal.GEMINI_POOL):
            if pool == source:
                continue
            signal = readings[pool] = _read_pool_signal(pool, task=task)
            if signal["rule"] == _pool_signal.OPEN:
                if signal.get("effective") or pool == _pool_signal.GEMINI_POOL:
                    opened.add(pool)
            elif grant := _pool_grant_for(task, pool, signal):
                # Only the existing spawn gate spends this task's grant.
                signal["grant_id"] = grant["grant_id"]
                granted.add(pool)
        admitted = opened | granted
        if not admitted or (allowed_families is not None and not (admitted & allowed_families)):
            return None

        prior = set()
        ancestors = _ancestor_tasks_by_id(q(), task)
        root = task.context.get("lineage_root_task_id")
        if isinstance(root, str) and root and root not in ancestors:
            if root_task := q().get_eligible_task(root):
                ancestors[root] = root_task
        for parent in ancestors.values():
            if parent.task_id == task.task_id or parent.task_type not in _pool_signal.GATED_TASK_TYPES:
                continue
            attribution = q().get_attribution(parent.task_id) or {}
            prior.add(provider_family(attribution.get("agent") or parent.context.get("agent_override")
                                      or parent.context.get("implementer_agent")))
        holder = _DISPATCH_ROLE_TO_AGENT.get("reviewer")
        current = task.context.get("reviewer_agent")
        # ChatGPT is review-only. Require an explicit open even when it is
        # the current reviewer, without admitting it for implementation.
        if holder == _chatgpt_review.PROVIDER_NAME:
            signal = readings[holder] = _pool_signal.read_pool_signal(pool=holder)
            if signal["rule"] == _pool_signal.OPEN and signal.get("effective"):
                opened.add(holder)
        reviewers = _independent_review_providers(
            chatgpt_open=_chatgpt_review.PROVIDER_NAME in opened)
        # Use a checkout the dispatcher can actually claim. Role-bound
        # backends and ChatGPT are never implementation fallback targets.
        candidates = dict.fromkeys((*_DISPATCH_ROLE_TO_AGENT.values(),
                                    *_DISPATCH_DISCUSS_WORKTREES, *worktree_map))
        for agent in candidates:
            family = provider_family(agent)
            if (family not in admitted
                    or (allowed_families is not None and family not in allowed_families)
                    or agent in ROLE_BOUND_PROVIDERS
                    or role_policy_refusal("implementer", agent, project)
                    or gemini_athena_only_refusal(project, agent, task_type=task.task_type)
                    or not (_DISPATCH_DISCUSS_WORKTREES.get(agent) or _agent_worktree(
                        worktree_map, agent, "implementer", role_to_agent=_DISPATCH_ROLE_TO_AGENT))):
                continue
            # Keep an existing independent choice. A new review needs its
            # own open pool, never a grant bound to the implementation.
            reviewer = next((r for r in (current, holder, *reviewers)
                             if r in reviewers and provider_family(r) not in prior | {family}
                             and (r not in ROLE_BOUND_PROVIDERS or r == holder)
                             and (r == current or provider_family(r) in opened)), None)
            if reviewer:
                return PoolRoute(agent, reviewer, {
                    p: {k: v for k, v in s.items() if k != "path"} for p, s in readings.items()})
        return None

    def _pool_gate_dispatch(task: TaskRequest, *, spawn: bool = True) -> bool:
        """Last check on a claimed row before a gated spawn. True = parked.
        Only a fresh valid ``open`` for the round's pool dispatches; hold
        and UNKNOWN both park, unless a Quota grant matches (#1047). With
        ``spawn`` a granted dispatch spends one use (``pool_grant_used``)
        before the spawn; the start-site check (``spawn=False``) only leaves
        a granted row pending."""
        pool = _pool_of(task)
        if pool is None:
            return False
        signal = _read_pool_signal(pool, task=task)
        if signal["rule"] == _pool_signal.OPEN:
            return False
        grant = _pool_grant_for(task, pool, signal)
        if grant is not None:
            if not spawn:
                return False
            used = q().record_pool_grant_use(task.task_id, grant)
            if used is not None:
                logger.info("pool signal %s: %s dispatched under grant %s (%s) use %d/%d",
                            signal["rule"], task.task_id, grant["grant_id"],
                            grant["authority_ref"], used, grant["max_dispatches"])
                return False
        if not _park_for_pool(task, signal) and q().get_task_status(
                task.task_id) == "in_progress":
            # §8 refused the requeue: never spawn without a fresh open;
            # the claim is left to orphan recovery.
            logger.warning("pool signal %s: %s could not be parked; not dispatching",
                           signal["rule"], task.task_id)
        return True

    def _apply_pool_signal() -> dict:
        """#1033: per pool, on hold or UNKNOWN park pending implement/fix rows
        of that pool; on a fresh valid open resume that pool's parked rows
        exactly once (the status predicate is the claim). A parked row that
        no longer maps to a gated pool follows the Claude pool, as before
        the per-pool round. The resumed row then meets the normal admission
        and STOP checks at dispatch. A successful pre-claim reroute counts
        as resumed, including on the tick which parked the original binding."""
        signals = {pool: _read_pool_signal(pool)
                   for pool in (*_pool_signal.POOLS, _pool_signal.GEMINI_POOL)}
        out: dict = {"rule": signals[_pool_signal.CLAUDE_POOL]["rule"],
                     "pools": {pool: sig["rule"] for pool, sig in signals.items()},
                     "parked": [], "resumed": []}
        for task in q().list_tasks(status="pending"):
            pool = _pool_of(task)
            if pool is None:
                continue
            signal = (_read_pool_signal(pool, task=task)
                      if pool == _pool_signal.GEMINI_POOL else signals[pool])
            if (signal["rule"] != _pool_signal.OPEN
                    and _pool_grant_for(task, pool, signal) is None):
                status = _park_for_pool(task, signal)
                if status == _pool_signal.WAITING_POOL_STATUS:
                    out["parked"].append(task.task_id)
                elif status == "pending":
                    out["resumed"].append(task.task_id)
        just_parked = set(out["parked"])
        cap_parked = {t.task_id for t in q().waiting_pool_rows_by_park_code(
            _pool_signal.REVIEW_OPEN_CAP_REASON)}
        # An explicit dispatch target can differ from the stored binding.
        gemini_parked = {t.task_id for t in q().waiting_pool_rows_by_park_code(
            _pool_signal.GEMINI_HOLD)}
        for task in q().list_tasks(status=_pool_signal.WAITING_POOL_STATUS):
            if task.task_id in cap_parked:
                continue   # #1037: the review cap owns that park
            pool = (_pool_signal.GEMINI_POOL if task.task_id in gemini_parked
                    else _pool_of(task) or _pool_signal.CLAUDE_POOL)
            signal = (_read_pool_signal(pool, task=task)
                      if pool == _pool_signal.GEMINI_POOL else signals[pool])
            reason = signal["reason"]
            if signal["rule"] != _pool_signal.OPEN:
                # #1047: a grant resumes the row under the hold; the
                # dispatcher spends the use at the spawn.
                grant = _pool_grant_for(task, pool, signal)
                if grant is None:
                    if (signal["rule"] == _pool_signal.HOLD
                            and task.task_id not in just_parked
                            and q().reroute_stale_provider_bindings(
                                pool, (), parked_task_id=task.task_id)):
                        out["resumed"].append(task.task_id)
                    continue
                reason = (f"pool grant {grant['grant_id']} "
                          f"authority={grant['authority_ref']}")[:300]
            if q().resume_pool_hold(task.task_id, rule=signal["rule"], reason=reason):
                logger.info("pool signal %s: resumed %s", signal["rule"], task.task_id)
                out["resumed"].append(task.task_id)
        return out

    app.state.apply_pool_signal = _apply_pool_signal

    def _review_provider_of(task: TaskRequest) -> str:
        """The reviewer provider this row dispatches to (override honoured)."""
        return _resolve_dispatch_target(task, "reviewer")[0]

    def _apply_review_open_cap() -> dict:
        """#1037: per reviewer provider, keep open (pending + in_progress)
        reviews at or under ``AGENT_CREW_REVIEW_OPEN_CAP``. Over the cap,
        auto-enqueued pending reviews (cascade successors: they carry
        ``prev_task_id``) are parked as ``waiting_pool`` / REVIEW_OPEN_CAP,
        lowest priority and newest first, with one typed event and one
        coordinator notice each. Under the cap, that provider's cap-parked
        rows resume oldest first, exactly once (the status predicate is the
        claim). Rows parked by the #1033 pool sweep keep their park: only
        REVIEW_OPEN_CAP rows are resumed here. No cap (unset, empty or
        invalid value): nothing is parked and every REVIEW_OPEN_CAP park is
        released, since the pool sweep never touches them (review of PR
        #1071: the documented rollback stranded them). STOP still keeps
        them parked, inside ``resume_pool_hold``."""
        cap = _pool_signal.review_open_cap()
        out: dict = {"cap": cap, "parked": [], "resumed": []}
        if cap is None:
            for task in q().waiting_pool_rows_by_park_code(_pool_signal.REVIEW_OPEN_CAP_REASON):
                reason = f"{_pool_signal.REVIEW_OPEN_CAP_ENV} cap disabled"
                if q().resume_pool_hold(task.task_id, rule=_pool_signal.REVIEW_OPEN_CAP_RULE,
                                        reason=reason):
                    logger.info("review open cap: resumed %s — %s", task.task_id, reason)
                    out["resumed"].append(task.task_id)
            return out
        open_by_provider: dict[str, int] = {}
        pending_by_provider: dict[str, list] = {}
        for status in ("pending", "in_progress"):
            for task in q().list_tasks(status=status):
                if task.task_type != "review":
                    continue
                provider = _review_provider_of(task)
                open_by_provider[provider] = open_by_provider.get(provider, 0) + 1
                if status == "pending":
                    pending_by_provider.setdefault(provider, []).append(task)
        parked_by_provider: dict[str, list] = {}
        for task in q().waiting_pool_rows_by_park_code(_pool_signal.REVIEW_OPEN_CAP_REASON):
            parked_by_provider.setdefault(_review_provider_of(task), []).append(task)
        for provider in sorted(set(open_by_provider) | set(parked_by_provider)):
            open_n = open_by_provider.get(provider, 0)
            # list_tasks is priority ASC, created_at ASC: reversed parks the
            # lowest-priority, newest auto review first.
            for task in reversed(pending_by_provider.get(provider, [])):
                if open_n <= cap:
                    break
                ctx = task.context if isinstance(task.context, dict) else {}
                if not isinstance(ctx.get("prev_task_id"), str):
                    continue   # not auto-enqueued: never parked by the cap
                reason = (f"{_pool_signal.REVIEW_OPEN_CAP_REASON}: {provider} "
                          f"open reviews {open_n} > cap {cap}")
                if not q().park_pool_hold(task.task_id, reason=reason,
                                          rule=_pool_signal.REVIEW_OPEN_CAP_RULE,
                                          code=_pool_signal.REVIEW_OPEN_CAP_REASON,
                                          pool=provider):
                    continue
                open_n -= 1
                logger.info("review open cap: parked %s as %s — %s", task.task_id,
                            _pool_signal.WAITING_POOL_STATUS, reason)
                _coordinator_notice(task.task_id, "review_open_cap_parked",
                                    f"reason={reason}")
                out["parked"].append(task.task_id)
            for task in parked_by_provider.get(provider, []):
                if open_n >= cap:
                    break
                reason = f"{provider} open reviews {open_n} < cap {cap}"
                if q().resume_pool_hold(task.task_id, rule=_pool_signal.REVIEW_OPEN_CAP_RULE,
                                        reason=reason):
                    open_n += 1
                    logger.info("review open cap: resumed %s — %s", task.task_id, reason)
                    out["resumed"].append(task.task_id)
        return out

    app.state.apply_review_open_cap = _apply_review_open_cap

    def _active_provider_cooldown_until(agent: str) -> Optional[float]:
        """Read active cooldown for ``agent``; Gemini-family routes check both
        canonical ``gemini`` and any stricter agent-specific hold (#1171)."""
        provider = QuotaBudgetProvider()
        keys = (
            dict.fromkeys(("gemini", agent, str(agent or "").strip().lower()))
            if is_gemini_family(agent)
            else (agent,)
        )
        strictest: Optional[float] = None
        for key in keys:
            if not key:
                continue
            until = provider.active_cooldown_until(key)
            if until is None:
                continue
            if strictest is None or math.isnan(until) or until > strictest:
                strictest = until
        return strictest

    def _hold_or_skip_provider_limit(task: TaskRequest, agent: str,
                                     until: Optional[float]) -> None:
        recorded_until = until if until is None or math.isfinite(until) else "unknown"
        q().requeue(task.task_id, reason="provider_cooldown")
        logger.warning(
            "provider cooldown: provider=%s since=unknown until=%s task=%s "
            "tasks_held=1", agent, recorded_until, task.task_id)

    def _honor_provider_cooldown(task: TaskRequest, agent: str) -> bool:
        """Hold work before spending this provider's slot."""
        if task.task_type not in ("implement", "fix", "review", "test"):
            return False
        until = _active_provider_cooldown_until(agent)
        if until is None:
            return False
        _hold_or_skip_provider_limit(task, agent, until)
        return True

    def _cascade_completed_duplicate_survivor(blocked_id: str) -> None:
        """Close the race where the standing verdict predates the handoff."""
        blocked_ctx = q().get_task_context(blocked_id) or {}
        survivor_id = blocked_ctx.get("duplicate_review_survivor")
        if not isinstance(survivor_id, str):
            return
        survivor = q().get_task(survivor_id)
        if (survivor is None or survivor.status != "completed"
                or survivor.task_type != "review"):
            return
        ctx = survivor.context if isinstance(survivor.context, dict) else {}
        if ctx.get("duplicate_review_lineage_from") != blocked_id:
            return
        result = q().get_result(survivor_id)
        if result is None or result.status != "completed":
            return
        pr = result.pr_number or ctx.get("pr_number")
        repo = str(ctx.get("repo") or "")
        if pr and not review_publication_decision(
                ctx, pr, repo=repo, repo_cwd=_any_worktree_path()).publish:
            return
        verdict = _resolve_verdict(result)
        if verdict == "request_changes" and _review_result_is_actionable(result):
            _auto_enqueue_fix(survivor_id, repo=repo)
        elif verdict == "approve":
            if ctx.get("no_tester"):
                logger.warning("duplicate review %s has no tester; merge remains blocked",
                               survivor_id)
            else:
                _auto_enqueue_test(survivor_id, repo=repo)

    def _record_prepared_base(task: TaskRequest, role: str, prepared_sha: str,
                              caller: str, worktree_path: str = "") -> bool:
        """Persist the exact prepared base, including an explicit unknown (#358).

        An implementer whose preparation returned nothing may fall back to the
        caller-supplied ``worktree_base_sha`` only when that commit is the
        worktree's current HEAD (review-98317bcb). The recorded field is also
        where an earlier fallback wrote its own SHA, so an unverified re-read
        would pin a base the worktree has already left.
        """
        try:
            base_key = "worktree_base_sha" if role == "implementer" else "reviewed_sha"
            prep_error = (task.context or {}).get("prep_error")
            source = (task.context or {}).get("prep_error_base_source")
            caller_base = (_object_id_or_empty((task.context or {}).get("worktree_base_sha"))
                           if role == "implementer" else "")
            if prep_error and source not in ("caller", "head"):
                prepared_sha = ""
            caller_when_unknown = not prep_error and not prepared_sha and bool(caller_base)
            if caller_when_unknown:
                wt = worktree_path or (worktree_map.get(role) if worktree_map else "") or ""
                head = _object_id_or_empty(_worktree_head(wt)) if wt else ""
                if head.lower() != caller_base.lower():
                    logger.warning(
                        "%s: %s caller base %s is not the worktree HEAD %s — "
                        "recording the base as unknown", caller, task.task_id,
                        caller_base[:9], head[:9] or "?")
                    caller_when_unknown = False
            if caller_when_unknown:
                prepared_sha = caller_base
            base_status = "known" if prepared_sha else "unknown"
            if caller_when_unknown:
                base_status = "caller_when_prep_unknown"
            if prep_error and prepared_sha:
                base_status = ("caller_after_prep_error" if source == "caller"
                               else "head_after_prep_error")
            base_context = {
                base_key: prepared_sha or None,
                "worktree_base_status": base_status,
            }
            base_context["prep_error"] = prep_error or None
            base_context["prep_error_base_source"] = source if prep_error else None
            rebase_target = str((task.context or {}).get("rebase_onto") or "").strip()
            if role == "implementer" and rebase_target:
                # #908: pin the target as dispatched, so a fix round's rebase
                # survives the target moving before its result is verified.
                wt = worktree_path or (worktree_map.get(role) if worktree_map else "") or ""
                base_context["rebase_onto_floor_sha"] = resolve_rebase_floor_sha(
                    wt, rebase_target)
            landed = (task.context or {}).get("sync_landed_bases", {})
            if isinstance(landed, dict):
                record = landed.get(role)
                if not isinstance(record, dict) and len(landed) == 1:
                    record = next(iter(landed.values()))
                if isinstance(record, dict):
                    base_context.update({
                        "sync_base_requested_ref": record.get("requested_ref"),
                        "sync_base_actual_ref": record.get("actual_ref"),
                        "sync_base_sha": record.get("sha"),
                        "sync_base_status": record.get("status", "unknown"),
                    })
            if role in ("reviewer", "tester"):
                if not retry_on_sqlite_lock(q().record_prepared_review_base, task.task_id, base_context):
                    if role == "reviewer":
                        _cascade_completed_duplicate_survivor(task.task_id)
                    return False
            else:
                retry_on_sqlite_lock(q().patch_context, task.task_id, base_context)
            task.context = {**(task.context or {}), **base_context}
            return True
        except Exception as exc:
            logger.exception("%s: could not record prepared base for %s", caller, task.task_id)
            if is_sqlite_locked_error(exc):
                raise
            return False

    app.state.record_prepared_base = _record_prepared_base

    def _complete_suppressed_review(task: TaskRequest, decision) -> bool:
        """End a suppressed review as a COMPLETED review carrying the standing verdict.

        ⛔Not `blocked`, and not `failed`. A suppression is "the review was
          deliberately skipped because a verdict already stands", which is a
          *reused judgement*, not an absent one. Every consumer that reads a
          terminal review reads it as a failure otherwise, and each of them
          then spends exactly what the canary exists to save:

          * `loop.handle_review_result` mapped it to `review_failed`, so
            `next_review_action` retried it twice and then gave up;
          * `blocked` is in `loop._DEAD_REVIEW_STATUSES`, so `enqueue_review`
            refused to reuse the task and minted a fresh `review-<uuid8>` at the
            identical head — which the canary suppressed again, one more canary
            receipt each time round;
          * the server-side cascade (`auto_enqueue_fix`) drops any review whose
            status is not `completed`, so the fix round never happened and the
            lineage simply stopped.

          Writing the standing verdict and its findings instead makes both
          paths take the ordinary `request_changes` branch: the fix step runs
          exactly as it would have after a real re-review, and the only thing
          that did not happen is the reviewer invocation.

        Returns ``True`` only once the terminal state is readable in the DB —
        the caller dispatches normally otherwise, so an unrecordable
        suppression can never silently swallow a review.
        """
        if not any(t.task_id == task.task_id
                   for t in q().list_tasks(status="in_progress")):
            return False
        ctx = task.context if isinstance(task.context, dict) else {}
        pr_number = ctx.get("pr_number", getattr(task, "pr_number", None))
        try:
            pr_number = (int(pr_number)
                         if pr_number is not None and not isinstance(pr_number, bool)
                         else None)
        except (TypeError, ValueError):
            pr_number = None
        findings = _canary.reuse_findings(
            getattr(decision, "standing_findings", None) or [],
            decision.standing_review_task_id)
        result = TaskResult(
            task_id=task.task_id, status="completed", summary=_canary.SUPPRESSED_REASON,
            verdict="request_changes", findings=findings, pr_number=pr_number,
        )
        if not q().suppress_review_atomically(
            task.task_id, result, decision_source=decision.decision_source,
            recommendation=decision.recommendation(),
            counterfactual=decision.counterfactual, reason=decision.reason,
        ):
            return False
        # These audit sinks are deliberately post-commit best effort.  They
        # cannot turn a committed suppression into a provider dispatch.
        try:
            _attr = q().get_attribution(task.task_id)
            record_context_event(
                _context_events_path, "task_completed",
                task_id=task.task_id, reason=_canary.SUPPRESSED_REASON,
                project=(_attr or {}).get("project"), role=(_attr or {}).get("role"),
                agent=(_attr or {}).get("agent"), context_id=(_attr or {}).get("context_id"),
            )
            if _attr:
                append_attribution_jsonl(_attr_jsonl_path, _attr)
        except Exception:
            logger.exception("tokenomics canary: post-commit audit failed for %s", task.task_id)
        # ⛔The cascade lives on the HTTP result endpoint, and this result never
        #   goes through it — the suppression writes it from inside dispatch. So
        #   drive the same transition here, or the reused verdict is recorded and
        #   nothing acts on it, which is the lineage stall from the other
        #   direction. `auto_enqueue_fix` is idempotent per review round and
        #   swallows its own errors (#244).
        try:
            _auto_enqueue_fix(task.task_id, repo=str(ctx.get("repo") or ""))
        except Exception:
            logger.exception(
                "tokenomics canary: fix cascade failed for suppressed review %s",
                task.task_id)
        return True

    def _tokenomics_canary_gate(task: TaskRequest, reviewed_sha: str) -> bool:
        """SEV-0 §11 ONE-TASK canary. ``True`` means this review was suppressed.

        The only behaviour change the matched evidence (quota-core
        ``sev0/phaseb-80-contract-emitter`` 869a3cf) supports: do not send a
        reviewer to a commit that a standing ``request_changes`` already
        describes. Every other review is evaluated, recorded and dispatched
        exactly as before.

        ⛔Fails open, in three places. An evaluation error, a receipt-write
          error, or an unarmed pin all end in a normal dispatch. Suppression is
          the narrow path and it only runs when everything about it is known
          and written down — a suppression nobody can read afterwards would be
          indistinguishable from the dispatcher silently losing the task.
        """
        try:
            context = task.context if isinstance(task.context, dict) else {}
            parent_id = context.get("prev_task_id")
            parent = q().get_task(parent_id) if isinstance(parent_id, str) and parent_id else None

            def _reviewed_artifact_kind() -> Optional[str]:
                current = parent
                seen = set()
                while current is not None and current.task_id not in seen:
                    seen.add(current.task_id)
                    if current.task_type == "implement":
                        kind = declared_artifact_kind(current)
                        if kind is not None:
                            return kind
                    current_context = current.context if isinstance(current.context, dict) else {}
                    previous_id = current_context.get("prev_task_id")
                    current = (q().get_task(previous_id) if isinstance(previous_id, str)
                               and previous_id else None)
                return None

            def _lineage_root_for(task_id: str) -> str:
                tasks_by_id: dict[str, TaskRequest] = {}
                current = task if task_id == task.task_id else q().get_task(task_id)
                while current is not None and current.task_id not in tasks_by_id:
                    tasks_by_id[current.task_id] = current
                    current_context = current.context if isinstance(current.context, dict) else {}
                    previous_id = current_context.get("prev_task_id")
                    current = (q().get_task(previous_id) if isinstance(previous_id, str)
                               and previous_id else None)
                first = tasks_by_id.get(task_id)
                return _lineage_root_task_id(tasks_by_id, first) if first else ""

            decision = _canary.evaluate_review_dispatch(
                task, reviewed_sha=reviewed_sha or "",
                standing_lookup=q().standing_request_changes_review,
                project=_server_identity()["project"],
                reviewed_artifact_kind=_reviewed_artifact_kind(),
                lineage_root_lookup=_lineage_root_for,
                evidence_lookup=_canary.github_comment_evidence,
            )
        except Exception:
            logger.exception(
                f"tokenomics canary: evaluation failed for {task.task_id} — dispatching")
            return False
        # Persist an intent-only receipt first. ``applied=true`` is written
        # only after the terminal transition below is observable in the DB.
        _recommendation = decision.recommendation()
        if decision.applied:
            _recommendation["applied"] = False
            _recommendation["transition_pending"] = True
        try:
            retry_on_sqlite_lock(
                q().record_tokenomics_canary_receipt,
                task.task_id,
                decision_source=decision.decision_source,
                recommendation=_recommendation,
                applied=False,
                counterfactual=decision.counterfactual,
                reason=decision.reason,
                cea_receipt_id=q().task_receipt_id(task.task_id),
            )
        except Exception:
            # ⛔Dispatch anyway. The receipt IS the canary's output; applying a
            #   suppression we could not record would spend the experiment and
            #   produce no measurement.
            logger.exception(
                f"tokenomics canary: receipt write failed for {task.task_id} — dispatching")
            return False
        if not decision.applied:
            if decision.extra.get("condition_holds"):
                logger.info(
                    f"tokenomics canary (shadow): {task.task_id} would be suppressed "
                    f"— {decision.reason}; standing request_changes "
                    f"{decision.standing_review_task_id} on {decision.target} "
                    f"@ {(decision.reviewed_sha or '?')[:9]}")
            return False
        if not _complete_suppressed_review(task, decision):
            try:
                _recommendation["transition_pending"] = False
                retry_on_sqlite_lock(
                    q().record_tokenomics_canary_receipt,
                    task.task_id, decision_source=decision.decision_source,
                    recommendation=_recommendation, applied=False,
                    counterfactual=decision.counterfactual,
                    reason="suppression_transaction_failed",
                    cea_receipt_id=q().task_receipt_id(task.task_id),
                )
            except Exception:
                logger.exception("tokenomics canary: could not record failed suppression for %s",
                                 task.task_id)
            logger.error(
                "tokenomics canary: could not confirm suppression for %s — dispatching",
                task.task_id,
            )
            return False
        logger.warning(
            f"tokenomics canary APPLIED: not dispatching review {task.task_id} — "
            f"{decision.standing_review_task_id} already stands as request_changes "
            f"on {decision.target} @ {(decision.reviewed_sha or '?')[:9]}. "
            f"Counterfactual: {decision.counterfactual}. "
            f"Roll back by unsetting {_canary.CANARY_ENV} (no restart).")
        return True

    # Expose watchdog tick on app.state so tests can drive it deterministically
    # without the asyncio loop. Production code never reads this attribute.
    app.state.reminded_task_ids = reminded_task_ids
    app.state.watchdog_expiry_counts = watchdog_expiry_counts

    def _try_push_next(role: str) -> None:
        """Legacy wake hook: dispatcher polling owns task delivery."""
        return

    def _try_push_discuss(agent: Optional[str]) -> None:
        """Legacy wake hook: dispatcher polling owns discuss delivery."""
        return

    def _resolve_pane_for_row(row: dict) -> Optional[str]:
        """Find the pane assigned to an in_progress task row. Mirrors the routing
        used by _try_push_next / _try_push_discuss so the watchdog inspects
        the same pane that received the task."""
        if not pane_map:
            return None
        ctx = row.get("context") or {}
        task_type = row["task_type"]
        if task_type == "discuss":
            agent = ctx.get("agent") if isinstance(ctx, dict) else None
            return (pane_map.get(agent) or pane_map.get(pane_provider(agent))) if agent else None
        if isinstance(ctx, dict) and ctx.get("agent_override"):
            override = ctx["agent_override"]
            return pane_map.get(override) or pane_map.get(pane_provider(override))
        role = _TYPE_TO_ROLE.get(task_type)
        return pane_map.get(role) if role else None

    _test_command_seen: list = [None]

    def _check_test_command() -> None:
        """#1329: a test_command that selection cannot read runs the full suite
        on every row. Say so once per command. Files are parsed only when changed."""
        if not state_path:
            return
        project_name = _server_identity()["project"]

        def _stamp(path: str):
            try:
                st = os.stat(path)
            except OSError:
                return None
            return st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

        stamp = (_stamp(state_path),
                 _stamp(os.path.join(_state_base(), project_name, _STATE_SCOPE_FILE)))
        if stamp == _test_command_seen[0]:
            return
        try:
            with open(state_path) as file:
                refused = _unreadable_test_command(json.load(file), project_name)
        except (OSError, ValueError) as exc:
            # Bad content stays bad until the file changes; a failed read may not.
            if not isinstance(exc, OSError) and not isinstance(exc.__cause__, OSError):
                _test_command_seen[0] = stamp
            return
        if refused:
            command, word = refused
            kind = f"{TEST_COMMAND_NOTICE}:{hashlib.sha256(command.encode()).hexdigest()}"
            _coordinator_notice(
                TEST_COMMAND_NOTICE_ID, kind,
                f"project={project_name} test selection cannot read {word!r} in "
                "test_command; every test row runs the full suite")
            # No stored claim (tasks DB locked): try again on the next tick.
            if q().coordinator_notice_detail(TEST_COMMAND_NOTICE_ID, kind) is None:
                return
        _test_command_seen[0] = stamp

    post_review_state: dict = {}

    def _watchdog_tick(now: float) -> dict:
        """One pass of the heartbeat watchdog. Returns a summary of actions for
        observability and tests:

        - ``bumped``  — task_ids whose last_activity_at we refreshed
        - ``reminded`` — task_ids that received a nudge for the first time
        - ``timed_out`` — task_ids that we auto-failed
        - ``recovered`` — unstarted dispatcher claims returned to pending
        """
        actions: dict = {"bumped": [], "reminded": [], "timed_out": []}
        try:
            _retry_unstopped_script_suites()
        except Exception:
            logger.exception("watchdog: orphaned script suite retry failed")
        # #342 E3: record-only catch-up when quota-core publishes a task's
        # decision after admission. A shadow read/write cannot stop watchdog.
        try:
            q().reresolve_tokenomics_shadow_receipts()
        except Exception:
            logger.exception("watchdog: tokenomics shadow re-resolution failed")
        try:
            for op_id, kind in q().advance_work_intents(now):
                _coordinator_notice("work-intent:" + op_id, kind,
                                    "work intent requires coordinator action")
        except Exception:
            logger.exception("watchdog: work intent liveness failed")
        try:
            for notice_task_id, notice_kind in q().retryable_coordinator_notices():
                _coordinator_notice(notice_task_id, notice_kind, "delivery retry")
        except Exception:
            logger.exception("watchdog: coordinator notice retry failed")
        try:
            _check_test_command()
        except Exception:
            logger.exception("watchdog: test_command check failed")
        try:
            _post_review.tick(q(), project or q().queue_project, _coordinator_notice,
                              now=now, state=post_review_state)
        except Exception:
            logger.exception("watchdog: post-review test notices failed")
        # #499 r0 HIGH: claude_cloud dispatches have no pane and are
        # otherwise invisible to this pane-oriented watchdog (every check
        # below resolves a pane per row and skips rows with none) — without
        # this, a cloud dispatch never completes and permanently occupies a
        # concurrency slot. Reconciled here, on the SAME periodic trigger
        # this watchdog already runs on, rather than a new scheduler.
        # Independent of pane_map so a cloud-only deployment (no tmux panes
        # configured at all) still reconciles.
        try:
            _reconcile_cloud_and_notify()
            if _claude_cloud.cloud_shadow_enabled():
                _claude_cloud.reconcile_shadow_reviews(q())
        except Exception:
            logger.exception("watchdog: claude_cloud reconciliation failed")
        try:
            _reconcile_chatgpt_reviews()
        except Exception:
            logger.exception("watchdog: chatgpt review reconciliation failed")
        try:
            for successor_id in q().readmit_parked_owner_conflicts():
                successor = q().get_task(successor_id)
                if successor is not None:
                    _try_push_next(_TYPE_TO_ROLE.get(successor.task_type, "implementer"))
        except Exception:
            logger.exception("watchdog: owner approval re-admission failed")
        rows = q().list_in_progress_with_activity()
        # A claim can commit before record_dispatch writes its lease. If that
        # write fails, no worker exists and ordinary expiry would mark the task
        # timed_out instead of making it runnable again.
        try:
            recover_after = float(os.getenv("AGENT_CREW_DISPATCH_CLAIM_RECOVER_SECONDS", "900"))
            if not math.isfinite(recover_after) or recover_after <= 0:
                raise ValueError("recovery interval must be positive")
        except ValueError:
            logger.warning("watchdog: invalid dispatcher claim recovery interval; using 900s")
            recover_after = 900.0
        active_dispatches = getattr(app.state, "dispatcher_active_tasks", {}) or {}
        recovered = set()
        for row in rows:
            claimed_at = row["last_activity_at"]
            if (row["claim_source"] != "dispatcher" or not claimed_at or
                    now - claimed_at < recover_after or row["lease_owner"] or
                    row["dispatched_at"] >= claimed_at or
                    (row["last_heartbeat_at"] or 0.0) > now - recover_after or
                    row["task_id"] in active_dispatches):
                continue
            try:
                if retry_on_sqlite_lock(
                        q().requeue_dispatcher_claim,
                        row["task_id"], unstarted_before=now - recover_after):
                    recovered.add(row["task_id"])
                    actions.setdefault("recovered", []).append(row["task_id"])
                    reason = "dispatcher_unstarted"
                    watchdog_expiry_counts[reason] = watchdog_expiry_counts.get(reason, 0) + 1
                    logger.error("WATCHDOG RECOVER: task_id=%s reason=%s count=%d",
                                 row["task_id"], reason, watchdog_expiry_counts[reason])
                else:
                    logger.warning("watchdog: unstarted claim recovery refused for %s",
                                   row["task_id"])
            except Exception:
                logger.exception("watchdog: failed to recover unstarted claim %s", row["task_id"])
        rows = [row for row in rows if row["task_id"] not in recovered]
        try:
            orphan_grace = float(os.getenv("AGENT_CREW_ORPHAN_GRACE_S", "1800"))
            if not math.isfinite(orphan_grace) or orphan_grace < 0:
                raise ValueError("grace must be non-negative and finite")
        except ValueError:
            logger.warning("watchdog: invalid orphan grace; using 1800s")
            orphan_grace = 1800.0
        expired_orphans: set[str] = set()
        for row in rows:
            lease_end = row.get("lease_expires_at")
            if lease_end is None or not math.isfinite(lease_end):
                continue
            # #887: a heartbeat proves liveness only while it is fresh. The
            # lease is not renewed, so a heartbeat after it moves the deadline
            # to heartbeat+grace — never exempts the row forever.
            last_heartbeat = row.get("last_heartbeat_at") or 0.0
            if not math.isfinite(last_heartbeat):
                last_heartbeat = 0.0
            if now <= max(lease_end, last_heartbeat) + orphan_grace:
                continue
            task_id = row["task_id"]
            if task_id in _unstopped_script_orphans:
                continue
            active = active_dispatches.get(task_id)
            if active is not None and (not hasattr(active, "done") or not active.done()):
                continue
            with _active_dispatch_lock:
                entry = _active_dispatch_processes.get(task_id)
                proc = entry.proc if isinstance(entry, _DispatchSlot) else entry
                live_child = entry is not None and (proc is None or
                                                     getattr(proc, "returncode", None) is None)
            if live_child:
                continue
            pane_id = row.get("dispatch_pane_id") or row.get("dispatch_target", "")
            if pane_id.startswith("%"):
                try:
                    if pane_busy_fn and pane_busy_fn(pane_id):
                        continue
                except Exception:
                    logger.exception("watchdog: orphan pane activity check failed for %s", task_id)
                    continue
            if _fail_if_active(task_id, "orphan_lease_expired", status="timed_out",
                               details={"lease_expires_at": lease_end,
                                        "grace_seconds": orphan_grace}):
                expired_orphans.add(task_id)
                actions["timed_out"].append(task_id)
                watchdog_expiry_counts["orphan_lease_expired"] = (
                    watchdog_expiry_counts.get("orphan_lease_expired", 0) + 1)
                logger.error("WATCHDOG TIMEOUT: task_id=%s reason=orphan_lease_expired "
                             "count=%d", task_id,
                             watchdog_expiry_counts["orphan_lease_expired"])
        rows = [row for row in rows if row["task_id"] not in expired_orphans]
        in_progress_ids = {r["task_id"] for r in rows}
        # Drop completed/failed tasks from the reminder dedupe set so a recycled
        # task_id (or a re-enqueued retry) doesn't get its reminder suppressed.
        reminded_task_ids.intersection_update(in_progress_ids)

        # Dispatcher claims own a subprocess rather than a tmux conversation.
        # A busy pane belongs to whichever task runs there now; it must never
        # refresh an older dispatcher row's activity. Expire a displaced row
        # immediately, or an idle row after its live-process leash, even when
        # no pane reminder was delivered.
        script_claims: set[str] = set()
        for row in rows:
            if (row["task_type"] == "test" and
                    row.get("dispatch_agent") == _script_tester.SCRIPT_TESTER and
                    row.get("dispatch_target") == "script_tester"):
                task_id = row["task_id"]
                script_claims.add(task_id)
                if task_id in _unstopped_script_orphans:
                    continue
                # A failing head runs the same suite again on base. Bound both
                # runs and checkout setup, regardless of pane/dispatcher claim.
                stored_timeout = (row.get("context") or {}).get("script_test_timeout_s")
                stored_rerun_budget = (row.get("context") or {}).get(
                    "script_test_rerun_budget_s")
                state = {"test_timeout_s": stored_timeout} if stored_timeout is not None else {}
                if stored_timeout is None and state_path and os.path.exists(state_path):
                    try:
                        with open(state_path) as file:
                            state = json.load(file)
                    except (OSError, ValueError):
                        logger.exception("watchdog: could not read script test config")
                if stored_rerun_budget is not None:
                    state["script_test_rerun_budget_s"] = stored_rerun_budget
                budget = _script_tester.watchdog_timeout_seconds(state, timeout_seconds)
                last_activity = max(row["last_activity_at"],
                                    row.get("last_heartbeat_at") or 0.0,
                                    row.get("dispatched_at") or 0.0) or now
                idle_for = max(0.0, now - last_activity)
                if idle_for >= budget and _fail_if_active(
                        task_id, "watchdog_script_test_timeout", status="timed_out",
                        details={"idle_seconds": round(idle_for, 1),
                                 "threshold_seconds": budget}):
                    actions["timed_out"].append(task_id)
                    watchdog_expiry_counts["script_test_timeout"] = (
                        watchdog_expiry_counts.get("script_test_timeout", 0) + 1)
                continue
            if row.get("claim_source") != "dispatcher":
                continue
            task_id = row["task_id"]
            pane_id = _resolve_pane_for_row(row)
            later = next((candidate["task_id"] for candidate in
                          q().later_dispatcher_tasks_same_role(task_id)
                          if _resolve_pane_for_row(candidate) == pane_id), None) if pane_id else None
            # Dispatcher output or process heartbeats extend the idle lease;
            # last_activity_at alone is not refreshed for these claims.
            last_activity = max(row["last_activity_at"], row.get("last_heartbeat_at") or 0.0,
                                row.get("dispatched_at") or 0.0) or now
            idle_for = max(0.0, now - last_activity)
            effective_timeout = timeout_seconds
            if pane_id:
                try:
                    _pane_state = pane_liveness_fn(pane_id)
                    if _pane_state == "alive":
                        effective_timeout *= alive_timeout_multiplier
                    elif _pane_state != "dead":
                        logger.warning("watchdog: pane liveness unknown task=%s pane=%s",
                                       task_id, pane_id)
                        effective_timeout *= alive_timeout_multiplier
                except Exception:
                    logger.exception("watchdog: dispatcher pane liveness failed for %s", pane_id)
                    effective_timeout *= alive_timeout_multiplier
            reason = ("dispatcher_superseded" if later else
                      "dispatcher_idle" if idle_for >= effective_timeout else "")
            if not reason:
                continue
            details = {"idle_seconds": round(idle_for, 1),
                       "threshold_seconds": effective_timeout,
                       "pane_id": pane_id, "later_task_id": later}
            if _fail_if_active(task_id, f"watchdog_{reason}",
                               status="timed_out", details=details):
                actions["timed_out"].append(task_id)
                watchdog_expiry_counts[reason] = watchdog_expiry_counts.get(reason, 0) + 1
                logger.error("WATCHDOG TIMEOUT: task_id=%s reason=%s "
                             "idle_for=%.0fs count=%d", task_id, reason,
                             idle_for, watchdog_expiry_counts[reason])

        return actions

    # Stash the tick for tests; harmless in production (never read by handlers).
    app.state.watchdog_tick = _watchdog_tick

    async def _periodic_tick_loop(name: str, interval: float, tick: Callable[[], Any],
                                  on_result: Optional[Callable[[Any], None]] = None) -> None:
        """#1390: run a synchronous tick in a worker thread, one at a time.

        A tick that writes through ``q()`` can sit in SQLite's busy handler for
        the whole busy_timeout while a ``/result`` transaction holds the write
        lock. On the event loop that stalled every request (8114: ``/health``
        88 s with ``lock_wait_ms=0``). In a thread only the tick waits.

        Single-flight like the dispatcher's ``_start_refresh``: a tick still
        running at the next interval is not doubled up; the interval is skipped
        and one warning is logged until it finishes. Cancelling the loop waits
        up to 1 s for an in-flight tick, then drops it; the thread finishes its
        current statement and its result is discarded. The tick has its own one-thread executor rather than
        the loop's default one: ``asyncio.run`` joins the default executor on
        exit, so a tick parked in busy_timeout would otherwise hold shutdown.
        """
        in_flight: Optional[asyncio.Future] = None
        skip_logged = False
        executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"crew-{name}-tick")

        def _report(done: asyncio.Future) -> None:
            if done.cancelled():
                return
            try:
                result = done.result()
            except Exception:
                logger.exception("%s tick raised — continuing", name)
                return
            if on_result is not None:
                try:
                    on_result(result)
                except Exception:
                    logger.exception("%s tick result handling raised — continuing", name)

        try:
            while True:
                await asyncio.sleep(interval)
                if in_flight is not None and not in_flight.done():
                    if not skip_logged:
                        logger.warning("%s tick still running; skipping this interval", name)
                        skip_logged = True
                    continue
                skip_logged = False
                in_flight = asyncio.get_running_loop().run_in_executor(executor, tick)
                in_flight.add_done_callback(_report)
        except asyncio.CancelledError:
            # A tick about to finish gets a short grace so its bookkeeping
            # lands; one parked in busy_timeout is dropped, not waited for.
            if in_flight is not None and not in_flight.done():
                with contextlib.suppress(Exception):
                    await asyncio.wait({in_flight}, timeout=1.0)
                in_flight.cancel()
            return
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    async def _watchdog_loop() -> None:
        """Periodic background sweep, off the event loop. Cancels cleanly on shutdown."""
        await _periodic_tick_loop("watchdog", watchdog_interval,
                                  lambda: _watchdog_tick(time.time()))

    def _anomaly_tick() -> dict:
        """Sync entry point for the wrong-repo anomaly sweep (Issue #80)."""
        return check_wrong_repo(state_path=state_path)

    # Stash for tests (drive without the asyncio loop).
    app.state.anomaly_tick = _anomaly_tick

    def _log_anomaly_result(result: dict) -> None:
        if result.get("anomalies"):
            logger.warning(
                f"anomaly sweep: {result['anomalies']} wrong-repo events "
                f"(notified={result.get('notified')})"
            )

    async def _anomaly_loop() -> None:
        """Periodic wrong-repo sweep, off the event loop. Cancels cleanly on shutdown."""
        await _periodic_tick_loop("anomaly", anomaly_interval, _anomaly_tick,
                                  on_result=_log_anomaly_result)

    # ── Headless dispatcher (subprocess-per-task model) ──────────────────────
    # Built from state.json's role assignment. A broken state blocks dispatch.
    # Recheck its mtime before dispatch so a live role change takes effect.
    try:
        _DISPATCH_ROLE_TO_AGENT: dict[str, str] = _load_role_to_agent(state_path)
        _ROLE_MAP_REFUSAL: RoleResolutionError | None = None
    except RoleResolutionError as exc:
        _DISPATCH_ROLE_TO_AGENT = {}
        _ROLE_MAP_REFUSAL = exc
        logger.error("dispatcher: role configuration refused: %s", exc)

    def _notice_role_map_refusal() -> bool:
        if _ROLE_MAP_REFUSAL is None:
            return False
        for pending in q().list_tasks(status="pending"):
            if pending.status == "pending" and pending.task_type in TASK_TYPE_TO_ROLE:
                coordinator_notice_once(q(), pending.task_id, "role_resolution_refused",
                                        f"reason={_ROLE_MAP_REFUSAL.reason}")
        return True
    def _role_map_stamp():
        if not state_path:
            return None
        stamps = []
        for path in (state_path, os.path.join(os.path.dirname(state_path), "fallback_chains.json")):
            try:
                stat = os.stat(path)
                stamps.append((stat.st_mtime_ns, stat.st_size, stat.st_ino, stat.st_mode))
            except OSError:
                stamps.append(None)
        return tuple(stamps)

    _role_map_cached_stamp = _role_map_stamp()
    logger.info("dispatcher: effective role map at startup: %s", _DISPATCH_ROLE_TO_AGENT)

    _DISPATCH_DISCUSS_WORKTREES = _load_discuss_worktrees(state_path)

    def _refresh_role_map() -> None:
        nonlocal _role_map_cached_stamp, _ROLE_MAP_REFUSAL
        stamp = _role_map_stamp()
        if stamp == _role_map_cached_stamp:
            _notice_role_map_refusal()
            return
        try:
            mapping = _load_role_to_agent(state_path)
            _ROLE_MAP_REFUSAL = None
        except RoleResolutionError as exc:
            mapping = {}
            _ROLE_MAP_REFUSAL = exc
            logger.error("dispatcher: role configuration refused: %s", exc)
        _role_map_cached_stamp = stamp
        if _state_worktree_map and not _WORKTREE_SYNC_DISABLED:
            refreshed_worktrees = _load_worktree_map(state_path)
            worktree_map.update(refreshed_worktrees)
            for role in tuple(worktree_map):
                if role not in refreshed_worktrees:
                    worktree_map.pop(role)
        refreshed_discuss = _load_discuss_worktrees(state_path)
        _DISPATCH_DISCUSS_WORKTREES.clear()
        _DISPATCH_DISCUSS_WORKTREES.update(refreshed_discuss)
        if mapping != _DISPATCH_ROLE_TO_AGENT:
            _DISPATCH_ROLE_TO_AGENT.update(mapping)
            for role in tuple(_DISPATCH_ROLE_TO_AGENT):
                if role not in mapping:
                    _DISPATCH_ROLE_TO_AGENT.pop(role)
        logger.info("dispatcher: state changed; effective role map: %s", mapping)
        _notice_role_map_refusal()

    def _provider_worktree(agent: str) -> Optional[str]:
        return (_DISPATCH_DISCUSS_WORKTREES.get(agent)
                or _DISPATCH_DISCUSS_WORKTREES.get(pane_provider(agent)))

    def _reroute_stale_bindings() -> list[str]:
        """#891: re-resolve role-bound providers from the CURRENT role map
        before any claim. A pending task bound to a backend that has since lost
        the task's role goes back to that role's current holder."""
        _refresh_role_map()
        moved: list[str] = []
        for provider in ROLE_BOUND_PROVIDERS:
            moved += q().reroute_stale_provider_bindings(
                provider, provider_task_types(provider, _DISPATCH_ROLE_TO_AGENT),
                reviewer_holder=_DISPATCH_ROLE_TO_AGENT.get("reviewer"))
        if moved:
            logger.warning("dispatcher: rerouted %s off a provider that no longer holds "
                           "their role (role map: %s)", moved, _DISPATCH_ROLE_TO_AGENT)
        return moved

    def _independent_review_providers(*, chatgpt_open: bool = False) -> list[str]:
        """#986/#1281: providers this dispatcher can actually hand a review to now,
        in preference order (claude_cloud first when cloud dispatch is on)."""
        out: list[str] = []
        if _claude_cloud.cloud_dispatch_enabled():
            out.append(_claude_cloud.CLOUD_PROVIDER_NAME)
        if chatgpt_open:
            out.append(_chatgpt_review.PROVIDER_NAME)
        project = _server_identity()["project"]
        candidates = [*_DISPATCH_ROLE_TO_AGENT.values(), *_DISPATCH_DISCUSS_WORKTREES]
        if gemini_athena_only_refusal(project, "gemini", task_type="review") is None:
            candidates.append("gemini")
        for agent in candidates:
            if (not agent or agent in out or agent in ROLE_BOUND_PROVIDERS
                    or agent == _script_tester.SCRIPT_TESTER
                    or role_policy_refusal("reviewer", agent, project)
                    or gemini_athena_only_refusal(project, agent, task_type="review")):
                continue
            # A local provider needs a checkout the dispatcher can resolve.
            if (_provider_worktree(agent)
                    or worktree_map.get(agent)
                    or any(worktree_map.get(r)
                           for r, a in _DISPATCH_ROLE_TO_AGENT.items() if a == agent)):
                out.append(agent)
        return out

    def _bind_independent_reviews() -> dict[str, list[str]]:
        """#986: before any claim, bind each review whose reviewer would be its
        implementer's provider to an independent dispatchable provider, or end
        it once as BLOCKED(INDEPENDENT_REVIEW_UNAVAILABLE) with one notice."""
        _refresh_role_map()
        outcome = q().bind_independent_reviews(
            _DISPATCH_ROLE_TO_AGENT.get("reviewer"), _independent_review_providers())
        if outcome["bound"]:
            logger.warning("dispatcher: bound %s to an independent reviewer (role map: %s)",
                           outcome["bound"], _DISPATCH_ROLE_TO_AGENT)
        _notice_independent_review_blocks(outcome["blocked"])
        return outcome

    def _notice_independent_review_blocks(task_ids: list[str]) -> None:
        for task_id in task_ids:
            task = q().get_task(task_id)
            block = ((task.context or {}).get("independent_review_block") or {}) if task else {}
            _coordinator_notice(
                task_id, "independent_review_unavailable",
                f"{INDEPENDENT_REVIEW_UNAVAILABLE} implementer={block.get('implementer_agent')} "
                f"reviewer={block.get('reviewer_agent')} pr={block.get('pr_number')} "
                f"owner={block.get('owner')} resume={block.get('resume_trigger')}")

    async def _dispatch_independent_cloud_reviews() -> None:
        """#986: a review bound to claude_cloud for independence dispatches on
        the cloud review adapter even when cloud holds no reviewer role. When the
        cloud CLI cannot run, the bound review ends once with the typed block."""
        if (not _claude_cloud.cloud_dispatch_enabled()
                or _DISPATCH_ROLE_TO_AGENT.get("reviewer") == _claude_cloud.CLOUD_PROVIDER_NAME):
            return
        outcome = await asyncio.to_thread(
            _claude_cloud.dispatch_cloud_for_role, q(),
            role="reviewer", task_type="review", state_path=state_path,
            review_guard_fn=_refuse_self_review,
            role_to_agent=dict(_DISPATCH_ROLE_TO_AGENT), independent_only=True)
        skip = outcome.skipped_reason or ""
        if skip.startswith("cli_unsupported:"):
            # #1390: block + notice write SQLite; keep them off the loop.
            await asyncio.to_thread(
                lambda: _notice_independent_review_blocks(q().block_independent_reviews(
                    _claude_cloud.CLOUD_PROVIDER_NAME, skip)))


    # #772: the test stage is a deterministic script, not a provider call.
    # One run at a time per server: suites share the repo's object store and
    # the base-result cache.
    def _script_tester_active() -> bool:
        _refresh_role_map()
        return _DISPATCH_ROLE_TO_AGENT.get("tester") == _script_tester.SCRIPT_TESTER

    def _run_script_test_task(task: TaskRequest) -> None:
        """Run one claimed test task by script and submit it like any result."""
        # Both entry points hold _script_test_lock. Give each attempt its own
        # wakeup before dispatch so a later claim never inherits a cancellation.
        cancelled = threading.Event()
        _script_waiters[task.task_id] = cancelled
        try:
            _dispatch_script_test(task, cancelled)
        finally:
            _script_waiters.pop(task.task_id, None)

    def _dispatch_script_test(task: TaskRequest, cancelled: threading.Event) -> None:
        state = {}
        if state_path and os.path.exists(state_path):
            try:
                with open(state_path) as f:
                    state = json.load(f)
            except (OSError, ValueError):
                logger.exception("script test: could not read %s", state_path)
        # Same P2 DISPATCH → EXECUTE_START → RESULT receipts as a pane or a
        # subprocess; the executor is this server, not a provider.
        test_config = _script_tester.resolve_test_config(state, "")
        lease_owner = f"script:{uuid.uuid4().hex}"
        try:
            nonce = retry_on_sqlite_lock(
                q().record_dispatch, task.task_id, channel="api",
                agent=_script_tester.SCRIPT_TESTER,
                target="script_tester", lease_owner=lease_owner,
                raise_on_locked=True,
                raise_on_error=True,
                context_patch={
                    "script_test_timeout_s": test_config.timeout_s,
                    "script_test_rerun_budget_s":
                        test_config.rerun_budget_s})
        except AdmissionRefused as exc:
            logger.warning("script test: dispatch refused for %s — %s", task.task_id, exc)
            return
        except Exception as exc:
            logger.exception("script test: dispatch record failed for %s", task.task_id)
            if is_sqlite_locked_error(exc):
                try:
                    retry_on_sqlite_lock(q().requeue, task.task_id, reason="record_dispatch_locked")
                except Exception:
                    logger.exception("script test: requeue after dispatch lock failed for %s", task.task_id)
            else:
                _fail_if_active(task.task_id, "dispatch_record_failed",
                                details={"error": str(exc)[:300], "exception_type": type(exc).__name__})
            return
        if nonce:
            started = retry_on_sqlite_lock(
                q().start_execution, task.task_id, nonce,
                presenter=_script_tester.SCRIPT_TESTER)
            if isinstance(started, dict) and started.get("go") is False:
                logger.warning("script test: start refused for %s — %s", task.task_id,
                               started.get("reason"))
                return
        repo_path = _any_worktree_path()
        try:
            retry_on_sqlite_lock(
                q().record_attribution,
                task_id=task.task_id, project=_server_identity()["project"],
                agent=_script_tester.SCRIPT_TESTER, role="tester", task_type="test",
                worktree_path=repo_path, git_branch=task.branch or "",
                status="in_progress", provider_session_id=None, started_at=time.time(),
            )
        except Exception as exc:
            logger.exception("script test: attribution record failed for %s", task.task_id)
            if is_sqlite_locked_error(exc):
                try:
                    retry_on_sqlite_lock(q().requeue, task.task_id, reason="attribution_unrecorded")
                except Exception:
                    logger.exception("script test: requeue after attribution lock failed for %s", task.task_id)
            else:
                _fail_if_active(task.task_id, "attribution_unrecorded",
                                details={"error": str(exc)[:300], "exception_type": type(exc).__name__})
            return
        # #1082: a loaded host holds the full suite. The row stays in_progress;
        # each load reading is a heartbeat so the watchdog does not expire the
        # wait, and one typed event marks the start of each wait.
        from agent_crew import auto_batch

        def check_active() -> bool:
            """Return False on a failed read, raise on confirmed loss of ownership."""
            if cancelled.is_set():
                raise _script_tester.HostSuiteAbandoned("cancelled")
            try:
                snapshot = q().get_task_status_and_lease(task.task_id)
            except (sqlite3.Error, TimeoutError):
                logger.warning("script test: liveness read failed for %s", task.task_id,
                               exc_info=True)
                snapshot = None
            # A DELETE that committed during a slow or failed read still wins.
            if cancelled.is_set():
                raise _script_tester.HostSuiteAbandoned("cancelled")
            if snapshot is None:
                return False
            status, owner = snapshot
            if status != "in_progress":
                raise _script_tester.HostSuiteAbandoned(status or "missing")
            if owner != lease_owner:
                raise _script_tester.HostSuiteAbandoned("lease_changed")
            return True

        def set_group(pgid: Optional[int], start_ticks: Optional[int]) -> bool:
            from agent_crew.host_suite import held_suite_slot
            if cancelled.is_set():
                raise _script_tester.HostSuiteAbandoned("cancelled")
            return retry_on_sqlite_lock(
                q().set_script_group, task.task_id, lease_owner, pgid, start_ticks,
                held_suite_slot.get() if pgid else None)

        ctx = task.context if isinstance(task.context, dict) else {}
        pr_num = ctx.get("pr_number") if ctx.get("pr_number") is not None else task.pr_number
        pr_num = pr_num if type(pr_num) is int and pr_num > 0 else None
        pr_repo = str(ctx.get("repo") or "").strip()

        def _read_pr_state() -> str:
            from agent_crew.github import pr_state
            return pr_state(pr_num, repo=pr_repo) if pr_repo else "unknown"

        ws = q().get_suite_wait_state(task.task_id)
        initial_resume = (_script_tester.HostSuiteResume(
            ws["ticket_id"], ws["enqueued_at"], ws["enqueued_wall"], ws["boot_id"]) if ws else None)
        load_gate = _script_tester.HostLoadGate.from_env(
            port=port, cancel_event=cancelled, check_active=check_active,
            read_pr_state=_read_pr_state if pr_num is not None else None,
            on_pr_check_error=lambda f: q().record_exec_event(
                task.task_id, _script_tester.PR_CHECK_UNREAD_EVENT, pr_number=pr_num, repo=pr_repo, **f),
            on_head_failed=lambda f: q().record_exec_event(task.task_id, _script_tester.HEAD_FAILED_EVENT, **f),
            initial_resume=initial_resume, keep_queued=True,
            on_ticket_registered=lambda r: q().record_suite_enqueue(
                task.task_id, enqueued_at=r.enqueued_at, enqueued_wall=r.enqueued_wall, boot_id=r.boot_id),
            on_slot_acquired=lambda: q().record_suite_slot_acquired(task.task_id),
            on_acquired=lambda: auto_batch.at_acquire(q(), task, repo_path),
            on_wait_start=lambda fields: q().record_exec_event(
                task.task_id, _script_tester.HOST_BUSY_WAIT_EVENT, **fields),
            on_check=lambda _reading: q().record_heartbeat(
                task.task_id, source=_script_tester.HOST_BUSY_WAIT_EVENT),
            on_deferred=lambda fields: (
                q().patch_context(task.task_id, {"script_test_deferred": fields}),
                q().record_exec_event(task.task_id, "host_suite_deferred", **fields)))
        try:
            result = _script_tester.execute_test_task(
                task, repo=repo_path, state=state,
                cache_dir=os.path.join(os.path.dirname(db_path), "script_test_cache"),
                receipt_lookup=q().iter_script_test_results, load_gate=load_gate,
                project=_server_identity()["project"], set_group=set_group,
                suite_marker=script_suite_marker(db_path, task.task_id))
            check_active()
        except _script_tester.HostSuiteAbandoned as exc:
            reason = str(exc)
            if reason in ("pr_closed", "pr_merged"):
                try:
                    if cancel_task_with_signal(
                        q(), task.task_id, state_path=state_path, pane_map=pane_map,
                        events_path=_context_events_path, reason=reason, expected_status="in_progress",
                    ).get("cancelled"):
                        _lineage_end_notice(task.task_id)
                except Exception:
                    logger.exception("script test: cancel for %s failed for %s", reason, task.task_id)
            q().record_exec_event(task.task_id, "host_suite_abandoned", reason=reason,
                                  lease_owner=lease_owner, unresolved_ticket_id=exc.unresolved_ticket_id)
            return
        except auto_batch.BatchHandoff:
            _try_push_next("reviewer")
            return
        script_record = result.error_info["script_test"]
        if script_record.get("effective_test_scope"):
            retry_on_sqlite_lock(
                q().record_test_economics,
                task.task_id,
                effective_test_scope=script_record["effective_test_scope"],
                test_scope_source=script_record["test_scope_source"],
                test_scope_hash=script_record.get("selection_hash") or _scope_fingerprint(
                    {"full_suite": True}),
                selected_test_files=script_record.get("selected_test_files"),
                selection_hash=script_record.get("selection_hash"),
                scope_fallback=script_record.get("scope_fallback"),
            )
        if isinstance(result.error_info["script_test"].get("head"), dict):
            # The suite ran and made no LLM calls. A setup error or explicit
            # no-command skip has no such observation and keeps tokens NULL.
            from agent_crew.telemetry import TaskTelemetry
            retry_on_sqlite_lock(
                q().record_task_telemetry, task.task_id, TaskTelemetry(
                    uncached_input_tokens=0, cache_write_tokens=0, cache_read_tokens=0,
                    output_tokens=0, reasoning_tokens=0,
                ))
        # Results with a node map store the full record in the result transaction.
        head = script_record.get("head")
        if not isinstance(head, dict) or not isinstance(head.get("node_outcomes"), dict):
            retry_on_sqlite_lock(q().patch_context, task.task_id, {"script_test": script_record})
        logger.info("script test: task=%s status=%s %s", task.task_id, result.status,
                    result.summary)
        if nonce:
            result.executor_binding = {"nonce": nonce, "presenter": _script_tester.SCRIPT_TESTER}
        if cancelled.is_set():
            return
        submit_result(task.task_id, result,
                      x_agent_crew_project=_server_identity()["project"])

    def _drain_script_tests() -> None:
        if _unstopped_script_orphans:
            return
        if not _script_test_lock.acquire(blocking=False):
            return
        try:
            while True:
                from agent_crew.auto_batch import recover_waits
                recover_waits(q())
                task = q().dequeue(agent=_script_tester.SCRIPT_TESTER, role="tester", claimed_via="script_tester",
                                   claim_source="script_tester")
                if task is None:
                    return
                try:
                    _run_script_test_task(task)
                except Exception:
                    logger.exception("script test: task %s raised", task.task_id)
                    _fail_if_active(task.task_id, "script_test_exception")
        finally:
            _script_test_lock.release()

    app.state.drain_script_tests = _drain_script_tests

    # Transient retry counts live in task context and survive a server restart.
    try:
        _MAX_TRANSIENT_RETRY = int(os.getenv("AGENT_CREW_TRANSIENT_RETRY_MAX", "3"))
    except ValueError:
        _MAX_TRANSIENT_RETRY = 3
    # #581: after this long of continuous capacity refusals the task gets a
    # `provider_capacity_blocked` exec event (a coordinator watches for it).
    try:
        _CAPACITY_BLOCKED_AFTER_S = float(os.getenv("AGENT_CREW_CAPACITY_BLOCKED_AFTER_S", "3600"))
    except ValueError:
        _CAPACITY_BLOCKED_AFTER_S = 3600.0

    # #202: append-only context lifecycle event stream, separate from
    # attribution.jsonl (see context_identity.record_context_event).
    _context_events_path = os.path.join(os.path.dirname(db_path), "context_events.jsonl")
    project_refusals.reset()  # /health counts from this server's start (#1504).
    _attr_jsonl_path = os.path.join(os.path.dirname(db_path), "attribution.jsonl")
    # context_key → seen since this process started. A resume that's read
    # from a context_state row already present in the DB (i.e. NOT created
    # by this process) is a durable-restart recovery, not a first-touch
    # resume — the first such resolution per process gets its own
    # "context_recovered" event so restart-survival is directly observable
    # instead of just inferrable (#202 acceptance criterion).
    _seen_context_keys_this_process: set[str] = set()

    def _retry_transient_prep(task: TaskRequest) -> bool:
        """Requeue a transient prep failure once before it needs a human (#896).

        A git timeout under host load (alpha_engine 10-28: load 27-37, a fetch
        taking 36.5 s) is infrastructure, not a broken task. The first one
        backs off and retries; once retries are spent the caller ends it in
        needs_human (`_transient_prep_exhausted`) — even for an implementer
        whose prep returned a caller/HEAD fallback, which may be an unrelated
        stale commit. Any other prep error keeps the pre-#896 handling (#812).
        Callers ask this BEFORE recording a base.
        """
        ctx = task.context or {}
        prep_error = ctx.get("prep_error")
        if prep_error not in _PREP_TRANSIENT_ERRORS:
            return False
        if int(ctx.get("prep_retry_count") or 0) >= _PREP_TRANSIENT_RETRIES:
            return False
        try:
            requeued = retry_on_sqlite_lock(
                q().defer_prep_retry, task.task_id, delay_s=_PREP_RETRY_BACKOFF_S,
                prep_error=str(prep_error))
        except Exception as exc:
            logger.exception("prep retry: requeue failed task_id=%s", task.task_id)
            if is_sqlite_locked_error(exc):
                raise
            return False
        if requeued:
            logger.warning("prep retry: %s hit %s — requeued, not before %.0fs",
                           task.task_id, prep_error, _PREP_RETRY_BACKOFF_S)
        return requeued

    def _transient_prep_exhausted(task: TaskRequest) -> bool:
        """A transient prep error that `_retry_transient_prep` did not requeue (#896)."""
        return (task.context or {}).get("prep_error") in _PREP_TRANSIENT_ERRORS

    def _prep_failure_details(task: TaskRequest) -> dict:
        ctx = task.context or {}
        return {"prep_error": ctx.get("prep_error"),
                "prep_retry_count": int(ctx.get("prep_retry_count") or 0)}

    def _fail_if_active(task_id: str, reason: str, *, status: str = "failed",
                        details: Optional[dict] = None,
                        kind: Optional[str] = None) -> bool:
        """End a task only when it is still in_progress (agent may have submitted first).

        `status` distinguishes two things the dispatcher used to conflate (#265):

          * `failed` — the work is known to have gone wrong (non-zero exit,
            exhausted quota, retries spent);
          * `timed_out` — we stopped waiting and do not know. The worker may
            still be running and may still POST a result, which is exactly what
            happened six times in one day on alpha_engine.

        Both are terminal for scheduling. Only the first is a failure, and a
        consumer deciding whether to re-issue work needs to tell them apart.
        """
        tasks = q().list_tasks(status="in_progress")
        active_task = next((t for t in tasks if t.task_id == task_id), None)
        if active_task is not None:
            try:
                summary = reason
                if details and details.get("launch_state") == "launched_unattributed":
                    _term = details.get("termination_status") or "unknown"
                    summary = f"launched-unattributed: {reason} ({_term})"
                elif (reason == "prompt_too_large_for_argv" and details
                      and "size" in details and "limit" in details):
                    summary = f"{reason} (size={details['size']}, limit={details['limit']})"
                if details and "last_output_age_s" in details:
                    summary += f" (last output {details['last_output_age_s']:.1f}s ago)"
                terminal_result = TaskResult(
                    task_id=task_id, status=status, summary=summary,
                    error_info={"reason": reason, "final": status == "failed",
                                **(details or {}),
                                "kind": kind or (FailureKind.TIMEOUT.value if status == "timed_out"
                                                 else FailureKind.AGENT_FAILED.value)})
                # The list above is only a snapshot; a worker result can land
                # before this write. CAS on in_progress so it is never
                # overwritten (#884).
                retry_on_sqlite_lock(
                    q().submit_result, task_id, terminal_result,
                    expected_status="in_progress",
                    before_commit=rebase_restore_before_commit(
                        q(), active_task, terminal_result, repo_cwd=_any_worktree_path()),
                    dispatcher_failed=status == "failed",
                    dispatcher_timeout=status == "timed_out")
                try:
                    _claude_cloud.record_terminal_cloud_cost(q(), task_id)
                except Exception:
                    logger.exception("cloud cost recording failed for task=%s", task_id)
                if status in ("timed_out", "needs_human"):
                    # Revoke the old attempt before the dispatch coroutine can
                    # release its execution slot for a successor (#773).
                    _stop_worker_for_ended_task(task_id, reason=reason)
                    if status == "needs_human":
                        _lineage_end_notice(task_id)
                    else:
                        _coordinator_notice(task_id, reason, summary)
                elif status == "failed":
                    _lineage_end_notice(task_id)
                capture_result_best_effort(db_path, task_id, TaskResult(
                    task_id=task_id, status=status, summary=summary),
                    own_project=_server_identity()["project"])
                _attr = q().get_attribution(task_id)
                record_context_event(
                    _context_events_path,
                    "task_failed" if status == "failed" else "task_timed_out",
                    task_id=task_id, reason=reason, **(details or {}),
                    project=(_attr or {}).get("project"),
                    role=(_attr or {}).get("role"),
                    agent=(_attr or {}).get("agent"),
                    context_id=(_attr or {}).get("context_id"),
                )
                # #202 review finding 2: append the terminal state too, not
                # just the dispatch-time snapshot, so a JSONL-only consumer
                # can see this task actually failed.
                if _attr:
                    append_attribution_jsonl(_attr_jsonl_path, _attr)
                return q().get_task_status(task_id) == status
            except Exception:
                logger.exception(f"_fail_if_active: could not fail task {task_id}")
        return False

    def _resolve_dispatch_target(task: TaskRequest, role: str) -> tuple[str, Optional[str]]:
        """Resolve the (agent, worktree_path) a task will actually dispatch
        into, honoring ``task.context["agent_override"]`` (#188) — e.g.
        `crew run --reviewer gemini`. Without this the CLI flag has no
        effect and review always routes to the role's default agent
        (codex), making it a SPOF.

        Pure/side-effect-free on purpose: shared by ``_dispatcher_loop``
        (to serialize dispatch by the *resolved* worktree, not just role —
        #202 review of PR #203, finding 1: two different roles' tasks can
        both resolve into the same overridden agent's worktree and, since
        role-level exclusivity doesn't see that, run concurrently against
        one provider `--continue` conversation and corrupt it) and
        ``_dispatch_task`` (to actually run it). Both callers resolving via
        the same function means they can never disagree about the target.
        """
        _refresh_role_map()
        if task.task_type == "discuss":
            ctx = task.context if isinstance(task.context, dict) else {}
            agent = (ctx.get("agent") or "").strip().lower()
            wt = (_provider_worktree(agent) or
                  _agent_worktree(worktree_map, agent, role,
                                  role_to_agent=_DISPATCH_ROLE_TO_AGENT))
            return agent, wt or None
        agent = _DISPATCH_ROLE_TO_AGENT.get(role, "claude")
        wt_override: Optional[str] = None
        _ctx = task.context if isinstance(task.context, dict) else {}
        _override = (_ctx.get("agent_override") or "").strip().lower() if isinstance(_ctx, dict) else ""
        if _override and _override != agent:
            wt_override = (_provider_worktree(_override)
                           or worktree_map.get(_override))
            for _r, _a in _DISPATCH_ROLE_TO_AGENT.items():
                if _a == _override:
                    _wt_candidate = worktree_map.get(_r)
                    if _wt_candidate:
                        wt_override = _wt_candidate
                        break
            if wt_override:
                agent = _override
        wt = wt_override or worktree_map.get(role)
        return agent, wt

    async def _retry_locked_dispatch_write(fn: Callable, *args, **kwargs):
        for attempt in range(3):
            try:
                return fn(*args, **kwargs)
            except sqlite3.OperationalError as exc:
                if not is_sqlite_locked_error(exc) or attempt == 2:
                    raise
                await asyncio.sleep(0.05 * (2 ** attempt))

    async def _recover_unspawned_dispatch(task_id: str, reason: str) -> None:
        for attempt in range(3):
            try:
                if await asyncio.to_thread(q().requeue_dispatcher_claim, task_id, reason=reason):
                    logger.error("dispatcher: recovered unspawned task=%s reason=%s",
                                 task_id, reason)
                else:
                    logger.warning("dispatcher: unspawned claim recovery refused task=%s reason=%s",
                                   task_id, reason)
                return
            except sqlite3.OperationalError as exc:
                if not is_sqlite_locked_error(exc) or attempt == 2:
                    logger.exception("dispatcher: requeue failed for %s", task_id)
                    return
                await asyncio.sleep(0.05 * (2 ** attempt))
            except Exception:
                logger.exception("dispatcher: requeue failed for %s", task_id)
                return

    async def _recover_dispatch_exception(task_id: str, exc: Exception) -> None:
        with _active_dispatch_lock:
            entry = _active_dispatch_processes.get(task_id)
            unspawned = entry is None or (isinstance(entry, _DispatchSlot) and entry.proc is None)
        if unspawned:
            if is_sqlite_locked_error(exc):
                await _recover_unspawned_dispatch(task_id, "dispatch_exception_locked")
            else:
                _fail_if_active(task_id, "dispatch_exception")

    async def _dispatch_task(task: TaskRequest, role: str,
                             dispatch_agent: Optional[str] = None,
                             dispatch_worktree: Optional[str] = None) -> None:
        """Spawn a headless agent subprocess for one task and await its exit.

        ``dispatch_worktree`` is the #875 slot checkout the dispatcher leased
        for this task; ``None`` means the agent's own (slot-1) worktree.
        """
        _ctx = task.context if isinstance(task.context, dict) else {}
        _override = (_ctx.get("agent_override") or "").strip().lower() if isinstance(_ctx, dict) else ""
        if _refuse_gemini_outside_athena(task, _override, dispatch_agent):
            return
        if _override and _refuse_role_policy(task, _override):
            return
        agent, wt = _resolve_dispatch_target(task, role)
        if dispatch_agent is not None:
            agent = dispatch_agent
        if dispatch_worktree:
            wt = dispatch_worktree
        if _refuse_gemini_outside_athena(task, agent):
            return
        if _refuse_role_policy(task, agent):
            return
        if _refuse_self_review(task, agent):
            return
        _gemini_model: Optional[str] = (
            _pool_signal.resolve_gemini_task_model(task.context, agent=agent)
            if is_gemini_family(agent) else None
        )
        # Explicit retry/failover targets can differ from the queued binding.
        if (is_gemini_family(agent) and task.task_type in _pool_signal.GATED_TASK_TYPES
                and not _pool_signal.is_exempt_project(_server_identity()["project"])):
            pool_sig = _read_pool_signal(_pool_signal.GEMINI_POOL,
                                         gemini_model=_gemini_model)
            if pool_sig["rule"] != _pool_signal.OPEN:
                _park_for_pool(task, pool_sig)
                return
        if task.task_type == "test" and agent == _script_tester.SCRIPT_TESTER:
            # #772: before any provider cooldown or spawn — no provider runs here.
            def _locked_script_test() -> None:
                with _script_test_lock:
                    _run_script_test_task(task)
            await asyncio.to_thread(_locked_script_test)
            return
        if _honor_provider_cooldown(task, agent):
            return
        if _override and _override != _DISPATCH_ROLE_TO_AGENT.get(role, "claude"):
            if agent == _override:
                logger.info(
                    f"dispatcher: agent_override {_override} → wt={wt} "
                    f"(task={task.task_id}, role={role})"
                )
            else:
                logger.warning(
                    f"dispatcher: agent_override={_override!r} has no worktree; "
                    f"falling back to role default agent={agent}"
                )
        logger.debug(f"dispatcher: _dispatch_task enter role={role!r} worktree_map_keys={list(worktree_map.keys())} task={task.task_id} agent={agent}")
        if not wt:
            logger.error(f"dispatcher: no worktree for role={role!r} worktree_map={worktree_map!r} task={task.task_id}")
            _fail_if_active(task.task_id, "no_worktree")
            return

        _project = task.project or os.path.basename(db_path.rstrip("/").rsplit("/", 2)[-2])

        # #272: a test stage runs alone in its worktree. The dispatcher's
        # `active_worktrees` set already refuses two concurrent tasks per
        # worktree, but it is one process's memory: it does not survive a
        # restart while a `start_new_session=True` child keeps running, and it
        # cannot see a second dispatcher at all. alpha_engine#5541 saw two
        # `make test` runs start 69s apart in one worktree. An flock outside
        # the process closes both gaps.
        #
        # ⛔Non-blocking, then requeue — the same shape as the worktree-collision
        #   branch in `_dispatcher_loop`. Parking a role slot on a blocking
        #   acquire would trade a concurrency bug for a stall.
        #
        # ⛔Taken HERE, ahead of the attribution row and `task_started`, not
        #   just before the subprocess. #204 pins `started_at` on first write
        #   and never overwrites it, so a deferred attempt used to stamp
        #   dispatch time and then hand the lock wait back as provider runtime
        #   — the exact conflation #278 exists to remove. A deferred attempt now
        #   writes no attribution, claims no context generation, and emits no
        #   `task_started`; it emits a deferral event instead.
        _lock_stack = contextlib.ExitStack()
        _lock_wait_seconds, _lock_defer_count = 0.0, 0
        if task.task_type == "test":
            try:
                _test_lock_acquired = _lock_stack.enter_context(test_stage_lock(wt))
            except TestStageLockUnavailable:
                logger.exception("dispatcher: test-stage lock unavailable task=%s", task.task_id)
                _fail_if_active(task.task_id, "test_stage_lock_unavailable",
                                kind=FailureKind.CONFIG_ERROR.value)
                return
            if not _test_lock_acquired:
                _lock_stack.close()
                try:
                    _defers, _first_at = await _retry_locked_dispatch_write(
                        q().note_test_lock_defer, task.task_id)
                except Exception:
                    logger.exception(
                        f"dispatcher: could not count the lock deferral for {task.task_id}")
                    _defers, _first_at = 0, 0.0
                logger.info(
                    f"dispatcher: deferring test task={task.task_id} — another "
                    f"test stage already holds the lock for {wt} "
                    f"(defer #{_defers}, #272/#278)")
                try:
                    record_context_event(
                        _context_events_path, "test_stage_deferred",
                        task_id=task.task_id, project=_project, role=role, agent=agent,
                        task_type=task.task_type, defer_count=_defers,
                        waiting_since=_first_at,
                        lock_wait_seconds=round(max(0.0, time.time() - _first_at), 3)
                        if _first_at else 0.0,
                    )
                except Exception:
                    logger.exception(
                        f"dispatcher: deferral event failed for {task.task_id}")
                try:
                    await _retry_locked_dispatch_write(q().requeue, task.task_id)
                except sqlite3.OperationalError as exc:
                    if is_sqlite_locked_error(exc):
                        await _recover_unspawned_dispatch(task.task_id, "test_lock_requeue_locked")
                    else:
                        raise
                return
            # Acquired. Any earlier deferrals on this task are scheduler delay,
            # and this is the moment their total is finally knowable.
            try:
                _prior = q().get_task_context(task.task_id) or {}
                _lock_defer_count = _prior.get("test_lock_defer_count") or 0
                _first_at = _prior.get("test_lock_first_deferred_at") or 0.0
                if _lock_defer_count and _first_at:
                    _lock_wait_seconds = round(max(0.0, time.time() - float(_first_at)), 3)
            except Exception:
                logger.exception(
                    f"dispatcher: could not read lock-wait for {task.task_id}")
        # #202: resolve the explicit provider model once so attribution and
        # argv cannot drift. An unpinned Claude/Codex model remains unknown.
        # For Gemini, reuse the exact resolved target checked by the share gate
        # above so gate model == dispatched argv model (#1171 × #1216).
        if is_gemini_family(agent):
            _known_model = (
                _gemini_model if _gemini_model is not None
                else _resolve_gemini_model()
            )
        elif is_agy_claude(agent):
            # #1249: an unknown agy-claude pin is a config error, never a
            # silent fallback to another model.
            try:
                _known_model = _resolve_agy_claude_model()
            except ValueError as exc:
                logger.error("dispatcher: refusing task=%s — config_error: %s", task.task_id, exc)
                _lock_stack.close()
                _fail_if_active(
                    task.task_id, "config_error",
                    status="needs_human" if task.task_type == "test" else "failed",
                    details={"provider": agent, "error": str(exc)},
                    kind=FailureKind.CONFIG_ERROR.value,
                )
                return
        else:
            _known_model = _task_model_escalation(_ctx, agent) or (
                _resolve_claude_model(wt) if agent == "claude" else
                _resolve_codex_model() if agent == "codex" else ""
            )

        # #202: resolve durable context identity before dispatch. A context
        # is scoped by (project, agent, worktree) — not role — since
        # agent_override can route a task from one role into another
        # agent's worktree and genuinely resume that agent's ongoing
        # conversation (Agent ≠ Role ≠ Context). An explicit
        # task.context["context_reset"] forces a new context/generation;
        # otherwise the first dispatch into a (project, agent, worktree)
        # triple is "fresh" and later dispatches may resume it. Agy always
        # starts fresh (#982).
        # #982: agy starts a new conversation on every dispatch, including
        # retries in the same worktree. Keep logical context identity aligned.
        _force_context_reset = (is_agy_runner(agent) or
                                (isinstance(_ctx, dict) and bool(_ctx.get("context_reset"))))
        # ⛔Initialised before the provider branches so the event gate below can
        #   read it for ANY agent, and named for the CONTEXT rather than for agy:
        #   it carries claude's cap decision too, and a name that says otherwise
        #   is how the event came to report every claude trip as `provider=agy`
        #   (#260 review). This boolean is the cap decision itself —
        #   `_force_context_reset` is not, because an operator's explicit
        #   task.context.context_reset sets it too (review-99ad8ad0).
        _ctx_over = False
        _ctx_cap_info = {}
        # Keep lineage attribution separate from the byte/token cap cause.
        _lineage_reset = False
        _codex_planned = ""      # the session a codex resume would use, if any
        _renew_previous_session = ""
        if agent == "codex":
            # #260 review: measurable now that #262 binds a resume to one
            # session. The rollout file is the conversation that resume
            # replays, so it is the same measurement as the other two providers.
            #
            # ⛔Resolve WHICH session first. The resume below prefers the
            #   durable `provider_session_id`, which can be an older rollout
            #   than the newest for this cwd — so measuring "newest" could let
            #   an oversized stored session resume uncapped, or reset a healthy
            #   one because an unrelated newer rollout was large. Peeked
            #   without minting a context, since the cap decision feeds the
            #   `force_reset` that minting depends on.
            _codex_planned = (q().peek_context_provider_session_id(
                _project, agent, wt) or "").strip()
            if not _codex_planned:
                _codex_planned = codex_session_for_cwd(wt)
            if (_codex_mode == "renew_rehydrate"
                    and task.task_type == "implement"
                    and not _ctx.get("fix_round")
                    and not _force_context_reset and _codex_planned):
                _renew_previous_session = _codex_planned
                _force_context_reset = True
            # #1004: the context is keyed on the worktree, so without this every
            # review in a reviewer pane resumed ONE codex session for days
            # (~205K context re-sent per turn). Resume only inside a lineage —
            # a fix round of the same task — and start fresh when the previous
            # task in this context belongs to another one.
            if not _force_context_reset:
                try:
                    _codex_prev_task = q().peek_context_last_task_id(_project, agent, wt)
                    if (_codex_prev_task
                            and q().task_lineage_root_id(_codex_prev_task)
                            != q().task_lineage_root_id(task.task_id)):
                        _force_context_reset = True
                        _lineage_reset = True
                        logger.info(
                            "dispatcher: codex task=%s follows %s of another lineage "
                            "in %s — forcing a fresh provider conversation (#1004): "
                            "lineage changed", task.task_id, _codex_prev_task, wt)
                except Exception:
                    # Fail closed: an unverifiable lineage must not authorize
                    # resuming another task's session (review-impl-1004a-r0).
                    # A wrongly fresh fix round costs one re-read; a wrong
                    # resume re-sends a foreign context on every turn.
                    _force_context_reset = True
                    logger.exception(
                        "dispatcher: codex lineage lookup failed for task=%s — "
                        "forcing a fresh provider conversation (#1004)", task.task_id)
            _ctx_over, _ctx_cap_info = codex_context_exceeds_cap(
                wt, max_mb=_codex_cap_mb, session_id=_codex_planned)
        elif agent == "claude":
            # #260: the same defect on the other provider. `--continue` was
            # unconditional here, so the session never rotated — one file per
            # worktree since 2026-08-21, alpha_engine's at 290 MB. Sizing is
            # provider-specific; everything after this line is not.
            _ctx_over, _ctx_cap_info = claude_context_exceeds_cap(wt)
            _previous_task_id = ""
            try:
                _previous_task_id = q().peek_context_last_task_id(_project, agent, wt)
                # review-2912af95: compare even when the previous task IS this
                # task. Capacity/transient paths re-dispatch the same task_id,
                # and its earlier attribution row holds the model that last
                # ran in this conversation — a pin changed in between must
                # not be `--continue`d onto the old model's context. Without a
                # pin, telemetry may backfill the observed model into that row;
                # comparing it with the empty pin would reset every dispatch.
                if _previous_task_id and _known_model:
                    _previous_model = (q().get_attribution(_previous_task_id) or {}).get("model") or ""
                    if _previous_model != _known_model:
                        _force_context_reset = True
            except Exception:
                logger.exception("dispatcher: Claude model lookup failed for task=%s", task.task_id)
            if os.getenv("AGENT_CREW_CLAUDE_CONTEXT_SCOPE", "lineage").strip().lower() != "worktree":
                try:
                    if _previous_task_id and _previous_task_id != task.task_id:
                        _lineage_ids, _ = task_lineage(db_path, task.task_id)
                        if _previous_task_id not in _lineage_ids:
                            _force_context_reset = True
                            _lineage_reset = True
                except Exception:
                    logger.exception(
                        "dispatcher: Claude lineage lookup failed for task=%s; "
                        "keeping worktree context policy", task.task_id,
                    )
        if _ctx_over:
            _force_context_reset = True
            logger.warning(
                "dispatcher: %s context %s for %s is %.1f MB (cap %.0f MB) — "
                "forcing a fresh provider conversation (#236, #260)",
                _ctx_cap_info.get("provider", agent),
                _ctx_cap_info.get("conversation_id", "?"), wt,
                _ctx_cap_info.get("bytes", 0) / 1048576.0,
                _ctx_cap_info.get("cap_mb", 0),
            )
        try:
            _ctx_info = await _retry_locked_dispatch_write(
                q().get_or_create_context,
                project=_project, agent=agent, worktree_path=wt, role=role,
                task_id=task.task_id, force_reset=_force_context_reset,
            )
        except sqlite3.OperationalError as exc:
            logger.exception("dispatcher: context identity write failed for %s", task.task_id)
            _lock_stack.close()
            if is_sqlite_locked_error(exc):
                await _recover_unspawned_dispatch(task.task_id, "context_state_locked")
            else:
                _fail_if_active(task.task_id, "dispatch_context_failed",
                                details={"error": str(exc)[:300], "exception_type": type(exc).__name__})
            return
        except Exception as exc:
            logger.exception("dispatcher: context identity write failed for %s", task.task_id)
            _lock_stack.close()
            _fail_if_active(task.task_id, "dispatch_context_failed",
                            details={"error": str(exc)[:300], "exception_type": type(exc).__name__})
            return
        _context_key = _ctx_info["context_key"]
        _is_recovery = (
            _ctx_info["context_policy"] == "resume"
            and _context_key not in _seen_context_keys_this_process
        )
        _seen_context_keys_this_process.add(_context_key)
        if _ctx_info["context_policy"] == "fresh":
            _ctx_event_type = "context_created" if _ctx_info["context_generation"] == 1 else "context_reset"
        elif _is_recovery:
            # First time THIS process has resolved a context row it didn't
            # create itself — it must have survived a restart (#202
            # "context/task lifecycle survives Agent Crew restart").
            _ctx_event_type = "context_recovered"
        else:
            _ctx_event_type = "context_resumed"
        try:
            record_context_event(
                _context_events_path, _ctx_event_type,
                task_id=task.task_id, project=_project, role=role, agent=agent,
                context_id=_ctx_info["context_id"],
                context_generation=_ctx_info["context_generation"],
                session_task_index=_ctx_info["session_task_index"],
                previous_task_id=_ctx_info["previous_task_id"],
                **({"tripped_by": "lineage"} if _lineage_reset else {}),
            )
            # A provider swap relative to the role's *configured default*
            # agent means retry/fallback routing redirected this dispatch —
            # surface it as its own event so that lineage doesn't have to
            # be re-derived from task.context on every read.
            # #236: the generic context_reset event does not say WHY. Emit
            # the measured cause so a reset forced by the size cap is
            # distinguishable from an operator-requested one.
            # Gate on the cap decision, never on "a reset happened and the
            # conversation has some bytes" — every conversation has bytes, and
            # an operator reset would then be mislabelled as a cap trip,
            # corrupting exactly the signal #236 added this event to measure.
            if _ctx_over:
                record_context_event(
                    _context_events_path, "provider_context_capped",
                    task_id=task.task_id, project=_project, role=role, agent=agent,
                    context_id=_ctx_info["context_id"],
                    context_generation=_ctx_info["context_generation"],
                    # #260 review: the provider that actually tripped the cap.
                    # Hardcoding "agy" here predated claude having a cap at all,
                    # and once it did, every claude trip was telemetered as agy —
                    # corrupting the one field that says which store overflowed.
                    provider=_ctx_cap_info.get("provider", agent),
                    conversation_id=_ctx_cap_info.get("conversation_id", ""),
                    bytes=_ctx_cap_info.get("bytes", 0),
                    cap_mb=_ctx_cap_info.get("cap_mb", 0),
                    # #284: bytes alone cannot say WHY a claude session tripped,
                    # and on this fleet the two signals barely correlate — a
                    # 9.33 MB store carried a larger window than a 32.53 MB one.
                    # `tripped_by` makes a reset attributable to a cause; the
                    # window is reported whether or not a token cap is set.
                    context_tokens=_ctx_cap_info.get("context_tokens"),
                    cap_tokens=_ctx_cap_info.get("cap_tokens", 0),
                    tripped_by=_ctx_cap_info.get("tripped_by", ""),
                    **({"reason": _ctx_cap_info["reason"]}
                       if _ctx_cap_info.get("reason") else {}),
                )
            elif _ctx_cap_info:
                # #288: the normal-traffic row. #285 computed the window on
                # every dispatch and then dropped it — the only durable sink was
                # the cap event above, which fires under `if _ctx_over:`, and
                # with the token cap off by default (#284) that is never. So the
                # fleet's measured 500k–600k windows produced no rows at all and
                # the threshold decision #284 deferred to the quota layer had
                # nothing to stand on.
                #
                # ⛔A DISTINCT event. `provider_context_capped` means "a reset
                #   was forced"; overloading it to also mean "here is a number"
                #   would corrupt the one signal that already works. And exactly
                #   one row per dispatch — this is the `elif` of the cap, so an
                #   observation and a cap can never both be counted.
                #
                # ⛔Guarded on `_ctx_cap_info` being non-empty, which means a
                #   measurement was ATTEMPTED. "Not measured" and "measured,
                #   unknown" are different: the first leaves no row, the second
                #   leaves one with `context_tokens: null`. Dropping unknowns
                #   instead would bias the sample toward readable sessions.
                record_context_event(
                    _context_events_path, "provider_context_observed",
                    task_id=task.task_id, project=_project, role=role, agent=agent,
                    task_type=task.task_type,
                    context_id=_ctx_info["context_id"],
                    context_generation=_ctx_info["context_generation"],
                    provider=_ctx_cap_info.get("provider", agent),
                    provider_session_id=_ctx_cap_info.get("conversation_id", ""),
                    # `.get(key)` without a default on purpose: absent stays
                    # None, so unknown is null and a measured zero is 0.
                    context_tokens=_ctx_cap_info.get("context_tokens"),
                    context_bytes=_ctx_cap_info.get("bytes"),
                    cap_mb=_ctx_cap_info.get("cap_mb", 0),
                    cap_tokens=_ctx_cap_info.get("cap_tokens", 0),
                )
            _role_default_agent = _DISPATCH_ROLE_TO_AGENT.get(role)
            if _role_default_agent and agent != _role_default_agent:
                record_context_event(
                    _context_events_path, "provider_fallback",
                    task_id=task.task_id, project=_project, role=role,
                    from_agent=_role_default_agent, to_agent=agent,
                    context_id=_ctx_info["context_id"],
                )
            record_context_event(
                _context_events_path, "task_started",
                task_id=task.task_id, project=_project, role=role, agent=agent,
                task_type=task.task_type, context_id=_ctx_info["context_id"],
            )
        except Exception:
            logger.exception(f"dispatcher: context event emission failed for task={task.task_id}")

        # retry_of / fallback_of: lineage set by _auto_retry_failed_task and
        # pipeline.auto_fallback_failed_task respectively when they enqueue
        # a follow-up task (#202 — reconstructable without re-deriving from
        # each task's own context dict).
        _retry_of = _ctx.get("retry_of", "")
        _fallback_of = _ctx.get("fallback_from_task_id", "") if isinstance(_ctx, dict) else ""

        # Prepare worktree: stash local changes, fetch origin, checkout right branch.
        #
        # ⛔Moved AHEAD of the attribution/economics block by #289. Preparing
        #   after it meant a task whose target could not be resolved had already
        #   written an attribution row, a `test_scope_resolved` event and its
        #   #278 treatment fields — economics describing a test run that was
        #   about to not happen. Refusing early leaves no row to correct.
        if not _WORKTREE_SYNC_DISABLED:
            try:
                _reviewed_sha = await asyncio.to_thread(
                    _prepare_worktree_for_task,
                    wt, task.task_id, task.branch or "", role,
                    task_context=task.context if isinstance(task.context, dict) else {},
                    task_type=task.task_type,
                )
                # #896: retry a transient prep error before recording or
                # delivering anything, whatever fallback SHA prep returned.
                if _retry_transient_prep(task):
                    _lock_stack.close()
                    return
                # #896: retries spent — needs_human even with a fallback SHA.
                if _transient_prep_exhausted(task):
                    _lock_stack.close()
                    _fail_if_active(task.task_id, "prepared_base_not_recorded",
                                    status="needs_human",
                                    details=_prep_failure_details(task))
                    return
                # #253/#358: record the exact prepared commit, or explicit
                # unknown, before prompt construction.  A prep failure still
                # dispatches, but can no longer masquerade as an unrecorded
                # stale base later in the task lineage.
                if not _record_prepared_base(task, role, _reviewed_sha, "dispatcher",
                                             worktree_path=wt):
                    _lock_stack.close()
                    _fail_if_active(task.task_id, "prepared_base_not_recorded",
                                    status="needs_human")
                    return
                if (task.context or {}).get("prep_error") and not _reviewed_sha:
                    _lock_stack.close()
                    _fail_if_active(task.task_id, "prepared_base_not_recorded",
                                    status="needs_human",
                                    details=_prep_failure_details(task))
                    return
                if _reviewed_sha:
                    await asyncio.to_thread(_restore_task_wip, q(), task, wt)
                logger.info(
                    f"dispatcher: worktree prepared for {role} "
                    f"task_id={task.task_id} branch={task.branch or '(none)'} "
                    f"at {(_reviewed_sha or '?')[:9]}"
                )
            except WipRestoreConflict as exc:
                logger.error("dispatcher: WIP restore failed task_id=%s: %s", task.task_id, exc)
                _lock_stack.close()
                _fail_if_active(task.task_id, "wip_restore_conflict",
                                details={"wip_stash": exc.sha, "wip_restore_error": str(exc)})
                return
            except WorktreePrepRefused as exc:
                # ⛔needs_human, not failed and not a retry. A retry would make
                #   the same `gh` call again; a `failed` routes into the
                #   fallback/retry machinery and eventually spends another
                #   provider on the same unanswerable question. Someone has to
                #   look at why the PR head cannot be resolved (#289).
                logger.error(
                    f"dispatcher: refusing to dispatch {role} task_id={task.task_id} "
                    f"— {exc}"
                )
                _lock_stack.close()
                _fail_if_active(task.task_id, getattr(exc, "reason", "worktree_prep_refused"),
                                status="needs_human")
                return
            except sqlite3.OperationalError as exc:
                if not is_sqlite_locked_error(exc):
                    logger.exception(
                        f"dispatcher: worktree prep DB error for {role} task_id={task.task_id}"
                    )
                    _lock_stack.close()
                    _fail_if_active(task.task_id, "prepared_base_not_recorded",
                                    details={"error": str(exc)[:300], "exception_type": type(exc).__name__})
                    return
                logger.exception(
                    f"dispatcher: worktree prep DB locked for {role} task_id={task.task_id}"
                )
                await _recover_unspawned_dispatch(task.task_id, "worktree_prep_db_locked")
                _lock_stack.close()
                return
            except Exception:
                logger.exception(
                    f"dispatcher: worktree prep failed for {role} task_id={task.task_id} — continuing"
                )

        # SEV-0 §11 ONE-TASK tokenomics canary — the last gate before the
        # provider is spent. Placed AFTER worktree prep because the commit the
        # reviewer would read is only known once it is prepared, and BEFORE the
        # protocol/pane work because everything past this point costs provider
        # tokens. Prep itself costs none.
        if task.task_type == "review" and _tokenomics_canary_gate(
            task, (task.context or {}).get("reviewed_sha") or ""
        ):
            _lock_stack.close()
            return

        if not await asyncio.to_thread(
            _ensure_role_protocol,
            role, wt, _project, os.path.join(os.path.dirname(db_path), "port"), agent=agent, port=port,
            base_branch=str((task.context or {}).get("base_branch") or ""),
        ):
            _lock_stack.close()
            _fail_if_active(task.task_id, "missing_role_protocol")
            return

        # Record durable attribution before dispatch so quota systems can map
        # token usage back to the project even after worktrees are torn down (#174).
        # #1179: fail closed — a failed attribution write (or an error computing
        # attribution fields) must NEVER be followed by a provider dispatch.
        _repo_url = ""
        _test_scope_event_fields = None
        try:
            _repo_url = (await asyncio.to_thread(subprocess.run,
                ["git", "-C", wt, "remote", "get-url", "origin"],
                capture_output=True, text=True, timeout=5,
            )).stdout.strip()
            _git_branch = (await asyncio.to_thread(subprocess.run,
                ["git", "-C", wt, "rev-parse", "--abbrev-ref", "HEAD"],
                capture_output=True, text=True, timeout=5,
            )).stdout.strip()
            if _git_branch == "HEAD":
                # #280: a detached worktree reports the literal string "HEAD",
                # which is not a branch and joins to nothing downstream. Record
                # what the task was dispatched FOR — the fix that stopped us
                # owning the ref must not also erase which branch this is about.
                _git_branch = (task.branch or "").strip() or "HEAD"
            # #262: bind codex to a session that belongs to THIS worktree.
            # `resume --last` is global, so the binding has to be ours: prefer
            # the provider_session_id already recorded for this context, then a
            # bounded search of codex's own store, then nothing — and "nothing"
            # means fresh, never a guess.
            _codex_session = ""
            if agent == "codex" and _ctx_info["context_policy"] == "resume":
                # The session the cap already measured — resolved the same way,
                # once, so the two decisions cannot disagree.
                _codex_session = (_ctx_info.get("provider_session_id")
                                  or _codex_planned or "").strip()
                if not _codex_session:
                    _codex_session = codex_session_for_cwd(wt)
                    if _codex_session:
                        logger.info(
                            "dispatcher: bound codex session %s to %s from its own "
                            "rollout store (#262)", _codex_session[:8], wt)
                if not _codex_session:
                    logger.info(
                        "dispatcher: no codex session recorded for %s — starting a "
                        "fresh one rather than resuming whatever ran last on this "
                        "host (#262)", wt)

            await _retry_locked_dispatch_write(
                q().record_attribution,
                task_id=task.task_id,
                project=_project,
                agent=agent,
                role=role,
                task_type=task.task_type,
                worktree_path=wt,
                repo_url=_repo_url,
                git_branch=_git_branch,
                status="in_progress",
                model=_known_model,
                context_id=_ctx_info["context_id"],
                provider_session_id=(_codex_session
                                     or _ctx_info.get("provider_session_id") or ""),
                context_policy=_ctx_info["context_policy"],
                context_generation=_ctx_info["context_generation"],
                session_task_index=_ctx_info["session_task_index"],
                previous_task_id=_ctx_info.get("previous_task_id") or "",
                retry_of=_retry_of,
                fallback_of=_fallback_of,
            )
            if agent == "claude":
                # Claude's append-only transcript is shared by sequential
                # tasks in this worktree. Persist its pre-invocation byte
                # offset so result handling reads only this task's suffix.
                await _retry_locked_dispatch_write(
                    q().patch_context, task.task_id, {"claude_transcript_start":
                        claude_task_start_boundary(
                            wt, provider_session_id=_ctx_info.get("provider_session_id") or "")})
            # #278: the tester treatment, as a structured field rather than a
            # sentence in the agent's summary. Resolved on the dispatch path so
            # it reflects the config in force for THIS task — an operator can
            # change the scope between two tasks of one run, and a cohort built
            # from setup-time state would silently mix the two.
            if task.task_type == "test":
                _scope = _load_test_scope(wt, _project)
                _admitted = await _retry_locked_dispatch_write(
                    q().cea_admitted_test_scope, task.task_id)
                if _admitted is not None:
                    _scope = {**_scope, "full_suite": False,
                              "source": _admitted["source_kind"],
                              "source_kind": _admitted["source_kind"]}
                elif (isinstance(task.context, dict)
                        and task.context.get("test_scope") not in (None, "")):
                    logger.warning(
                        "dispatcher: ingress test_scope ignored (§7.2) task_id=%s "
                        "requested=%r source=%r", task.task_id,
                        task.context.get("test_scope"),
                        task.context.get("test_scope_source"))
                _scope_name = _effective_scope(_scope)
                _scope_hash = _scope_fingerprint(_scope)
                await _retry_locked_dispatch_write(
                    q().record_test_economics,
                    task.task_id,
                    effective_test_scope=_scope_name,
                    test_scope_source=_scope.get("source_kind", "builtin"),
                    test_scope_hash=_scope_hash,
                    lock_wait_seconds=_lock_wait_seconds,
                    lock_defer_count=_lock_defer_count,
                )
                _test_scope_event_fields = {
                    "effective_test_scope": _scope_name,
                    "test_scope_source": _scope.get("source_kind", "builtin"),
                    "test_scope_hash": _scope_hash,
                    "lock_wait_seconds": _lock_wait_seconds,
                    "lock_defer_count": _lock_defer_count,
                }
        except sqlite3.OperationalError as exc:
            logger.exception(
                "dispatcher: attribution record failed (attribution_unrecorded) for task=%s",
                task.task_id,
            )
            if is_sqlite_locked_error(exc):
                await _recover_unspawned_dispatch(task.task_id, "attribution_unrecorded")
                _lock_stack.close()
            else:
                _lock_stack.close()
                _fail_if_active(
                    task.task_id, "attribution_unrecorded",
                    details={"launch_state": "not_launched", "provider_launched": False,
                             "error": str(exc)[:300], "exception_type": type(exc).__name__},
                )
            return
        except Exception as exc:
            logger.exception(
                "dispatcher: attribution record failed (attribution_unrecorded) for task=%s",
                task.task_id,
            )
            _lock_stack.close()
            _fail_if_active(
                task.task_id, "attribution_unrecorded",
                details={"launch_state": "not_launched", "provider_launched": False,
                         "error": str(exc)[:300], "exception_type": type(exc).__name__},
            )
            return

        # Append-only JSONL mirrors after durable SQLite attribution committed.
        try:
            if _test_scope_event_fields:
                record_context_event(
                    _context_events_path, "test_scope_resolved",
                    task_id=task.task_id, project=_project, role=role, agent=agent,
                    context_id=_ctx_info["context_id"],
                    **_test_scope_event_fields,
                )
            _attr_row = await _retry_locked_dispatch_write(q().get_attribution, task.task_id)
            if _attr_row:
                append_attribution_jsonl(_attr_jsonl_path, _attr_row)
        except Exception:
            logger.exception(f"dispatcher: attribution JSONL mirror failed for task={task.task_id}")


        # ⛔DISPATCH decides here, before the prompt exists, because the nonce it
        #   mints must be *inside* that prompt — a subprocess cannot be handed
        #   one afterwards. The pid is bound once the process exists
        #   (`bind_dispatch_target`); binding a target is telemetry, deciding a
        #   dispatch is not.
        # ⛔The reservation goes in BEFORE the dispatch commits — see
        #   `_reserve_dispatch_slot`. From here on every exit path must release
        #   it: the refusal below does so explicitly, everything after the spawn
        #   is covered by the `finally` that pops the registry.
        # Resolved once (main's per-task `dispatch_timeout_s`): the lease and
        # the wall-clock kill below must agree on the same budget.
        timeout_secs = _dispatch_timeout_for_role(role, _ctx)
        _slot = _reserve_dispatch_slot(task.task_id)
        try:
            _dispatch_nonce = await _retry_locked_dispatch_write(q().record_dispatch,
                task.task_id, channel=_DISPATCH_CHANNEL.get(agent, f"{agent}_cli"),
                agent=agent, target=f"{agent}:pending",
                lease_owner=f"{agent}:pending",
                lease_seconds=timeout_secs, raise_on_locked=True, raise_on_error=True)
        except AdmissionRefused as exc:
            logger.warning("dispatcher: dispatch refused for %s — %s", task.task_id, exc)
            _release_dispatch_slot(task.task_id, _slot)
            _lock_stack.close()
            return
        except sqlite3.Error as exc:
            logger.exception("dispatcher: record_dispatch failed for %s", task.task_id)
            if is_sqlite_locked_error(exc):
                await _recover_unspawned_dispatch(task.task_id, "record_dispatch_locked")
                _release_dispatch_slot(task.task_id, _slot)
                _lock_stack.close()
            else:
                _release_dispatch_slot(task.task_id, _slot)
                _lock_stack.close()
                _fail_if_active(
                    task.task_id, "dispatch_record_failed",
                    details={"launch_state": "not_launched", "provider_launched": False,
                             "error": str(exc)[:300], "exception_type": type(exc).__name__},
                )
            return
        except Exception:
            _release_dispatch_slot(task.task_id, _slot)
            _lock_stack.close()
            raise
        message = _format_task_message(
            task, port, nonce=_dispatch_nonce, project=_server_identity()["project"])
        if _renew_previous_session:
            _summary = codex_latest_compaction_summary(_renew_previous_session)
            _seed = "summary_and_checkpoint" if _summary else "checkpoint_only"
            _previous_context = (q().get_task_context(_ctx_info["previous_task_id"])
                                 if _ctx_info.get("previous_task_id") else {})
            _chain_root = (_ctx.get("chain_root") or _ctx.get("prev_task_id")
                           or task.task_id)
            _checkpoint = {
                "task_id": task.task_id, "branch": task.branch,
                "pr_number": _ctx.get("pr_number") or _previous_context.get("pr_number"),
                "previous_task_id": _ctx_info.get("previous_task_id"),
                "chain_root": _chain_root,
            }
            # The existing ADR-001 store supplies verified owner statements.
            # Only already provisioned project-local memory is read; a missing
            # store must not be confused with a successful empty evidence read.
            _owner_facts = []
            _checkpoint["owner_authority_facts_status"] = "UNKNOWN"
            def read_owner_facts():
                from agent_crew.memory_runtime import effective_owner_statements
                _storage = getattr(_memory_provider, "storage", None)
                if _storage is None and memory_enabled():
                    _memory_db = os.path.expanduser(os.getenv(
                        "AGENT_CREW_SHADOW_MEMORY_DB", "").strip())
                    if not _memory_db:
                        raise FileNotFoundError("owner evidence storage is not configured")
                    _storage = SQLiteMemoryStorage.existing(_memory_db)
                if _storage is not None:
                    return "OK", [
                        {"source_ref": record.value.get("source_ref"),
                         "text": record.value.get("text")}
                        for record in effective_owner_statements(_storage, _project)
                    ]
                return "DISABLED", []
            try:
                (_checkpoint["owner_authority_facts_status"],
                 _owner_facts) = await asyncio.wait_for(
                    asyncio.to_thread(read_owner_facts), timeout=.3)
            except Exception as exc:
                _checkpoint["owner_authority_facts_status"] = "UNKNOWN:" + type(exc).__name__
                logger.exception("dispatcher: owner memory read failed for %s", task.task_id)
            _checkpoint["owner_authority_facts"] = _owner_facts
            _renew_block = (
                "ADR-001 7.7 renewal checkpoint (verify current sources):\n"
                + json.dumps(_checkpoint, ensure_ascii=False)
                + ("\nPrevious Codex rollout compaction summary:\n" + _summary
                   if _summary else "")
            )
            message = _renew_block + "\n\n" + message
            try:
                await _retry_locked_dispatch_write(q().patch_context, task.task_id, {
                    "context_renewal": {"mode": _codex_mode, "seed": _seed,
                                        "previous_session_id": _renew_previous_session,
                                        "chain_root": _chain_root},
                })
            except sqlite3.OperationalError as exc:
                logger.exception("dispatcher: context renewal failed for %s", task.task_id)
                if is_sqlite_locked_error(exc):
                    await _recover_unspawned_dispatch(task.task_id, "patch_context_locked")
                    _release_dispatch_slot(task.task_id, _slot)
                    _lock_stack.close()
                else:
                    _release_dispatch_slot(task.task_id, _slot)
                    _lock_stack.close()
                    _fail_if_active(
                        task.task_id, "dispatch_context_failed",
                        details={"launch_state": "not_launched", "provider_launched": False,
                                 "error": str(exc)[:300], "exception_type": type(exc).__name__},
                    )
                return
            except Exception as exc:
                logger.exception("dispatcher: context renewal failed for %s", task.task_id)
                _release_dispatch_slot(task.task_id, _slot)
                _lock_stack.close()
                _fail_if_active(
                    task.task_id, "dispatch_context_failed",
                    details={"launch_state": "not_launched", "provider_launched": False,
                             "error": str(exc)[:300], "exception_type": type(exc).__name__},
                )
                return
        # ADR-001 live recall is independent of Context Pack. Reuse its scoped
        # storage reader and render keys so the worker can verify each source.
        if memory_enabled():
            _served = {"status": "UNKNOWN", "reason": "storage_not_configured"}
            try:
                _memory_db = os.path.expanduser(os.getenv(
                    "AGENT_CREW_SHADOW_MEMORY_DB", "").strip())
                if _memory_db:
                    def read_live_memory():
                        storage = SQLiteMemoryStorage.existing(_memory_db)
                        return dispatch_memory_block(
                            storage, role, task.task_id,
                            MemoryScope(project=_adr001_project(_project)))
                    _memory_block, _served = await asyncio.wait_for(
                        asyncio.to_thread(read_live_memory), timeout=2.0)

                    _served["status"] = "OK"
                    if _served["authoritative"] or _served["failure_pattern"]:
                        message = _memory_block + "\n\n" + message
            except Exception as exc:
                _served = {"status": "UNKNOWN", "reason": type(exc).__name__}
                logger.exception("dispatcher: ADR-001 live read failed for %s", task.task_id)
        else:
            _served = {"status": "DISABLED"}
        try:
            await _retry_locked_dispatch_write(
                q().patch_context, task.task_id, {"memory_served": _served})
            record_context_event(
                _context_events_path, "memory_served_live",
                task_id=task.task_id, project=_project,
                memory_served=_served,
            )
        except Exception:
            logger.exception("dispatcher: ADR-001 receipt failed for %s", task.task_id)
        # #239: assemble a bounded, provenance-linked Context Pack from durable
        # project sources and prepend it. Opt-in (AGENT_CREW_CONTEXT_PACK) and
        # fail-soft: a retrieval failure yields a pack that SAYS it is degraded
        # rather than a silent empty one, so absence of an artifact is never
        # mistaken for absence of fact.
        _pack = None
        _state_dir = os.path.dirname(db_path)
        _pack_parents = []
        if _cpack.enabled() or _cpack.inject_gate_enabled() or _cpack.shadow_enabled():
            _parent_id = _ctx.get("prev_task_id") if isinstance(_ctx, dict) else None
            _seen_parents = set()
            while (isinstance(_parent_id, str) and _parent_id
                   and _parent_id not in _seen_parents and len(_pack_parents) < 8):
                _seen_parents.add(_parent_id)
                try:
                    _parent_ctx = await asyncio.to_thread(q().get_task_context, _parent_id) or {}
                except Exception:
                    logger.exception("dispatcher: context pack lineage lookup failed for %s", task.task_id)
                    break
                _pack_parents.append(_parent_ctx)
                _parent_id = (_parent_ctx.get("prev_task_id")
                              if isinstance(_parent_ctx, dict) else None)
        _pack_kwargs = {"project": _project, "repo": _repo_slug(_repo_url),
                        "lineage_contexts": _pack_parents}
        if _cpack.enabled():
            _pack = _cpack.build_pack_for_task(
                _ctx if isinstance(_ctx, dict) else {},
                task_id=task.task_id, task_type=task.task_type, role=role,
                **_pack_kwargs,
                repo_path=wt, branch=task.branch,
                description=task.description or "",
                episodes_path=os.path.join(_state_dir, "episodes.jsonl"),
                # #240: persisted procedures reach the dispatch from here.
                # Passed explicitly rather than derived inside the builder so
                # the wiring is visible at the call site — the previous
                # version's absence is exactly what review-2016dcf3 caught.
                procedures_path=os.path.join(_state_dir, "procedures.jsonl"),
                shadow_path=os.path.join(_state_dir, "procedure_shadow.jsonl"),
            )
            _block = _pack.to_prompt_block()
            if _block:
                message = _block + "\n\n" + message
            try:
                # ⛔Merged, not splatted alongside explicit kwargs. `telemetry()`
                #   already carries `role`, so passing `role=role` here raised
                #   `TypeError: got multiple values for keyword argument 'role'`
                #   on EVERY dispatch — swallowed by the except below, so the
                #   feature recorded nothing at all and said nothing about it
                #   (#258, found by quota-core while building the consumer).
                #   Building one dict makes the collision impossible rather than
                #   merely absent: the next key added to telemetry() cannot
                #   silently switch this off again.
                # ⛔Identity is applied LAST and therefore wins. Merging the
                #   other way round fixed the crash but handed the pack the
                #   power to relabel the event: a future telemetry key called
                #   `task_id` or `context_id` would silently attribute this
                #   pack to a different task, and an attribution record that
                #   lies is worse than one that is missing (#258 review).
                #   `role` is the one known overlap and carries the same value
                #   from both sides.
                _identity = {
                    "task_id": task.task_id,
                    "project": _project,
                    "role": role,
                    "agent": agent,
                    "context_id": _ctx_info["context_id"],
                    "context_generation": _ctx_info["context_generation"],
                }
                _telemetry = _pack.telemetry()
                _shadowed = (set(_telemetry) & set(_identity)) - {"role"}
                if _shadowed:
                    # Dropping a telemetry field silently is a smaller harm than
                    # mislabelling the event, but it is still a harm — say it,
                    # so the collision is fixed rather than absorbed.
                    logger.warning(
                        "dispatcher: context pack telemetry carries dispatch "
                        "identity keys %s for task=%s; the dispatcher's values "
                        "win and the pack's are dropped (#258)",
                        sorted(_shadowed), task.task_id,
                    )
                _event_fields = {**_telemetry, **_identity}
                record_context_event(
                    _context_events_path, "context_pack_built", **_event_fields,
                )
                # Durable linkage: the pack that produced this dispatch is
                # recorded on the task, so a terminal outcome can be attributed
                # back to the exact context it was given.
                await _retry_locked_dispatch_write(
                    q().patch_context, task.task_id, {
                        "context_pack_id": _pack.pack_id,
                        "context_pack_hash": _pack.pack_hash,
                        "context_pack_degraded": _pack.degraded,
                    })
                # #342(A) producer: degraded means an observed retrieval
                # failure/incomplete required context (false); a healthy pack
                # proves recall only when it contains items (true).  A disabled
                # search or empty healthy pack has no such observation, so it
                # remains NULL (unknown), never a guessed false or true.
                # This is telemetry only: any persistence failure must never
                # alter dispatch, admission, STOP, or the rendered message.
                try:
                    await _retry_locked_dispatch_write(
                        q().record_required_context_recalled,
                        task.task_id, None)
                except Exception:
                    logger.exception(
                        "dispatcher: required_context_recalled telemetry failed for %s",
                        task.task_id,
                    )
            except Exception:
                logger.exception(
                    f"dispatcher: context pack telemetry failed for {task.task_id}")
        elif (agent == "claude" and _cpack.inject_gate_enabled() and _ctx_over
              and _ctx_cap_info.get("tripped_by") == "tokens"
              and _ctx_info["context_policy"] == "fresh"):
            # The token cap already chose a fresh session. The gate only
            # describes missing context; it cannot change that decision.
            try:
                _gate_pack = _cpack.build_pack_for_task(
                    _ctx if isinstance(_ctx, dict) else {},
                    task_id=task.task_id, task_type=task.task_type, role=role,
                    **_pack_kwargs,
                    repo_path=wt, branch=task.branch,
                    description=task.description or "",
                    episodes_path=os.path.join(_state_dir, "episodes.jsonl"),
                    procedures_path=os.path.join(_state_dir, "procedures.jsonl"),
                    shadow_path=os.path.join(_state_dir, "procedure_shadow.jsonl"),
                )
                _gate = _cpack.is_sufficient(
                    _gate_pack, task_type=task.task_type,
                    fix_round=(_ctx.get("fix_round") if type(_ctx.get("fix_round")) is int else 0),
                    retry_of=str(_retry_of or _ctx.get("retry_of") or "") if isinstance(_ctx, dict) else "",
                )
                _block = _gate_pack.to_prompt_block(inject_gate=_gate)
                _identity = {
                    "task_id": task.task_id, "project": _project, "role": role,
                    "agent": agent, "context_id": _ctx_info["context_id"],
                    "context_generation": _ctx_info["context_generation"],
                }
                if _block:
                    record_context_event(
                        _context_events_path, "inject_gate",
                        **{**_gate_pack.telemetry(), **_identity,
                           "ok": _gate.ok, "missing_signals": _gate.missing_signals,
                           "pack_tokens": _cpack.estimate_tokens(_block),
                           "fresh_reason": "token_cap"},
                    )
                    message = _block + "\n\n" + message
            except Exception:
                logger.exception("dispatcher: context pack inject gate failed for %s", task.task_id)
        elif _cpack.shadow_enabled():
            # Observe the whole pack without changing the signed task row or
            # the bytes sent to the provider. Shadow failures cannot gate dispatch.
            try:
                _shadow_pack = _cpack.build_pack_for_task(
                    _ctx if isinstance(_ctx, dict) else {},
                    task_id=task.task_id, task_type=task.task_type, role=role,
                    **_pack_kwargs,
                    repo_path=wt, branch=task.branch,
                    description=task.description or "",
                    episodes_path=os.path.join(_state_dir, "episodes.jsonl"),
                    procedures_path=os.path.join(_state_dir, "procedures.jsonl"),
                    shadow_path=os.path.join(_state_dir, "procedure_shadow.jsonl"),
                )
                _identity = {
                    "task_id": task.task_id,
                    "project": _project,
                    "role": role,
                    "agent": agent,
                    "context_id": _ctx_info["context_id"],
                    "context_generation": _ctx_info["context_generation"],
                }
                _telemetry = _shadow_pack.telemetry()
                _shadowed = (set(_telemetry) & set(_identity)) - {"role"}
                if _shadowed:
                    logger.warning(
                        "dispatcher: context pack telemetry carries dispatch "
                        "identity keys %s for task=%s; the dispatcher's values "
                        "win and the pack's are dropped (#258)",
                        sorted(_shadowed), task.task_id,
                    )
                _item_types = {item.artifact_type for item in _shadow_pack.items}
                record_context_event(
                    _context_events_path, "context_pack_built",
                    **{
                        **_telemetry, **_identity,
                        "shadow": True,
                        "advisory": True,
                        "pack_tokens": _cpack.estimate_tokens(_shadow_pack.to_prompt_block()),
                        "warm_context_tokens": _ctx_cap_info.get("context_tokens"),
                        "context_policy": _ctx_info["context_policy"],
                        "has_issue": _cpack.TYPE_ISSUE in _item_types,
                        "has_acceptance_criteria": _cpack.TYPE_AC in _item_types,
                        "has_linked_review": _cpack.TYPE_REVIEW in _item_types,
                        # #1048: recorded, not inferred from the `fix-` prefix.
                        "fix_round": _cpack._ctx_int(
                            _ctx.get("fix_round") if isinstance(_ctx, dict) else 0),
                        "no_ac": any(
                            item.artifact_type == _cpack.TYPE_ISSUE
                            and "no_ac=true" in (item.provenance or "")
                            for item in _shadow_pack.items),
                    },
                )
            except Exception:
                logger.exception(
                    "dispatcher: context pack shadow failed for %s", task.task_id)

        # #322/A2: Durable-memory observation. The legacy provider remains
        # optional; the hybrid backend enables this seam when configured. It sits
        # after the baseline message (including any Context Pack) is complete,
        # and its result is deliberately never assigned to `message`, `task`,
        # routing, retry, or context-policy state.  A provider failure is
        # converted to telemetry by `shadow_retrieve`, not an execution error.
        # Recall requires the causal prev_task_id chain. Broad shadow retrieval
        # also includes older completed tasks on the same PR; those are useful
        # context but are not required decisions for this task (#342 E).
        _lineage_known = False
        try:
            _causal_predecessors, _lineage_pr = await asyncio.to_thread(
                task_lineage, db_path, task.task_id, include_same_pr=False)
            _lineage_known = True
        except Exception:
            logger.exception("dispatcher: lineage lookup failed for %s", task.task_id)
            _parent = _ctx.get("prev_task_id") if isinstance(_ctx, dict) else None
            _causal_predecessors = (_parent,) if isinstance(_parent, str) and _parent else ()
            _lineage_pr = task.pr_number or (_ctx.get("pr_number") if isinstance(_ctx, dict) else None)
        if _lineage_known and not _causal_predecessors:
            try:
                await _retry_locked_dispatch_write(
                    q().record_required_context_recalled,
                    task.task_id, None, recall_not_applicable=True)
            except Exception:
                logger.exception("dispatcher: root recall evidence failed for %s", task.task_id)
        if (shadow_memory_enabled and not memory_enabled()) or _ranked_memory is not None:
            try:
                try:
                    _predecessors, _lineage_pr = await asyncio.to_thread(
                        task_lineage, db_path, task.task_id)
                except Exception:
                    logger.exception("dispatcher: broad lineage lookup failed for %s", task.task_id)
                    _predecessors = _causal_predecessors
                _memory_request = MemoryRequest(
                        project=_project,
                        task_id=task.task_id,
                        issue=str(_ctx.get("issue", "")) if isinstance(_ctx, dict) else "",
                        context_id=_ctx_info["context_id"],
                        agent_identity=agent,
                        context_generation=_ctx_info["context_generation"],
                        authoritative_ref=(
                            _ctx.get("reviewed_sha", "") if isinstance(_ctx, dict) else ""),
                        branch=task.branch,
                        commit_ref=(
                            _ctx.get("reviewed_sha", "") if isinstance(_ctx, dict) else ""),
                        memory_types=(
                            "procedural", "episodic", "decision", "failure_pattern", "evidence"),
                        predecessor_task_ids=_predecessors,
                        pr_number=_lineage_pr,
                        limit=min(SHADOW_RETRIEVAL_MAX_ROWS, max(10, len(_predecessors))),
                    )
                _ranked_receipt = None
                if _ranked_memory is not None:
                    _fleet = str(_ctx.get("fleet") or os.getenv("AGENT_CREW_MEMORY_FLEET", ""))
                    if not _fleet:
                        logger.warning(
                            "dispatcher: hybrid memory fleet unset for task=%s; "
                            "fleet-scoped records will be omitted", task.task_id)
                    _ranked_scope = MemoryScope(
                        fleet=_fleet, project=_project,
                        issue=str(_ctx.get("issue", "")),
                        task_id=task.task_id,
                        context_generation=_ctx_info["context_generation"])
                    from agent_crew.memory_hybrid import retrieve_ranked_bounded
                    _ranked_receipt = await retrieve_ranked_bounded(
                        _ranked_memory, _ranked_scope, task.description, role,
                        _memory_request.limit, 16000)
                    _rows = [*_ranked_receipt["head"], *_ranked_receipt["middle"]]
                    # A failed final head rejoin is not a verified empty: type
                    # it unavailable so the receipt cannot read as success.
                    _head_unverified = (
                        _ranked_receipt.get("head_verification") != "verified")
                    _shadow_result = MemoryResult(
                        provider="memory_runtime", backend="hybrid",
                        state=("unavailable" if _head_unverified else
                               "results" if _rows else "empty"),
                        error_type="head_unverified" if _head_unverified else "",
                        latency_ms=_ranked_receipt["latency_ms"],
                        items=tuple(MemoryItem(
                            item_id=row["key"], project=_project,
                            memory_type=row["layer"],
                            source_ref=str(row["value"].get("source_ref") or row["key"]),
                            excerpt=str(row["value"].get("text") or ""), rank=index,
                        ) for index, row in enumerate(_rows, 1)),
                    )
                else:
                    _shadow_result = shadow_retrieve_bounded(
                        _memory_provider, _memory_request, shadow_memory_timeout_seconds)
                try:
                    _storage = (_ranked_memory if _ranked_memory is not None else
                                getattr(_memory_provider, "storage", None))
                    _recall = await asyncio.to_thread(
                        _lineage_recall_observation, _storage, db_path, _project,
                        _causal_predecessors)
                    # Root tasks were marked not applicable above. A shadow
                    # retrieval has no predecessor decision to observe and
                    # must not erase that attribution marker.
                    # Existence is telemetry only, never proof of delivered context.
                except Exception:
                    logger.exception("dispatcher: lineage recall telemetry failed for %s",
                                     task.task_id)
                _shadow_event = {
                    **shadow_telemetry(_shadow_result),
                    "lineage_decision_exists": locals().get("_recall"),
                    **({"ranked_status": _ranked_receipt["status"],
                        "ranked_reason": _ranked_receipt["reason"],
                        "omitted_n": len(_ranked_receipt["omitted"]),
                        "omitted_reasons": _ranked_receipt["omitted"],
                        "retrieval_mode": _ranked_receipt["mode"],
                        "superseded_served": _ranked_receipt["superseded_served"],
                        "head_bytes": _ranked_receipt["head_bytes"],
                        "head_verification": (
                            "unverified" if _head_unverified else "verified"),
                        "fleet": _ranked_scope.fleet}
                       if _ranked_receipt is not None else {}),
                    "task_id": task.task_id,
                    "project": _project,
                    "role": role,
                    "agent": agent,
                    "context_id": _ctx_info["context_id"],
                    "context_generation": _ctx_info["context_generation"],
                }
                record_context_event(
                    _context_events_path, "shadow_memory_retrieval", **_shadow_event,
                )
                # Durable telemetry only. The task object used to render `message`
                # remains untouched, so this write cannot influence this dispatch.
                await _retry_locked_dispatch_write(
                    q().patch_context, task.task_id, {"shadow_memory": {
                        key: value for key, value in _shadow_event.items()
                        if key not in {"task_id", "project", "role", "agent", "context_id", "context_generation"}
                    }})
            except Exception:
                # Telemetry persistence is also non-critical; do not let it turn a
                # successful baseline dispatch into a memory-dependent failure.
                logger.exception("dispatcher: shadow memory telemetry failed for task=%s", task.task_id)
        # Bind the exact rendered predecessor identities before command formation.
        _delivery_identities = []
        if _causal_predecessors:
            try:
                from agent_crew.memory_delivery import render_predecessors
                _delivery_store = (_ranked_memory or getattr(_memory_provider, "storage", None))
                if _delivery_store is not None:
                    _decision_block, _delivery_identities = await asyncio.wait_for(
                        asyncio.to_thread(render_predecessors, _delivery_store, _project,
                                          _causal_predecessors, deadline=time.monotonic()+.3), .3)
                    message = _decision_block + "\n\n" + message
            except Exception:
                logger.exception("dispatcher: predecessor delivery capture failed for %s", task.task_id)
        from agent_crew.memory_delivery import pending as _delivery_pending
        _delivery_observation = _delivery_pending(
            _dispatch_nonce, "stdin_file",
            message.encode(), _delivery_identities, _causal_predecessors)
        await _retry_locked_dispatch_write(
            q().patch_context, task.task_id, {"memory_delivery": _delivery_observation})
        if _causal_predecessors:
            # Recall stays unknown until credit_result proves delivery. Root
            # tasks were already marked not applicable above, and only when
            # their lineage was actually known.
            await _retry_locked_dispatch_write(
                q().record_required_context_recalled, task.task_id, None)
        # Per-role log file so `tail -f dispatch_{role}.log` in the pane
        # shows a continuous stream across all tasks for that role.
        log_path = os.path.join(os.path.dirname(db_path), f"dispatch_{role}.log")

        if agent == "claude":
            # #260: resume only when Agent Crew's own context policy says so —
            # the treatment #236 gave gemini and never gave claude. While
            # `--continue` was unconditional, a freshly minted context
            # (generation 1, an operator reset, or a cap trip) still resumed
            # the provider's old session, so identity and provider state
            # disagreed and the session could never rotate.
            cmd = ["claude", "-p"]
            if _ctx_info["context_policy"] == "resume":
                cmd.append("--continue")
            cmd += ["--dangerously-skip-permissions",
                    "--verbose", "--output-format", "stream-json"]
            if _known_model:
                cmd += ["--model", _known_model]
        elif is_agy_runner(agent):
            # Compare agy's cwd mapping before and after this invocation so a
            # zero-turn failure cannot attribute its predecessor's session.
            try:
                _agy_before_conversation_id = agy_conversation_size(wt)[1]
            except Exception:
                logger.exception("dispatcher: agy conversation lookup failed before task=%s", task.task_id)
                _agy_before_conversation_id = None
            # gemini-cli + oauth-personal stopped serving on 2026-06-18
            # (IneligibleTierError) and the replacement, Antigravity CLI
            # (`agy`), now ships a CPU-compat build (1.0.10+) that runs on
            # this host. Switch the dispatched binary accordingly:
            #   `gemini --resume latest --yolo`  →  `agy --dangerously-skip-permissions`
            # Stream NDJSON progress so a long turn grows the dispatch log
            # and remains active under the existing idle timeout.
            # Pin a display name explicitly so kickoffs don't get routed to a
            # rotating default. Override via AGENT_CREW_GEMINI_MODEL; a bad
            # pin is classified as not-run if agy returns a zero-turn error.
            # (_known_model resolved earlier,
            # before dispatch, so the attribution record and this cmd can't
            # drift apart — #202.)
            # #1282: deliver the prompt via the #1026 private stdin file instead
            # of `-p <message>`. Linux caps one argv element at 128 KiB
            # (MAX_ARG_STRLEN), and `agy` in text input mode (the default) reads
            # the prompt from stdin when `-p` is omitted.
            cmd = ["agy", "--dangerously-skip-permissions", "--model", _known_model,
                   "--output-format", "stream-json"]
        else:  # codex — resume last session for context continuity; falls back to fresh if none exists
            # #260: policy-aware for the same reason as claude above. Codex has
            # no per-worktree store to size — `~/.codex/sessions` is partitioned
            # by date, not by cwd, and `resume --last` means the last session
            # globally — so there is no cap to apply here, only the reset that
            # an explicit context_reset or a first-generation context implies.
            # Sizing codex would need a signal the CLI does not currently expose;
            # not inventing one.
            # #262: resume the session BOUND TO THIS WORKTREE, by id.
            # ⛔Never `--last`. It selects the newest session anywhere on the
            #   host, so a resume here could attach another project's provider
            #   state while telemetry still reported this project's logical
            #   context — an identity and economics mismatch, and a
            #   cross-project content leak.
            cmd = ["codex", "exec"]
            if _codex_session:
                cmd += ["resume", _codex_session]
            cmd += ["--dangerously-bypass-approvals-and-sandbox", "--json"]
            if _known_model:
                cmd += ["--model", _known_model]  # #1216 per-task escalation / pin
            cmd.append("-")

        # #1171 × #1216 launch-boundary recheck: after the last awaited
        # preparation and immediately before spawn (no intervening await on the
        # open path), recheck the exact captured --model against a fresh signal
        # for non-exempt Gemini work and recheck provider cooldown (including
        # Athena). On hold/unknown or cooldown, never spawn: return through the
        # existing typed park/cooldown path, account for the unspawned attempt,
        # and release reservations/locks.
        if (is_gemini_family(agent) and task.task_type in _pool_signal.GATED_TASK_TYPES
                and not _pool_signal.is_exempt_project(_server_identity()["project"])):
            _launch_gemini_model = (
                None if _gemini_model is None
                else cmd[cmd.index("--model") + 1]
            )
            _launch_pool_sig = _read_pool_signal(
                _pool_signal.GEMINI_POOL, gemini_model=_launch_gemini_model)
            if _launch_pool_sig["rule"] != _pool_signal.OPEN:
                try:
                    _parked = _park_for_pool(task, _launch_pool_sig)
                    if _parked:
                        try:
                            q().update_attribution_status(
                                task.task_id, _pool_signal.WAITING_POOL_STATUS)
                        except Exception:
                            logger.exception(
                                "dispatcher: attribution status update failed on launch park task=%s",
                                task.task_id)
                    elif q().get_task_status(task.task_id) == "in_progress":
                        logger.warning(
                            "pool signal %s: %s could not be parked at launch boundary; not dispatching",
                            _launch_pool_sig["rule"], task.task_id)
                    try:
                        record_context_event(
                            _context_events_path, "dispatch_deferred",
                            task_id=task.task_id, project=_project, role=role, agent=agent,
                            context_id=_ctx_info["context_id"],
                            gate="gemini_share", rule=_launch_pool_sig["rule"],
                            parked=_parked, model=_launch_gemini_model,
                            launch_state="not_launched", provider_launched=False,
                        )
                    except Exception:
                        logger.exception(
                            "dispatcher: launch-boundary park event failed for task=%s",
                            task.task_id)
                finally:
                    _release_dispatch_slot(task.task_id, _slot)
                    _cancel_pending_kill(task.task_id)
                    _lock_stack.close()
                return
        if task.task_type in ("implement", "fix", "review", "test"):
            _launch_cooldown_until = _active_provider_cooldown_until(agent)
            if _launch_cooldown_until is not None:
                try:
                    _hold_or_skip_provider_limit(task, agent, _launch_cooldown_until)
                    if q().get_task_status(task.task_id) == "pending":
                        try:
                            q().update_attribution_status(task.task_id, "pending")
                        except Exception:
                            logger.exception(
                                "dispatcher: attribution status update failed on launch cooldown task=%s",
                                task.task_id)
                    try:
                        record_context_event(
                            _context_events_path, "dispatch_deferred",
                            task_id=task.task_id, project=_project, role=role, agent=agent,
                            context_id=_ctx_info["context_id"],
                            gate="provider_cooldown",
                            launch_state="not_launched", provider_launched=False,
                        )
                    except Exception:
                        logger.exception(
                            "dispatcher: launch-boundary cooldown event failed for task=%s",
                            task.task_id)
                finally:
                    _release_dispatch_slot(task.task_id, _slot)
                    _cancel_pending_kill(task.task_id)
                    _lock_stack.close()
                return

        logger.info(f"dispatcher: {agent} task={task.task_id} role={role} wt={wt} timeout={timeout_secs}s")
        # Only pop the retry counter on a terminal outcome. Flipped to False
        # right before the early `return` on a successful requeue — that
        # `return` still runs `finally`, so without this flag the counter
        # was erased every attempt and _MAX_TRANSIENT_RETRY never actually
        # capped anything (#201).
        _terminal = True
        _task_log_tail = ""
        _prompt_path = None
        _task_log_f = None
        try:
            _oversized = _oversized_argv_element(cmd)
            if _oversized is not None:
                _argv_size, _argv_limit = _oversized
                logger.error(
                    "dispatcher: refusing spawn for %s task=%s — "
                    "prompt_too_large_for_argv (size=%d, limit=%d)",
                    agent, task.task_id, _argv_size, _argv_limit,
                )
                _fail_if_active(
                    task.task_id, "prompt_too_large_for_argv",
                    status="failed",
                    details={
                        "size": _argv_size,
                        "limit": _argv_limit,
                        "provider": agent,
                        "launch_state": "not_launched",
                        "provider_launched": False,
                        "not_run": True,
                    },
                    kind=FailureKind.CONFIG_ERROR.value,
                )
                return
            import datetime as _dt
            _log_f, _task_log_f = _open_dispatch_log_handles(log_path)
            with _log_f as log_f:
                log_f.write(
                    (
                        f"\n{'='*60}\n"
                        f"TASK {task.task_id} | {role} | "
                        f"{_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                        f"{'='*60}\n"
                    ).encode("utf-8")
                )
                log_f.flush()
                # Captured after the marker via fstat on the open read handle so
                # the transient-error scan and progress wait follow this inode (#200, #1524).
                _task_log_start_offset = os.fstat(_task_log_f.fileno()).st_size
                # #236: window for correlating agy's own log with this task.
                _task_started_wall = time.time()
                # Override TELEGRAM_STATE_DIR to worktree's .telegram so the
                # subagent doesn't inherit the crew server's state dir and steal
                # the coordinator bot's Telegram connection.
                # Strip PYTHONPATH/PYTHONHOME so codex/gemini python wrappers
                # don't load the server's 3.10 stdlib under a 3.12 interpreter
                # (causes "SRE module mismatch" crash on subprocess startup).
                _dispatch_env = worker_environment(os.environ, wt)
                # start_new_session=True puts proc in its own process group so
                # we can kill the whole tree on timeout — agent CLIs (gemini,
                # agy, codex) spawn helper children that survive a plain
                # proc.kill() and reparent to PID 1 as orphans (#191).
                #
                # ⛔The spawn MUST stay inside this `with`. `log_f` is passed
                #   as the child's stdout/stderr, and the spawn reads its
                #   `.fileno()` to dup it into the child — outside the block the
                #   handle is closed and every dispatch dies with
                #   "I/O operation on closed file" (review of 720ac76). The
                #   child keeps its own dup, so closing ours on exit is safe.
                # #1026 / #1282: the prompt reaches stdin from a private file
                #   opened before the spawn for every CLI provider (claude,
                #   codex, and gemini/agy). A pipe written after the spawn
                #   depended on the loop running within the CLI's stdin wait.
                _prompt_path = _write_dispatch_prompt_file(
                    os.path.dirname(db_path), task.task_id, message.encode())
                try:
                    with open(_prompt_path, "rb") as _prompt_f:
                        proc = await asyncio.create_subprocess_exec(
                            *cmd, stdin=_prompt_f,
                            stdout=log_f, stderr=log_f, cwd=wt, env=_dispatch_env,
                            start_new_session=True,
                        )
                except OSError as exc:
                    if exc.errno == errno.E2BIG:
                        _max_arg = max((len(os.fsencode(arg)) for arg in cmd), default=0)
                        _total_argv = sum(len(os.fsencode(arg)) + 1 for arg in cmd)
                        _argv_size = (_max_arg if _max_arg > _MAX_ARGV_ELEMENT_BYTES
                                      else _total_argv)
                        logger.error(
                            "dispatcher: E2BIG on spawn for %s task=%s — "
                            "prompt_too_large_for_argv (size=%d, limit=%d)",
                            agent, task.task_id, _argv_size, _MAX_ARGV_ELEMENT_BYTES,
                        )
                        _fail_if_active(
                            task.task_id, "prompt_too_large_for_argv",
                            status="failed",
                            details={
                                "size": _argv_size,
                                "limit": _MAX_ARGV_ELEMENT_BYTES,
                                "provider": agent,
                                "launch_state": "not_launched",
                                "provider_launched": False,
                                "not_run": True,
                            },
                            kind=FailureKind.CONFIG_ERROR.value,
                        )
                        return
                    if task.task_type != "test":
                        raise
                    _fail_if_active(task.task_id, "config_error", status="needs_human",
                                    details={"provider": agent, "launch_error": str(exc)[:300]})
                    return
            # ⛔I-B: publish the child into its reservation and decide, under the
            #   same lock, whether a cancel has already landed. A cancel that
            #   committed in the handoff window is not allowed to end with the
            #   dispatcher awaiting the child it just authorized away.
            if await _claim_spawned_child(task.task_id, _slot, proc):
                return
            # G12 / #1179: bind pid/lease under bounded lock retry; fail closed
            # after spawn. Because the subprocess already launched, NEVER claim
            # "no provider launched": report launched-unattributed, SIGKILL the
            # process group/session, and prove bounded reaping or report
            # termination_unresolved (needs_human).
            try:
                await _retry_locked_dispatch_write(
                    q().bind_dispatch_target,
                    task.task_id, target=f"pid:{proc.pid}",
                    lease_owner=f"{agent}:pid:{proc.pid}",
                    raise_on_locked=True, raise_on_error=True,
                )
            except Exception as exc:
                logger.exception("dispatcher: bind_dispatch_target failed for %s pid=%s",
                                 task.task_id, proc.pid)
                _bind_session_killed: list[int] = []
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                    _bind_session_killed = kill_session(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                _reaped = False
                _reap_error = ""
                try:
                    await asyncio.wait_for(proc.wait(), timeout=_BIND_REAP_TIMEOUT_S)
                    _reaped = True
                except asyncio.TimeoutError:
                    _reap_error = f"reap_timeout_{_BIND_REAP_TIMEOUT_S}s"
                    logger.error(
                        "dispatcher: launched-unattributed child pid=%s for %s did not exit within %.1fs",
                        proc.pid, task.task_id, _BIND_REAP_TIMEOUT_S,
                    )
                except Exception as _reap_exc:
                    _reap_error = str(_reap_exc)[:200]
                    logger.exception(
                        "dispatcher: failed to reap launched-unattributed child pid=%s for %s",
                        proc.pid, task.task_id,
                    )
                _base_bind_reason = (
                    "dispatch_target_bind_locked"
                    if is_sqlite_locked_error(exc)
                    else "dispatch_target_bind_failed"
                )
                _bind_reason = (
                    _base_bind_reason if _reaped else f"{_base_bind_reason}_unresolved"
                )
                _bind_status = "failed" if _reaped else "needs_human"
                _termination_status = (
                    "terminated_and_reaped" if _reaped else "termination_unresolved"
                )
                _bind_details = {
                    "launch_state": "launched_unattributed",
                    "provider_launched": True,
                    "pid": proc.pid,
                    "reaped": _reaped,
                    "returncode": getattr(proc, "returncode", None),
                    "termination_status": _termination_status,
                    "session_killed": _bind_session_killed,
                    "error": str(exc)[:300],
                    "exception_type": type(exc).__name__,
                }
                if _reap_error:
                    _bind_details["reap_error"] = _reap_error
                _fail_if_active(
                    task.task_id, _bind_reason,
                    status=_bind_status,
                    details=_bind_details,
                )
                return
            try:
                from agent_crew.memory_delivery import prove_delivery
                _delivery_proof = prove_delivery(
                    _delivery_observation, proc.pid, prompt_path=_prompt_path)
                await _retry_locked_dispatch_write(
                    q().patch_context, task.task_id, {"memory_delivery": _delivery_proof})
            except Exception:
                # Ownership precedes all fallible post-spawn persistence.
                # Reuse cancellation's group termination, escalation and reap
                # before the outer finally removes the slot or cleans the tree.
                with _active_dispatch_lock:
                    _slot.cancel_requested = True
                    _slot.cancel_reason = "delivery_setup_failed"
                await _claim_spawned_child(task.task_id, _slot, proc)
                raise
            _idle_timeout_secs = _dispatch_idle_timeout()
            def _on_log_truncate(new_size: int) -> None:
                nonlocal _task_log_start_offset
                if new_size < _task_log_start_offset:
                    _task_log_start_offset = 0
            _timeout_reason, _last_output_age = await _wait_for_dispatch_activity(
                proc, _task_log_f, _task_log_start_offset,
                hard_timeout_s=timeout_secs, idle_timeout_s=_idle_timeout_secs,
                on_progress=lambda: q().record_heartbeat(
                    task.task_id, source="output_progress"),
                on_truncate=_on_log_truncate,
            )
            session_killed = []
            if _timeout_reason:
                # Kill the entire process group, not just the direct child.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                    session_killed = kill_session(proc.pid, signal.SIGKILL)
                    logger.warning("dispatcher cleanup: task=%s session_killed=%s",
                                   task.task_id, session_killed)
                except (ProcessLookupError, PermissionError):
                    pass
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                logger.error("dispatcher: %s task=%s last_output_age=%.1fs",
                             _timeout_reason, task.task_id, _last_output_age)
            # The provider adapter reads only JSON event fields from this
            # attempt. Diagnostic prose and echoed task text carry no policy.
            _provider_failed_at = time.time()
            # #1378: only a failed attempt (timeout, non-zero exit, or no
            # result posted) carries provider failure. A completed run's log
            # can still hold error-shaped lines from tool output.
            _exit_failed = bool(_timeout_reason) or proc.returncode != 0
            _attempt_failed = (_exit_failed
                               or q().get_task_status(task.task_id) == "in_progress")
            _provider_failure = provider_failure_from_log(
                _task_log_f, since_offset=_task_log_start_offset, agent=agent,
                failed_at=_provider_failed_at) if _attempt_failed else None
            if _provider_failure:
                # A clean exit failed only for want of a result, and one may
                # land while the log is parsed: annotate only if still
                # in_progress, atomically, and otherwise drop the failure.
                _annotated = await _retry_locked_dispatch_write(
                    q().annotate_error_info, task.task_id,
                    {"provider": agent, **_provider_failure},
                    require_status=None if _exit_failed else "in_progress")
                if not _annotated and not _exit_failed:
                    _provider_failure = None
            _failure_kind = failure_kind(_provider_failure)
            # #202: best-effort provider_session_id capture + compaction
            # detection, scoped to just this task's own output (same
            # since_offset technique as #200, so a previous task's leftover
            # text can't bleed into it). Both are observational — a miss
            # doesn't mean anything went wrong, just that nothing reliable
            # was observed on stdout for this provider.
            try:
                _task_log_f.seek(
                    0 if os.fstat(_task_log_f.fileno()).st_size < _task_log_start_offset
                    else _task_log_start_offset)
                _task_log_tail = _task_log_f.read().decode("utf-8", errors="replace")
                if agent == "claude":
                    _discovered_session_id = extract_claude_session_id(_task_log_tail)
                    if _discovered_session_id and _discovered_session_id != _ctx_info.get("provider_session_id"):
                        await _retry_locked_dispatch_write(
                            q().update_context_provider_session_id, _context_key, _discovered_session_id)
                elif is_agy_runner(agent):
                    # agy's cwd mapping now points to the conversation this
                    # dispatch created. Bind it to the existing identity rows.
                    _, _discovered_session_id = agy_conversation_size(wt)
                    if (_agy_before_conversation_id is not None
                            and _discovered_session_id
                            and _discovered_session_id != _agy_before_conversation_id):
                        await _retry_locked_dispatch_write(
                            q().update_context_provider_session_id, _context_key, _discovered_session_id)
                        await _retry_locked_dispatch_write(
                            q().update_attribution_provider_session_id, task.task_id, _discovered_session_id)
                elif agent == "codex":
                    # #262: close the loop. The run just now wrote a rollout for
                    # THIS worktree, so it is at the top of codex's newest day —
                    # cheap to find, and once recorded the next resume needs no
                    # search at all. Without this a fresh codex task would never
                    # acquire a binding and every dispatch would start over.
                    _codex_after = ((codex_thread_id_from_output(_task_log_tail)
                                     if _renew_previous_session else "")
                                    or codex_session_for_cwd(wt))
                    if _codex_after and _codex_after != _ctx_info.get("provider_session_id"):
                        await _retry_locked_dispatch_write(
                            q().update_context_provider_session_id, _context_key, _codex_after)
                        logger.info(
                            "dispatcher: recorded codex session %s for %s (#262)",
                            _codex_after[:8], wt)
                    if _renew_previous_session:
                        if _codex_after and _codex_after != _renew_previous_session:
                            await _retry_locked_dispatch_write(
                                q().update_attribution_provider_session_id, task.task_id, _codex_after)
                        _renew_fields = {
                            "mode": _codex_mode, "seed": _seed,
                            "previous_session_id": _renew_previous_session,
                            "new_session_id": (_codex_after if _codex_after != _renew_previous_session else ""),
                            "task_id": task.task_id, "chain_root": _chain_root,
                        }
                        await _retry_locked_dispatch_write(
                            q().patch_context, task.task_id, {"context_renewal": _renew_fields})
                        record_context_event(_context_events_path, "context_renewed",
                                             project=_project, agent=agent, role=role,
                                             **_renew_fields)
                if detect_context_compaction(_task_log_tail):
                    record_context_event(
                        _context_events_path, "context_compacted",
                        task_id=task.task_id, project=_project, role=role, agent=agent,
                        context_id=_ctx_info["context_id"],
                    )
            except Exception:
                logger.exception(f"dispatcher: context observation failed for task={task.task_id}")
            try:
                await _retry_locked_dispatch_write(
                    _record_exit_response_telemetry, q(), task.task_id, agent, _task_log_tail,
                    project=_project)
                _telemetry_attr = await _retry_locked_dispatch_write(
                    q().get_attribution, task.task_id)
                if _telemetry_attr:
                    append_attribution_jsonl(_attr_jsonl_path, _telemetry_attr)
            except Exception:
                logger.exception("dispatcher: terminal telemetry enrichment failed for task=%s", task.task_id)
            _codex_no_result_details = {}
            if agent == "codex" and _codex_session:
                # Stat only the rollout this worker actually resumed. A missing
                # file is unknown, not a measured zero-byte conversation.
                _rollout_bytes = codex_session_size_for_id(_codex_session)
                _codex_no_result_details = {
                    "provider_session_id": _codex_session,
                    "codex_rollout_bytes": _rollout_bytes or None,
                    "codex_context_cap_mb": _codex_cap_mb,
                }
            if _timeout_reason == "stdin_closed_before_write":
                _fail_if_active(task.task_id, _timeout_reason,
                                details={"failure_class": "infra"})
            elif _timeout_reason:
                # The task receipt, error_info, and event all carry the fired
                # limit and output age for post-mortem inspection.
                _fail_if_active(task.task_id, _timeout_reason, status="timed_out",
                                details={"session_killed_pids": session_killed,
                                         "last_output_age_s": round(_last_output_age, 3),
                                         "timeout_limit_s": (timeout_secs if _timeout_reason == "dispatcher_timeout"
                                                             else _idle_timeout_secs),
                                         **_codex_no_result_details})
            elif _failure_kind == FailureKind.CAPACITY.value:
                # #581: an external outage, not a task failure. Cool down and
                # requeue, forever; never the transient budget, never another
                # provider or model (owner policy: codex exhaustion is HOLD).
                try:
                    _cap_n = int(q().get_task_context(task.task_id)
                                 .get("provider_capacity_count") or 0) + 1
                    _delay = _capacity_cooldown_s(_cap_n)
                    _cap = await _retry_locked_dispatch_write(
                        q().defer_provider_capacity,
                        task.task_id, delay_s=_delay,
                        blocked_after_s=_CAPACITY_BLOCKED_AFTER_S, provider_tag=_provider_failure["provider_code"])
                    if _cap is not None and _cap["readmit"]:
                        _succ = _readmit_provider_capacity(task.task_id, _cap, _delay, _provider_failure["provider_code"])
                        logger.warning(
                            "dispatcher: provider_capacity (%s) on task=%s — receipt spent; "
                            "re-admitted as %s, not before +%.0fs",
                            _provider_failure["provider_code"], task.task_id, _succ, _delay)
                    if _cap is not None:
                        _blocked_for = time.time() - _cap["since"]
                        (logger.error if _blocked_for >= _CAPACITY_BLOCKED_AFTER_S
                         else logger.warning)(
                            "dispatcher: provider_capacity (%s) on task=%s — requeued, "
                            "not before +%.0fs (refusal %d, blocked %.0fs)%s",
                            _provider_failure["provider_code"], task.task_id, _delay, _cap["count"], _blocked_for,
                            " — provider_capacity_blocked" if _cap["blocked"] else "")
                    _terminal = False
                    return
                except Exception:
                    logger.exception(
                        f"dispatcher: capacity requeue failed for task={task.task_id}")
                _fail_if_active(task.task_id, "provider_capacity_requeue_failed")
            elif agent == "codex" and _failure_kind == FailureKind.PROVIDER_LIMIT.value:
                failed_at = _provider_failed_at
                cache = _codex_quota_cache()
                _retry_after = _provider_failure.get("retry_after")
                reset_at = (failed_at + _retry_after
                            if isinstance(_retry_after, (int, float)) else None)
                if q().park_codex_quota(
                    task.task_id, failed_at=failed_at, reset_at=reset_at,
                    account_fingerprint=cache.get("account_fingerprint")):
                    logger.warning("dispatcher: codex quota exhausted task=%s reset_at=%s; held",
                                   task.task_id, reset_at)
                    _terminal = False
                    return
                _fail_if_active(task.task_id, "codex_quota_park_failed")
            elif _failure_kind in {FailureKind.TRANSIENT.value, FailureKind.TIMEOUT.value}:
                _n = int((q().get_task_context(task.task_id) or {}).get("transient_retry_attempt") or 0) + 1
                if _n <= _MAX_TRANSIENT_RETRY:
                    try:
                        await _retry_locked_dispatch_write(
                            q().patch_context, task.task_id, {"transient_retry_attempt": _n})
                        await _retry_locked_dispatch_write(q().requeue, task.task_id)
                        logger.warning(
                            f"dispatcher: transient {_provider_failure['provider_code']} on "
                            f"task={task.task_id} — requeued "
                            f"(attempt {_n}/{_MAX_TRANSIENT_RETRY})"
                        )
                        _terminal = False
                        return
                    except Exception:
                        logger.exception(
                            f"dispatcher: requeue failed for task={task.task_id}"
                        )
                        _retry_failure_reason = "transient_requeue_failed"
                else:
                    _retry_failure_reason = "transient_max_retries"
                    logger.error(
                        f"dispatcher: transient {_provider_failure['provider_code']} on "
                        f"task={task.task_id} — giving up after "
                        f"{_MAX_TRANSIENT_RETRY} retries"
                    )
                    # Only an exhausted 429 establishes a provider limit for
                    # named replacement. A failed requeue is still transient.
                    if (_failure_kind == FailureKind.TRANSIENT.value
                            and _provider_failure["provider_code"] == "http_429"):
                        _failure_kind = FailureKind.PROVIDER_LIMIT.value
                        _provider_failure = {**_provider_failure, "kind": _failure_kind}
                _fail_if_active(task.task_id, _retry_failure_reason,
                                details=_provider_failure, kind=_failure_kind)
            elif _failure_kind == FailureKind.PROVIDER_LIMIT.value:
                # Quota / tier failures — won't recover in minutes, no point
                # retrying. Surface the cause clearly so operators see why
                # the task died (#192).
                logger.error(
                    f"dispatcher: {_provider_failure['provider_code']} on task={task.task_id} — "
                    "failing without retry (quota reset / migration required)"
                )
                _fail_if_active(task.task_id, _failure_kind,
                                details={"provider": agent, **_provider_failure},
                                kind=_failure_kind)
            elif _failure_kind == FailureKind.CONFIG_ERROR.value:
                _fail_if_active(task.task_id, "config_error",
                                status="needs_human" if task.task_type == "test" else "failed",
                                details=_provider_failure, kind=_failure_kind)
            elif _failure_kind == FailureKind.AGENT_FAILED.value:
                _fail_if_active(task.task_id, "provider_error",
                                details=_provider_failure, kind=_failure_kind)
            elif proc.returncode != 0:
                if task.task_type == "test":
                    _silent_exit = not _task_log_tail.strip()
                    _reason = "provider_test_not_run"
                    # A completely silent child crash is an execution failure.
                    # Keep that terminal status for attribution, but mark its
                    # result as not-run so a CLI loop cannot treat it as a test
                    # verdict and re-implement the unchanged PR.
                    _fail_if_active(
                        task.task_id, _reason,
                        status="failed" if _silent_exit else "needs_human",
                        details={"provider": agent, "provider_exit_code": proc.returncode,
                                 "not_run": True, **_codex_no_result_details})
                else:
                    _fail_if_active(task.task_id, f"exit_{proc.returncode}",
                                    details=_codex_no_result_details)
            else:
                # Same reasoning: the process is gone without a result, but the
                # POST can still be in flight. "We did not observe a result" is
                # not "the work failed".
                _fail_if_active(task.task_id, "no_result_submitted", status="timed_out",
                                details=_codex_no_result_details)
        except Exception:
            logger.exception(f"dispatcher: error task={task.task_id}")
            _fail_if_active(task.task_id, "dispatcher_exception")
        finally:
            if _task_log_f is not None:
                with contextlib.suppress(OSError):
                    _task_log_f.close()
            if _prompt_path:
                with contextlib.suppress(OSError):
                    os.unlink(_prompt_path)
            with _active_dispatch_lock:
                _active_dispatch_processes.pop(task.task_id, None)
            # The process is reaped; a cancel's pending SIGKILL now has no
            # legitimate target and must not outlive it (review of 720ac76).
            _cancel_pending_kill(task.task_id)
            # #272: release the test-stage lock before anything else in the
            # teardown can raise — a leaked flock would block every later test
            # on this worktree until the process exits.
            _lock_stack.close()
            # Rotate dispatch logs and the attribution ledger when they cross
            # the cap (#193). Append-only paths grew to >100MB in production.
            try:
                _log_cap_mb = int(os.getenv("AGENT_CREW_LOG_MAX_MB", "50"))
            except ValueError:
                _log_cap_mb = 50
            _rotate_log_if_oversized(log_path, _log_cap_mb)
            _rotate_log_if_oversized(
                os.path.join(os.path.dirname(db_path), "attribution.jsonl"),
                _log_cap_mb,
            )
            # Reset worktree after task (success or failure) so it's clean for the next task.
            # The cleanup wipes agent_crew's per-role protocol files (.claude/CLAUDE.md
            # is untracked → `git clean -fd` removes it; AGENTS.md / GEMINI.md are often
            # tracked → `git checkout .` reverts the agent_crew block back to the
            # project's committed version). Both paths break the implementer's review
            # delegation flow (issue #187). After the reset we re-write all role
            # protocol files so the next dispatch finds them intact.
            #
            # #482: a task that did not complete may have left finished but
            # uncommitted work (codex hit its limit right before `git commit`).
            # Stash it first, named after the task; completed tasks are reset
            # exactly as before.
            _reset_safe = False
            try:
                if wt and q().get_task_status(task.task_id) != "completed":
                    _wip = await asyncio.to_thread(_stash_dirty_worktree, wt, task.task_id)
                    if _wip is None:
                        logger.error("dispatcher: stash failed for %s task=%s in %s; "
                                     "manual recovery required; refusing reset", role,
                                     task.task_id, wt)
                        await _retry_locked_dispatch_write(
                            q().annotate_error_info, task.task_id, {
                                "wip_stash_error": "manual_recovery_required", "wip_worktree": wt})
                    else:
                        _reset_safe = True
                    if _wip:
                        await _retry_locked_dispatch_write(
                            q().annotate_error_info, task.task_id, {
                                "wip_stash": _wip, "wip_worktree": wt})
                else:
                    _reset_safe = True
            except Exception:
                logger.exception(f"dispatcher: wip stash failed for {role} task={task.task_id}")
            if _reset_safe:
                try:
                    await asyncio.to_thread(subprocess.run,
                        ["git", "-C", wt, "checkout", "."],
                        capture_output=True,
                    )
                    await asyncio.to_thread(subprocess.run,
                        [
                            "git", "-C", wt, "clean", "-fd",
                            "-e", ".claude/CLAUDE.md",
                            "-e", "AGENTS.md",
                            "-e", "GEMINI.md",
                        ],
                        capture_output=True,
                    )
                    logger.debug(f"dispatcher: worktree reset after task={task.task_id} role={role}")
                except Exception:
                    logger.exception(f"dispatcher: worktree reset failed for {role} task={task.task_id}")
            # Re-apply agent_crew protocol files for every role we host. Idempotent —
            # implementer's .claude/CLAUDE.md is overwritten; AGENTS.md/GEMINI.md get
            # the marker block re-merged onto the project's content.
            try:
                _port_file = os.path.join(os.path.dirname(db_path), "port")
                if os.path.exists(_port_file):
                    _proj = (
                        task.project
                        or os.path.basename(os.path.dirname(db_path))
                        or "project"
                    )
                    for _r, _wt in worktree_map.items():
                        if not _wt:
                            continue
                        _agent = _DISPATCH_ROLE_TO_AGENT.get(_r, "")
                        await asyncio.to_thread(
                            instructions.write,
                            _r, _wt, _proj, _port_file,
                            agent=_agent, delivery="dispatcher",
                            base_branch=str((task.context or {}).get("base_branch") or ""),
                        )
            except Exception:
                logger.exception(
                    f"dispatcher: protocol re-write failed after task={task.task_id} role={role}"
                )

    async def _dispatcher_loop() -> None:
        """Poll the DB every AGENT_CREW_DISPATCH_INTERVAL seconds and spawn
        headless agent subprocesses.

        ⭐**동시성 키는 실행 자원이다 — `task_type` 이 아니다.**

        2026-09-23 실측(alpha_engine `:8101`): pane 세 개가 전부 비어 있는데도
        `implement` 두 건이 직렬로 돌았다. 루프가 `for role in (...)` 로 **역할
        슬롯**을 잠갔고 `agent_override` 는 그 뒤 실행 대상을 고를 때만 읽혔기
        때문이다 — override 로 다른 worker 에 보낸 두 번째 implement 가
        **스케줄 단계에서** 막혔다. 실효 병렬도가 3이 아니라 1이었다.

        이제 잠그는 것은 두 가지뿐이다:

        - **execution slot(`worker_id`)** — 같은 worker 에 동시에 두 task 금지.
          한 provider 의 `--continue` 세션을 둘이 나눠 쓸 수 없다.
        - **worktree lease** — 같은 worktree 에 동시 writer 금지(#202 / PR #203
          finding 1). 서로 다른 worker 라도 override 로 같은 worktree 에 겹칠 수 있다.

        ⛔`task_type`·`role` 은 잠금 키가 아니다. 서로 다른 worker + 서로 다른
        worktree 면 같은 task_type 도 병렬로 돈다.

        ⛔slot 은 **pane 이 아니라 `worker_id`** 다. pane 은 전달 계층의 관심사이고
        여기서는 쓰지 않는다 — tmux 가 아닌 worker backend(컨테이너·원격 러너)가
        추가돼도 이 스케줄러를 다시 뜯지 않게 하기 위해서다.
        """
        active_workers: set[str] = set()      # execution slot lease: worker_id
        active_worktrees: set[str] = set()    # worktree lease: 해석된 worktree 경로
        active_tasks: dict[str, asyncio.Task] = {}   # task_id → asyncio.Task
        task_slots: dict[str, str] = {}       # task_id → worker_id
        ci_rechecks: set[int] = set()
        refresh_tasks: dict[str, asyncio.Task] = {}
        refresh_skips_logged: set[str] = set()
        cloud_refresh_after = 0.0
        merge_replay_after = 0.0

        def _start_refresh(name: str, fn: Callable, *args, **kwargs) -> None:
            previous = refresh_tasks.get(name)
            if previous is not None and not previous.done():
                if name not in refresh_skips_logged:
                    logger.warning("dispatcher: %s refresh still running; skipping this tick", name)
                    refresh_skips_logged.add(name)
                return
            refresh_skips_logged.discard(name)
            task = asyncio.create_task(asyncio.to_thread(fn, *args, **kwargs))
            refresh_tasks[name] = task

            def _report_refresh(done: asyncio.Task) -> None:
                if done.cancelled():
                    return
                try:
                    done.result()
                except Exception:
                    logger.exception("dispatcher: %s refresh failed — continuing dispatch", name)

            task.add_done_callback(_report_refresh)

        async def _recheck_merge_ci(number: int, repo: str, review_id: str) -> None:
            try:
                await asyncio.to_thread(_auto_merge_pr, number, repo=repo,
                                        repo_cwd=_any_worktree_path(),
                                        review_task_id=review_id)
            except Exception:
                logger.exception("CI merge recheck failed for PR #%s — continuing dispatch", number)
            finally:
                ci_rechecks.discard(number)

        # Keep every configured role for an agent; the execution slot still
        # serializes that agent's tasks across those roles.
        _ROLE_PRIORITY = {"implementer": 0, "reviewer": 1, "tester": 2}
        def _worker_role_map():
            by_agent: dict[str, list[str]] = {}
            workers: list[str] = []
            for role, agent in sorted(_DISPATCH_ROLE_TO_AGENT.items(),
                                      key=lambda kv: _ROLE_PRIORITY.get(kv[0], 99)):
                by_agent.setdefault(agent, []).append(role)
                if agent and agent not in workers:
                    workers.append(agent)
            # Providers with a configured checkout can receive an explicit
            # review override even when they hold no default role (#188/#924).
            for agent in (*_DISPATCH_DISCUSS_WORKTREES,
                          *(k for k in worktree_map
                            if k not in TASK_TYPE_TO_ROLE.values())):
                if agent and agent not in workers:
                    workers.append(agent)
            # #1249: agy-claude shares the gemini checkout so explicit
            # agent_override="agy-claude" tasks are claimed without changing
            # the default role mapping.
            if ("gemini" in _DISPATCH_DISCUSS_WORKTREES
                    and AGY_CLAUDE_AGENT not in workers):
                workers.append(AGY_CLAUDE_AGENT)
            # Discuss can use an agent with no assigned task role.
            discuss_workers = list(dict.fromkeys(
                [worker for worker in workers
                 if worker not in (_script_tester.SCRIPT_TESTER, _chatgpt_review.PROVIDER_NAME)]
                + [agent for agent in _DISPATCH_DISCUSS_WORKTREES
                   if agent in PANE_PROVIDERS or is_agy_runner(agent)]))
            return by_agent, workers, discuss_workers

        # ⭐dispatcher 가 **실제로 들고 있는 lease**. orphan 판정의 권위다 —
        #   `in_progress` 인데 여기 없으면 주인이 사라진 task 다(GET /tasks/orphans).
        app.state.dispatcher_active_tasks = active_tasks
        app.state.dispatcher_active_workers = active_workers
        app.state.dispatcher_active_worktrees = active_worktrees

        interval = float(os.getenv("AGENT_CREW_DISPATCH_INTERVAL", "2"))
        _tick_spawns: list[tuple[str, Callable[[], Any]]] = []
        try:
            while True:
                await asyncio.sleep(interval)
                try:
                    # #1390: the role-map refresh (its refusal notice writes
                    # SQLite) and the DB sweeps below run in a thread, one after
                    # another as before; on the loop a write parked in SQLite's
                    # busy handler stalled every HTTP request.
                    await asyncio.to_thread(_refresh_role_map)
                    if await asyncio.to_thread(_notice_role_map_refusal):
                        continue
                    await asyncio.to_thread(_reroute_stale_bindings)
                    await asyncio.to_thread(_bind_independent_reviews)
                    _AGENT_TO_ROLES, _workers, _discuss_workers = _worker_role_map()
                    await _dispatch_independent_cloud_reviews()
                    try:
                        await asyncio.to_thread(_resume_codex_quota_holds)
                    except Exception:
                        logger.exception("codex quota hold scan failed — continuing dispatch")
                    try:
                        await asyncio.to_thread(_apply_pool_signal)
                    except Exception:
                        logger.exception("pool signal scan failed — continuing dispatch")
                    try:
                        await asyncio.to_thread(_apply_review_open_cap)
                    except Exception:
                        logger.exception("review open cap scan failed — continuing dispatch")
                    try:
                        for op in await asyncio.to_thread(q().pending_ci_merge_ops):
                            number = op.get("pr_number")
                            detail = op.get("last_error") or ""
                            checked = re.search(r" checked=([0-9.]+)", detail)
                            if (not number or number in ci_rechecks or
                                    (checked and time.time() - float(checked.group(1)) < 10)):
                                continue
                            review = await asyncio.to_thread(
                                q().latest_completed_review_for_pr, int(number))
                            if not review:
                                continue
                            repo = (review.context or {}).get("repo") or ""
                            ci_rechecks.add(int(number))
                            asyncio.create_task(_recheck_merge_ci(int(number), repo, review.task_id))
                    except Exception:
                        logger.exception("CI merge recheck scan failed — continuing dispatch")
                    if time.monotonic() >= merge_replay_after:
                        merge_replay_after = time.monotonic() + 10.0
                        _start_refresh("owed merges", replay_suppressed)
                    # Shadow-only receipt refresh; a slow contract read must not
                    # delay dispatch or HTTP responses.
                    _start_refresh(
                        "rounds-cap", _pipeline_reresolve_pending_rounds_caps, q(),
                        pane_map=pane_map, on_fix_enqueued=_try_push_next)
                    _start_refresh("owner approval", q().readmit_parked_owner_conflicts)
                    if _unstopped_script_orphans:
                        _start_refresh("orphaned-script-suites", _retry_unstopped_script_suites)
                    if (_claude_cloud.cloud_dispatch_enabled()
                            and time.monotonic() >= cloud_refresh_after):
                        cloud_refresh_after = time.monotonic() + max(
                            interval, min(10.0, _claude_cloud.cloud_stale_seconds() / 4))
                        _start_refresh("cloud reviews", _reconcile_cloud_and_notify)
                        if _claude_cloud.cloud_shadow_enabled():
                            _start_refresh("shadow reviews", _claude_cloud.reconcile_shadow_reviews, q())
                    logger.debug(
                        f"dispatcher: loop tick worktree_map_keys={list(worktree_map.keys())} "
                        f"active_workers={sorted(active_workers)} "
                        f"active_worktrees={len(active_worktrees)}"
                    )
                    try:
                        await asyncio.to_thread(_stop_externally_terminated_workers)
                    except Exception:
                        logger.exception("external terminal scan failed — continuing dispatch")
                    # Reap completed dispatches, freeing their slots.
                    done = [tid for tid, t in list(active_tasks.items()) if t.done()]
                    for tid in done:
                        active_tasks.pop(tid, None)
                        slot = task_slots.pop(tid, None)
                        if slot:
                            active_workers.discard(slot)

                    _slot_counts = _agent_slot_counts()
                    for worker in _workers:
                        # #875: a worker is skipped only when every one of its
                        # slots is held. Default (no env) is one slot: unchanged.
                        _worker_slots = _slot_counts.get(worker, 1)
                        if all(_agent_slot_key(worker, _k) in active_workers
                               for _k in range(1, _worker_slots + 1)):
                            continue
                        # Slot 1 busy ⇒ only implement/review/fix may take an
                        # extra slot; do not claim a test task just to requeue it.
                        _primary_busy = worker in active_workers
                        _worker_roles = _AGENT_TO_ROLES.get(worker, [])
                        _cloud_local_fallback = False
                        if (worker == _claude_cloud.CLOUD_PROVIDER_NAME and
                                not _claude_cloud.cloud_dispatch_enabled()):
                            # #919: no role of a disabled cloud worker may fall
                            # through to local dispatch (it has no worktree, so
                            # the task would fail no_worktree). Leave it pending.
                            for _cloud_role in _worker_roles:
                                _cloud_type = _ROLE_TO_TYPE.get(_cloud_role)
                                if _cloud_type:
                                    await asyncio.to_thread(
                                        _notice_cloud_disabled_role, _cloud_role, _cloud_type)
                            continue
                        if worker == _chatgpt_review.PROVIDER_NAME:
                            # #1000: reviewer-only, no pane and no checkout. The
                            # adapter owns dequeue and admission; it never falls
                            # through to a local dispatch.
                            if "reviewer" in _worker_roles:
                                await asyncio.to_thread(
                                    _chatgpt_review.dispatch_chatgpt_review, q(),
                                    role_to_agent=dict(_DISPATCH_ROLE_TO_AGENT),
                                    review_guard_fn=_refuse_self_review,
                                    state_path=state_path)
                            continue
                        if (worker == _claude_cloud.CLOUD_PROVIDER_NAME and
                                "implementer" in _worker_roles):
                            # The adapter owns dequeue and admission.  A cap or
                            # capacity skip must leave the task pending for this
                            # mapped worker, never launch a local subprocess.
                            # #1033: the tick sweep parked every pending
                            # row unless the signal is a fresh open; the
                            # adapter dequeues itself, so skip it rather
                            # than race an enqueue.
                            _cloud_implement_dispatched = False
                            if (_pool_signal.is_exempt_project(_server_identity()["project"])
                                    or _read_pool_signal()["rule"] == _pool_signal.OPEN):
                                _cloud_implement_outcome = await asyncio.to_thread(
                                    _claude_cloud.dispatch_cloud_for_role, q(),
                                    role="implementer", task_type="implement",
                                    state_path=state_path, review_guard_fn=_refuse_self_review,
                                    role_to_agent=dict(_DISPATCH_ROLE_TO_AGENT))
                                _cloud_implement_dispatched = _cloud_implement_outcome.dispatched
                            if _cloud_implement_dispatched or _worker_roles == ["implementer"]:
                                continue
                            if "reviewer" in _worker_roles and _claude_cloud.cloud_dispatch_enabled():
                                await asyncio.to_thread(
                                    _claude_cloud.dispatch_cloud_for_role, q(),
                                    role="reviewer", task_type="review",
                                    state_path=state_path, review_guard_fn=_refuse_self_review,
                                    role_to_agent=dict(_DISPATCH_ROLE_TO_AGENT))
                            continue
                        if (_worker_roles == ["reviewer"] and
                                worker == _claude_cloud.CLOUD_PROVIDER_NAME and
                                _claude_cloud.cloud_dispatch_enabled()):
                            if _claude_cloud.cloud_shadow_enabled():
                                _cloud_local_fallback = True
                            else:
                                # The cloud adapter owns dequeue and admission.
                                _cloud_outcome = await asyncio.to_thread(
                                    _claude_cloud.dispatch_cloud_for_role, q(),
                                    role="reviewer", task_type="review",
                                    state_path=state_path, review_guard_fn=_refuse_self_review,
                                    role_to_agent=dict(_DISPATCH_ROLE_TO_AGENT))
                                _skip = _cloud_outcome.skipped_reason or ""
                                # #989: a capped or busy cloud review is HELD
                                # pending (the adapter records a typed reason and
                                # one notice). It never falls back to local Claude.
                                if not _skip.startswith("cli_unsupported:"):
                                    continue
                                _cloud_local_fallback = True
                        _default_role = _worker_roles[0] if _worker_roles else ""
                        task = None
                        for _candidate_role in _worker_roles:
                            if _primary_busy and _candidate_role == "tester":
                                continue
                            # Stage 1 checks overrides independent of task type;
                            # Stage 2 checks each role this worker owns.
                            _shadow_skip_ids = None
                            if (_candidate_role == "reviewer" and
                                    _claude_cloud.cloud_shadow_enabled() and
                                    _claude_cloud.cloud_max_per_day() != 0):
                                _shadow_skip_ids = await asyncio.to_thread(
                                    _claude_cloud.cloud_review_skip_ids, q())
                            # g12: keep claimed_via on the same line as the claim call.
                            task = await asyncio.to_thread(lambda: q().dequeue(claimed_via="dispatcher",
                                agent=worker, role=_candidate_role,
                                claim_source="dispatcher", skip_task_ids=_shadow_skip_ids))
                            if task is not None:
                                break
                        if task is None and not _worker_roles:
                            # Checkout-only workers can take explicit review
                            # overrides. Local code agents can also take a
                            # cloud-cap implement fallback. Gemini takes an
                            # implement override only where the role policy
                            # allows it (#1171); never test work.
                            # agy-claude may also take explicit test overrides (#1249).
                            if is_agy_claude(worker):
                                _override_types = ["review", "test"]
                            elif (provider_family(worker) in ("codex", "claude")
                                  or role_policy_refusal(
                                      "implementer", worker,
                                      _server_identity()["project"]) is None):
                                _override_types = ["implement", "review"]
                            else:
                                _override_types = ["review"]
                            for _override_type in _override_types:
                                if _primary_busy and _override_type == "test":
                                    continue
                                task = await asyncio.to_thread(lambda: q().dequeue(claimed_via="dispatcher",
                                    agent=worker, claim_source="dispatcher",
                                    override_task_type=_override_type))
                                if task is not None:
                                    break
                        if task is None:
                            continue
                        # 프로토콜·결과 처리는 task_type 이 정한다.
                        # override 는 **실행 자원만** 바꾼다(역할을 바꾸지 않는다).
                        role = _TYPE_TO_ROLE.get(
                            task.task_type, _default_role or "implementer")
                        _target_agent, _target_wt = _resolve_dispatch_target(task, role)
                        _dispatch_agent = None
                        if (_cloud_local_fallback and role == "reviewer" and
                                _target_agent == _claude_cloud.CLOUD_PROVIDER_NAME):
                            _target_agent = _dispatch_agent = "claude"
                        _slot = _target_agent or worker
                        _slot_wt: Optional[str] = None
                        _base_wt = _target_wt
                        if ((_slot in active_workers or
                                (_target_wt and _target_wt in active_worktrees)) and
                                _target_wt and _dispatch_agent is None and
                                task.task_type in ("implement", "review", "fix") and
                                _slot not in (_script_tester.SCRIPT_TESTER,
                                              _claude_cloud.CLOUD_PROVIDER_NAME)):
                            # #875: first free extra slot of this agent. Lease,
                            # attribution, cleanup and the #272 lock all key on
                            # the worktree path, so nothing else changes.
                            for _k in range(2, _slot_counts.get(_slot, 1) + 1):
                                _k_key = _agent_slot_key(_slot, _k)
                                _k_wt = _agent_slot_worktree(_target_wt, _k)
                                if _k_key not in active_workers and _k_wt not in active_worktrees:
                                    _slot, _target_wt, _slot_wt = _k_key, _k_wt, _k_wt
                                    break
                        if _slot in active_workers:
                            # override 가 이미 바쁜 worker 를 가리켰다.
                            logger.info(
                                f"dispatcher: deferring task={task.task_id} — execution slot "
                                f"{_slot} is held (task_type={task.task_type})"
                            )
                            await asyncio.to_thread(retry_on_sqlite_lock, q().requeue, task.task_id)
                            continue
                        if _target_wt and _target_wt in active_worktrees:
                            # 같은 worktree 에 두 writer 를 붙이지 않는다.
                            logger.info(
                                f"dispatcher: deferring task={task.task_id} role={role} "
                                f"agent={_target_agent} — worktree lease {_target_wt} is held"
                            )
                            await asyncio.to_thread(retry_on_sqlite_lock, q().requeue, task.task_id)
                            continue
                        # #1033: parked waiting_pool (hold or unknown signal). After
                        # the slot/lease deferrals so a #1047 grant use is spent only
                        # on a row that is about to spawn.
                        if (_dispatch_agent is None
                                and await asyncio.to_thread(_pool_gate_dispatch, task)):
                            continue
                        active_workers.add(_slot)
                        if _target_wt:
                            active_worktrees.add(_target_wt)
                        task_slots[task.task_id] = _slot
                        if _claude_cloud.cloud_shadow_enabled() and role == "reviewer":
                            try:
                                await asyncio.to_thread(_claude_cloud.launch_shadow_review, q(), task,
                                                        state_path=state_path)
                            except Exception:
                                logger.exception(
                                    "dispatcher: cloud shadow launch failed task=%s",
                                    task.task_id,
                                )

                        async def _run(
                            t: TaskRequest = task, r: str = role, s: str = _slot,
                            w: Optional[str] = _target_wt,
                            a: Optional[str] = _dispatch_agent,
                            sw: Optional[str] = _slot_wt,
                            base: Optional[str] = _base_wt,
                        ) -> None:
                            try:
                                if sw and not await asyncio.to_thread(
                                        _ensure_slot_worktree, base or "", sw):
                                    # Not a task failure: leave it pending for a
                                    # slot (or slot 1) that can actually take it.
                                    await _recover_unspawned_dispatch(
                                        t.task_id, "slot_worktree_unavailable")
                                    return
                                if sw:
                                    await app.state.dispatch_task(
                                        t, r, dispatch_agent=a, dispatch_worktree=sw)
                                else:
                                    await app.state.dispatch_task(t, r, dispatch_agent=a)
                            except Exception as exc:
                                logger.exception("dispatcher: task %s raised", t.task_id)
                                await _recover_dispatch_exception(t.task_id, exc)
                            finally:
                                _drop_unspawned_reservation(t.task_id)
                                active_workers.discard(s)
                                if w:
                                    active_worktrees.discard(w)
                                active_tasks.pop(t.task_id, None)
                                task_slots.pop(t.task_id, None)

                        _tick_spawns.append((task.task_id, _run))

                    # discuss 도 **같은 execution slot 네임스페이스**를 쓴다.
                    # ⛔예전에는 `discuss_<agent>` 라는 별도 키였다 — 같은 provider 에
                    #   일반 task 와 discuss 가 동시에 붙을 수 있었다(같은 결함의 변종).
                    for agent in _discuss_workers:
                        if agent in active_workers:
                            continue
                        task = await asyncio.to_thread(lambda: q().dequeue_discuss_for_agent(agent, claimed_via="dispatcher",
                            claim_source="dispatcher"))
                        if task is None:
                            continue
                        assigned_roles = _AGENT_TO_ROLES.get(agent) or []
                        if assigned_roles:
                            role = assigned_roles[0]
                        else:
                            try:
                                role = resolve_agent_role(agent)
                            except RoleResolutionError:
                                role = ""  # Discussion can use a checkout-only provider.
                        _target_agent, _target_wt = _resolve_dispatch_target(task, role)
                        _slot = _target_agent or agent
                        if _slot in active_workers:
                            logger.info(
                                f"dispatcher: deferring discuss task={task.task_id} "
                                f"— execution slot {_slot} is held"
                            )
                            await asyncio.to_thread(retry_on_sqlite_lock, q().requeue, task.task_id)
                            continue
                        if _target_wt and _target_wt in active_worktrees:
                            logger.info(
                                f"dispatcher: deferring discuss task={task.task_id} agent={agent} "
                                f"— worktree lease {_target_wt} is held"
                            )
                            await asyncio.to_thread(retry_on_sqlite_lock, q().requeue, task.task_id)
                            continue
                        active_workers.add(_slot)
                        if _target_wt:
                            active_worktrees.add(_target_wt)
                        task_slots[task.task_id] = _slot

                        async def _run_discuss(
                            t: TaskRequest = task, r: str = role, s: str = _slot,
                            w: Optional[str] = _target_wt,
                        ) -> None:
                            try:
                                await _dispatch_task(t, r)
                            except Exception as exc:
                                logger.exception("dispatcher: discuss task %s raised", t.task_id)
                                await _recover_dispatch_exception(t.task_id, exc)
                            finally:
                                _drop_unspawned_reservation(t.task_id)
                                active_workers.discard(s)
                                if w:
                                    active_worktrees.discard(w)
                                active_tasks.pop(t.task_id, None)
                                task_slots.pop(t.task_id, None)

                        _tick_spawns.append((task.task_id, _run_discuss))
                except Exception:
                    logger.exception("dispatcher loop raised — continuing")
                finally:
                    # #1390: spawn only after every claim of this tick. The
                    # claims await threads; a _run started earlier would run its
                    # synchronous prep on the loop in those gaps and delay the
                    # next worker's claim (cross-worker overlap lost). Spawning
                    # in finally also hands every claimed slot to a _run, whose
                    # own finally releases it, even when the pass raised.
                    for _spawn_id, _spawn_fn in _tick_spawns:
                        active_tasks[_spawn_id] = asyncio.create_task(_spawn_fn())
                    _tick_spawns.clear()
                    app.state.dispatcher_last_tick_monotonic = time.monotonic()
        except asyncio.CancelledError:
            for t in active_tasks.values():
                t.cancel()
            for t in refresh_tasks.values():
                t.cancel()
            return

    app.state.dispatcher_enabled = _dispatcher_enabled
    app.state.dispatcher_last_tick_monotonic = None
    # Same rationale as watchdog_tick/anomaly_tick above: expose the dispatch
    # path so a test can drive one real dispatch deterministically, rather
    # than asserting against a helper the dispatcher may not actually call.
    # Its absence is why PR #241 shipped a Context Pack that silently omitted
    # the acceptance criteria on every live dispatch while unit tests passed.
    # Exposed for integration tests and operational introspection of the exact
    # provider/worktree decision the dispatcher will use.
    app.state.resolve_dispatch_target = _resolve_dispatch_target
    app.state.reroute_stale_bindings = _reroute_stale_bindings
    app.state.bind_independent_reviews = _bind_independent_reviews
    app.state.dispatch_independent_cloud_reviews = _dispatch_independent_cloud_reviews
    # The dispatcher loop calls through this attribute, so a test can hold a
    # dispatch open and observe slot/lease decisions (#875).
    app.state.dispatch_task = _dispatch_task
    app.state.review_implementer_agent = _review_implementer_agent
    app.state.refuse_self_review = _refuse_self_review
    app.state.refuse_role_policy = _refuse_role_policy
    app.state.try_push_next = _try_push_next
    app.state.active_dispatch_processes = _active_dispatch_processes
    # Exposed so a test can assert no kill is left armed after it finishes —
    # and defuse one in teardown if it is.
    app.state.cancel_kill_timers = _cancel_kill_timers
    app.state.terminate_worker = _terminate_worker
    # The cancel/spawn handoff (#51 I-B): the reservation helpers and the lock
    # they share, so a test can drive a real interleaving instead of asserting
    # against its own copy of the ordering.
    app.state.active_dispatch_lock = _active_dispatch_lock
    app.state.reserve_dispatch_slot = _reserve_dispatch_slot
    app.state.claim_spawned_child = _claim_spawned_child
    app.state.stop_worker_for_ended_task = _stop_worker_for_ended_task
    app.state.stop_externally_terminated_workers = _stop_externally_terminated_workers
    # Same rationale (#248, #265): expose the terminal-marking helper so a test
    # can drive the real timeout path instead of asserting against a
    # reimplementation of it.
    app.state.fail_if_active = _fail_if_active
    # ── End headless dispatcher ───────────────────────────────────────────────

    def _auto_enqueue_review(
        impl_task_id: str,
        pr_number: Optional[int] = None,
        result=None,
    ) -> None:
        """HTTP-side wrapper: run the transport-agnostic cascade then push.

        The body of the cascade lives in ``agent_crew.pipeline`` so the MCP
        ``submit_result`` path can fire the same hook (#123). This wrapper
        only adds the tmux push side-effect, which the MCP path skips —
        agents on the MCP loop pull tasks themselves.
        """
        review_id = _pipeline_auto_enqueue_review(
            q(),
            impl_task_id,
            pr_number,
            pane_map=pane_map,
            server_project=project,
            # #305: the implementer's own report of where it pushed. Without it
            # the cascade can only route from the task, which for a
            # watch-ingested issue is `main`.
            result=result,
            repo_cwd=_any_worktree_path(),
            coordinator_notify_fn=coordinator_notify_fn,
            reviewer_provider=_DISPATCH_ROLE_TO_AGENT.get("reviewer", ""),
        )
        if isinstance(review_id, str) and review_id:
            try:
                _apply_review_open_cap()   # #1037: park over the cap before any push
            except Exception:
                logger.exception("review open cap check failed after enqueue of %s", review_id)
            _try_push_next("reviewer")
        elif ((parent := q().get_task(impl_task_id)) is not None
              and isinstance(parent.context, dict)
              and parent.context.get("review_retry_task_id")):
            _try_push_next("implementer")

    def _auto_enqueue_test(review_task_id: str, repo: str = "") -> None:
        """HTTP-side wrapper: run the transport-agnostic cascade then push.
        See ``_auto_enqueue_review`` for the rationale (#123)."""
        test_id = _pipeline_auto_enqueue_test(
            q(),
            review_task_id,
            pane_map=pane_map,
            server_project=project,
            repo=repo,
            repo_cwd=_any_worktree_path(),
            tester_agent=_DISPATCH_ROLE_TO_AGENT.get("tester"),
            coordinator_notify_fn=coordinator_notify_fn,
        )
        if test_id:
            _try_push_next("tester")

    def _any_worktree_path() -> str:
        """A worktree that is a checkout of THIS project's repository.

        Used only to resolve the repo slug for `gh`. Any role's worktree will
        do — they are all checkouts of the same repository — and "" is returned
        when none is configured, which callers treat as "repository unknown".
        """
        try:
            for role in ("implementer", "reviewer", "tester"):
                path = (worktree_map or {}).get(role) or ""
                if path and os.path.isdir(os.path.join(path, ".git")):
                    return path
                if path and os.path.exists(os.path.join(path, ".git")):
                    return path            # linked worktree: .git is a file
        except Exception:  # noqa: BLE001
            pass
        return ""

    def _successor_project_for(parent_task_id: str, ctx: Optional[dict] = None) -> str:
        """The project a server-internal successor is admitted under (§7.1, s4j).

        In precedence order: the parent row's own project, the project its
        context named, then this dispatcher's identity — which is
        `_server_identity()`'s, i.e. the `create_app` argument or the state
        directory the DB sits in (#248). `""` only when none of the three
        answer, and an empty project is then refused with a receipt rather
        than crashing the caller.
        """
        row_project = ""
        try:
            parent = q().get_task(parent_task_id)
            if parent is not None:
                row_project = str(getattr(parent, "project", "") or "").strip()
        except Exception:  # noqa: BLE001 — provenance, never a reason to drop the successor
            row_project = ""
        ctx_project = str((ctx or {}).get("project") or "").strip()
        return row_project or ctx_project or str(_server_identity()["project"] or "").strip()

    def _requeue_review_at_head(review_task_id: str, pr_number, head: str, ctx) -> None:
        """Enqueue one head-anchored review for a PR whose head moved (#304).

        The body is shared with the MCP transport (#887); only the project
        fallback to this dispatcher's identity is server-specific.
        """
        _pipeline_requeue_review_at_head(
            q(), review_task_id, pr_number, head, ctx,
            project=_successor_project_for(
                review_task_id, ctx if isinstance(ctx, dict) else {}),
            reviewer_provider=_DISPATCH_ROLE_TO_AGENT.get("reviewer", ""),
            coordinator_notify_fn=coordinator_notify_fn)

    def _auto_enqueue_fix(review_task_id: str, repo: str = "") -> Optional[str]:
        """HTTP-side wrapper: run the transport-agnostic cascade then push.
        See ``_auto_enqueue_review`` for the rationale (#123, #244)."""
        # The cascade records its own errors, but the invariant it is
        # protecting belongs here: a result submission must never 500 because
        # a FOLLOW-UP failed. The agent has already done the work, and an
        # agent that cannot POST its result is a task the dispatcher marks
        # failed on timeout.
        try:
            fix_id = _pipeline_auto_enqueue_fix(
                q(),
                review_task_id,
                pane_map=pane_map,
                server_project=project,
                repo=repo,
                # #253 review: name the repository. This process's cwd is the
                # instance directory, which belongs to a DIFFERENT repo, so any
                # `gh` call that infers from it asks the wrong one. An agent
                # worktree is a checkout of the right repository, so it is the
                # correct place to resolve from when the task context carries
                # no explicit `repo`.
                repo_cwd=_any_worktree_path(),
                # #314 §4 P0: replay 중엔 fix-budget exhaustion PR comment skip.
                suppress_side_effects=_REPLAYING.get(),
                coordinator_notify_fn=coordinator_notify_fn,
            )
            if fix_id:
                # #1033: park at the start site unless the signal is a
                # fresh open; the dispatcher re-checks before any spawn.
                try:
                    _fix = q().get_task(fix_id)
                    if _fix is not None and _fix.status == "pending":
                        _pool_gate_dispatch(_fix, spawn=False)
                except Exception:
                    logger.exception("pool hold check failed for %s", fix_id)
                _try_push_next("implementer")
            return fix_id
        except _PausedError:
            # #314 §4 P0-2: pipeline이 이미 outbox reopen했음 — handler suppressed 200 위해 전파.
            raise
        except Exception as exc:
            logger.exception(
                f"_auto_enqueue_fix: cascade failed for {review_task_id} — "
                f"the review result stands, the fix was not enqueued"
            )
            from agent_crew.pipeline import record_cascade_enqueue_failure
            record_cascade_enqueue_failure(q(), review_task_id, "fix", exc,
                                           coordinator_notify_fn)
        return None

    def _refuse_not_run(task_id: str, code: str) -> None:
        # Keep the existing lineage_end routing, but commit its delivery intent
        # together with the evidence, before completing the cascade lease.
        task = q().get_task(task_id, compact=True)
        notice = ("lineage_end", _lineage_end_task_detail(q(), task))
        proof = retry_on_sqlite_lock(q().record_successor_refusal, task_id,
                                     f"test_not_run:{code}", notice=notice)
        if proof != "PROVEN_REFUSAL":
            if q().has_successor(task_id):
                return
            raise RuntimeError(f"unproven test_not_run refusal for {task_id}")
        _coordinator_notice(task_id, *notice)

    def _auto_enqueue_conflict_rebase(test_task_id: str, result: TaskResult) -> Optional[str]:
        """Rebase the exact PR head a script test could not squash (#854)."""
        def refuse(code: str) -> None:
            _refuse_not_run(test_task_id, code)

        if os.getenv("AGENT_CREW_AUTO_REBASE_ON_CONFLICT", "1") == "0":
            return refuse("rebase_disabled")
        parent = q().get_task(test_task_id, compact=True)
        if parent is None or parent.task_type != "test":
            raise RuntimeError(f"missing conflict test {test_task_id}")
        info = result.error_info if isinstance(result.error_info, dict) else {}
        script = info.get("script_test") if isinstance(info.get("script_test"), dict) else {}
        source = str(script.get("head_sha") or "").strip().lower()
        if not re.fullmatch(r"[0-9a-f]{40}", source):
            logger.warning("auto rebase: test %s has no verified conflicting head", test_task_id)
            return refuse("rebase_head_unverified")

        lineage = []
        current, seen = parent, set()
        while current is not None and current.task_id not in seen and len(seen) < 64:
            seen.add(current.task_id)
            context = current.context if isinstance(current.context, dict) else {}
            if context.get("auto_rebase_of"):
                logger.info("auto rebase: lineage of %s already has a rebase round", test_task_id)
                return refuse("rebase_round_used")
            lineage.append((current, context))
            previous = context.get("prev_task_id")
            current = q().get_task(previous, compact=True) if isinstance(previous, str) and previous else None

        def inherited(key: str):
            return next((ctx[key] for _, ctx in lineage if ctx.get(key) not in (None, "")), None)

        pr_number = result.pr_number or inherited("pr_number")
        repo = inherited("repo")
        branch = parent.branch
        lineage_base = inherited("base_branch")
        issue = inherited("issue")
        tier = inherited("risk_tier")
        if (not isinstance(pr_number, int) or isinstance(pr_number, bool)
                or not isinstance(repo, str) or not repo.strip()
                or not isinstance(issue, int) or isinstance(issue, bool) or issue <= 0
                or not isinstance(tier, int) or isinstance(tier, bool) or not 0 <= tier <= 3
                or not branch):
            logger.warning("auto rebase: test %s lacks a safe PR lineage", test_task_id)
            return refuse("rebase_unsafe_lineage")
        from agent_crew.script_tester import pr_base_branch
        try:
            base = pr_base_branch(pr_number, repo=repo)
        except Exception:
            if _REPLAYING.get():
                raise
            logger.warning("auto rebase: test %s cannot determine PR base for PR #%s",
                           test_task_id, pr_number, exc_info=True)
            return refuse("pr_base_unknown")
        if not isinstance(base, str) or not base.strip():
            if _REPLAYING.get():
                raise RuntimeError("conflict replay: PR base unavailable")
            logger.warning("auto rebase: test %s cannot determine PR base for PR #%s",
                           test_task_id, pr_number)
            return refuse("pr_base_unknown")
        base = base.strip()
        if lineage_base and lineage_base != base:
            logger.warning("auto rebase: PR #%s lineage base %r differs from PR base %r; "
                           "using PR base", pr_number, lineage_base, base)
        if branch == base:
            logger.warning("auto rebase: test %s lacks a safe PR lineage", test_task_id)
            return refuse("rebase_unsafe_lineage")
        from agent_crew.github import pr_head_sha, pr_state
        state = pr_state(pr_number, repo=repo)
        if state != "open":
            if _REPLAYING.get() and state not in ("closed", "merged"):
                raise RuntimeError("conflict replay: PR state unavailable")
            logger.warning("auto rebase: PR #%s is not confirmed open", pr_number)
            return refuse("pr_not_open")
        current_head = pr_head_sha(pr_number, repo=repo)
        if _REPLAYING.get() and not current_head:
            raise RuntimeError("conflict replay: PR head unavailable")
        if current_head != source:
            logger.warning("auto rebase: PR #%s no longer points at %s", pr_number, source)
            return refuse("head_moved")

        # #908: the target tip the test could not squash onto is the floor the
        # rebase result is held to, so later merges on base do not void it.
        floor = str(script.get("base_sha") or "").strip().lower()
        if not re.fullmatch(r"[0-9a-f]{40}", floor):
            floor = ""

        rebase_id = f"rebase-pr{pr_number}-{source}"
        existing = q().get_task(rebase_id)
        if existing is not None:
            old = existing.context if isinstance(existing.context, dict) else {}
            return rebase_id if old.get("auto_rebase_of") == test_task_id else refuse("rebase_id_conflict")

        context = {"prev_task_id": test_task_id, "auto_rebase_of": test_task_id,
                   "artifact_kind": "rebase",
                   "rebase_onto": base, "rebase_source_sha": source,
                   "rebase_onto_sha": floor or None, "base_branch": base, "pr_number": pr_number,
                   "repo": repo, "issue": issue, "issue_number": issue,
                   "risk_tier": tier}
        for key in ("implementer_agent", "reviewer_agent", "coordinator_managed",
                    "external_operation_id", "lineage_root_task_id", "fix_round",
                    "fix_round_grant", "risk_declaration"):
            value = inherited(key)
            if value is not None:
                context[key] = value
        if isinstance(context.get("implementer_agent"), str):
            context["agent_override"] = context["implementer_agent"]
        description = (
            f"Rebase PR #{pr_number} on branch {branch!r} onto origin/{base} "
            f"after script test {test_task_id} could not squash head {source}. "
            "Resolve conflicts preserving both sides' intent and re-run targeted tests. "
            f"On success force-push with --force-with-lease=refs/heads/{branch}:{source} "
            "and report completed with the new head for independent review and script testing. "
            "Do not push on needs_human or failed. Do not open a new PR."
        )
        try:
            q().enqueue(TaskRequest(
                task_id=rebase_id, task_type="implement", description=description,
                branch=branch, context=context, project=parent.project),
                ingress="cascade.fix",
                _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
        except TaskAlreadyExistsError:
            existing = q().get_task(rebase_id)
            old = existing.context if existing and isinstance(existing.context, dict) else {}
            return rebase_id if old.get("auto_rebase_of") == test_task_id else refuse("rebase_id_conflict")
        except _PausedError:
            try:
                retry_on_sqlite_lock(q().outbox_reopen, test_task_id)
            except Exception:
                logger.exception("auto rebase: outbox reopen failed for %s", test_task_id)
            raise
        except LineageHumanGateError as exc:
            reason = exc.reason
            terminal = f"successor_refused: {reason}"
            logger.warning("auto rebase: enqueue refused for %s: %s", test_task_id, exc)
            # The outcome and the scoped notice must survive together. Let a
            # failed transaction propagate to the outbox owner for replay.
            notice = (f"{CONFLICT_REBASE_NOTICE_PREFIX}{reason}",
                      f"{terminal} {exc} — rebase not enqueued")
            if reason in ("fix_budget_exhausted", "fix_rounds_exhausted", "fix_grant_exhausted"):
                retry_on_sqlite_lock(q().record_successor_refusal, test_task_id, reason,
                                     notice=notice)
            else:
                # Suppress lineage_end without creating grant evidence.
                retry_on_sqlite_lock(q().merge_task_context, test_task_id,
                                     {"cascade_outcome": terminal}, notice=notice)
            _coordinator_notice(test_task_id, *notice)
            return None
        except Exception:
            if _REPLAYING.get():
                raise
            logger.exception("auto rebase: enqueue failed for %s", test_task_id)
            return refuse("rebase_enqueue_failed")
        try:
            _try_push_next("implementer")
        except _PausedError:
            raise
        except Exception:
            logger.exception("auto rebase: push failed for %s", rebase_id)
        return rebase_id

    def _readmit_provider_capacity(task_id: str, cap: dict, delay_s: float, tag: str) -> str:
        """Re-admit capacity-refused work whose receipt §8 superseded (#581).

        Under enforcement the attempt budget (default one) is spent by the
        first capacity refusal, and a SUPERSEDED receipt never re-enters (P4),
        so the row cannot simply go back to pending. The work goes back through
        admission instead, exactly as `_auto_retry_failed_task` does it: a
        successor with a deterministic id via the `retry.failed_task` ingress,
        lineage in `original_task_id`, its own receipt verified at every gate.
        The id is `retry-<root>-a<n>` off the streak's first task, not nested
        per hop, so a long outage neither grows the id nor walks the lineage
        past `_CEA_LINEAGE_MAX_DEPTH` (parent → id → root, always two hops).
        It inherits the cooldown and the capacity streak (so the 60-min event
        stays one per streak) and not `retry_attempt` — the transient budget is
        not spent. The old row is cancelled only after the successor exists.
        """
        original = q().get_task(task_id)
        if original is None:
            return ""
        ctx = _successor_context(original.context)
        ctx["lineage_root_task_id"] = ctx.get("lineage_root_task_id") or task_id
        for key in (RESULT_BRANCH_CONTEXT_KEY, RESULT_COMMIT_CONTEXT_KEY):
            ctx.pop(key, None)
        root = str(ctx.get("provider_capacity_root") or task_id)
        ctx.update({"original_task_id": task_id, "retry_of": task_id,
                    "provider_capacity_root": root,
                    "push_not_before": time.time() + delay_s,
                    "push_refusal_reason": tag,
                    "provider_capacity_count": cap["count"],
                    "provider_capacity_since": cap["since"]})
        successor = TaskRequest(
            task_id=f"retry-{root}-a{cap['count']}",
            task_type=original.task_type, description=original.description,
            branch=original.branch, priority=DefaultPriority(original.priority), context=ctx,
            project=(str(getattr(original, "project", "") or "").strip()
                     or _successor_project_for(task_id, ctx)),
        )
        from agent_crew.queue import TaskAlreadyExistsError as _TAE
        try:
            q().enqueue(successor, ingress="retry.failed_task",
                        _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
        except _TAE:
            logger.info("dispatcher: capacity successor %s already exists", successor.task_id)
        q().cancel(task_id, reason=f"provider_capacity_readmitted:{successor.task_id}",
                   expected_status="in_progress")
        return successor.task_id

    def _auto_retry_failed_task(task_id: str, result: TaskResult, task_type: str) -> bool:
        """Auto-retry a failed task if it hasn't exceeded max retries.
        Return whether a retry or provider-limit escalation was recorded."""
        MAX_RETRIES = MAX_TASK_RETRIES
        try:
            # Get the original task to extract description, branch, and context
            original_task = q().get_task(task_id)
            if original_task is None:
                return False
            # A reported commit at the pushed PR/branch head is already work
            # for the coordinator to assess. Repeating the implement on that
            # same head spends an agent invocation without changing the artifact.
            if task_type == "implement" and result.commit:
                from agent_crew.github import _repo_slug, branch_head_sha, get_repo, pr_head_sha
                task_ctx = original_task.context if isinstance(original_task.context, dict) else {}
                head = ""
                try:
                    repo = _repo_slug(str(task_ctx.get("repo") or ""))
                    if not repo:
                        attribution = q().get_attribution(task_id) or {}
                        worktree = attribution.get("worktree_path") or _any_worktree_path()
                        repo = _repo_slug(get_repo(cwd=worktree) if worktree else "")
                    pr_number = result.pr_number or task_ctx.get("pr_number")
                    branch = result.branch or original_task.branch
                    if repo and isinstance(pr_number, int) and not isinstance(pr_number, bool):
                        head = pr_head_sha(pr_number, repo=repo)
                    if not head and repo and branch:
                        head = branch_head_sha(branch, repo)
                except Exception:
                    # A read failure cannot be evidence that work was pushed.
                    logger.exception("_auto_retry_failed_task: head lookup failed for %s", task_id)
                if head and head.lower() == result.commit.lower():
                    retry_on_sqlite_lock(q().patch_context, task_id, {
                        "retry_skipped_reason": "work_pushed_or_unchanged_head",
                    })
                    logger.info(
                        "_auto_retry_failed_task: skipping %s; reported commit %s is pushed head",
                        task_id, result.commit,
                    )
                    return False
            _refusal_reason = (
                (result.error_info.get("reason") if isinstance(result.error_info, dict) else None)
                or (original_task.error_info.get("reason")
                    if isinstance(original_task.error_info, dict) else None)
            )
            if _refusal_reason == "prompt_too_large_for_argv":
                logger.info("_auto_retry_failed_task: skipping %s (%s)", task_id, _refusal_reason)
                return False
            kind = failure_kind(result.error_info) or failure_kind(original_task.error_info)
            if (task_type == "implement" and kind not in {
                    FailureKind.TRANSIENT.value, FailureKind.TIMEOUT.value,
                    FailureKind.CAPACITY.value, FailureKind.PROVIDER_LIMIT.value}):
                logger.info("_auto_retry_failed_task: no typed transient cause for %s", task_id)
                return False
            # #167: use the DB context retry_attempt, not result.retry_count.
            # Agents always submit retry_count=0 (they don't track it); the DB
            # context is the authoritative source of how many times this chain
            # has been retried.
            db_retry_attempt = (
                original_task.context.get("retry_attempt", 0)
                if isinstance(original_task.context, dict)
                else 0
            )
            if db_retry_attempt >= MAX_RETRIES:
                logger.info(
                    f"Task {task_id} failed (status={result.status}), "
                    f"but DB retry_attempt={db_retry_attempt} >= MAX_RETRIES={MAX_RETRIES}"
                )
                if failure_kind(result.error_info) == FailureKind.PROVIDER_LIMIT.value:
                    # No cross-provider fallback (#308). Preserve the old
                    # fallback chain's durable exhaustion signal instead of
                    # letting the last same-role retry disappear into a log.
                    gate_id = f"escalation-{task_id}-provider-limit"
                    message = (
                        f"Provider limit after {MAX_RETRIES} same-role retries; "
                        f"task_id: {task_id}; task_type: {task_type}; "
                        f"last summary: {(result.summary or '')[:200]}"
                    )
                    try:
                        q().create_gate(GateRequest(
                            id=gate_id, type="escalation", message=message,
                        ))
                    except sqlite3.IntegrityError:
                        pass  # Same failed result replayed; reuse its gate.
                    retry_on_sqlite_lock(
                        q().patch_context, task_id, {"provider_limit_escalation": gate_id})
                    logger.warning("provider limit exhausted: task=%s gate=%s", task_id, gate_id)
                    return True
                return False

            # #161: review tasks with no branch AND no pr_number have no way to
            # locate a PR — retrying will produce the same failure. Abort early
            # to prevent the review-retry loop.
            if task_type == "review":
                task_ctx = original_task.context if isinstance(original_task.context, dict) else {}
                if not original_task.branch and not task_ctx.get("pr_number"):
                    logger.warning(
                        f"_auto_retry_failed_task: skipping review retry for {task_id} "
                        f"— no branch and no pr_number; retry would loop (#161)"
                    )
                    return False
                # #216: a branch IS set here, but if it genuinely has no PR
                # (open or closed), a retry re-dispatches the exact same
                # branch to the exact same "gh pr list" dead end — the agent
                # rediscovers "no PR" itself, burning a full invocation to
                # relearn what the dispatcher can check in one cheap `gh pr
                # list` call. Observed live: 2 review tasks each retried
                # twice (4 wasted attempts total) against branches with no
                # PR the whole time.
                if original_task.branch and not task_ctx.get("pr_number"):
                    from agent_crew.github import branch_has_pr
                    _has_pr = branch_has_pr(original_task.branch)
                    if _has_pr is None:
                        retry_on_sqlite_lock(
                            q().patch_context, task_id, {"retry_skipped_reason": "pr_lookup_unknown"})
                        logger.warning("_auto_retry_failed_task: PR lookup unknown for %s; "
                                       "ending lineage without a retry", task_id)
                        return False
                    if _has_pr is False:
                        logger.warning(
                            f"_auto_retry_failed_task: skipping review retry for {task_id} "
                            f"— branch {original_task.branch!r} has no PR (open or closed); "
                            f"retry would hit the same dead end (#216)"
                        )
                        return False

            # Create retry task with incremented retry count
            retry_context = _successor_context(original_task.context)
            retry_context["lineage_root_task_id"] = (
                retry_context.get("lineage_root_task_id") or task_id)
            retry_risk = retry_context.pop("risk_declaration", None)
            # Both fields are post-admission observations. Older brokers sign
            # them when they arrive in an admission context, while claim-time
            # verification excludes them (#578).
            retry_context.pop("risk_tier_shadow", None)
            if (isinstance(retry_risk, dict)
                    and retry_risk.get("declaration_source", "explicit") == "explicit"):
                retry_risk = {
                    **retry_risk,
                    "inherited_from": retry_risk.get("inherited_from") or task_id,
                }
            retry_context.pop(RESULT_BRANCH_CONTEXT_KEY, None)
            retry_context.pop(RESULT_COMMIT_CONTEXT_KEY, None)
            retry_context["retry_attempt"] = db_retry_attempt + 1
            retry_context["original_task_id"] = task_id
            retry_context["retry_of"] = task_id

            # #314 §4 P0-1: 결정론 successor id — retry attempt로 구분(replay가 같은 attempt→같은 id).
            retry_req = TaskRequest(
                task_id=f"retry-{task_id}-a{db_retry_attempt + 1}",
                task_type=task_type,  # type: ignore
                description=original_task.description,
                branch=original_task.branch,
                priority=DefaultPriority.for_retry(original_task.priority),
                context=retry_context,
                # s4j: a retry is the same work, so the same project. The row is
                # right here — `original_task` — so prefer it over the lookup.
                project=(str(getattr(original_task, "project", "") or "").strip()
                         or _successor_project_for(task_id, retry_context)),
            )
            from agent_crew.queue import TaskAlreadyExistsError as _TAE
            try:
                q().enqueue(retry_req, ingress="retry.failed_task",
                            _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
            except _TAE:
                logger.info(f"_auto_retry_failed_task: {retry_req.task_id} 이미 존재 — 멱등 skip")
            else:
                if isinstance(retry_risk, dict):
                    try:
                        retry_on_sqlite_lock(
                            q().patch_context, retry_req.task_id, {
                                "risk_declaration": _risk_declaration(
                                    retry_req.description,
                                    {**retry_context, "risk_declaration": retry_risk}),
                            })
                    except Exception:
                        logger.exception("retry risk telemetry failed for %s", retry_req.task_id)
            logger.info(f"Task {task_id} auto-retried (attempt {result.retry_count + 1}/{MAX_RETRIES})")
            # Try to push the retry task
            role = _TYPE_TO_ROLE.get(task_type)
            if role:
                try:
                    _try_push_next(role)
                except Exception:
                    # The durable retry already exists; a pane nudge failure
                    # must not turn it into a false no-successor notice.
                    logger.exception("_auto_retry_failed_task: push failed for %s",
                                     retry_req.task_id)
            return True
        except _PausedError:
            # #314 §4 P0-2: STOP race — 부모(failed task) outbox reopen + 전파(handler suppressed 200).
            try:
                retry_on_sqlite_lock(q().outbox_reopen, task_id)
            except Exception:
                logger.exception(f"_auto_retry_failed_task: outbox_reopen({task_id}) 실패")
            raise
        except Exception as e:
            logger.warning(f"Failed to auto-retry task {task_id}: {e}")
            return False

    def _review_repository(ctx: dict) -> tuple[str, str]:
        worktree = (_load_worktree_map(state_path) or {}).get("reviewer", "")
        repo = ctx.get("repo") or (get_repo(cwd=worktree) if worktree else "") or ""
        return repo, worktree

    def _reserve_review_comment(key: str, pr: int, *, retry: bool) -> Optional[dict]:
        queue = _LockRetryingQueue(q())
        try:
            reservation = queue.external_op_reserve(key, pr_number=pr, review_retry=retry)
        except sqlite3.Error as exc:
            reservation = {"state": "error", "reason": str(exc)}
        if reservation.get("admitted"):
            return reservation
        if reservation.get("state") == "stop_blocked":
            logger.warning("%s: review comment STOP admission refused (PR #%s)", key, pr)
            return None
        error = reservation.get("reason") or (
            "database is locked" if reservation.get("locked") else "external_op_reserve failed")
        logger.error("%s: review comment reserve error (PR #%s): %s", key, pr, error)
        try:
            queue.record_review_reserve_error(key, pr, error)
        except sqlite3.Error:
            # Even a completely unavailable writer leaves the stored review
            # discoverable by the missing-receipt scan.
            logger.exception("%s: could not record failed review comment reservation", key)
        return None

    def _publish_review_comment(task_id: str, result: TaskResult, pr: int, repo: str,
                                publication, *, reviewer: str = "",
                                marker_found: Optional[bool] = None) -> None:
        """Share STOP admission, crash recovery and receipt handling across both paths."""
        from agent_crew.github import post_review_comment, pr_has_comment_containing

        key = f"comment:review:{task_id}"
        reservation = _reserve_review_comment(key, pr, retry=marker_found is not None)
        if not reservation or reservation["state"] == "done":
            return
        if reservation["state"] == "reserved" and not reservation["claimed"]:
            return  # Another publisher is still inside the lease.
        queue = _LockRetryingQueue(q())
        if not repo:
            if reservation["claimed"]:
                queue.external_op_mark(key, "failed", last_error="repo identity unresolved",
                                       inc_attempt=True)
            logger.warning("%s: review comment skipped, repo identity unresolved", key)
            return
        if marker_found is None and not reservation["reserved"]:
            # Live re-entry after a possible remote success and local crash.
            marker_found = pr_has_comment_containing(pr, f"task: {task_id}", repo=repo)
            if marker_found is None:
                logger.warning("%s: review comment presence unknown, deferring", key)
                return
        if marker_found:
            queue.external_op_mark(key, "done")
            logger.info("%s: review comment reconciled on PR #%s", key, pr)
            return
        if not reservation["claimed"]:
            return
        verdict = _resolve_verdict(result)
        if verdict not in ("approve", "request_changes"):
            logger.warning("%s: invalid review result, no comment posted", key)
            return
        ok = post_review_comment(
            pr_number=pr, verdict=verdict, summary=result.summary or "",
            findings=result.findings or [], files_reviewed=result.files_reviewed,
            reviewed_head_sha=getattr(publication, "reviewed_head_sha", ""), task_id=task_id,
            reviewer=reviewer or next((k for k in (pane_map or {}) if k in PANE_PROVIDERS), "agent"),
            repo=repo,
        )
        if ok:
            queue.external_op_mark(key, "done")
            logger.info("%s: posted review comment on PR #%s", key, pr)
        else:
            queue.external_op_mark(key, "failed", last_error="post_review_comment returned False",
                                   inc_attempt=True)
            logger.warning("%s: post_review_comment failed on PR #%s", key, pr)

    review_comment_cursor = None

    def _reconcile_review_comments(limit: int = 5) -> None:
        """Recover only the comment, never replay a test, fix or merge (#1394)."""
        from agent_crew.github import pr_has_comment_containing, pr_state

        nonlocal review_comment_cursor
        queue = _LockRetryingQueue(q())
        if limit <= 0:
            return
        rows = queue.pending_review_comments(before=review_comment_cursor, limit=limit)
        if rows and queue.get_runtime_state().get("effective_state") != "ACTIVE":
            return
        review_comment_cursor = rows[-1]["cursor"] if len(rows) == limit else None
        for row in rows:
            task_id = row["task_id"]
            try:
                ctx = queue.get_task_context(task_id, compact=True)
                result = queue.get_result(task_id, compact=True)
                if (not result or result.status != "completed"
                        or _resolve_verdict(result) not in ("approve", "request_changes")
                        or hold_mismatched_pr_result(task_id, result, ctx)[1]):
                    continue
                pr = normalize_pr_number(result.pr_number or ctx.get("pr_number"))
                repo, worktree = _review_repository(ctx)
                if not pr or not repo:
                    continue
                found = pr_has_comment_containing(pr, f"task: {task_id}", repo=repo)
                if found is None:
                    continue
                publication = None
                if not found:
                    # A timed-out last attempt can still have reached GitHub.
                    # Retire only after the marker is definitively absent.
                    if row["attempt"] >= 2:
                        queue.skip_review_comment(row, pr, "review comment attempts exhausted")
                        continue
                    if queue.has_superseding_review(task_id):
                        queue.skip_review_comment(row, pr, "review superseded")
                        continue
                    state = pr_state(pr, repo=repo)
                    if state != "open":
                        if state in ("closed", "merged"):
                            queue.skip_review_comment(row, pr, f"PR {state}")
                        continue
                    publication = review_publication_decision(ctx, pr, repo=repo, repo_cwd=worktree)
                    if not publication.publish:
                        if publication.status == "stale":
                            queue.skip_review_comment(row, pr, f"stale review: {publication.reason}")
                        continue
                    # The task row holds the accepted verdict. Only the outbox
                    # retains the optional file list from the original result.
                    if row["result_json"]:
                        stored = json.loads(row["result_json"])
                        if stored.get("status") == "completed" and stored.get("task_id") == task_id:
                            result.files_reviewed = stored.get("files_reviewed")
                _publish_review_comment(task_id, result, pr, repo, publication,
                                        reviewer=row["dispatch_agent"] or ctx.get("reviewer_agent"),
                                        marker_found=found)
            except Exception:
                logger.exception("review comment recovery failed for %s", task_id)

    app.state.reconcile_review_comments = _reconcile_review_comments

    async def _review_comment_loop() -> None:
        await asyncio.sleep(min(watchdog_interval, 60.0))
        while True:
            try:
                await asyncio.to_thread(_reconcile_review_comments)
            except Exception:
                logger.exception("review comment scan failed")
            await asyncio.sleep(60.0)

    def _reserve_merge_op(op_key: str, pr_number: int) -> dict:
        resv = q().external_op_reserve(op_key, pr_number=pr_number)
        if resv.get("state") == "error":
            if resv.get("locked"):
                raise sqlite3.OperationalError("database is locked during merge reservation")
            raise _MergeBookkeepingError(f"external_op_reserve({op_key}) failed")
        return resv

    def _merge_implement_id(review_task_id: str) -> str:
        # A fault in eligible-lineage lookup must not prevent recording an
        # error. This walk grants no authority to merge.
        current, seen = review_task_id, set()
        while current and current not in seen and len(seen) < 32:
            seen.add(current)
            task = retry_on_sqlite_lock(q().get_task, current, compact=True)
            if task is None:
                break
            if task.task_type == "implement":
                return task.task_id
            current = (task.context or {}).get("prev_task_id") or ""
        return ""

    def _auto_merge_pr(pr_number: int, repo: str = "", repo_cwd: str = "",
                       review_task_id: str = "", test_task_id: str = "", *,
                       owner: str = "", merge: Optional[dict] = None,
                       replay: bool = False, refused: str = "") -> bool:
        """Run one leased PASS continuation or a post-publication CI check.

        The lease is already durable before *any* merge writes. If even error
        recording hits a busy writer, leave it reclaimable by the next sweep.
        """
        merge = merge or {}
        attempt = merge.get("attempt", 1)
        progress = {"stage": "reserve", "merge": merge, "owner": owner,
                    "replay": replay, "outcome": "refused", "refusal": refused}
        failure, retry, implement_id = None, False, ""
        try:
            if not refused:
                if attempt > _MAX_MERGE_ATTEMPTS:
                    raise _MergeBookkeepingError("merge attempt cap after expired lease")
                if _auto_merge_pr_once(pr_number, repo, repo_cwd, review_task_id,
                                       test_task_id, progress):
                    return True  # defer committed the pending transition
        except Exception as exc:
            logger.exception("_auto_merge_pr: PR #%s crashed at %s", pr_number, progress["stage"])
            stage = progress["stage"]
            failure = {"stage": stage, "error": (
                f"auto_merge_crashed stage={stage} {type(exc).__name__}: {exc}")[:500]}
            receipt = progress.get("receipt") or {}
            retry = (is_sqlite_locked_error(exc) and attempt < _MAX_MERGE_ATTEMPTS
                     and receipt.get("attempt", 0) + 1 < _MAX_MERGE_ATTEMPTS)
            implement_id = progress.get("implement_task_id") or merge.get("gate_task_id")
            if not implement_id:
                try:
                    implement_id = _merge_implement_id(review_task_id)
                except Exception:
                    logger.exception("cannot resolve implement row for %s", review_task_id)

        mq = _LockRetryingQueue(q())
        if not owner:
            # Dispatcher CI rechecks have no PASS outbox lease. The existing
            # CI receipt remains available to its own recheck loop.
            if failure:
                if implement_id:
                    mq.mark_needs_human(implement_id, failure["error"], {"merge_test_gate": {
                        **failure, "pr_number": pr_number, "head_sha": progress.get("head_sha", ""),
                        "replay_owed": False}})
                coordinator_notice_once(mq, implement_id or review_task_id,
                                        "merge_bookkeeping_failed", failure["error"],
                                        coordinator_notify_fn)
            return False

        refusal = progress["refusal"]
        if replay and progress["outcome"] == "refused" and not failure:
            refusal = refusal or "merge_gate_refused"
        try:
            retry, notice = mq.finish_test_merge(
                test_task_id, owner, outcome=progress["outcome"], failure=failure,
                cap=_MAX_MERGE_ATTEMPTS,
                implement_id=implement_id, retry=retry, receipt=progress.get("receipt"),
                refusal=refusal)
        except Exception:
            logger.exception("merge settlement failed for %s; retaining lease", test_task_id)
            return True
        if notice:
            coordinator_notice_once(mq, *notice, coordinator_notify_fn)
        # A terminal failure already has a durable notice. Suppress a
        # second lineage_end wake-up for the same result.
        return retry or bool(notice and not replay)

    def _auto_merge_pr_once(pr_number: int, repo: str, repo_cwd: str,
                            review_task_id: str, test_task_id: str,
                            progress: dict) -> Optional[bool]:
        """Merge PR via gh CLI after the pipeline approves it (#171).

        #1277: every bookkeeping write here goes through retry_on_sqlite_lock.
        ``progress`` carries what is known so far (head, implement row) so the
        crash handler in :func:`_auto_merge_pr` can record where it stopped.
        """
        # #314 재리뷰: STOP 확인과 merge 시작을 원자화한다. external_op_reserve가 같은 BEGIN
        # IMMEDIATE 트랜잭션에서 runtime_stop을 확인해 unpaused일 때만 admit+reserve → STOP이
        # reservation보다 먼저 linearize되면 admitted=False로 차단(별도 STOP 체크와 reserve 사이의
        # TOCTOU 제거). §5: crash(merge 후 done 전)는 재기동 시 reserved 보고 pr_state 재확인.
        from agent_crew.github import (COORDINATOR_HOLD_LABEL, get_repo,
                                       independent_review_for_head,
                                       independent_review_succeeded, head_checks_state,
                                       pr_hold_reason, merge_pr, pr_head_sha, pr_state,
                                       publish_independent_review_status)
        op_key = f"merge:pr:{pr_number}"
        mq = _LockRetryingQueue(q())
        leave_to_coordinator = os.getenv("AGENT_CREW_AUTO_MERGE", "").strip().lower() in (
            "0", "false", "no", "off")
        merge = progress["merge"]

        def defer(*, stopped=False):
            if not test_task_id:
                return False
            progress["stage"] = "defer_test_merge"
            target = dict(merge)
            if stopped:
                # A genuine STOP is not a failed attempt. Use the pinned
                # PASS head; STOP forbids even a remote head lookup here.
                if target.get("attempt", 1) > 1:
                    target["attempt"] -= 1
                else:
                    target.pop("attempt", None)
            if not mq.defer_test_merge(test_task_id, target, owner=progress["owner"]):
                raise _MergeBookkeepingError("owed merge outbox not updated")
            return True

        resv = retry_on_sqlite_lock(_reserve_merge_op, op_key, int(pr_number))
        if not resv.get("admitted"):
            if resv.get("state") == "stop_blocked":
                return defer(stopped=True)
            raise _MergeBookkeepingError("merge reservation unavailable")
        _batch_task = mq.get_task(test_task_id) if test_task_id else None
        _is_batch = _batch_task is not None and "auto_batch_attempt" in _batch_task.context

        def batch_covered():
            if not _is_batch:
                return True
            from agent_crew.auto_batch import close_superseded
            return close_superseded(mq, _batch_task, _any_worktree_path())

        def capture_merged():
            own_project = _server_identity()["project"]
            capture_merge_best_effort(db_path, review_task_id, own_project=own_project)
            ingest_config = os.getenv("AGENT_CREW_MEMORY_INGEST_CONFIG", "").strip()
            if ingest_config:
                try:
                    _memory_ingest.launch_postmerge_ingest(
                        ingest_config, own_project=own_project)
                except Exception:
                    logger.exception("memory ingest launch failed after merge")

        def reconcile_done():
            if not batch_covered():
                mq.external_op_mark(op_key, "failed", last_error="batch_coverage_unproven")
                return
            progress["outcome"] = "merged"

        if resv.get("state") == "done":
            reconcile_done()
            return
        _merge_repo = repo or (get_repo(cwd=repo_cwd) if repo_cwd else "") or ""
        progress["stage"] = "pr_head_sha"
        head_sha = pr_head_sha(int(pr_number), repo=_merge_repo) if _merge_repo else ""
        progress["head_sha"] = head_sha
        pinned = merge.get("head_sha")
        if progress["replay"] and pinned:
            if not head_sha:
                raise _MergeBookkeepingError("pr_head_unknown")
            if pinned != head_sha:
                progress["refusal"] = "head_changed"
                return

        def protected(op):
            stop = merge_receipt_stop(op, head_sha, _MAX_MERGE_ATTEMPTS)
            if stop == "merged":
                reconcile_done()
            elif stop and progress["replay"]:
                progress["refusal"] = stop
            return bool(stop)

        if protected(resv):
            return
        if head_sha:
            # Only a current, admitted, unprotected receipt may be charged
            # for a crash. Don't overwrite another head if reset itself fails.
            if (resv["state"] == "reserved" or
                    (resv.get("last_error") or "").startswith(f"head={head_sha} ")):
                progress["receipt"] = resv
            progress["stage"] = "external_op_reset_failed_head"
            resv = mq.external_op_reset_failed_head(op_key, head_sha) or resv
            if protected(resv):
                progress.pop("receipt", None)
                return
            progress["receipt"] = resv

        def fail(reason: str, *, timeout_head: str = "", has_notice: bool = False) -> None:
            error = f"head={timeout_head or head_sha or 'unknown'} {reason}"
            notice = None
            # A dispatcher recheck has no PASS lease or subsequent lineage_end.
            # Keep the existing dedicated gate notices as the sole wake there.
            if not progress["owner"] and not has_notice:
                attempt = resv["attempt"] + (0 if timeout_head else 1)
                kind = _notice_policy.merge_recheck_kind(pr_number, attempt, error)
                notice = (review_task_id, kind, f"pr_number={pr_number} {error}")
            mq.external_op_mark(op_key, "skipped" if timeout_head else "failed",
                                last_error=error, inc_attempt=not timeout_head, notice=notice)
            if notice:
                coordinator_notice_once(mq, *notice, coordinator_notify_fn)

        if not _merge_repo:
            fail("repo identity unresolved (no explicit repo, no "
                 "project worktree) — fail-closed, no merge attempted")
            logger.warning(f"_auto_merge_pr: repo identity 미확정 — merge 억제(PR #{pr_number}, "
                           f"mutation 0)")
            return
        # reconciliation: 맹목 재실행이 아니라 실제 상태를 먼저 확인.
        st = pr_state(int(pr_number), repo=_merge_repo)
        if st == "merged":
            if not batch_covered():
                fail("batch_merged_artifact_unproven")
                return
            retry_on_sqlite_lock(q().external_op_mark, op_key, "done", merge_repo=_merge_repo)
            progress["outcome"] = "merged"
            capture_merged()
            return
        if st == "closed":
            progress["refusal"] = "pr_closed"
            if not progress["replay"]:
                fail("PR closed(비가역) — 자동 merge 불가")
            return
        if st == "unknown":
            fail(f"kind={FailureKind.TRANSIENT.value} pr_state_unknown")
            if (resv["attempt"] + 1 >= _MAX_MERGE_ATTEMPTS or
                    merge.get("attempt", 1) >= _MAX_MERGE_ATTEMPTS):
                progress["refusal"] = "merge_attempt_cap"
                return
            return defer()
        from agent_crew.conformance_gate import (ConformancePersistenceFailure,
                                                 _conformance_gate_allows_merge,
                                                 _review_design_conformance_allows_merge,
                                                 resolve_merge_lineage,
                                                 test_pass_for_head)

        progress["stage"] = "lineage"
        lineage = resolve_merge_lineage(mq, review_task_id, int(pr_number), head_sha)
        if lineage.error or lineage.kind not in ("implement", "review"):
            reason = lineage.error or f"conformance gate lineage unresolved for review {review_task_id}"
            fail(reason)
            logger.warning("_auto_merge_pr: PR #%s %s", pr_number, reason)
            return
        is_review_rooted = lineage.kind == "review"
        implement_task = None if is_review_rooted else lineage.root_task
        gate_task = lineage.review_task if is_review_rooted else lineage.root_task
        if implement_task is not None:
            progress["implement_task_id"] = implement_task.task_id
        progress["stage"] = "conformance_gate"
        if is_review_rooted:
            decision = _review_design_conformance_allows_merge(
                q(), lineage, pr_number=int(pr_number), head_sha=head_sha)
            if isinstance(decision, ConformancePersistenceFailure):
                raise decision.error
            if not decision:
                gate_record = mq.get_task_context(gate_task.task_id).get("conformance_gate", {})
                reason = gate_record.get("error") or f"conformance gate BLOCK on PR #{pr_number}"
                fail(reason)
                logger.warning("_auto_merge_pr: %s", reason)
                return
            if mq.get_task_context(gate_task.task_id).get("conformance") == "external_pr_no_implement":
                logger.info("_auto_merge_pr: PR #%s conformance: external_pr_no_implement (review %s)",
                            pr_number, gate_task.task_id)
        else:
            implement_ctx = (implement_task.context
                             if isinstance(implement_task.context, dict) else {})
            decision = _conformance_gate_allows_merge(
                q(), implement_task.task_id, project=_server_identity()["project"],
                pr_number=int(pr_number),
                title=implement_task.description.splitlines()[0][:72],
                task_desc=implement_task.description, issue=implement_ctx.get("issue"),
                receipt_dir=os.path.join(os.path.dirname(os.path.abspath(db_path)),
                                         "conformance_receipts"), repo=_merge_repo)
            if isinstance(decision, ConformancePersistenceFailure):
                # The leased crash handler needs the original SQLITE_BUSY/LOCKED.
                raise decision.error
            if not decision:
                gate_record = mq.get_task_context(implement_task.task_id).get("conformance_gate", {})
                reason = gate_record.get("error") or f"conformance gate BLOCK on PR #{pr_number}"
                fail(reason)
                logger.warning("_auto_merge_pr: %s", reason)
                return
        # The HTTP cascade is allowed to run for every admitted task. Its
        # test result alone is not authority to merge: crew run and external
        # coordinators also submit test results and own their own merge policy.
        # Require the independent review status on the current PR head for
        # every server-side merge, regardless of caller-controlled context.
        head, reviewer_agent, approved_review_id, reason = independent_review_for_head(
            mq, int(pr_number), _merge_repo, review_task_id)
        if not head:
            fail(reason)
            logger.warning("_auto_merge_pr: PR #%s review status refused: %s", pr_number, reason)
            return
        expected, refusal, head_only = None, {}, True
        if os.getenv(_script_tester.RECEIPT_ROLLBACK_ENV) != "1":
            from agent_crew.github import receipt_destination, receipt_destination_head_only
            destination = receipt_destination(_merge_repo, int(pr_number))
            head_only = receipt_destination_head_only(destination)
            if destination["reason"] and not head_only:
                retry_on_sqlite_lock(q().patch_context, gate_task.task_id,
                                     {"receipt_destination": destination})
                fail(destination["reason"])
                return
            if head_only:
                # Proven outside-scope destination: pre-receipt path.
                retry_on_sqlite_lock(q().patch_context, gate_task.task_id,
                                     {"receipt_destination": destination})
                logger.info("_auto_merge_pr: PR #%s receipt path not used: %s",
                            pr_number, destination["reason"])
        if not head_only:
            try:
                expected = _script_tester.expected_merge_receipt(
                    repo=_any_worktree_path(), repo_slug=_merge_repo, pr_number=int(pr_number),
                    head_sha=head, project=_server_identity()["project"], db_path=db_path,
                    state_path=state_path)
            except _script_tester.ReceiptHeadChanged:
                fail("head_changed")
                return
            except Exception:
                logger.exception("suite receipt inputs unavailable")
                fail("receipt_inputs_unavailable")
                return
        progress["stage"] = "test_pass_for_head"
        if not test_pass_for_head(mq, review_task_id, int(pr_number), head,
                                  expected=expected, refusal=refusal,
                                  head_only=head_only):
            reason = ("structured test PASS for reviewed head missing" if head_only
                      else refusal.get("reason") or "receipt_missing")
            if expected is not None:
                from agent_crew.github import defer_receipt_publication
                invalidation = defer_receipt_publication(_merge_repo, int(pr_number), expected)
                retry_on_sqlite_lock(q().patch_context, gate_task.task_id,
                                     {"receipt_status_invalidation": invalidation})
            fail(reason, has_notice=True)
            gate_extra = {"merge_test_gate": {"error": reason,
                                              "pr_number": int(pr_number),
                                              "head_sha": head}}
            if implement_task is not None:
                retry_on_sqlite_lock(q().mark_needs_human, implement_task.task_id, reason,
                                     gate_extra)
            else:
                retry_on_sqlite_lock(q().patch_context, gate_task.task_id, gate_extra)
            coordinator_notice_once(mq, gate_task.task_id,
                                    "merge_test_pass_missing", reason,
                                    coordinator_notify_fn)
            logger.warning("_auto_merge_pr: PR #%s has no test PASS for head %s",
                           pr_number, head)
            return
        if expected is not None:
            from agent_crew.github import receipt_boundary
            boundary = receipt_boundary(_merge_repo, int(pr_number), expected)
            if boundary["reason"]:
                from agent_crew.github import defer_receipt_publication
                defer_receipt_publication(_merge_repo, int(pr_number), expected)
                fail(boundary["reason"], has_notice=True)
                boundary_extra = {"merge_test_gate": {"error": boundary["reason"],
                                                      "pr_number": int(pr_number), **boundary}}
                if implement_task is not None:
                    retry_on_sqlite_lock(q().mark_needs_human, implement_task.task_id,
                                         boundary["reason"], boundary_extra)
                else:
                    retry_on_sqlite_lock(q().patch_context, gate_task.task_id, boundary_extra)
                coordinator_notice_once(mq, gate_task.task_id,
                                        "same_base_publication_blocked", boundary["reason"],
                                        coordinator_notify_fn)
                return
        progress["stage"] = "publish_independent_review_status"
        if not publish_independent_review_status(
                _merge_repo, head, approved_review_id, reviewer_agent,
                pr_number=int(pr_number), expected=expected, refusal=refusal):
            raise _MergeBookkeepingError(refusal.get("reason") or "review status publish failed")
        progress["stage"] = "independent_review_succeeded"
        if not independent_review_succeeded(int(pr_number), _merge_repo,
                expected=expected, refusal=refusal):
            raise _MergeBookkeepingError(
                refusal.get("reason") or "crew/independent-review success missing on PR head")
        progress["outcome"] = "published"
        progress["stage"] = "after_publish"
        if leave_to_coordinator:
            retry_on_sqlite_lock(q().external_op_mark, op_key, "skipped")
            logger.info("_auto_merge_pr: PR #%s merge left to coordinator", pr_number)
            return
        ci_state, ci_detail = head_checks_state(_merge_repo, head)
        if ci_state in ("red", "error", "infra_unavailable"):
            reason = f"CI {ci_state}: {ci_detail}"
            fail(reason)
            logger.warning("_auto_merge_pr: PR #%s %s — merge refused", pr_number, reason)
            return
        if ci_state == "pending":
            previous = resv.get("last_error") or ""
            match = re.match(rf"head={re.escape(head)} CI pending since=([0-9.]+)", previous)
            since = float(match.group(1)) if match else time.time()
            if time.time() - since >= 120:
                fail(f"CI pending timed out: {ci_detail}", timeout_head=head)
                logger.info("_auto_merge_pr: PR #%s CI pending beyond 120s; merge left to coordinator",
                            pr_number)
                return
            retry_on_sqlite_lock(q().external_op_mark, op_key, "reserved",
                                 last_error=f"head={head} CI pending since={since} "
                                            f"checked={time.time()}: {ci_detail}")
            return
        # #1082: a coordinator hold is re-read last, right before the merge.
        hold = pr_hold_reason(int(pr_number), repo=_merge_repo)
        if hold:
            retry_on_sqlite_lock(q().external_op_mark, op_key, "skipped",
                                 last_error=f"head={head} {hold}")
            if gate_task is not None:
                coordinator_notice_once(
                    mq, gate_task.task_id, "merge_left_to_coordinator",
                    f"pr_number={pr_number} head={head} reason_code={hold} "
                    f"label={COORDINATOR_HOLD_LABEL}", coordinator_notify_fn)
            logger.warning("_auto_merge_pr: PR #%s %s — merge left to coordinator",
                           pr_number, hold)
            return
        # Integration batches never use the unpinned legacy rollback path.
        if _is_batch and expected is None:
            fail("batch_requires_pinned_receipt")
            return
        if _is_batch:
            _accepted = mq.get_result(test_task_id)
            _record = ((_accepted.error_info or {}).get("script_test") or {}) if _accepted else {}
            mq.patch_context(test_task_id, {"auto_batch_merge_evidence": {
                "expected": expected, "receipt_digest": _record.get("receipt", {}).get("digest")}})
            _batch_task = mq.get_task(test_task_id)
        # st == 'open' → merge 시도
        progress["stage"] = "merge_pr"
        ok = merge_pr(int(pr_number), merge_method="merge" if _is_batch else "squash", repo=_merge_repo,
                      **({"expected": expected, "refusal": refusal}
                         if expected is not None else {}))
        if ok:
            if not batch_covered():
                fail("batch_merged_artifact_unproven")
                return
            retry_on_sqlite_lock(q().external_op_mark, op_key, "done", merge_repo=_merge_repo)
            progress["outcome"] = "merged"
            capture_merged()
            logger.info(f"_auto_merge_pr: merged PR #{pr_number} (squash) → done(receipt) — #171/§5")
        else:
            fail(refusal.get("reason") or "gh pr merge 실패")
            logger.warning(f"_auto_merge_pr: gh pr merge #{pr_number} 실패 — failed 기록(재시도 가능)")

    def _auto_fallback_failed_task(
        task_id: str,
        result: TaskResult,
        task_type: str,
    ) -> bool:
        """HTTP-side wrapper around the transport-agnostic fallback hook.

        The decision logic moved to ``agent_crew.pipeline.auto_fallback_failed_task``
        so MCP can call the same path (#123). Push side-effect stays
        HTTP-only — when fallback enqueues a successor task, nudge that
        role's pane.
        """
        handled = _pipeline_auto_fallback_failed_task(
            q(),
            task_id,
            result,
            task_type,
            pane_map=pane_map,
            state_path=state_path,
            fallback_disabled=bool(fallback_disabled),
            # #314 §4 P0: replay 중엔 escalation gate/telegram 같은 side effect skip(중복 방지).
            suppress_side_effects=_REPLAYING.get(),
        )
        if handled:
            role = _TYPE_TO_ROLE.get(task_type)
            if role:
                # No-op when no successor was enqueued (escalation path).
                _try_push_next(role)
        return handled

    def _server_identity() -> dict:
        """Which dispatcher is this? (#248 AC1)

        ⛔`project` cannot be taken from the `create_app` argument alone: the
          module-level `app` every live server is launched from never passes it,
          so all four dispatchers would report `project=""` and the provenance
          gate could not tell them apart. The state directory is the identity
          that actually exists in production — `~/.agent_crew/<project>/tasks.db`
          — so fall back to it, and report the paths alongside so identity is
          unambiguous even when an inherited AGENT_CREW_PORT is misleading.
        """
        name = project or ""
        if not name and db_path:
            parent = os.path.basename(os.path.dirname(os.path.abspath(db_path)))
            if parent and parent != ".agent_crew":
                name = parent
        return {"project": name, "db_path": db_path, "port": port or 0,
                "state_path": state_path or ""}

    def _require_project_identity(client_project: Optional[str]) -> None:
        if not identity_required:
            return
        server_project = _server_identity()["project"]
        if client_project and client_project == server_project:
            return
        logger.error("#362 project identity rejected task transport: expected project=%r, server project=%r",
                     client_project, server_project)
        if not client_project:
            raise HTTPException(status_code=428, detail="X-Agent-Crew-Project is required")
        raise HTTPException(status_code=409, detail=(
            f"project identity mismatch: expected project={client_project!r}, "
            f"server project={server_project!r}"))

    @app.post("/memory/retrieve_ranked")
    async def memory_retrieve_ranked(
            payload: dict = Body(...),
            x_agent_crew_project: Optional[str] = Header(None)):
        """Serve the A2 middle to coordinator hooks under a 300 ms bound."""
        from agent_crew.memory_hybrid import LATENCY_BUDGET_SECONDS, budget_clock, retrieve_ranked_bounded
        _ranked_deadline = budget_clock(_ranked_memory).clock() + LATENCY_BUDGET_SECONDS
        _require_project_identity(x_agent_crew_project)
        if _ranked_memory is None:
            raise HTTPException(status_code=503, detail="hybrid memory is not configured")
        from agent_crew.memory_runtime import MemoryScope
        fields = payload.get("scope") or {}
        if not isinstance(fields, dict):
            raise HTTPException(status_code=422, detail="scope must be an object")
        try:
            scope = MemoryScope(**fields)
            if scope.project != project:
                raise HTTPException(status_code=409, detail="memory project mismatch")
            query = str(payload.get("query") or "")
            role = str(payload.get("role") or "implementer")
            k = int(payload.get("k", 20))
            byte_budget = int(payload.get("byte_budget", 16000))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return await retrieve_ranked_bounded(
            _ranked_memory, scope, query, role, min(96, max(0, k)),
            min(65536, max(0, byte_budget)), deadline=_ranked_deadline)

    @app.get("/health")
    def health():
        """Liveness plus the build this process is actually running (#248).

        The provenance rides on /health deliberately: the thing that polls a
        server to see whether it is up is the thing that should notice it is up
        on the wrong code. #247's gap survived because "the server is running"
        and "the server is running the merged fix" were separate questions and
        only the first one had an answer.
        """
        from agent_crew.memory_hybrid import ranked_health
        ident = _server_identity()
        snap = _prov.snapshot(project=ident["project"], port=ident["port"])
        # #314 §6: 이 런타임이 실제로 DB(runtime_stop)에서 읽은 STOP 상태를 노출한다. fleet_stop이
        # post-restart ACK를 판정할 때 pause.json만이 아니라 "새 build가 DB stop epoch/incident를
        # 읽어 paused로 올라왔는지"를 확인할 수 있어야 canary 자격이 생긴다. 조회 불가는 fail-closed(paused).
        try:
            _stop = q().get_stop_epoch()
            _stop_out = {"epoch": _stop.get("epoch"), "paused": bool(_stop.get("paused")),
                         "incident": _stop.get("incident")}
        except Exception:
            _stop_out = {"epoch": None, "paused": True, "incident": None, "error": "read_failed"}
        # P6 (ADR E11 @6cbce565): "/health.runtime_state exposes it." A state that
        # is not in the runtime row does not exist — CX-4j is a runtime that was
        # "quarantined" by record while its own row said otherwise, so the row is
        # what this endpoint reports. `effective_state` folds in the tighten-only
        # pause.json signal; `state` is the stored row.
        try:
            _rs = q().get_runtime_state()
            _runtime_state_out = {
                "state": _rs.get("state"),
                "effective_state": _rs.get("effective_state"),
                "epoch": _rs.get("epoch"),
                "reason": _rs.get("reason"),
                "decision_id": _rs.get("decision_id"),
                "incident": _rs.get("incident"),
                "pause_json_tightening": _rs.get("pause_json_tightening"),
                "read_failed": bool(_rs.get("read_failed")),
            }
        except Exception:
            _runtime_state_out = {"state": "STOPPED", "effective_state": "STOPPED", "epoch": None,
                                  "reason": "runtime_state_unreadable", "decision_id": None,
                                  "incident": None, "pause_json_tightening": None,
                                  "read_failed": True}
        # s4i item 2: how many rows are still in the queue with no receipt at
        # all. Under `shadow` they claim and dispatch and are REPORTed; under
        # `enforce` claim refuses them. "Is this project ready for enforce?" is
        # that number reaching zero, so it rides on the endpoint an operator
        # already polls rather than living only in a log nobody greps.
        try:
            _cea_out = {"legacy_rows": q().cea_legacy_rows(),
                        "owner_conflicts_parked": q().parked_owner_conflict_count(),
                        "owner_approval_requests": q().owner_approval_request_counts()}
        except Exception as exc:
            _cea_out = {"legacy_rows": {"error": f"{type(exc).__name__}: {exc}"}}
        try:
            _risk_out = {"missing_root_count": q().missing_root_risk_metadata_count()}
        except Exception as exc:
            _risk_out = {"missing_root_count": None,
                         "error": f"{type(exc).__name__}: {exc}"}
        try:
            _outbox_out = q().outbox_counts()
        except Exception as exc:
            _outbox_out = {"pending": None, "expired": None,
                           "error": f"{type(exc).__name__}: {exc}"}
        try:
            _work_intents_out = q().work_intent_counts()
        except Exception as exc:
            # /health is also used before TestClient enters the lifespan and
            # must remain a liveness probe if its queue is unavailable.
            _work_intents_out = {"error": f"{type(exc).__name__}: {exc}"}
        try:
            _notices_gave_up = q().coordinator_notices_gave_up_24h()
        except Exception:
            _notices_gave_up = None
        return {
            "status": "ok",
            "coordinator_notice_sink": coordinator_notice_sink(),
            "coordinator_notices_gave_up_24h": _notices_gave_up,
            "schema_version": QUEUE_SCHEMA_VERSION,
            "work_intents": _work_intents_out,
            "project": ident["project"],
            "identity": ident,
            "stop": _stop_out,
            "runtime_state": _runtime_state_out,
            "cea": _cea_out,
            "risk_declaration": _risk_out,
            "outbox": _outbox_out,
            "hybrid_memory": {"available": _ranked_memory is not None,
                              "startup_fallback_count": _ranked_startup_fallback_count,
                              **ranked_health(_ranked_memory),
                              **({"vectors": _ranked_memory.cached_vector_status()} if _ranked_memory else {})},
            "memory_capture": project_refusals.snapshot(),
            "dispatcher_tick_age_s": (
                max(0.0, time.monotonic() - app.state.dispatcher_last_tick_monotonic)
                if app.state.dispatcher_last_tick_monotonic is not None else None
            ),
            # G_DT: pushes refused because the target pane runs no agent CLI.
            "delivery_guard": {"delivery": _delivery_raw,
                               "refusals": dict(delivery_guard_refusals)},
            "build": {
                "commit": snap["commit"],
                "commit_short": snap["commit_short"],
                **({"commit_unknown": snap["commit_unknown"]} if "commit_unknown" in snap else {}),
                "ref": snap["ref"],
                "dirty": snap["dirty"],
                "code_fingerprint": snap["code_fingerprint"],
                "package_version": snap["package_version"],
                "started_at": snap["started_at"],
                "uptime_s": snap["uptime_s"],
                "pid": snap["pid"],
                "source_root": snap["source_root"],
                "checkout_commit": snap["checkout_commit"],
                "checkout_moved_since_start": snap["checkout_moved_since_start"],
                "source_changed_since_start": snap["source_changed_since_start"],
            },
        }

    @app.get("/runtime/coordinator")
    def get_runtime_coordinator():
        """Generic, project-scoped coordinator authority (#309 K1)."""
        return q().get_coordinator_state()

    @app.post("/runtime/coordinator/handoff")
    def handoff_runtime_coordinator(body: dict):
        """Advance coordinator authority with a generation CAS; never dispatches work."""
        required = ("coordinator_id", "generation")
        missing = [key for key in required if key not in body]
        if missing:
            raise HTTPException(status_code=422, detail=f"missing required coordinator fields: {missing}")
        result = q().advance_coordinator(
            coordinator_id=str(body["coordinator_id"]), generation=body["generation"],
            provider=str(body.get("provider") or "unknown"),
            model=str(body.get("model") or "unknown"),
            provider_session_id=str(body.get("provider_session_id") or "unknown"),
            handoff_reason=str(body.get("handoff_reason") or ""),
            previous_receipt_hash=str(body.get("previous_receipt_hash") or ""),
        )
        if not result["accepted"]:
            raise HTTPException(status_code=409, detail=result)
        return result

    @app.get("/runtime/export")
    def export_runtime_state():
        """Read-only successor-coordinator snapshot; no scheduler coupling (#309)."""
        return q().export_project_runtime_state()

    @app.get("/provenance")
    def provenance(expect: str = ""):
        """Full build provenance, optionally graded against an expected ref.

        `GET /provenance?expect=98d869d` answers "is this dispatcher running a
        build that contains #238?" — the question #247 had to answer by SSHing
        to the host and reading `git HEAD`, which is also the question a
        before/after measurement must gate on before labelling a cohort.

        ⛔Read-only by contract. It never pulls, restarts, or repairs anything;
          a safe-boundary deployment stays an operator action (#248).
        """
        from agent_crew.memory_hybrid import ranked_health
        ident = _server_identity()
        snap = _prov.snapshot(project=ident["project"], port=ident["port"])
        out = dict(snap)
        out["identity"] = ident
        if expect:
            out["expected"] = _prov.compare(expect, snap=snap)
        return out

    @app.get("/policy/roles")
    def get_role_policy():
        """Which provider families may hold each role (#889), for enqueue pre-checks."""
        return {"roles": role_policy(_server_identity()["project"]), "task_type_to_role": dict(TASK_TYPE_TO_ROLE)}

    @app.post("/pane_map/reload")
    def reload_pane_map():
        """Re-read pane_map.json from disk and update routing in-place.
        Called by `crew setup` when panes are recreated without restarting the server."""
        new_pm = _load_pane_map()
        if new_pm is None:
            return {"status": "error", "message": "AGENT_CREW_PANE_MAP not set or file missing"}
        if pane_map is None:
            return {"status": "error", "message": "server pane_map is None (cannot update in-place)"}
        pane_map.clear()
        pane_map.update(new_pm)
        logger.info(f"pane_map reloaded: {pane_map}")
        return {"status": "ok", "pane_map": pane_map}

    def _validate_task_admission_request(task: TaskRequest) -> None:
        """Apply the public /tasks guard to an atomically admitted first task."""
        _refresh_role_map()
        def _agent_can_receive(agent: object) -> bool:
            if not isinstance(agent, str):
                return False
            pane_key = pane_provider(agent)
            return (agent in _DISPATCH_ROLE_TO_AGENT.values() or
                    agent in _DISPATCH_DISCUSS_WORKTREES or
                    (bool(pane_key) and pane_key in _DISPATCH_DISCUSS_WORKTREES) or
                    (agent not in TASK_TYPE_TO_ROLE.values()
                     and bool(worktree_map.get(agent))) or
                    (not _dispatcher_enabled and bool(
                        pane_map and (pane_map.get(agent) or (pane_key and pane_map.get(pane_key))))))

        ctx = task.context if isinstance(task.context, dict) else {}
        unknown = sorted(set(ctx) - TASK_CONTEXT_KEYS)
        if unknown:
            raise HTTPException(status_code=422, detail=f"unknown_context_key:{unknown[0]}")
        if "suppressed_merge" in ctx:
            raise HTTPException(status_code=422, detail="reserved_context_key:suppressed_merge")
        if "rebase_restored_from" in ctx:
            raise HTTPException(status_code=422, detail="reserved_context_key:rebase_restored_from")
        if "memory_delivery" in ctx:
            # #716: the delivery proof is server-owned; credit_result trusts it.
            raise HTTPException(status_code=422, detail="reserved_context_key:memory_delivery")
        if "fix_round_grant" in ctx and (type(ctx["fix_round_grant"]) is not int
                                         or ctx["fix_round_grant"] < 0):
            # #1039: the grant is a round budget; anything else would be
            # quarantined as a malformed row at fix time instead of refused here.
            raise HTTPException(status_code=422,
                                detail="fix_round_grant must be an integer >= 0")
        if "cap_inherited_from" in ctx:
            # #1216: admission computes the inherited cap history from the
            # superseded lineage; a client cannot declare its own.
            raise HTTPException(status_code=422,
                                detail="reserved_context_key:cap_inherited_from")
        if "admission_head_sha" in ctx:
            # #1253: admission records the live PR head at enqueue; a client
            # cannot declare or spoof its own.
            raise HTTPException(status_code=422,
                                detail="reserved_context_key:admission_head_sha")
        if "model_escalation" in ctx:
            # #1216: a per-task model is valid only as an RCA's corrective
            # strategy. Refused here for every task type; the lineage gate
            # re-checks it for roots and extra rounds.
            from agent_crew.lineage_human_gate import (
                model_escalation_refusal, task_failure_rca)
            _escalation_refusal = model_escalation_refusal(ctx, task_failure_rca(ctx))
            if _escalation_refusal:
                raise HTTPException(status_code=422, detail=_escalation_refusal)
        _pin_refusal = provider_pin_refusal(task.task_type, ctx)
        if _pin_refusal is not None:
            raise HTTPException(status_code=422, detail=_pin_refusal)
        if (ctx.get("directive") or ctx.get("op")) and not ctx.get("external_operation_id"):
            raise HTTPException(status_code=422, detail="directive requires external_operation_id")
        is_rebase_directive = (task.task_type == "implement" and
                               (str(ctx.get("directive") or ctx.get("op") or "").lower() == "rebase"
                                or bool(re.match(r"\s*rebase\b", task.description, re.IGNORECASE))))
        cloud_implement = (task.task_type == "implement" and task.branch and
                           (ctx.get("agent_override") or _DISPATCH_ROLE_TO_AGENT.get("implementer"))
                           == _claude_cloud.CLOUD_PROVIDER_NAME)
        worktree = _any_worktree_path()
        repo = (_repo_slug(str(ctx.get("repo") or ""))
                or (_repo_slug(get_repo(cwd=worktree)) if worktree else "")) if (
            ctx.get("artifact_kind") == "rebase" or is_rebase_directive or cloud_implement
        ) else ""
        def _open_pr() -> Optional[int]:
            if not repo:
                raise HTTPException(status_code=422, detail="repo required for PR branch validation")
            try:
                return _task_context_open_pr(task.branch, repo)
            except (OSError, subprocess.TimeoutExpired, RuntimeError,
                    ValueError, KeyError, TypeError) as exc:
                raise HTTPException(status_code=422, detail="open_pr_lookup_unavailable") from exc
        if ctx.get("artifact_kind") == "rebase" or is_rebase_directive:
            # A plain implement mentioning rebase is a round only when its
            # branch already has an open PR. A declared rebase always is one.
            if ctx.get("artifact_kind") == "rebase" or (task.branch and _open_pr()):
                default_branch = _task_context_default_branch(repo) if repo else ""
                if not default_branch or ctx.get("rebase_onto") != default_branch:
                    raise HTTPException(status_code=422, detail=(
                        f"rebase_onto must equal repo default branch {default_branch or '(unresolved)'}"))
        if cloud_implement:
            open_pr = _open_pr()
            if open_pr is not None:
                field_pr = normalize_pr_number(task.pr_number)
                context_pr = normalize_pr_number(ctx.get("pr_number"))
                if ((field_pr is None and context_pr is None)
                        or (task.pr_number is not None and field_pr != open_pr)
                        or (ctx.get("pr_number") is not None and context_pr != open_pr)):
                    raise HTTPException(status_code=422, detail=(
                        f"claude_cloud continuation requires matching pr_number:{open_pr}"))
        if task.task_type in {"review", "test"}:
            # Pipeline successors are built in-process. An external PR review
            # or test must identify the PR before admission. The dispatcher
            # resolves and pins its current head before delivery (#289).
            field_pr = normalize_pr_number(task.pr_number)
            context_value = ctx.get("pr_number")
            context_pr = normalize_pr_number(context_value)
            if ((task.pr_number is not None and field_pr is None)
                    or (context_value is not None and context_pr is None)
                    or (field_pr is not None and context_pr is not None and field_pr != context_pr)):
                raise HTTPException(status_code=422, detail="context.pr_number differs from pr_number")
            canonical_pr = field_pr or context_pr
            if canonical_pr is None:
                raise HTTPException(status_code=422, detail="review/test requires pr_number")
            task.pr_number = canonical_pr
            ctx["pr_number"] = canonical_pr
            task.context = ctx
        # #889: one role policy on every route — explicit override, the
        # lineage's implementer/tester choice, and the role assignment itself.
        # The branch name is a label and never selects the agent.
        role = TASK_TYPE_TO_ROLE.get(task.task_type)
        if (_ROLE_MAP_REFUSAL and _ROLE_MAP_REFUSAL.reason == AGY_CLAUDE_ROLE_REFUSAL
                and role == "implementer" and not ctx.get("agent_override")):
            raise HTTPException(status_code=422, detail=str(_ROLE_MAP_REFUSAL))
        checks = [(role, ctx.get("agent_override") or _DISPATCH_ROLE_TO_AGENT.get(role or "")),
                  ("implementer", ctx.get("implementer_agent")),
                  ("tester", ctx.get("tester_agent"))]
        for policy_role, choice in checks:
            reason = role_policy_refusal(policy_role, choice, _server_identity()["project"])
            if reason is not None:
                raise HTTPException(status_code=422, detail=reason)
        reason = gemini_implementer_binding_refusal(task.task_type, ctx)
        if reason is not None:
            raise HTTPException(status_code=422, detail=reason)
        for field in ("agent_override", "implementer_agent", "reviewer_agent"):
            choice = ctx.get(field)
            if choice is not None and not _agent_can_receive(choice):
                raise HTTPException(status_code=422, detail=(
                    f"{field} {choice!r} has no claimable role on this server; "
                    f"role map: {_DISPATCH_ROLE_TO_AGENT}"))
        if (ctx.get("implementer_agent") and ctx.get("reviewer_agent")
                and provider_family(ctx["implementer_agent"]) == provider_family(ctx["reviewer_agent"])):
            raise HTTPException(status_code=422, detail=(
                "independent reviewer must differ from implementer; "
                f"role map: {_DISPATCH_ROLE_TO_AGENT}"))
        try:
            validate_http_root_risk(ctx)
        except InvalidRiskTierError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            validate_local_inputs(ctx)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/work-intents/admit", status_code=201)
    def admit_work_intent(body: dict,
                          x_agent_crew_project: Optional[str] = Header(default=None)):
        _require_project_identity(x_agent_crew_project)
        required = ("external_operation_id", "project", "repo", "issue", "coordinator_identity",
                    "coordinator_session", "priority", "risk_tier", "execution_slo_s")
        if any(body.get(key) in (None, "") for key in required):
            raise HTTPException(status_code=422, detail=f"required: {', '.join(required)}")
        if body["project"] != _server_identity()["project"]:
            raise HTTPException(status_code=422, detail="work intent project differs from server")
        try:
            if (isinstance(body["risk_tier"], bool)
                    or not isinstance(body["risk_tier"], int)
                    or not 0 <= body["risk_tier"] <= 3
                    or isinstance(body["priority"], bool)
                    or not isinstance(body["priority"], int)
                    or isinstance(body["issue"], bool)
                    or not isinstance(body["issue"], int)
                    or body["issue"] <= 0
                    or not isinstance(body["execution_slo_s"], (int, float))
                    or not math.isfinite(body["execution_slo_s"])
                    or body["execution_slo_s"] <= 0):
                raise ValueError("invalid issue, priority, risk_tier or execution_slo_s")
            if any(not isinstance(body[key], str) or not body[key].strip()
                   for key in ("external_operation_id", "project", "repo",
                               "coordinator_identity", "coordinator_session")):
                raise ValueError("work intent identity fields must be nonempty text")
            if body.get("task") is not None:
                task = TaskRequest(**body["task"])
                _validate_task_admission_request(task)
            return q().admit_work_intent(body)
        except TaskAlreadyExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except DuplicateReviewError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except PausedError as exc:
            raise HTTPException(status_code=423, detail=str(exc)) from exc
        except WorkIntentTargetConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/work-intents")
    def list_work_intents(state: Optional[str] = None,
                          x_agent_crew_project: Optional[str] = Header(default=None)):
        _require_project_identity(x_agent_crew_project)
        return q().list_work_intents(state)

    @app.get("/work-intents/{op_id}")
    def get_work_intent(op_id: str,
                        x_agent_crew_project: Optional[str] = Header(default=None)):
        _require_project_identity(x_agent_crew_project)
        result = q().get_work_intent(op_id)
        if result is None:
            raise HTTPException(status_code=404, detail="work intent not found")
        return result

    @app.post("/work-intents/{op_id}/bind")
    def bind_work_intent(op_id: str, body: dict,
                         x_agent_crew_project: Optional[str] = Header(default=None)):
        _require_project_identity(x_agent_crew_project)
        if not isinstance(body.get("task_id"), str) or not body["task_id"]:
            raise HTTPException(status_code=422, detail="task_id required")
        try:
            return q().bind_work_intent(op_id, body["task_id"])
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/work-intents/{op_id}/unbind")
    def unbind_work_intent(op_id: str, body: dict,
                           x_agent_crew_project: Optional[str] = Header(default=None)):
        """#1415: remove stale roots from an intent, optionally rebinding them."""
        _require_project_identity(x_agent_crew_project)
        try:
            return q().unbind_work_intent(op_id, body.get("task_ids"),
                                          reason=body.get("reason"),
                                          authority=body.get("authority"),
                                          rebind_to=body.get("rebind_to"))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except TypeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/work-intents/{op_id}/block")
    def block_work_intent(op_id: str, body: dict,
                          x_agent_crew_project: Optional[str] = Header(default=None)):
        _require_project_identity(x_agent_crew_project)
        try:
            return q().decide_work_intent(op_id, "BLOCKED", blocker=body)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/work-intents/{op_id}/supersede")
    @app.post("/work-intents/{op_id}/reject")
    def close_work_intent(op_id: str, body: dict, request: Request,
                          x_agent_crew_project: Optional[str] = Header(default=None)):
        _require_project_identity(x_agent_crew_project)
        decision = "SUPERSEDED" if request.url.path.endswith("/supersede") else "REJECTED"
        try:
            return q().decide_work_intent(op_id, decision,
                                          reason=body.get("reason") or "",
                                          authority=body.get("authority") or "")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/lineages/{task_id}/retire", status_code=200)
    def retire_lineage(task_id: str, body: dict = Body(default_factory=dict),
                       x_agent_crew_project: Optional[str] = Header(default=None)):
        _require_project_identity(x_agent_crew_project)
        if not isinstance(body, dict):
            raise HTTPException(status_code=422, detail="request body must be a JSON object")
        authority = body.get("authority", "coordinator")
        reason = body.get("reason", "")
        if not isinstance(authority, str) or not authority.strip() or authority != authority.strip():
            raise HTTPException(status_code=422, detail="authority must be nonempty text")
        if reason is not None and not isinstance(reason, str):
            raise HTTPException(status_code=422, detail="reason must be text")
        return q().retire_closed_lineage(
            task_id, project=_server_identity()["project"],
            authority=authority, reason=reason or "",
        )

    @app.post("/tasks", status_code=201)
    def post_task(task: TaskRequest,
                  x_agent_crew_project: Optional[str] = Header(default=None)):
        """Enqueue a task.

        ``201`` → ``{"task_id": "..."}``.

        ``409`` → the ``task_id`` is already taken, with the existing row's
        status so a caller can tell "already running" from "already finished"
        without a second request (#273). ⛔The payload is NESTED under
        ``detail``, because it is raised as an ``HTTPException`` like every
        other error this server returns::

            {"detail": {"error": "task_id already exists",
                        "task_id": "...", "status": "pending"}}

        PR #274 documented a top-level body; that was never what went over the
        wire, and a client coding to it read ``None`` for every field. The
        envelope is the contract — a lone ``JSONResponse`` here would make this
        one endpoint's error shape unique — and
        ``tests/unit/test_issue_273_duplicate_task_id.py`` asserts the whole
        body so the description cannot drift from it again.

        ⛔No ``in_flight_for_issue``. #294's lexical in-flight advisory — match
        the issue number, log a warning, return the colliding ids — was a
        *second* duplicate matcher living beside admission, and the ADR removes
        it (§11.1 row 14, fixture CXC-1). Matching on an issue number is
        matching on a label: two tasks that mean the same thing under different
        issue numbers were never flagged, and four tasks that legitimately share
        one issue were. Duplicate suppression belongs to the engine's
        ``intent_hash`` (Π P4), which is computed from what the task *is*, and
        it decides rather than advises. Until that index lands, admission does
        not pretend to answer the question at all — an advisory nobody can act
        on is worse than a stated gap.
        """
        _require_project_identity(x_agent_crew_project)
        _validate_task_admission_request(task)
        logger.info(f"POST /tasks: task_type={task.task_type}, task_id (will assign)...")
        try:
            # #892: a lock that outlasts busy_timeout rolled the INSERT back, so
            # a bounded retry cannot double-enqueue. A lock that outlasts the
            # retries is a 503 the caller can act on, never a bare 500.
            for attempt in range(_ENQUEUE_LOCK_ATTEMPTS):
                try:
                    task_id = q().enqueue(task, ingress="http.tasks")
                    break
                except sqlite3.OperationalError as exc:
                    if "database is locked" not in str(exc).lower():
                        raise
                    if attempt == _ENQUEUE_LOCK_ATTEMPTS - 1:
                        logger.error("POST /tasks: database still locked after %d attempts "
                                     "task_id=%s", _ENQUEUE_LOCK_ATTEMPTS, task.task_id)
                        raise HTTPException(
                            status_code=503,
                            detail={"error": "tasks database is locked",
                                    "reason": "database_locked",
                                    "task_id": task.task_id, "retryable": True},
                            headers={"Retry-After": _ENQUEUE_LOCK_RETRY_AFTER},
                        )
                    logger.warning("POST /tasks: database is locked, retrying "
                                   "(attempt %d/%d) task_id=%s",
                                   attempt + 1, _ENQUEUE_LOCK_ATTEMPTS, task.task_id)
                    time.sleep(0.05 * (2 ** attempt))
        except InvalidConstituentsError as e:
            raise HTTPException(status_code=422, detail={"error": e.code, "message": str(e)}) from e
        except InvalidRiskTierError as e:
            raise HTTPException(status_code=422, detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        except TaskAlreadyExistsError as e:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": "task_id already exists",
                    "task_id": e.task_id,
                    "status": e.status,
                },
            )
        except DuplicateReviewError as e:
            raise HTTPException(
                status_code=409,
                detail={"error": e.code, "existing_task_id": e.existing_task_id},
            )
        parked = q().get_task(task_id)
        if parked is not None and parked.status == "needs_human" and (
                parked.context or {}).get("owner_conflict"):
            return _JSONResponse(status_code=423, content={
                "error": "admission held", "reason": "OWNER_CONFLICT",
                "task_id": task_id, "receipt_id": q().task_receipt_id(task_id)})
        logger.info(f"POST /tasks: enqueued task_id={task_id}")
        return {"task_id": task_id}

    @app.get("/tasks/next")
    def get_next_task(role: str = "", agent: str = "",
                      x_agent_crew_project: Optional[str] = Header(default=None)):
        _require_project_identity(x_agent_crew_project)
        _refresh_role_map()
        if _notice_role_map_refusal():
            raise HTTPException(status_code=409,
                                detail=f"role_resolution_refused: {_ROLE_MAP_REFUSAL.reason}")
        # #172: in MCP-only mode the LLM must use the get_next_task MCP tool,
        # not curl-poll this HTTP endpoint — block to prevent idle token burn.
        if not _push_enabled:
            raise HTTPException(
                status_code=405,
                detail=(
                    f"HTTP task polling disabled (AGENT_CREW_DELIVERY={_delivery_raw!r}). "
                    "Use the MCP get_next_task tool instead of curl-polling this endpoint."
                ),
            )
        # #889: an unnamed poller has no provider family to check, so it may
        # not claim restricted work. Refuse before the claim so the task stays
        # pending for a named provider.
        anonymous = anonymous_pull_refusal(role, agent)
        if anonymous is not None:
            raise HTTPException(status_code=409, detail=anonymous)
        # #891: the claim checks role ownership against the live role map.
        _refresh_role_map()
        try:
            task = retry_on_sqlite_lock(
                q().dequeue, agent=agent, role=role, claimed_via="http_poll",
                role_to_agent=dict(_DISPATCH_ROLE_TO_AGENT),
            )
        except sqlite3.OperationalError as exc:
            if is_sqlite_locked_error(exc):
                logger.exception("GET /tasks/next: dequeue locked for role=%s agent=%s", role, agent)
                raise HTTPException(
                    status_code=503,
                    detail={
                        "error": "dequeue_locked",
                        "task_id": None,
                        "recovered": True,
                        "launch_state": "not_launched",
                        "detail": str(exc)[:300],
                    },
                )
            raise
        if task is None:
            return None
        # #889: a pull is a delivery route too. The claim has committed, so a
        # task this agent may not hold is left needs_human, never handed out.
        if _refuse_role_policy(task, agent):
            raise HTTPException(status_code=409, detail=role_policy_refusal(
                TASK_TYPE_TO_ROLE.get(task.task_type), agent, _server_identity()["project"]))
        try:
            nonce = retry_on_sqlite_lock(
                q().record_dispatch,
                task.task_id, channel="api", agent=agent or None,
                target=f"http_poll:{agent or 'anonymous'}",
                lease_owner=f"http_poll:{agent or 'anonymous'}",
                lease_seconds=claim_lease_seconds(),
                raise_on_locked=True, raise_on_error=True,
            )
        except AdmissionRefused as exc:
            # The claim already committed; the dispatch did not. Say so rather
            # than hand out a task the gate refused.
            raise HTTPException(status_code=409, detail=str(exc))
        except Exception as exc:
            # #1179: fail closed on HTTP pull — never hand out a claimed task
            # when record_dispatch failed. Perform bounded recovery of the
            # claimed row and return a typed 503 failure.
            logger.exception("GET /tasks/next: record_dispatch failed for %s", task.task_id)
            if is_sqlite_locked_error(exc):
                _pull_reason = "record_dispatch_locked"
                _recovered = False
                try:
                    retry_on_sqlite_lock(q().requeue, task.task_id, reason=_pull_reason)
                    _recovered = retry_on_sqlite_lock(q().get_task_status, task.task_id) == "pending"
                except Exception:
                    logger.exception("GET /tasks/next: bounded requeue failed for %s", task.task_id)
                raise HTTPException(
                    status_code=503,
                    detail={
                        "error": _pull_reason,
                        "task_id": task.task_id,
                        "recovered": _recovered,
                        "launch_state": "not_launched",
                        "detail": str(exc)[:300],
                    },
                )
            _pull_reason = "dispatch_record_failed"
            _recovered = False
            try:
                _recovered = bool(_fail_if_active(
                    task.task_id, _pull_reason,
                    details={
                        "launch_state": "not_launched",
                        "provider_launched": False,
                        "delivery": "http_poll",
                        "error": str(exc)[:300],
                        "exception_type": type(exc).__name__,
                    },
                ))
            except Exception:
                logger.exception("GET /tasks/next: fail-closed recovery failed for %s", task.task_id)
            raise HTTPException(
                status_code=503,
                detail={
                    "error": _pull_reason,
                    "task_id": task.task_id,
                    "recovered": _recovered,
                    "launch_state": "not_launched",
                    "detail": str(exc)[:300],
                },
            )
        # ⛔Additive: every field a poller already reads is unchanged. The nonce
        #   is presented back at `/tasks/{id}/start` and with the result under
        #   `executor_binding`; `None` means none was minted and the two later
        #   call sites have nothing to check (P2).
        return {**dataclasses.asdict(task), "dispatch_nonce": nonce}

    @app.get("/tasks")
    def list_tasks(status: str = "", limit: Optional[int] = Query(default=None, ge=1),
                   x_agent_crew_project: Optional[str] = Header(default=None)):
        """Return the newest 200 tasks by default, in queue display order.

        Use ?status=... without a limit for all matching rows, including old ones.
        Explicit limits are capped at 500. For contexts over 8 KiB, follow
        context._detail to GET /tasks/{task_id} for the full task. Rows over
        16 KiB name omitted preview fields in _truncated_fields and link to _detail.
        """
        _require_project_identity(x_agent_crew_project)
        if limit is not None:
            limit = min(limit, TASK_LIST_MAX_LIMIT)
        elif not status:
            limit = TASK_LIST_DEFAULT_LIMIT
        rows = q().list_task_views(_task_list_row, status=status, limit=limit)
        return Response(b"[" + b",".join(rows) + b"]", media_type="application/json")

    def _dispatcher_lease_view() -> tuple[Optional[set], Optional[set]]:
        """dispatcher 가 지금 들고 있는 (task_id lease, worker slot) 을 돌려준다.

        ⛔dispatcher 가 안 돌고 있으면 `(None, None)` 이다 — 그때 "lease 가 없다"
          를 "주인이 사라졌다" 로 읽으면 **살아 있는 task 를 orphan 으로 오인**한다.
          그래서 호출부는 `lease_tracking` 을 함께 보고해야 한다.
        """
        _tasks = getattr(app.state, "dispatcher_active_tasks", None)
        _workers = getattr(app.state, "dispatcher_active_workers", None)
        if _tasks is None:
            return None, None
        return set(_tasks.keys()), set(_workers or ())

    @app.get("/tasks/orphans")
    def list_orphan_tasks(older_than: float = 0.0):
        """`in_progress` 인데 **주인(dispatcher lease)이 없는** task 를 보여준다.

        ⭐2026-09-23 실측: worker 프로세스가 사라졌는데 task 3건이 78분 동안
          `in_progress` 로 남아 레인을 잡았다. 그때 쓸 수 있던 API 는 **전역
          `expire-stale`** 뿐이라, 한 건을 치우려다 라이브 3건이 같이 취소됐다.
          이 조회는 아무것도 바꾸지 않는다 — 스윕 전에 대상과 건수를 먼저 본다.

        ⛔`lease_tracking=false` 면 이 목록은 orphan 판정이 아니라 **단순
          in_progress 목록**이다(dispatcher 미가동). 그 상태에서 recover 를
          돌리면 살아 있는 task 를 되돌릴 수 있다.
        """
        _leased, _ = _dispatcher_lease_view()
        _now = time.time()
        rows = q().list_in_progress_activity()
        out = []
        for r in rows:
            _ts = r["last_activity_at"] or r["created_at"]
            _age = max(0.0, _now - _ts) if _ts else None
            _orphan = (
                _leased is not None
                and r["claim_source"] == "dispatcher"
                and r["task_id"] not in _leased
            )
            if _age is not None and _age < older_than:
                continue
            _ctx = r.get("context") or {}
            out.append({
                "task_id": r["task_id"],
                "task_type": r["task_type"],
                "idle_s": round(_age, 1) if _age is not None else None,
                "agent_override": (_ctx.get("agent_override") or None),
                "claim_source": r["claim_source"] or "unknown",
                "has_dispatcher_lease": (None if _leased is None
                                         else r["task_id"] in _leased),
                "orphan": _orphan,
            })
        return {
            "lease_tracking": _leased is not None,
            "in_progress": len(rows),
            "listed": len(out),
            "orphans": sum(1 for r in out if r["orphan"]),
            "older_than": older_than,
            "tasks": out,
        }

    @app.get("/tasks/{task_id}")
    def get_task(task_id: str, x_agent_crew_project: Optional[str] = Header(default=None)):
        _require_project_identity(x_agent_crew_project)
        task = q().get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"Task {task_id!r} not found")
        # G12 / D6: additive — every field a client already reads is
        # unchanged; `execution` is the claim/dispatch/lease record.
        return {**dataclasses.asdict(task), "execution": q().get_exec_state(task_id)}

    @app.post("/tasks/{task_id}/start", status_code=200)
    def start_task(task_id: str, body: dict = Body(default_factory=dict),
                   x_agent_crew_project: Optional[str] = Header(default=None)):
        _require_project_identity(x_agent_crew_project)
        """P2 EXECUTE_START — the pane's one-shot go/no-go before it starts work.

        ``{"nonce": "<the dispatch nonce from the task block>"}`` →
        ``{"go": true|false, "reason": ...}``. The nonce is single-use: the
        first caller spends it, and a second caller presenting the same one is
        told no. A worker that gets ``go: false`` must not start.

        ⛔This endpoint is the check, not the enforcement. Nothing stops a pane
          from skipping the call; what step 2b adds is the task block that makes
          calling it the only way to learn what to do. Answering honestly here
          first is what lets that change be about the protocol rather than about
          the decision.
        """
        nonce = body.get("nonce") if isinstance(body, dict) else None
        presenter = body.get("presenter") if isinstance(body, dict) else None
        try:
            return q().start_execution(task_id, nonce if isinstance(nonce, str) else None,
                                       presenter=presenter if isinstance(presenter, str) else None)
        except Exception as exc:
            logger.exception(f"POST /tasks/{task_id}/start failed")
            raise HTTPException(status_code=500, detail=str(exc))

    @app.post("/tasks/{task_id}/result", status_code=200)
    def submit_worker_result(task_id: str, result: TaskResult,
                             x_agent_crew_project: Optional[str] = Header(default=None)):
        """The worker-facing result entry point (#1050, Alfred option (a)).

        A worker cannot report on a row it was never handed, so this route —
        and only this route — refuses results on rows with no dispatch
        provenance. Server-internal callers use :func:`submit_result` directly.
        """
        return submit_result(task_id, result, x_agent_crew_project=x_agent_crew_project,
                             _worker_entry=True)

    def submit_result(task_id: str, result: TaskResult,
                      x_agent_crew_project: Optional[str] = None, *,
                      _worker_entry: bool = False,
                      before_commit: Optional[ResultBeforeCommit] = None):
        """Accept active results; keep rejected late payloads as exec events.

        System-ended rows return HTTP 409. A late original whose fallback
        owns the lineage returns an acknowledged, ignored result instead.

        ``before_commit`` is handed to :meth:`TaskQueue.submit_result`: a
        reconciler's companion evidence then commits or rolls back with the
        result row itself (#1216 rev3.1 D2), and nothing below -- cascade,
        attribution, notices -- runs when it raised.
        """
        _require_project_identity(x_agent_crew_project)
        logger.info(f"POST /tasks/{task_id}/result: status={result.status}")
        # Capture context before marking done — we need the agent name for
        # discuss-task follow-up pushes.
        _task = q().get_task(task_id, compact=True)
        ctx = _task.context if _task else {}
        _artifact_held = None
        _provider_error = result.error_info if isinstance(result.error_info, dict) else {}
        if (_task is not None and _task.task_type == "test" and result.status == "failed"
                and (_provider_error.get("reason") in {"config_error", "provider_test_not_run"}
                     or (_provider_error.get("provider_status") == "ERROR"
                         and _provider_error.get("provider_num_turns") in (0, "0")))):
            _provider_error = {**_provider_error, "reason": "config_error",
                               "final": False, "not_run": True}
            result = dataclasses.replace(result, status="needs_human",
                                         error_info=_provider_error)
        # #586: a review result that `_resolve_verdict` cannot map to a verdict
        # used to be marked done (200) and then dropped by the cascade, so the
        # reviewer never learned it was rejected. Refuse it before anything is
        # written; the task stays live for a re-post with `verdict`.
        # Never inferred from the summary text.
        if (not _REPLAYING.get() and _task is not None
                and _task.task_type == "review"
                and result.status == "completed"
                and (_task.status in ("pending", "in_progress")
                     or (_task.status == "failed" and result.status == "completed"))
                and _resolve_verdict(result) not in ("approve", "request_changes")):
            raise HTTPException(status_code=422, detail=(
                "review result requires a `verdict` field: \"approve\" with no "
                "findings, or \"request_changes\" with at least one finding "
                f"(got verdict={result.verdict!r}, findings={len(result.findings or [])})"))
        try:
            _runtime_paused = q().get_runtime_state().get("effective_state") != "ACTIVE"
        except Exception:
            # STOP state is safety authority.  Do not rewrite an in-flight
            # result while its state cannot be read; submit_result will retain
            # its established fail-closed cascade handling (#313).
            _runtime_paused = True
        _artifact_context = _task.context if _task is not None and isinstance(_task.context, dict) else {}
        _artifact_verified = None
        _inferred_artifact = None
        # T5, ADR §11.1 row 10 / fixture CXC-6a: "dispatch base absent" is a
        # FAIL, never a pass. An implement task that completes with no declared
        # artifact contract and no `worktree_base_sha`/`reviewed_sha` gives the
        # gate nothing to check the completion against — so the honest answer is
        # that the artifact is unproven, not that the rule did not apply. Logging
        # "not applied" and accepting `completed` made an *absent input* read as
        # a passing check, which is the one thing P7 forbids a gate to do.
        #
        # ⛔Held under the project's rollout mode, not unconditionally: under
        #   `shadow`/`off` this is recorded and the result stands, because the
        #   whole point of shadow is to measure how many live tasks this would
        #   have caught before it catches any.
        # #887: one helper for both transports — MCP walked around this rule.
        _no_base = (None if _runtime_paused or _REPLAYING.get()
                    else dispatch_base_absent_hold(_task, result))
        if _no_base is not None:
            _artifact_held = _no_base
            result = no_artifact_result(result, _no_base)
        # #374: the check follows the task's declared contract; undeclared
        # tasks keep #353's commit rule exactly (artifact_gate_applies).
        if (not _runtime_paused and not _REPLAYING.get()
                and artifact_gate_applies(_task, result)):
            _ok, _detail = verify_task_artifact(
                _task, result, repo_cwd=_any_worktree_path(),
                commit_verifier=verify_implement_artifact)
            if (not _ok and _detail.startswith(MISSING_IMPLEMENT_REF_DETAIL)
                    and _task is not None and _task.task_type == "implement"
                    and _task.status == "in_progress"):
                # A result with no refs may still have a git-proven artifact
                # in the exact worktree recorded for this active dispatch (#573).
                # A late revision must not adopt the next task's HEAD there.
                try:
                    attribution = q().get_attribution(task_id) or {}
                    wt = str(attribution.get("worktree_path") or "")
                    base = str(_artifact_context.get("worktree_base_sha") or "")
                    if wt and base:
                        head = _branch_ref(wt, "HEAD")
                        if head and head != base and _is_ancestor(wt, base, head):
                            current_branch = subprocess.run(
                                ["git", "-C", wt, "symbolic-ref", "--quiet", "--short", "HEAD"],
                                capture_output=True, text=True, timeout=30,
                            )
                            branch = (current_branch.stdout.strip()
                                      if current_branch.returncode == 0 else "")
                            candidate = dataclasses.replace(result, commit=head, branch=branch)
                            candidate_ok, candidate_detail = verify_task_artifact(
                                _task, candidate, repo_cwd=wt,
                                commit_verifier=verify_implement_artifact)
                            result, _ok, _detail = candidate, candidate_ok, candidate_detail
                            if candidate_ok:
                                _inferred_artifact = {
                                    "source": "worktree_head", "worktree_path": wt,
                                    "commit": head, "branch": branch,
                                }
                                logger.info(
                                    "POST /tasks/%s/result: inferred worktree artifact "
                                    "worktree=%s commit=%s branch=%s",
                                    task_id, wt, head, branch,
                                )
                except Exception:
                    logger.exception("POST /tasks/%s/result: worktree artifact probe failed",
                                     task_id)
            if not _ok:
                _artifact_held = _detail
                result = no_artifact_result(result, _detail)
            else:
                _artifact_verified = {"kind": declared_artifact_kind(_task) if declared_artifact_kind(_task) is not None else "commit",
                                      "detail": _detail}
                if _inferred_artifact is not None:
                    _artifact_verified.update(_inferred_artifact)
        # #268: does this result even claim to be about the PR we dispatched
        # it for? Must happen before the row is written, so what lands in the
        # DB is the held form — a human reading the row later sees the
        # disagreement, not a clean `completed` that quietly renamed its
        # target. Both numbers survive: `requested` in the context, `reported`
        # on the row.
        result, _pr_mismatch = hold_mismatched_pr_result(task_id, result, ctx, q())
        # #1025: copy the discuss worktree's uncommitted files into findings
        # before the row is written; the next dispatch prep wipes them.
        _discuss_missing: list = []
        if (not _REPLAYING.get() and _task is not None
                and _task.task_type == "discuss" and result.status == "completed"
                and _task.status == "in_progress"):
            try:
                _discuss_wt = str((q().get_attribution(task_id) or {}).get("worktree_path") or "")
                result, _discuss_missing = capture_discuss_result(result, _discuss_wt or None)
            except Exception:
                logger.exception("POST /tasks/%s/result: discuss artifact capture failed",
                                 task_id)
        # #265: worker-reported failures can still be revised by that worker.
        # Queue admission now refuses a timeout, cancel or dispatcher failure
        # under the write lock, so those statuses never reach revision logging.
        _prior = q().get_task(task_id, compact=True)
        _prior = _prior.status if _prior is not None else ""
        _adopted_fallback_id = None
        if (_task is not None and _task.task_type == "implement"
                and _prior in ("failed", "timed_out") and result.status == "completed"):
            _fallbacks = q().list_fallback_tasks_for_original(task_id)
            # Only an unfinished, unique fallback may be withdrawn. The queue
            # checks the same lineage under its result write lock; if this
            # snapshot is stale, the fallback still wins and the late result
            # is retained as evidence only.
            if len(_fallbacks) == 1 and _fallbacks[0].status in ("pending", "in_progress"):
                _fallback_id = _fallbacks[0].task_id
                try:
                    _cancelled = cancel_task(_fallback_id)
                    if isinstance(_cancelled, dict) and _cancelled.get("status") == "cancelled":
                        _adopted_fallback_id = _fallback_id
                        logger.info("POST /tasks/%s/result: adopted late original; "
                                    "cancelled fallback %s", task_id, _fallback_id)
                except Exception:
                    logger.exception("POST /tasks/%s/result: fallback cancellation failed",
                                     task_id)
        # §2.2 / P2 RESULT. Popped, not read: the nonce is a spent credential
        # and must not reach `result_json`. `presenter` defaults to the task's
        # dispatch agent only when the worker did not name itself — an asserted
        # identity either way under P2a, and the receipt records that it is.
        _nonce, _presenter = result.take_executor_binding()
        merge_owner = "" if _REPLAYING.get() else f"merge-{uuid.uuid4().hex}"
        not_run = (_script_tester.not_run_trigger(result.status, result.error_info)
                   if _task is not None and _task.task_type == "test"
                   and not _pr_mismatch and "auto_batch_attempt" not in ctx else None)
        not_run_owner = f"not-run-{uuid.uuid4().hex}" if not_run else None
        try:
            task_type = retry_on_sqlite_lock(
                q().submit_result, task_id, result, nonce=_nonce,
                presenter=_presenter,
                worker_entry=_worker_entry, merge_owner=merge_owner,
                before_commit=(before_commit if result.status == "completed"
                               else rebase_restore_before_commit(
                                   q(), _task, result, repo_cwd=_any_worktree_path())),
                # This one held result is an invitation
                # to correct the same execution's refs.
                # Keep its RUNNING receipt so P2 can
                # validate the same spent start nonce
                # on the corrected POST. Other terminal
                # results still consume their receipt.
                consume_receipt=not (
                    _artifact_held is not None and
                    _artifact_held.startswith(MISSING_IMPLEMENT_REF_DETAIL)
                ),
                cascade_owner=not_run_owner,
                allow_review_replay=_REPLAYING.get(),
                validate_review=not _REPLAYING.get(),
                adopted_fallback_task_id=_adopted_fallback_id)
            try:
                _claude_cloud.record_terminal_cloud_cost(q(), task_id)
            except Exception:
                logger.exception("cloud cost recording failed for task=%s", task_id)
            try:
                from agent_crew.memory_delivery import credit_result
                credit_result(q(), task_id, _nonce)
            except Exception:
                logger.exception("dispatcher: delivery credit failed for %s", task_id)
            capture_result_best_effort(db_path, task_id, result,
                                       own_project=_server_identity()["project"])
            # #750: quota-core's configured atomic publisher runs off-thread.
            # A failed or slow emitter cannot change result admission or latency.
            try:
                _contract_emit.schedule_emit(_server_identity()["project"])
            except Exception:
                logger.exception("quota contract emit scheduling failed for task=%s", task_id)
            # #348: coordinator-managed loops consume the persisted result,
            # not this handler's in-memory object. Keep this deliberately
            # outside submit_result's STOP-atomic transaction: a telemetry-like
            # ref update must never alter result admission, cascade/outbox, or
            # pause suppression semantics.
            _result_ref = {
                key: value for key, value in (
                    (RESULT_BRANCH_CONTEXT_KEY, result.branch),
                    (RESULT_COMMIT_CONTEXT_KEY, result.commit),
                    ("result_artifact", _artifact_verified),
                ) if value
            }
            if _result_ref:
                try:
                    retry_on_sqlite_lock(q().merge_task_context, task_id, _result_ref)
                except Exception:
                    logger.exception(
                        "POST /tasks/%s/result: could not persist result ref metadata",
                        task_id,
                    )
            logger.info(f"POST /tasks/{task_id}/result: marked done, task_type={task_type}")
            if _prior in _LATE_RESULT_STATUSES and result.status != _prior:
                logger.warning(
                    f"POST /tasks/{task_id}/result: LATE RESULT — this task was "
                    f"already {_prior!r} and is now {result.status!r}. Anything that "
                    f"read the earlier status has a stale verdict (#265)."
                )
                try:
                    _attr = q().get_attribution(task_id)
                    record_context_event(
                        _context_events_path, "task_result_late",
                        task_id=task_id, previous_status=_prior,
                        new_status=result.status,
                        project=(_attr or {}).get("project"),
                        role=(_attr or {}).get("role"),
                        agent=(_attr or {}).get("agent"),
                        context_id=(_attr or {}).get("context_id"),
                    )
                except Exception:
                    logger.exception(
                        f"POST /tasks/{task_id}/result: late-result event failed")
        except RebaseRestoreError as exc:
            logger.error("POST /tasks/%s/result: %s", task_id, exc)
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except AdmissionRefused as exc:
            # P2 RESULT refused under enforce — nothing was written. 409, with
            # the validator's own reason: a worker that presented an unspent
            # nonce (never asked /start for its go/no-go) must learn that, not
            # read a 500 and retry the same bypass.
            logger.warning(f"POST /tasks/{task_id}/result: refused — {exc}")
            raise HTTPException(status_code=409, detail=str(exc))
        except LateResultRejected as exc:
            # The queue decided this under its write lock and committed only a
            # late_result evidence event. No attribution or cascade may follow.
            from fastapi.responses import JSONResponse
            logger.warning("POST /tasks/%s/result: %s", task_id, exc)
            if exc.fallback_task_id:
                return {"status": "ignored_late_result",
                        "fallback_task_id": exc.fallback_task_id}
            return JSONResponse(status_code=409, content={
                "late_result": True, "accepted": False,
                "task_id": task_id, "prior_status": exc.status,
                "reason": str(exc),
            })
        except ParkedResultRejected as exc:
            # #1050: refused under the result write lock with nothing written —
            # no state change, no exec event, no fallback or retry.
            from fastapi.responses import JSONResponse
            logger.warning("POST /tasks/%s/result: %s", task_id, exc)
            return JSONResponse(status_code=409, content={
                "parked": True, "accepted": False,
                "task_id": task_id, "prior_status": exc.status,
                "reason": str(exc),
            })
        except CompletedReviewRejected as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except DuplicateReviewResult:
            return {"status": "ok", "duplicate": True}
        except InvalidReviewResult as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except ValueError as e:
            msg = str(e)
            logger.error(f"POST /tasks/{task_id}/result: error: {msg}")
            status_code = 404 if "not found" in msg.lower() else 422
            raise HTTPException(status_code=status_code, detail=msg)
        # #202: lifecycle event for the agent-self-reported terminal outcome
        # (the internal dispatcher-detected failure paths emit their own
        # task_failed from _fail_if_active — this covers the case where the
        # agent process itself completed and called back here).
        try:
            _attr = q().get_attribution(task_id)
            record_context_event(
                _context_events_path,
                "task_completed" if result.status == "completed" else "task_failed",
                task_id=task_id, outcome=result.status,
                project=(_attr or {}).get("project"),
                role=(_attr or {}).get("role"),
                agent=(_attr or {}).get("agent"),
                context_id=(_attr or {}).get("context_id"),
            )
            # #202 review finding 2: terminal-state line, not just the
            # dispatch-time snapshot (q().submit_result already set
            # status/outcome/completed_at on this row before we read it).
            if _attr:
                append_attribution_jsonl(_attr_jsonl_path, _attr)
                # #239: emit a compact episode at this safe boundary — the
                # task is terminal, so nothing is in flight. References and
                # metadata only; no prompt or source content is stored.
                try:
                    _ep_ctx = q().get_task_context(task_id, compact=True) or {}
                    _cpack.append_episode(
                        os.path.join(os.path.dirname(db_path), "episodes.jsonl"),
                        _cpack.build_episode(
                            _attr,
                            {"summary": result.summary, "findings": result.findings,
                             "pr_number": result.pr_number,
                             "error_info": result.error_info},
                            issue=_ep_ctx.get("issue"),
                        ),
                    )
                except Exception:
                    logger.exception(
                        f"POST /tasks/{task_id}/result: episode emission failed")
        except Exception:
            logger.exception(f"POST /tasks/{task_id}/result: context event emission failed")
        if _pr_mismatch:
            # #268: the result is on the row and stays there. Everything that
            # would ACT on it stops — posting the verdict to a PR the reviewer
            # may never have read is the exact shape of alpha_engine#5288, and
            # enqueueing a fix/test/merge off it spends real work on a target
            # nobody has confirmed. `_try_push_next` is skipped too: the role
            # is idle, but the next thing it should get is a human's decision.
            _requested, _reported = _pr_mismatch
            logger.warning(
                f"POST /tasks/{task_id}/result: cascade stopped — dispatched for "
                f"PR #{_requested}, result reports PR #{_reported}. Result stored "
                f"as needs_human (#268)."
            )
            try:
                _attr = q().get_attribution(task_id)
                record_context_event(
                    _context_events_path, "task_result_pr_mismatch",
                    task_id=task_id, requested_pr=_requested, reported_pr=_reported,
                    task_type=task_type,
                    project=(_attr or {}).get("project"),
                    role=(_attr or {}).get("role"),
                    agent=(_attr or {}).get("agent"),
                    context_id=(_attr or {}).get("context_id"),
                )
            except Exception:
                logger.exception(
                    f"POST /tasks/{task_id}/result: pr-mismatch event failed")
            _lineage_end_notice(task_id)
            return {"status": "ok", "held": "pr_number_mismatch",
                    "requested_pr": _requested, "reported_pr": _reported}
        # #314 §3/§4 STOP: result는 이미 persist(marked done)돼 lineage/audit 보존됨.
        # 억제 판단은 queue.submit_result가 result 저장과 **같은 원자 txn**에서 확정해 cascade_outbox에
        # 기록했다(state='pending' → 억제 / 'applied' → 라이브 처리). 서버는 pause를 재확인하지 않고
        # 그 원자 결정(outbox state)만 신뢰한다 → 재확인 divergence 제거. outbox row 자체가 durable
        # suppression 기록이며(§3, result 저장과 원자적), 재개 후 executor(replay endpoint)가 drain한다.
        # fail-closed: outbox 조회 불가/부재는 억제로 간주.
        try:
            _ob = retry_on_sqlite_lock(q().outbox_get, task_id)
        except Exception:
            _ob = None
        _suppressed = (_ob is None) or (_ob.get("state") == "pending")
        if _suppressed:
            _pepoch = (_ob or {}).get("stop_epoch")
            logger.warning(f"POST /tasks/{task_id}/result: [PAUSE-SUPPRESSED] cascade 억제됨 "
                           f"(task_type={task_type}, status={result.status}, outbox=pending, "
                           f"stop_epoch={_pepoch}). result는 저장됨, 후속 stage 미생성.")
            return {"status": "ok", "task_id": task_id, "suppressed_by_pause": True,
                    "pause_generation": _pepoch, "cascade_suppressed": True}
        if not_run_owner and (_ob["state"] != "replaying" or _ob["lease_owner"] != not_run_owner):
            # INSERT OR IGNORE retained a previous result or its active lease.
            return {"status": "ok", "duplicate": True}
        if _artifact_held is not None:
            logger.warning("POST /tasks/%s/result: no artifact — %s", task_id, _artifact_held)
            if declared_artifact_kind(_task) == "rebase":
                _lineage_end_notice(task_id)
            held = {"status": "ok", "task_id": task_id, "held": "no_artifact",
                    "reason": "no_artifact", "detail": _artifact_held}
            if _artifact_held.startswith(MISSING_IMPLEMENT_REF_DETAIL):
                held.update(missing=["branch", "commit", "pr_number"],
                            resend="POST the result again with branch, full commit SHA and pr_number")
            return held
        if task_type == "test" and isinstance(ctx, dict) and ctx.get("post_recovery_verification"):
            _record = ((result.error_info or {}).get("script_test")
                       if isinstance(result.error_info, dict) else None)
            outcome = ("PASS" if result.status == "completed"
                       and isinstance(_record, dict)
                       and _record.get("outcome") == "PASSED" else "FAIL")
            q().patch_context(task_id, {"post_recovery_verification_result": outcome})
            pr_number = ctx.get("pr_number")
            repo = ctx.get("repo") or ""
            if isinstance(pr_number, int) and repo:
                from agent_crew.github import post_pr_comment, pr_has_comment_containing
                marker = f"[agent_crew post-recovery verification] task: {task_id}"
                already_posted = pr_has_comment_containing(pr_number, marker, repo=repo)
                if already_posted is False:
                    body = (f"{marker}\nresult: {outcome}\n"
                            f"summary: {(result.summary or '')[:500]}")
                    if not post_pr_comment(pr_number, body, repo=repo):
                        logger.warning("post-recovery verification comment failed: task=%s PR=%s",
                                       task_id, pr_number)
                elif already_posted is None:
                    logger.warning("post-recovery verification comment deferred: task=%s PR=%s; "
                                   "existing comments could not be checked", task_id, pr_number)
        if task_type == "discuss":
            agent = ctx.get("agent") if isinstance(ctx, dict) else None
            logger.info(f"POST /tasks/{task_id}/result: discuss task, pushing next discuss for agent={agent}")
            if _discuss_missing:
                _coordinator_notice(task_id, DISCUSS_ARTIFACT_MISSING,
                                    "summary names a file that is missing or empty "
                                    f"and findings is empty: {', '.join(_discuss_missing)[:200]}")
            _try_push_discuss(agent)
            _lineage_end_notice(task_id)
        else:
            _lineage_continues_without_task = False
            # Failure handling uses typed evidence for same-role retry or hold.
            # #772: re-running a deterministic script repeats the same verdict.
            _test_verdict = handle_test_result(result) if task_type == "test" else None
            from agent_crew import auto_batch
            _batch_failure = False
            if ("auto_batch_attempt" in ctx and (
                    (task_type == "test" and result.status != "completed")
                    or (task_type == "review" and (result.status != "completed"
                        or _resolve_verdict(result) == "request_changes")))):
                _batch_failure = auto_batch.failed(q(), q().get_task(task_id), _any_worktree_path(), result)
                _try_push_next("reviewer")
            if _batch_failure:
                pass  # bounded subset retry replaces the generic fix cascade
            elif task_type == "test" and _test_verdict == "failed":
                logger.info(f"POST /tasks/{task_id}/result: actionable test failure; enqueueing fix")
                _fix_id = _auto_enqueue_fix(task_id, repo=str((ctx or {}).get("repo") or ""))
                _round = int((ctx or {}).get("fix_round") or 0) + 1
                if not _fix_id:
                    try:
                        _existing_fix = q().get_task(fix_task_id(task_id, _round))
                    except Exception:
                        logger.exception("test fix lookup failed for %s", task_id)
                        _existing_fix = None
                    if _existing_fix is None:
                        logger.info("test failure %s has no fix successor", task_id)
            elif not_run_owner:
                try:
                    if not_run == "script_test_merge_conflict":
                        _auto_enqueue_conflict_rebase(task_id, result)
                    else:
                        _refuse_not_run(task_id, not_run)
                    if not retry_on_sqlite_lock(q().outbox_mark_applied, task_id, not_run_owner):
                        raise RuntimeError("test_not_run cascade lease lost")
                except _PausedError:
                    raise  # STOP already reopened the outbox.
                except Exception as exc:
                    logger.exception("test_not_run cascade unfinished for %s", task_id)
                    try:
                        retry_on_sqlite_lock(q().outbox_finish_claim, task_id, not_run_owner,
                                             state="pending")
                    except Exception:
                        logger.exception("test_not_run lease will expire for %s", task_id)
                    raise HTTPException(status_code=503, detail={
                        "status": "HOLD", "reason": "test_not_run_cascade_pending",
                        "task_id": task_id,
                    }) from exc
            elif result.status == "failed" and _script_tester.is_script_test_result(result):
                logger.info(f"POST /tasks/{task_id}/result: script test failed; no retry")
            elif result.status == "failed":
                logger.info(f"POST /tasks/{task_id}/result: task failed with status=failed, evaluating fallback/retry")
                if _auto_fallback_failed_task(task_id, result, task_type):
                    _lineage_continues_without_task = True  # May be an escalation gate.
                elif _auto_retry_failed_task(task_id, result, task_type):
                    _lineage_continues_without_task = True
            # Auto-transition: impl task completed → auto-enqueue review task.
            # Pass through the PR number from the impl result so the reviewer
            # task description nails down which PR head to diff (#86).
            #
            _task_ctx = ctx if isinstance(ctx, dict) else {}
            if task_type == "implement" and result.status == "completed":
                logger.info(f"POST /tasks/{task_id}/result: impl task completed, auto-enqueueing review")
                _auto_enqueue_review(task_id, pr_number=result.pr_number,
                                     result=result)
            # Auto-transition: review approved → auto-enqueue test task. Use
            # the defensive verdict resolver so a clean `verdict=null`+`[]`
            # review counts as approved (#100). Skip when the review task was
            # created with no_tester=True (set by `crew run --no-tester`).
            # #178: post review verdict as GitHub PR comment
            # ⛔Bound for EVERY task type, not just reviews. The approve gate
            #   below reads it unconditionally, and assigning it only inside the
            #   review branch made every non-review result raise
            #   UnboundLocalError — 59 suites, caught by the full run.
            _pub = None
            if task_type == "review":
                _review_pr = result.pr_number or (ctx.get("pr_number") if isinstance(ctx, dict) else None)
                _review_repo, _reviewer_wt = _review_repository(ctx)
                # #304: a verdict describes the commit that was READ. If the PR
                # head has moved since this review was prepared, posting it
                # attributes a judgement to code the reviewer never saw — a
                # false statement about the PR, not merely a stale one. Measured
                # downstream 2026-09-14: a review pinned at 5b496a9f published
                # request_changes while the head was 28419e96, and the PR moved
                # on again with no head-anchored review anywhere.
                _pub = review_publication_decision(
                    ctx if isinstance(ctx, dict) else {}, _review_pr,
                    repo=_review_repo,
                    repo_cwd=_reviewer_wt,
                ) if _review_pr else None
                if _pub is not None and not _pub.publish:
                    logger.warning(
                        f"POST /tasks/{task_id}/result: NOT publishing this verdict to "
                        f"PR #{_review_pr} — {_pub.reason} (#304). The result itself is "
                        f"recorded; only the attribution to the wrong commit is stopped."
                    )
                    try:
                        retry_on_sqlite_lock(q().patch_context, task_id, {
                            "review_publication": _pub.status,
                            "review_publication_reason": _pub.reason,
                        })
                    except Exception:  # noqa: BLE001 — telemetry never breaks a result
                        logger.exception(
                            f"POST /tasks/{task_id}/result: could not record the "
                            f"suppressed publication for {task_id}")
                    if _pub.requeue_head:
                        _requeue_review_at_head(task_id, _review_pr, _pub.requeue_head, ctx)
                    _review_pr = None
                # #314: replay handles durable transitions only. A separate
                # marker-checked sweep repairs missing review comments (#1394).
                if _review_pr and not _REPLAYING.get():
                    _publish_review_comment(task_id, result, int(_review_pr), _review_repo, _pub)

            # #304 review (P1): suppressing the COMMENT was not enough. The
            # verdict's CONSEQUENCES ran regardless — an approve with
            # `no_tester=True` reached `_auto_merge_pr`, otherwise it spent a
            # tester — so a stale approval of the old commit could merge a PR
            # whose head had moved. That is strictly worse than the
            # mis-attributed comment #304 set out to stop, because a merge
            # cannot be undone by a later head-anchored review.
            #
            # ⛔Every review-driven transition is gated on the same decision,
            #   not just the one that writes to GitHub.
            _verdict_is_about_this_head = _pub is None or _pub.publish
            if (task_type == "review" and _resolve_verdict(result) == "approve"
                    and not _verdict_is_about_this_head):
                logger.warning(
                    f"POST /tasks/{task_id}/result: approval NOT acted on — "
                    f"{_pub.reason} (#304). No tester enqueued and no merge: this "
                    f"verdict is about a different commit."
                )
            elif task_type == "review" and _resolve_verdict(result) == "approve":
                review_ctx = ctx if isinstance(ctx, dict) else {}
                pr_number = result.pr_number or review_ctx.get("pr_number")
                if review_ctx.get("no_tester"):
                    logger.warning("POST /tasks/%s/result: no_tester prevents automatic merge",
                                   task_id)
                else:
                    logger.info(f"POST /tasks/{task_id}/result: review task approved, auto-enqueueing test")
                    _auto_enqueue_test(task_id, repo=_review_repo)
            # #244: review requested changes → auto-enqueue the fix. The
            # rejection path used to just end here, so every extra review round
            # needed an operator to hand-enqueue the fix with the findings
            # pasted in. Bounded by AGENT_CREW_REVIEW_FIX_MAX_ROUNDS inside the
            # cascade, so a reviewer that keeps rejecting cannot spin the loop.
            elif (task_type == "review" and _resolve_verdict(result) == "request_changes"
                    and not _batch_failure and _review_result_is_actionable(result)):
                logger.info(f"POST /tasks/{task_id}/result: review requested changes, auto-enqueueing fix")
                _auto_enqueue_fix(task_id, repo=_review_repo)
            # #171: test passed → merge the PR. pr_number carried via test context.
            if task_type == "test" and result.status == "completed":
                test_pr = result.pr_number or _task_ctx.get("pr_number")
                if test_pr and merge_owner and _ob.get("lease_owner") == merge_owner:
                    merge = retry_on_sqlite_lock(q().get_task_context, task_id, compact=True)[
                        "suppressed_merge"]
                    _lineage_continues_without_task = _auto_merge_pr(
                        int(merge["pr_number"]), repo=merge["repo"], repo_cwd=_any_worktree_path(),
                        review_task_id=merge["review_task_id"], test_task_id=task_id,
                        owner=merge_owner, merge=merge)
            _lineage_end_notice(task_id, continuation=_lineage_continues_without_task)
            # Task done → that role is now idle → push the next pending task of the same role.
            role = _TYPE_TO_ROLE.get(task_type)
            logger.info(f"POST /tasks/{task_id}/result: task_type={task_type} -> role={role}, calling _try_push_next")
            if role:
                _try_push_next(role)
        return {"status": "ok"}

    @app.post("/admin/replay-suppressed", status_code=200)
    def replay_suppressed():
        """#314 §4: 유효한 재개(unpaused) 후, STOP으로 억제됐던 result-cascade를 cascade_outbox에서
        drain해 1회 replay한다. lease CAS(outbox_claim)로 동시 replay를 dedup하고, 저장된 result_json
        으로 production submit_result를 재실행(cascade 중복 없음). 성공 시에만 applied로 CAS(at-most-once).
        crash한 replaying은 lease 만료 후 다음 호출/부팅에서 reclaim된다. fail-closed: 여전히 STOP이면 skip."""
        from agent_crew import pause as _pm
        import uuid as _uuid
        _sd = os.path.dirname(q()._db_path)
        # 여전히 STOP(runtime_stop 권위 OR pause.json additive)이면 replay 금지.
        try:
            if bool(q().get_stop_epoch()["paused"]) or _pm.is_paused(_sd):
                return {"status": "skipped", "reason": "still paused", "replayed": []}
        except Exception:
            return {"status": "skipped", "reason": "pause 판정불가(fail-closed)", "replayed": []}
        from agent_crew.protocol import TaskResult
        try:
            max_age = float(os.getenv("AGENT_CREW_OUTBOX_REPLAY_MAX_AGE_S", "86400"))
            if not math.isfinite(max_age) or max_age <= 0:
                raise ValueError("non-positive replay age")
        except ValueError:
            logger.warning("invalid AGENT_CREW_OUTBOX_REPLAY_MAX_AGE_S; using 86400")
            max_age = 86400.0
        done = []
        mq = _LockRetryingQueue(q())
        for rec in mq.outbox_pending(include_replaying=True):
            parent = rec.get("parent_task_id")
            if not parent:
                continue
            owner = f"replay-{_uuid.uuid4().hex[:8]}"
            claim = mq.outbox_claim(parent, owner)      # lease CAS: pending/만료replaying만
            if not claim:
                continue                                 # 다른 executor 처리중 or 이미 applied
            try:
                task = mq.get_task(parent, compact=True)
                ctx = (task.context if task is not None
                       and isinstance(task.context, dict) else {})
                owed = (ctx.get("suppressed_merge")
                        if rec.get("task_type") == "test" else None)
                if isinstance(owed, dict):
                    # The PASS is already committed. Re-drive only the merge,
                    # under a fresh STOP reservation and all the original gates.
                    refused = ("parent_cancelled_or_superseded"
                               if task.status != "completed" or mq.has_superseding_review(parent)
                               else "")
                    if not _auto_merge_pr(
                            int(owed["pr_number"]), repo=owed.get("repo") or ctx.get("repo") or "",
                            repo_cwd=_any_worktree_path(), review_task_id=owed.get("review_task_id") or "",
                            test_task_id=parent, owner=owner, merge=owed, replay=True, refused=refused):
                        done.append(parent)
                        op = mq.external_op_get(f"merge:pr:{owed['pr_number']}")
                        if op and op["state"] == "done":
                            _lineage_end_notice(parent)
                    continue
                created = float(claim["created_at"])
                # Once refused, the only outstanding action is a notification.
                # Never re-evaluate admission or depend on a still-open PR for it.
                notice = (q().conflict_rebase_notice(parent)
                          if rec.get("task_type") == "test" else None)
                if notice:
                    _coordinator_notice(parent, notice, "delivery retry")
                    if q().outbox_mark_applied(parent, owner):
                        done.append(parent)
                    continue
                rd = json.loads(claim["result_json"])
                trigger = (_script_tester.not_run_trigger(rd.get("status"), rd.get("error_info"))
                           if task is not None and task.task_type == "test"
                           and "auto_batch_attempt" not in ctx else None)
                if trigger:
                    stored = TaskResult(**rd)
                    if (task.status != stored.status or task.error_info != stored.error_info
                            or stored.task_id != parent or task.pr_number != stored.pr_number
                            or hold_mismatched_pr_result(parent, stored, ctx)[1]):
                        mq.outbox_finish_claim(parent, owner, state="expired")
                        continue
                    child = mq.has_successor(parent)
                    refused = mq.has_not_run_refusal(parent)
                    if child or refused or trigger == "host_suite_contended":
                        # Only local evidence or delivery can still be owed.
                        # Never retry a committed decision or consume a second nonce.
                        if not child:
                            if refused:
                                _coordinator_notice(parent, "lineage_end", "delivery retry")
                            else:
                                _refuse_not_run(parent, trigger)
                        if mq.outbox_mark_applied(parent, owner):
                            done.append(parent)
                        continue
                if not math.isfinite(created) or created > time.time():
                    disposition, reason = "pending", "invalid_created_at"
                elif time.time() - created > max_age:
                    disposition, reason = "expired", "age_limit"
                else:
                    if task is None:
                        disposition, reason = "pending", "parent_unavailable"
                    else:
                        if (task.status == "cancelled" or
                                mq.has_superseding_review(parent)):
                            disposition = "expired"
                            reason = "parent_cancelled_or_superseded"
                        else:
                            pr = (rd.get("pr_number") or task.pr_number or
                                  ctx.get("pr_number"))
                            if pr:
                                worktree = _any_worktree_path()
                                repo = (ctx.get("repo") or
                                        (get_repo(cwd=worktree) if worktree else "") or "")
                                if not repo:
                                    disposition, reason = "pending", "pr_repo_unavailable"
                                else:
                                    from agent_crew.github import pr_state
                                    state = pr_state(int(pr), repo=repo, timeout=5.0)
                                    if state in ("closed", "merged"):
                                        if trigger == "script_test_merge_conflict":
                                            _refuse_not_run(parent, "pr_not_open")
                                            if mq.outbox_mark_applied(parent, owner):
                                                done.append(parent)
                                            continue
                                        disposition, reason = "expired", f"pr_{state}"
                                    elif state != "open":
                                        disposition, reason = "pending", "pr_state_unknown"
                                    else:
                                        disposition, reason = "replay", ""
                            else:
                                disposition, reason = "replay", ""
            except Exception:
                logger.exception("outbox replay safety check failed parent=%s", parent)
                disposition, reason = "pending", "safety_check_failed"
            if disposition != "replay":
                mq.outbox_finish_claim(parent, owner, state=disposition)
                logger.warning("outbox replay %s parent=%s reason=%s", disposition,
                               parent, reason)
                continue
            # #314 §4 P0: replay 동안 _REPLAYING=True → submit_result가 durable cascade transition
            # (successor enqueue, stable id 멱등)만 재실행하고 non-idempotent side effect(PR comment/
            # escalation gate+telegram/queue push)는 skip. replay side-effect boundary 확립.
            _rtok = _REPLAYING.set(True)
            try:
                stored_result = TaskResult(**rd)
                if trigger == "script_test_merge_conflict":
                    # The accepted result has consumed its CEA receipt. Resume
                    # only the cascade, using the original head and live gate.
                    _auto_enqueue_conflict_rebase(parent, stored_result)
                    _lineage_end_notice(parent)
                    if q().outbox_mark_applied(parent, owner):
                        done.append(parent)
                    continue
                response = submit_result(parent, stored_result,
                                         x_agent_crew_project=_server_identity()["project"])
                if isinstance(response, dict) and response.get("suppressed_by_pause"):
                    mq.outbox_finish_claim(parent, owner, state="pending")
                    continue
                mq.outbox_mark_applied(parent, owner)
                done.append(parent)
            except Exception:
                logger.exception(f"replay-suppressed: {parent} 실패(lease 만료 후 reclaim)")
                mq.outbox_finish_claim(parent, owner, state="pending")
            finally:
                _REPLAYING.reset(_rtok)
        return {"status": "ok", "replayed": done,
                "pending_remaining": len(q().outbox_pending(include_replaying=False))}

    @app.delete("/tasks/{task_id}", status_code=200)
    def cancel_task(task_id: str, reason: str = _CANCEL_REASON_ATTEMPT):
        """G12 I-A then I-B, in that order.

        The authoritative cancel — status ``cancelled``, receipt ``REVOKED``,
        outstanding nonces spent — commits in one transaction BEFORE the worker
        is signalled.  720ac76 had it the other way round, which left two bad
        windows: a killed worker that was still authorized, and (if the commit
        then raised) a permanently dead attempt that the queue still believed
        was running.  On commit failure we return 5xx and kill nothing, so the
        caller can retry against an unchanged world.

        Only a row with unfinished work can be cancelled, including ``blocked``
        and ``needs_human``. A row already decided (completed, failed,
        cancelled, timed_out) answers 409 ``NOT_ACTIVE`` and
        nothing happens at all — no revocation, no nonce spent, no worker
        signal. Before this, DELETE on a completed task returned 200 and
        persisted ``cancelled``, retroactively revoking a finished attempt and
        orphaning the successors it had legitimately spawned (r4 review of
        c8ce45f). An unknown id stays the tolerated no-op it was.

        #336 (PR #382) rides on the same commit: once cancelled, the pane the
        server recorded at dispatch is interrupted (``cancel_task_with_signal``)
        and the dispatcher subprocess, if any, is stopped (I-B).
        """
        from fastapi.responses import JSONResponse as _JSONResponse
        # Snapshot the actual waiter before committing. A later dispatch of the
        # same task ID must never receive this attempt's wakeup.
        script_waiter = _script_waiters.get(task_id)
        script_group: list[tuple[int, int]] = []
        try:
            outcome = cancel_task_with_signal(
                q(), task_id, state_path=state_path, pane_map=pane_map,
                events_path=_context_events_path, reason=reason,
                script_group_out=script_group,
            )
        except ValueError:
            return {"status": "unknown", "reason": "NO_SUCH_TASK",
                    "worker_termination": "skipped"}
        except Exception:
            logger.exception("cancel: authoritative cancel failed task=%s", task_id)
            raise HTTPException(
                status_code=500,
                detail=f"cancel of {task_id!r} did not commit; worker left running",
            )
        if not outcome["cancelled"]:
            # A refusal wrote nothing, and the status that caused it is terminal
            # — it cannot have moved again.
            current = outcome["status"]
            # ⛔No worker termination either: the attempt this DELETE names has
            #   already ended, and any process still running under that id would
            #   belong to a later attempt we were not asked to touch.
            return _JSONResponse(
                status_code=409,
                content={"status": current, "reason": "NOT_ACTIVE",
                         "task_id": task_id},
            )
        if script_waiter is not None:
            script_waiter.set()
        outcome.pop("cancelled", None)
        if _script_tester.cancel_kill_enabled() and script_waiter is not None:
            outcome["worker_termination"] = "script_suite_stopping"
        elif _script_tester.cancel_kill_enabled() and script_group:
            term = _script_tester.terminate_script_group(
                *script_group[0], grace_s=_script_tester._script_kill_grace())
            outcome["worker_termination"] = (
                "script_suite_stopping" if term == "script_group_terminated" else term)
        else:
            outcome["worker_termination"] = _stop_worker_for_ended_task(
                task_id, reason=_CANCEL_REASON_ATTEMPT)
        _lineage_end_notice(task_id)
        return outcome

    @app.post("/tasks/{task_id}/recover", status_code=200)
    def recover_orphan_task(task_id: str, force: bool = False):
        """**단건** orphan 을 pending 으로 되돌린다(취소가 아니라 재큐).

        ⭐전역 `expire-stale` 없이 한 건만 안전하게 회수하기 위한 경로다.
        ⛔dispatcher lease 가 살아 있으면 거부한다 — 돌고 있는 task 를 되돌리면
          같은 worker 에 두 번째 프로세스가 붙는다. `force=true` 로만 넘어간다.
        """
        _leased, _ = _dispatcher_lease_view()
        _status = q().get_task_status(task_id)
        if _status is None:
            raise HTTPException(status_code=404, detail=f"unknown task {task_id}")
        if _status != "in_progress":
            return {"task_id": task_id, "recovered": False,
                    "reason": f"status={_status} (in_progress 가 아님)"}
        if _leased is None and not force:
            return {"task_id": task_id, "recovered": False,
                    "reason": "dispatcher lease 를 못 읽었다 — lease_tracking=false. "
                              "살아 있는 task 를 되돌릴 수 있으므로 거부한다(force 로 강제)"}
        if _leased is not None and task_id in _leased and not force:
            return {"task_id": task_id, "recovered": False,
                    "reason": "dispatcher 가 이 task 의 lease 를 들고 있다(실행 중)"}
        if not force and not q().requeue_dispatcher_claim(task_id):
            return {"task_id": task_id, "recovered": False,
                    "reason": "dispatcher claim provenance absent or changed"}
        if force:
            q().requeue(task_id)
        if q().get_task_status(task_id) != "pending":
            return {"task_id": task_id, "recovered": False,
                    "reason": "CEA requeue refused or task state changed"}
        logger.info(
            f"recover_orphan_task: {task_id} in_progress -> pending "
            f"(lease_tracking={_leased is not None}, force={force})"
        )
        return {"task_id": task_id, "recovered": True, "new_status": "pending",
                "lease_tracking": _leased is not None, "force": force}

    @app.post("/tasks/expire-stale", status_code=200)
    def expire_stale_tasks(
        older_than: float = 600.0,
        task_id: Optional[str] = None,
        dry_run: bool = True,
    ):
        """Preview stale work by default; cancel only a scoped or explicit sweep.

        A confirmed expiry uses the same authoritative cancel transaction and
        worker termination as the per-task cancel route. The preview returns
        candidate IDs without mutation; the caller must opt in with
        ``dry_run=false`` before any cancellation occurs.
        """
        candidates = q().expire_stale(older_than_seconds=older_than, dry_run=True) \
            if _expire_stale_supports_dry_run(q()) else None
        if candidates is None:
            raise HTTPException(
                status_code=501,
                detail="queue backend has no expire_stale(dry_run=...) — "
                       "refusing to guess the stale set",
            )
        if task_id is not None:
            candidates = [candidate for candidate in candidates if candidate == task_id]
            if not candidates:
                return {"cancelled": [], "dry_run": dry_run, "scope": task_id,
                        "reason": "task_id not among the stale in_progress tasks"}
        if dry_run:
            logger.info("POST /tasks/expire-stale: preview would cancel %s", candidates)
            return {"would_cancel": candidates, "dry_run": True,
                    "scope": task_id or "global"}

        cancelled = []
        signal_outcomes = {}
        terminations = {}
        for candidate in candidates:
            try:
                signal = cancel_task_with_signal(
                    q(), candidate, state_path=state_path, pane_map=pane_map,
                    events_path=_context_events_path,
                    reason=_CANCEL_REASON_STALE_LEASE,
                    expected_status="in_progress",
                )
            except ValueError:
                logger.warning("expire_stale: candidate disappeared: %s", candidate)
                continue
            except Exception:
                logger.exception("expire_stale: cancel failed task_id=%s", candidate)
                continue
            if not signal["cancelled"]:
                continue
            cancelled.append(candidate)
            signal_outcomes[candidate] = signal["cancel_signal_outcome"]
            try:
                terminations[candidate] = _stop_worker_for_ended_task(
                    candidate, reason=_CANCEL_REASON_STALE_LEASE)
            except Exception:
                logger.exception("expire_stale: worker termination failed task_id=%s",
                                 candidate)
                terminations[candidate] = "stop_error"
        if task_id is None:
            logger.warning("POST /tasks/expire-stale: GLOBAL sweep cancelled %s", cancelled)
            return {"cancelled": cancelled, "dry_run": False, "scope": "global",
                    "cancel_signal_outcomes": signal_outcomes,
                    "worker_termination": terminations}
        response = {"cancelled": cancelled, "dry_run": False, "scope": task_id,
                    "worker_termination": terminations}
        if cancelled:
            response.update({
                "worker_reachable": signal["worker_reachable"],
                "cancel_signal_outcome": signal["cancel_signal_outcome"],
                "pane_exit_observed": signal["pane_exit_observed"],
            })
        return response

    @app.post("/gates", status_code=201)
    def post_gate(gate: GateRequest):
        gate_id = q().create_gate(gate)
        return {"gate_id": gate_id}

    @app.get("/gates/pending")
    def get_pending_gates(x_agent_crew_project: Optional[str] = Header(default=None)):
        _require_project_identity(x_agent_crew_project)
        return q().list_gates(status="pending")

    @app.get("/gates/{gate_id}")
    def get_gate(gate_id: str):
        gates = q().list_gates()
        for g in gates:
            if g.id == gate_id:
                return g
        raise HTTPException(status_code=404, detail=f"Gate {gate_id!r} not found")

    @app.post("/gates/{gate_id}/resolve", status_code=200)
    def resolve_gate(gate_id: str, body: ResolveBody,
                     x_agent_crew_project: Optional[str] = Header(default=None)):
        _require_project_identity(x_agent_crew_project)
        try:
            q().resolve_gate(gate_id, approved=body.status == "approved")
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        if body.status == "approved":
            # A Tier 3 gate is intentionally created before its successor so
            # generic pending-task pushing alone cannot advance it.  Resume
            # the exact held transition first; the helper is idempotent via
            # deterministic child IDs and recognizes review vs test gates.
            try:
                _resume_tier3_gate(q(), gate_id, server_project=project)
            except Exception:
                logger.exception(
                    "resolve_gate: failed to resume Tier 3 gate %r after approval", gate_id
                )
            # Gate approved → push next pending tasks for all roles so the crew
            # continues without manual intervention after a human approval.
            for role in ("implementer", "reviewer", "tester"):
                try:
                    _try_push_next(role)
                except Exception:
                    logger.exception(
                        f"resolve_gate: _try_push_next({role!r}) raised after gate approval"
                    )
        return {"status": "resolved"}

    @app.post("/tasks/{task_id}/checkpoint", status_code=201)
    def save_checkpoint(task_id: str, checkpoint: dict,
                        x_agent_crew_project: Optional[str] = Header(default=None)):
        """Save a task checkpoint for fault recovery and time-travel debugging."""
        _require_project_identity(x_agent_crew_project)
        checkpoint_num = checkpoint.get("checkpoint_num", 0)
        state = checkpoint.get("state", {})
        try:
            checkpoint_id = retry_on_sqlite_lock(
                q().save_checkpoint, task_id, checkpoint_num, state)
            retry_on_sqlite_lock(q().record_heartbeat, task_id, source="worker_checkpoint")
            logger.info(f"POST /tasks/{task_id}/checkpoint: saved checkpoint {checkpoint_num}")
            return {"checkpoint_id": checkpoint_id}
        except Exception as e:
            logger.error(f"POST /tasks/{task_id}/checkpoint: error: {e}")
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/tasks/{task_id}/checkpoints")
    def list_task_checkpoints(task_id: str,
                              x_agent_crew_project: Optional[str] = Header(default=None)):
        """List all checkpoints for a task."""
        _require_project_identity(x_agent_crew_project)
        try:
            checkpoints = q().list_checkpoints(task_id)
            logger.info(f"GET /tasks/{task_id}/checkpoints: found {len(checkpoints)} checkpoints")
            return checkpoints
        except Exception as e:
            logger.error(f"GET /tasks/{task_id}/checkpoints: error: {e}")
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/tasks/{task_id}/checkpoint/latest")
    def get_latest_task_checkpoint(task_id: str,
                                   x_agent_crew_project: Optional[str] = Header(default=None)):
        """Retrieve the latest checkpoint for a task."""
        _require_project_identity(x_agent_crew_project)
        try:
            result = q().get_latest_checkpoint(task_id)
            if result is None:
                raise HTTPException(status_code=404, detail=f"No checkpoints found for task {task_id}")
            checkpoint_num, state = result
            logger.info(f"GET /tasks/{task_id}/checkpoint/latest: checkpoint {checkpoint_num}")
            return {"checkpoint_num": checkpoint_num, "state": state}
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"GET /tasks/{task_id}/checkpoint/latest: error: {e}")
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/tasks/{task_id}/checkpoint/{checkpoint_num}")
    def get_task_checkpoint(task_id: str, checkpoint_num: int,
                            x_agent_crew_project: Optional[str] = Header(default=None)):
        """Retrieve a specific checkpoint for time-travel debugging."""
        _require_project_identity(x_agent_crew_project)
        try:
            state = q().get_checkpoint(task_id, checkpoint_num)
            if state is None:
                raise HTTPException(status_code=404, detail=f"Checkpoint {checkpoint_num} not found for task {task_id}")
            logger.info(f"GET /tasks/{task_id}/checkpoint/{checkpoint_num}: retrieved")
            return {"checkpoint_num": checkpoint_num, "state": state}
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"GET /tasks/{task_id}/checkpoint/{checkpoint_num}: error: {e}")
            raise HTTPException(status_code=400, detail=str(e))

    return app


def _load_pane_map() -> Optional[dict]:
    path = os.getenv("AGENT_CREW_PANE_MAP")
    logger.info(f"_load_pane_map: AGENT_CREW_PANE_MAP={path}")
    if not path:
        logger.warning("_load_pane_map: AGENT_CREW_PANE_MAP not set")
        return None
    path = os.path.expanduser(path)  # Handle ~ in env var
    logger.info(f"_load_pane_map: expanded path={path}")
    try:
        with open(path) as f:
            pane_map = json.load(f)
            logger.info(f"_load_pane_map: loaded pane_map={pane_map}")
            return pane_map
    except FileNotFoundError:
        logger.error(f"_load_pane_map: file not found: {path}")
        return None


app = create_app(
    db_path=os.path.expanduser(os.getenv("AGENT_CREW_DB", "~/.agent_crew/default.db")),
    pane_map=_load_pane_map(),
    port=int(os.getenv("AGENT_CREW_PORT", "0") or 0),
    project=os.getenv("AGENT_CREW_PROJECT") or None,
    state_path=os.path.expanduser(os.getenv("AGENT_CREW_STATE", "")) or None,
)
