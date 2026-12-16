"""MCP server exposing the task queue to agents (Issue #106 PoC).

Agents pull work via MCP tools instead of receiving it through tmux paste-buffer
pushes. Mirrors the contract that alpha_engine's Persistent Session used and
is layered on top of the existing ``TaskQueue`` (SQLite) — no parallel state.

Tools exposed:

    get_next_task(agent, role)        → TaskRequest dict, or None
    submit_result(task_id, status,    → ack dict
                  summary, verdict,
                  findings, pr_number)
    bump_activity(task_id)            → ack dict
    get_task(task_id)                 → TaskRequest dict, or None
    list_pending(role)                → list[TaskRequest dict]

Two transports are wired up — `run_stdio()` for per-agent local launches,
`run_http(host, port)` for shared / observability use. Both share the same
in-process `TaskQueue` instance keyed on the configured DB path.

Phase 1 (this file): server + tools + parity tests.
Phase 2 (separate PR): wire into setup.py / instructions.py / cli.py so
agents actually use it.
"""
from __future__ import annotations

import logging
import os
from dataclasses import asdict
from typing import Any, Optional, Union

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:  # pragma: no cover — surfaced loud at import time
    FastMCP = None  # type: ignore

from agent_crew.loop import _resolve_verdict, handle_test_result
from agent_crew.discuss_artifacts import MISSING_WARNING as DISCUSS_ARTIFACT_MISSING, capture_discuss_result
from agent_crew.failure_kind import exception_failure_kind
from agent_crew.pipeline import (
    auto_enqueue_fix,
    auto_enqueue_gemini_advisory_test,
    auto_enqueue_review,
    auto_enqueue_test,
    fix_task_id,
    auto_fallback_failed_task,    hold_mismatched_pr_result,
    artifact_gate_applies, declared_artifact_kind, dispatch_base_absent_hold, no_artifact_result,
    verify_implement_artifact, verify_task_artifact, review_publication_decision,
    requeue_review_at_head, _successor_project,
)
from agent_crew.protocol import (
    TaskRequest, TaskResult, RESULT_BRANCH_CONTEXT_KEY, RESULT_COMMIT_CONTEXT_KEY,
)
from agent_crew.memory_capture import capture_result_best_effort
from agent_crew.queue import (
    AdmissionRefused, CompletedReviewRejected, DuplicateReviewResult, InvalidReviewResult,
    LateResultRejected, ParkedResultRejected, PausedError as _PausedError, TaskQueue,
    claim_lease_seconds, is_sqlite_locked_error, retry_on_sqlite_lock,
)
from agent_crew.pool_signal import gemini_added_passes_enabled
from agent_crew.role_mapping import (
    KNOWN_ROLE_AGENTS, RoleResolutionError, TASK_TYPE_TO_ROLE, anonymous_pull_refusal,
    is_gemini_advisory_context, is_gemini_advisory_task, is_gemini_family,
    provider_family, resolve_agent_role, role_policy_refusal,
)
from agent_crew.review_agreement import agreement_log_path, enqueue_review_agreement

logger = logging.getLogger(__name__)

# Default role per agent. The MCP `get_next_task(agent=...)` flow falls
# back to this when no explicit ``role`` is passed, so each agent picks up
# tasks of its primary type unless an override redirects work elsewhere.
# MCP provider polling still needs each provider's role when a project opts
# into a provider tester. The script tester default is a dispatch choice, not
# an agent identity; reversing it would remove gemini from this path (#772).
# Stays in lockstep with `setup._AGENT_TO_ROLE` without importing setup.


def _task_to_dict(task: TaskRequest, *, nonce: Optional[str] = None) -> dict[str, Any]:
    """Serialize a TaskRequest dataclass to a JSON-friendly dict.

    Applies the same task-type guard that the tmux push path uses
    (`server._guard_description`), so MCP-pull and tmux-push deliver
    semantically identical messages — Issue #110 phase 4-b.

    ``dispatch_nonce`` is part of "semantically identical": the tmux block
    carries it, so this transport carries it too. A nonce on one transport and
    not the other is a gate an agent passes by changing how it polls (#123).
    """
    # Local import to avoid an import cycle: server imports from queue
    # and queue does not import server, but mcp_server is a sibling
    # module; keeping the import inside the function makes the
    # dependency direction explicit.
    from agent_crew.server import _guard_description

    payload = asdict(task)
    payload["dispatch_nonce"] = nonce
    payload["description"] = _guard_description(task)
    return payload


def build_mcp_server(
    db_path: str,
    *,
    name: str = "agent_crew",
) -> "FastMCP":
    """Construct a FastMCP server bound to the SQLite task DB at ``db_path``.

    A fresh `TaskQueue` is opened in this process — the SQLite file is the
    shared state, so multiple `build_mcp_server` calls (e.g. one per agent
    via stdio) all see the same queue.
    """
    if FastMCP is None:
        raise RuntimeError(
            "mcp package not installed — `pip install mcp` "
            "(or add it to pyproject)"
        )

    queue = TaskQueue(db_path)
    mcp = FastMCP(name)

    def _record_pull_dispatch_or_recover(
        task: TaskRequest, *, agent: str,
    ) -> tuple[Optional[str], Optional[dict[str, Any]]]:
        """Record MCP pull dispatch strictly; fail closed with bounded recovery."""
        try:
            nonce = retry_on_sqlite_lock(
                queue.record_dispatch,
                task.task_id, channel="api", agent=agent or None,
                target=f"mcp:{agent or 'anonymous'}",
                lease_owner=f"mcp:{agent or 'anonymous'}",
                lease_seconds=claim_lease_seconds(),
                raise_on_locked=True, raise_on_error=True,
            )
            return nonce, None
        except AdmissionRefused as exc:
            return None, {"task_id": task.task_id, "dispatch_refused": str(exc)}
        except Exception as exc:
            logger.exception("MCP get_next_task: record_dispatch failed for %s", task.task_id)
            if is_sqlite_locked_error(exc):
                reason = "record_dispatch_locked"
                recovered = False
                try:
                    retry_on_sqlite_lock(queue.requeue, task.task_id, reason=reason)
                    recovered = retry_on_sqlite_lock(queue.get_task_status, task.task_id) == "pending"
                except Exception:
                    logger.exception("MCP get_next_task: bounded requeue failed for %s", task.task_id)
                return None, {
                    "task_id": task.task_id,
                    "dispatch_refused": reason,
                    "recovered": recovered,
                    "launch_state": "not_launched",
                    "error": str(exc)[:300],
                }
            reason = "dispatch_record_failed"
            recovered = False
            try:
                retry_on_sqlite_lock(
                    queue.submit_result,
                    task.task_id,
                    TaskResult(
                        task_id=task.task_id,
                        status="failed",
                        summary=f"{reason}: {str(exc)[:200]}",
                        error_info={
                            "reason": reason,
                            "launch_state": "not_launched",
                            "provider_launched": False,
                            "delivery": "mcp",
                            "error": str(exc)[:300],
                            "exception_type": type(exc).__name__,
                            "final": False,
                        },
                    ),
                    expected_status="in_progress",
                    dispatcher_failed=True,
                )
                recovered = retry_on_sqlite_lock(queue.get_task_status, task.task_id) == "failed"
            except Exception:
                logger.exception("MCP get_next_task: fail-closed recovery failed for %s", task.task_id)
            return None, {
                "task_id": task.task_id,
                "dispatch_refused": reason,
                "recovered": recovered,
                "launch_state": "not_launched",
                "error": str(exc)[:300],
            }

    @mcp.tool()
    def get_next_task(
        agent: str = "",
        role: str = "",
    ) -> Optional[dict[str, Any]]:
        """Pull the next task for ``agent``.

        Resolution order matches `queue.dequeue` semantics:

        - Tasks whose ``context.agent_override`` claims this agent come
          first, regardless of task_type. Operator overrides
          (``crew run --reviewer gemini``) and the rate-limit fallback
          chain (#81) both rely on this path for dynamic role
          reassignment.
        - Otherwise the agent's *default* role is consulted — codex
          picks implement, claude picks review, gemini picks test —
          excluding tasks claimed by another agent's override. Pass an
          explicit ``role=`` to override the default.

        Returns the task as a JSON-friendly dict, or ``None`` when the
        queue has no work ready. Tasks transition to ``in_progress``
        atomically.
        """
        # Anonymous pulls retain the role-policy refusal, including when no
        # role was supplied; they never attempt provider-name resolution.
        anonymous = anonymous_pull_refusal(role, agent)
        if anonymous is not None:
            return {"task_id": None, "dispatch_refused": anonymous}
        try:
            resolved_role = role or resolve_agent_role(agent)
        except RoleResolutionError as exc:
            if agent in KNOWN_ROLE_AGENTS:
                return None  # A known provider with no legacy role cannot claim anonymously.
            return {"task_id": None, "dispatch_refused": str(exc)}
        # #889: refuse an unnamed restricted pull before it claims anything.
        anonymous = anonymous_pull_refusal(resolved_role, agent)
        if anonymous is not None:
            return {"task_id": None, "dispatch_refused": anonymous}
        try:
            task = retry_on_sqlite_lock(
                queue.dequeue, agent=agent, role=resolved_role, claimed_via="mcp")
        except Exception as exc:
            if is_sqlite_locked_error(exc):
                logger.exception("MCP get_next_task: dequeue locked for agent=%s role=%s", agent, resolved_role)
                return {
                    "task_id": None,
                    "dispatch_refused": "dequeue_locked",
                    "recovered": True,
                    "launch_state": "not_launched",
                    "error": str(exc)[:300],
                }
            raise
        if task is None:
            return None
        # #889: the same role policy the push dispatcher enforces. The claim
        # has committed, so leave the task needs_human rather than deliver it.
        role_of_task = TASK_TYPE_TO_ROLE.get(task.task_type)
        refusal = role_policy_refusal(role_of_task, agent, queue.queue_project,
                                      advisory=is_gemini_advisory_task(task))
        if refusal is not None:
            try:
                retry_on_sqlite_lock(
                    queue.submit_result, task.task_id, TaskResult(
                        task_id=task.task_id, status="needs_human", summary=refusal,
                        error_info={"reason": refusal, "final": False,
                                    "role": role_of_task, "agent": agent}),
                    expected_status="in_progress")
            except Exception:
                logger.exception("role-policy refusal could not end task=%s", task.task_id)
            return {"task_id": task.task_id, "dispatch_refused": refusal}
        nonce, refusal_payload = _record_pull_dispatch_or_recover(task, agent=agent)
        if refusal_payload is not None:
            return refusal_payload
        try:
            return _task_to_dict(task, nonce=nonce)
        except Exception as exc:
            logger.exception("MCP task guard failed for %s", task.task_id)
            retry_on_sqlite_lock(
                queue.submit_result, task.task_id, TaskResult(
                    task_id=task.task_id, status="needs_human", summary="task guard unavailable",
                    error_info={"kind": exception_failure_kind(exc).value,
                                "reason": "guard_unavailable", "final": True}),
                expected_status="in_progress")
            return {"task_id": task.task_id, "dispatch_refused": "guard_unavailable"}

    @mcp.tool()
    def get_next_discuss_task(agent: str) -> Optional[dict[str, Any]]:
        """Discussion-channel variant — fan-out queue keyed on agent."""
        try:
            task = retry_on_sqlite_lock(
                queue.dequeue_discuss_for_agent, agent, claimed_via="mcp")
        except Exception as exc:
            if is_sqlite_locked_error(exc):
                logger.exception("MCP get_next_discuss_task: dequeue locked for agent=%s", agent)
                return {
                    "task_id": None,
                    "dispatch_refused": "dequeue_locked",
                    "recovered": True,
                    "launch_state": "not_launched",
                    "error": str(exc)[:300],
                }
            raise
        if task is None:
            return None
        nonce, refusal_payload = _record_pull_dispatch_or_recover(task, agent=agent)
        if refusal_payload is not None:
            return refusal_payload
        try:
            return _task_to_dict(task, nonce=nonce)
        except Exception as exc:
            logger.exception("MCP discuss guard failed for %s", task.task_id)
            retry_on_sqlite_lock(
                queue.submit_result, task.task_id, TaskResult(
                    task_id=task.task_id, status="needs_human", summary="task guard unavailable",
                    error_info={"kind": exception_failure_kind(exc).value,
                                "reason": "guard_unavailable", "final": True}),
                expected_status="in_progress")
            return {"task_id": task.task_id, "dispatch_refused": "guard_unavailable"}

    @mcp.tool()
    def submit_result(
        task_id: str,
        status: str = "completed",
        summary: str = "",
        verdict: Optional[str] = None,
        findings: Optional[list[Union[str, dict]]] = None,
        files_reviewed: Optional[list[str]] = None,
        error_info: Optional[dict] = None,
        # `int | str` for the same reason as the HTTP body: agents write PR
        # numbers as `#268`, and a transport that 422s on the spelling throws
        # the whole result away (review of PR #270).
        # `bool` is listed so pydantic cannot coerce `true` to `1` behind the
        # dataclass's back — the same hole the HTTP body had (review of PR #270).
        pr_number: Optional[Union[bool, int, str]] = None,
        # #305 (review of PR #307): an MCP caller could not report where it
        # pushed at all — these arguments did not exist, so the fields the
        # review cascade routes on could never be populated on this transport.
        # ⛔Both transports or neither: "a guard on one transport is a guard an
        #   agent walks around by changing how it reports" (#123), and the same
        #   is true of a capability.
        branch: str = "",
        commit: str = "",
        # #374: a declared `report` contract is proven by this object; without
        # the argument the contract was satisfiable over HTTP only.
        artifact: Optional[dict] = None,
        # ADR §2.2 / P2 RESULT — {"nonce": ..., "presenter": ...}, the nonce
        # handed to this worker in `get_next_task`'s `dispatch_nonce`. Both
        # transports or neither: without it an MCP worker could never pass the
        # RESULT gate, so `enforce` would have refused the whole transport.
        executor_binding: Optional[dict] = None,
    ) -> dict[str, Any]:
        """Mark a task done and store its result.

        ``status`` must be one of ``completed | failed | needs_human |
        timed_out | blocked``. Other fields are optional and used by the
        review/test paths.
        """
        try:
            result = TaskResult(
                task_id=task_id,
                status=status,  # type: ignore[arg-type]
                summary=summary,
                verdict=verdict,  # type: ignore[arg-type]
                findings=list(findings or []),
                files_reviewed=files_reviewed,
                error_info=error_info,
                pr_number=pr_number,
                # #305: `commit` is normalised by `TaskResult` itself — a value
                # that is not a full object id becomes empty rather than a pin
                # nothing can compare — so both transports inherit one rule.
                branch=branch,
                commit=commit,
                artifact=artifact,
                executor_binding=executor_binding,
            )
        except (ValueError, TypeError) as e:
            return {"acknowledged": False, "error": str(e)}
        # #268: cross-check the PR this result names against the one its task
        # was dispatched for, before the row is written — same gate as the HTTP
        # transport, because a guard on one transport is a guard an agent walks
        # around by changing how it reports (#123 exists for this reason).
        _task_ctx = queue.get_task_context(task_id)
        result, mismatch = hold_mismatched_pr_result(task_id, result, _task_ctx)
        _artifact_held = None
        _task = queue.get_task(task_id)
        # #1025: same discuss worktree capture as the HTTP transport.
        _discuss_missing: list = []
        if (_task is not None and _task.task_type == "discuss"
                and result.status == "completed" and _task.status == "in_progress"):
            try:
                _wt = str((queue.get_attribution(task_id) or {}).get("worktree_path") or "")
                result, _discuss_missing = capture_discuss_result(result, _wt or None)
            except Exception:
                logger.exception("MCP submit_result: discuss artifact capture failed for %s", task_id)
        try:
            _runtime_paused = queue.get_runtime_state().get("effective_state") != "ACTIVE"
        except Exception:
            _runtime_paused = True
        _artifact_verified = None
        # #887: the same T5 rule as HTTP, from the one shared helper.
        _no_base = None if _runtime_paused else dispatch_base_absent_hold(_task, result)
        if _no_base is not None:
            _artifact_held = _no_base
            result = no_artifact_result(result, _no_base)
        if not _runtime_paused and artifact_gate_applies(_task, result):
            # MCP is a per-worker subprocess launched from that worker's
            # checkout. Unlike HTTP it has no in-process worktree map; its cwd
            # is therefore the equivalent authoritative checkout. An explicit
            # context path remains available to embedding callers (#353).
            _ok, _detail = verify_task_artifact(
                _task, result,
                repo_cwd=str((_task_ctx or {}).get("artifact_repo_path") or os.getcwd()),
                commit_verifier=verify_implement_artifact)
            if not _ok:
                _artifact_held = _detail
                result = no_artifact_result(result, _detail)
            else:
                _artifact_verified = {"kind": declared_artifact_kind(_task) if declared_artifact_kind(_task) is not None else "commit",
                                      "detail": _detail}
        # Popped before the row is written — a spent credential does not belong
        # in `result_json` (see `TaskResult.executor_binding`).
        _nonce, _presenter = result.take_executor_binding()
        try:
            task_type = retry_on_sqlite_lock(
                queue.submit_result, task_id, result, nonce=_nonce,
                presenter=_presenter,
                validate_review=True,
                # #1050: the worker-facing entry point.
                worker_entry=True)
            capture_result_best_effort(queue.db_path, task_id, result)
        except AdmissionRefused as exc:
            # Both transports or neither: HTTP answers 409 for a refused P2
            # RESULT, so MCP refuses the same submission rather than letting
            # the same bypass through on the transport that has no status code.
            return {"acknowledged": False, "refused": exc.point,
                    "outcome": exc.outcome, "receipt_id": exc.receipt_id,
                    "error": str(exc)}
        except LateResultRejected as exc:
            # Same single guard as HTTP (queue.submit_result under the write
            # lock); only the evidence event was committed, so no cascade.
            return {"acknowledged": False, "late_result": True, "accepted": False,
                    "task_id": task_id, "prior_status": exc.status, "error": str(exc)}
        except CompletedReviewRejected as exc:
            return {"acknowledged": False, "accepted": False, "error": str(exc)}
        except ParkedResultRejected as exc:
            # #1050: same refusal as HTTP's 409 — nothing was written.
            return {"acknowledged": False, "parked": True, "accepted": False,
                    "task_id": task_id, "prior_status": exc.status, "error": str(exc)}
        except DuplicateReviewResult:
            return {"acknowledged": True, "task_id": task_id, "task_type": "review",
                    "duplicate": True}
        except InvalidReviewResult as exc:
            return {"acknowledged": False, "error": str(exc)}
        except ValueError as e:
            return {"acknowledged": False, "error": str(e)}
        # #348: mirror HTTP's post-commit, fail-soft persistence. This is
        # intentionally outside the STOP-atomic result submit and must not
        # change the cascade suppression response when STOP wins the race.
        _result_ref = {
            key: value for key, value in (
                (RESULT_BRANCH_CONTEXT_KEY, result.branch),
                (RESULT_COMMIT_CONTEXT_KEY, result.commit),
                ("result_artifact", _artifact_verified),
            ) if value
        }
        if _result_ref:
            try:
                retry_on_sqlite_lock(queue.merge_task_context, task_id, _result_ref)
            except Exception:
                logger.exception("MCP submit_result: could not persist result ref metadata for %s", task_id)
        if _discuss_missing:
            from agent_crew.server import coordinator_notice_once
            coordinator_notice_once(queue, task_id, DISCUSS_ARTIFACT_MISSING,
                                    "summary names a file that is missing or empty "
                                    f"and findings is empty: {', '.join(_discuss_missing)[:200]}")
        if mismatch:
            requested, reported = mismatch
            return {"acknowledged": True, "task_id": task_id, "task_type": task_type,
                    "held": "pr_number_mismatch",
                    "requested_pr": requested, "reported_pr": reported}
        if _artifact_held is not None:
            return {"acknowledged": True, "task_id": task_id, "task_type": task_type,
                    "held": "no_artifact", "reason": "no_artifact", "detail": _artifact_held}

        # Stage cascade — same hooks as the HTTP path so the pipeline does
        # not stall after the first stage when an agent uses MCP-only
        # delivery (#123). Push side-effects are not part of the cascade
        # contract; agents pull tasks themselves on the MCP loop.
        # #313: runtime STOP may become authoritative mid-cascade, and the queue
        # then refuses the successor enqueue atomically with PausedError. This
        # transport had NO handling at all, so that STOP raised straight out of
        # `submit_result`: the worker saw a failed submission instead of a
        # suppression and could not tell the two apart — and a retry loop on
        # that error would hammer a paused runtime. The durable state was
        # already safe; the CONTRACT was not.
        #
        # ⛔Same transport-parity rule this repo keeps relearning: "a guard on
        #   one transport is a guard an agent walks around by changing how it
        #   reports" (#123, #302, #305). Here it is the suppression contract
        #   rather than the guard, and it has to match HTTP's.
        #
        # ⛔This handler deliberately does NOT reopen the parent's outbox row.
        #   Every cascade helper it calls (auto_enqueue_review / _test / _fix /
        #   auto_fallback) already catches PausedError, reopens the parent, and
        #   re-raises — the chokepoint is inside the one function every caller
        #   reaches, which is where this repo keeps concluding a guard belongs.
        #   Review of PR #335 pushed on exactly this: my first version reopened
        #   here too, and the duplicate made BOTH copies mutation-invisible —
        #   deleting either one left the suite green because the other
        #   compensated, while deleting both left the row `applied` and the
        #   refused successor unrecoverable. Two copies of a safety rule mask
        #   each other's absence; one copy, tested, does not.
        try:
            continuation = _cascade_stage(queue, task_id, task_type, result, _task_ctx)
        except _PausedError as exc:
            logger.warning(f"[PAUSE-SUPPRESSED] mcp cascade refused: {exc} (parent={task_id})")
            return {"acknowledged": True, "task_id": task_id, "task_type": task_type,
                    "suppressed_by_pause": True, "cascade_suppressed": True,
                    "detail": "runtime STOP: execution-producing mutation atomically refused"}

        if not is_gemini_advisory_context(_task_ctx):
            from agent_crew.server import notify_lineage_end
            notify_lineage_end(queue, task_id, continuation=continuation)
        return {"acknowledged": True, "task_id": task_id, "task_type": task_type}

    def _verified_agent(queue: TaskQueue, tid: str) -> str:
        attr = queue.get_attribution(tid) if hasattr(queue, "get_attribution") else None
        if isinstance(attr, dict) and isinstance(attr.get("agent"), str) and attr["agent"].strip():
            return attr["agent"].strip()
        if hasattr(queue, "get_dispatch_attempt"):
            _, disp = queue.get_dispatch_attempt(tid)
            if isinstance(disp, str) and disp.strip():
                return disp.strip()
        return ""

    def _schedule_mcp_review_agreement(queue: TaskQueue, task_id: str, result: TaskResult,
                                       ctx: dict, *, is_advisory: bool) -> None:
        if not getattr(queue, "_db_path", ""):
            return
        agree_pr = result.pr_number or ctx.get("pr_number")
        agree_sha = (ctx.get("reviewed_sha") or ctx.get("expected_head_sha")
                     or ctx.get("head_sha") or result.commit or "")
        if not agree_pr or not agree_sha:
            return
        resolved_v = _resolve_verdict(result) if result.status == "completed" else "error"
        agree_verdict = resolved_v if resolved_v in ("approve", "request_changes") else "error"
        log_path = agreement_log_path(queue._db_path)
        project_name = getattr(queue, "queue_project", "") or ""
        repo_name = str(ctx.get("repo") or "")
        actual_rev = _verified_agent(queue, task_id)
        if is_advisory:
            source_id = ctx.get("advisory_source_task_id")
            actual_impl = (_verified_agent(queue, source_id)
                           if isinstance(source_id, str) and source_id else "")
            declared_impl = str(ctx.get("implementer_agent") or "").strip()
            if not is_gemini_family(actual_rev):
                enqueue_review_agreement(
                    queue, log_path=log_path, project=project_name,
                    pr_number=agree_pr, head_sha=agree_sha, side="gemini",
                    verdict="skipped", task_id=task_id, finding_count=0,
                    reviewer=actual_rev or "unverified", repo=repo_name,
                    skip_reason="unverified_reviewer",
                )
                return
            if is_gemini_family(actual_impl) or is_gemini_family(declared_impl):
                enqueue_review_agreement(
                    queue, log_path=log_path, project=project_name,
                    pr_number=agree_pr, head_sha=agree_sha, side="gemini",
                    verdict="skipped", task_id=task_id, finding_count=0,
                    reviewer=actual_rev, repo=repo_name, skip_reason="self_review",
                )
                return
            if not actual_impl and not declared_impl:
                enqueue_review_agreement(
                    queue, log_path=log_path, project=project_name,
                    pr_number=agree_pr, head_sha=agree_sha, side="gemini",
                    verdict="skipped", task_id=task_id, finding_count=0,
                    reviewer=actual_rev, repo=repo_name,
                    skip_reason="unverified_implementer",
                )
                return
            enqueue_review_agreement(
                queue, log_path=log_path, project=project_name,
                pr_number=agree_pr, head_sha=agree_sha, side="gemini",
                verdict=agree_verdict, task_id=task_id,
                finding_count=len(result.findings or []),
                reviewer=actual_rev, repo=repo_name,
                error=(result.summary if agree_verdict == "error" else None),
            )
            return
        if not (gemini_added_passes_enabled(db_path=queue._db_path)
                or queue.has_gemini_advisory_review(agree_pr, str(agree_sha))):
            return
        # Never count non-ChatGPT or unverified reviewers in the ChatGPT column.
        if provider_family(actual_rev) != "chatgpt":
            return
        enqueue_review_agreement(
            queue, log_path=log_path, project=project_name,
            pr_number=agree_pr, head_sha=agree_sha, side="chatgpt",
            verdict=agree_verdict, task_id=task_id,
            finding_count=len(result.findings or []),
            reviewer=actual_rev, repo=repo_name,
        )

    def _cascade_stage(queue, task_id, task_type, result, _task_ctx) -> bool:
        """The stage cascade itself, so the STOP handling above wraps all of it."""
        _ctx = _task_ctx if isinstance(_task_ctx, dict) else {}
        _is_advisory = is_gemini_advisory_context(_ctx)
        if _is_advisory:
            if task_type == "review":
                try:
                    _schedule_mcp_review_agreement(queue, task_id, result, _ctx, is_advisory=True)
                except Exception:
                    logger.exception("MCP submit_result: review agreement log failed for %s", task_id)
            # #1268 Invariant 1: advisory Gemini passes never trigger test, fix,
            # requeue, fallback, or merge cascades.
            return False
        if task_type == "implement" and result.status == "completed":
            # #305 (review of PR #307): forward the result. Without it this
            # transport routes from the implement TASK's branch — `main` for
            # every watch-ingested issue — and the review is pointed at a commit
            # that never contained the work.
            auto_enqueue_review(queue, task_id, pr_number=result.pr_number,
                                result=result)
        elif task_type == "review" and _resolve_verdict(result) == "approve":
            # #887: the #304 head gate HTTP applies before acting on an
            # approval. A verdict about a head that has moved neither spends a
            # tester nor reaches a merge.
            _ctx = _task_ctx if isinstance(_task_ctx, dict) else {}
            _review_pr = result.pr_number or _ctx.get("pr_number")
            _pub = review_publication_decision(
                _ctx, _review_pr, repo=_ctx.get("repo") or "",
                repo_cwd=os.getcwd()) if _review_pr else None
            if _pub is not None and not _pub.publish:
                logger.warning("MCP submit_result: approval NOT acted on for %s — %s (#304)",
                               task_id, _pub.reason)
                try:
                    retry_on_sqlite_lock(queue.patch_context, task_id, {
                        "review_publication": _pub.status,
                        "review_publication_reason": _pub.reason,
                    })
                except Exception:
                    logger.exception("MCP submit_result: could not record the suppressed "
                                     "approval for %s", task_id)
                if _pub.requeue_head:
                    # #887: HTTP requeues a review anchored on the new head;
                    # without it this transport stranded the lineage.
                    requeue_review_at_head(
                        queue, task_id, _review_pr, _pub.requeue_head, _ctx,
                        project=_successor_project(queue, queue.get_task(task_id)))
            else:
                auto_enqueue_test(queue, task_id)
        elif task_type == "review" and _resolve_verdict(result) == "request_changes":
            # #244: the rejection path must cascade on this transport too,
            # otherwise an MCP-only crew stalls on every request_changes.
            # canonical-repo-identity remediation: this transport has no
            # worktree-map concept, so the review task's own explicit
            # context.repo (if any) is the only signal available here —
            # unlike the HTTP wrapper, there is no process-cwd fallback to
            # avoid, only "use what the task context already names."
            auto_enqueue_fix(queue, task_id, repo=(_task_ctx or {}).get("repo") or "",
                             require_repo_default=True)
        if task_type == "review":
            try:
                _schedule_mcp_review_agreement(queue, task_id, result, _ctx, is_advisory=False)
            except Exception:
                logger.exception("MCP submit_result: review agreement log failed for %s", task_id)
        actionable_test_failure = (task_type == "test"
                                   and handle_test_result(result) == "failed")
        if actionable_test_failure:
            fix_id = auto_enqueue_fix(queue, task_id, repo=(_task_ctx or {}).get("repo") or "",
                                      require_repo_default=True)
            round_number = int((_task_ctx or {}).get("fix_round") or 0) + 1
            if not fix_id and queue.get_task(fix_task_id(task_id, round_number)) is None:
                logger.info("MCP test failure %s has no fix successor", task_id)
        elif task_type == "test" and result.status == "completed":
            try:
                auto_enqueue_gemini_advisory_test(
                    queue, task_id, result=result,
                    repo=str((_task_ctx or {}).get("repo") or ""),
                )
            except Exception:
                logger.exception("MCP submit_result: Gemini advisory test enqueue failed for %s",
                                 task_id)
        elif result.status == "failed":
            return bool(auto_fallback_failed_task(queue, task_id, result, task_type))
        return False

    @mcp.tool()
    def bump_activity(task_id: str) -> dict[str, Any]:
        """Heartbeat — update last_activity_at so the watchdog stays quiet
        while the agent is making slow but real progress."""
        try:
            retry_on_sqlite_lock(queue.bump_activity, task_id)
        except Exception as e:
            return {"acknowledged": False, "error": str(e)}
        return {"acknowledged": True, "task_id": task_id}

    @mcp.tool()
    def get_task(task_id: str) -> Optional[dict[str, Any]]:
        """Look up a task by ID. Returns None if unknown."""
        task = queue.get_task(task_id)
        return _task_to_dict(task) if task is not None else None

    @mcp.tool()
    def list_pending(role: str = "") -> list[dict[str, Any]]:
        """Return up to 100 pending tasks, optionally filtered by role
        (``implementer | reviewer | tester``)."""
        from agent_crew.queue import _ROLE_TO_TYPE

        tasks = queue.list_tasks(status="pending")
        if role:
            wanted = _ROLE_TO_TYPE.get(role)
            if wanted is None:
                return []
            tasks = [t for t in tasks if t.task_type == wanted]
        return [_task_to_dict(t) for t in tasks[:100]]

    @mcp.tool()
    def cancel_task(task_id: str) -> dict[str, Any]:
        """Cancel a task. Idempotent — succeeds even if the task is already
        completed or unknown (the underlying queue tolerates both)."""
        try:
            queue.cancel(task_id)
        except Exception as e:
            return {"acknowledged": False, "error": str(e)}
        return {"acknowledged": True, "task_id": task_id}

    # Stash the queue on the server so callers / tests can reach it without
    # opening a second SQLite connection.
    mcp._agent_crew_queue = queue  # type: ignore[attr-defined]
    return mcp


def run_stdio(db_path: Optional[str] = None) -> None:  # pragma: no cover
    """Entry point: ``python -m agent_crew.mcp_server`` — launches stdio MCP
    server bound to ``$AGENT_CREW_DB``."""
    db_path = db_path or os.path.expanduser(
        os.getenv("AGENT_CREW_DB", "/tmp/agent_crew_default.db")
    )
    mcp = build_mcp_server(db_path)
    logger.info("agent_crew MCP server (stdio) bound to %s", db_path)
    mcp.run()


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    run_stdio()
