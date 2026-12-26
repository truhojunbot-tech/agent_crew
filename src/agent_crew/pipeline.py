"""Stage cascade hooks — transport-agnostic (Issue #123).

When a task gets a result submitted, three follow-up flows may fire:

  1. ``auto_enqueue_review``           impl ✓  → enqueue a review task
  2. ``auto_enqueue_test``             review approve → enqueue a test task
  3. ``auto_enqueue_fix``              review request_changes / test failure → fix
  4. ``auto_fallback_failed_task``     compatibility hook (no substitution)

Both transports — HTTP ``submit_result`` and MCP ``submit_result`` — must
trigger these so the pipeline doesn't stall after the first stage when an
agent is on the MCP-only path (#106 cutover prerequisite).

The helpers operate on a ``TaskQueue`` and never touch tmux. Push
notifications (paste-buffer + send-keys) are an HTTP-side concern that
remains in ``server.py``: ``_auto_enqueue_review`` etc. wrap these
functions, run them first, and *then* call ``_try_push_next``.
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import sqlite3
import json
import subprocess
import time
from datetime import datetime, timezone
from dataclasses import dataclass, replace
from typing import Optional

from agent_crew.fallback import (
    default_agent_for_role,
)
from agent_crew.failure_kind import FailureKind, exception_failure_kind
from agent_crew.lineage_human_gate import DESIGN_ARTIFACT_KIND, LineageHumanGateError
from agent_crew.loop import _resolve_verdict, handle_test_result
from agent_crew.role_mapping import default_agent_for_role as baseline_agent_for_role
from agent_crew.protocol import (
    DefaultPriority,
    GateRequest,
    TaskRequest,
    TaskResult,
    normalize_pr_number,
)
from agent_crew.queue import (TaskQueue, PausedError, TaskAlreadyExistsError, ResultBeforeCommit,
                              DuplicateReviewError, MalformedStoredRow, AdmissionRefused,
                              _CEA_SYSTEM_SUCCESSOR_PROVENANCE,
                              retry_on_sqlite_lock, risk_declaration)
from agent_crew.tokenomics_shadow import shadow_recommendation_for_task_id
from agent_crew import tokenomics_canary as _tokenomics_canary
# §11.2 #14: the review/test contract comes from admission, already decided.
# ⛔Do not import ``agent_crew.risk_tier`` here. Asking it again at cascade time
#   is what made this file a second decision implementation; the static rule in
#   tests/unit/test_sev0_cea_guard_count.py fails if the import comes back.
from agent_crew.cea import cascade_contract as _cascade
from agent_crew.cea import callsites as _cea_callsites

logger = logging.getLogger(__name__)


def git_fetch_timeout_s() -> float:
    """One runtime timeout for every crew-managed fetch."""
    try:
        value = float(os.getenv("AGENT_CREW_GIT_FETCH_TIMEOUT_S", "180"))
        return value if math.isfinite(value) and value > 0 else 180.0
    except ValueError:
        return 180.0


def git_fetch_refspec(branch: str) -> str:
    return f"+refs/heads/{branch}:refs/remotes/origin/{branch}"


def git_fetch_origin(repo_cwd: str, *branches: str) -> subprocess.CompletedProcess:
    """Fetch named branches only, without opportunistic maintenance."""
    refs = list(dict.fromkeys(git_fetch_refspec(branch) for branch in branches if branch))
    if not refs:
        raise ValueError("fetch requires at least one named branch")
    command = ["git", "-C", repo_cwd, "-c", "gc.auto=0", "-c",
               "maintenance.auto=false", "fetch", "origin", *refs, "--quiet"]
    try:
        return subprocess.run(
            command, capture_output=True, text=True, timeout=git_fetch_timeout_s(),
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(command, 124, "", "fetch timed out")


def resolve_rebase_floor_sha(repo_cwd: str, target: str) -> str | None:
    """Full SHA of ``origin/<target>`` right now, or None when unresolvable (#908).

    Recorded at dispatch so the result-time rebase gate can floor descent at
    the target the worker was actually asked to rebase onto. Never raises.
    """
    try:
        if not repo_cwd or not target:
            return None
        if git_fetch_origin(repo_cwd, target).returncode != 0:
            return None
        resolved = subprocess.run(
            ["git", "-C", repo_cwd, "rev-parse", "--verify",
             f"origin/{target}^{{commit}}"],
            capture_output=True, text=True, timeout=30,
        )
        sha = resolved.stdout.strip()
        return sha if resolved.returncode == 0 and sha else None
    except Exception:
        return None


def successor_context(parent_context: object) -> dict:
    """Copy task metadata without the parent's per-receipt CEA decisions.

    Admission writes fresh ``cea_enqueue`` and ``cea_cascade`` blocks for the
    successor. A later result writes ``cea_result`` against that same receipt.
    None of those blocks can be carried over from the parent task.
    """
    if not isinstance(parent_context, dict):
        return {}
    return {key: value for key, value in parent_context.items()
            if not key.startswith("cea_") and key != "rebase_restored_from"}


_LINEAGE_INTENT_FIELDS = (
    "repo", "issue", "issue_number", "issue_title", "issue_body", "issue_url",
    "base_branch", "coordinator_managed", "coordinator_generation", "constituent_prs",
    "auto_batch_attempt", "auto_batch_source_tasks", "auto_batch_sources",
    "auto_batch_abandoned",
    "implementer_agent", "reviewer_agent", "no_tester", "risk_tier",
    "lineage_root_task_id", "external_operation_id", "fix_round_grant",
)


def _carry_lineage_intent(context: dict, parent_task: TaskRequest, role: str) -> None:
    """Keep durable CLI choices while selecting the successor's own role.

    ``agent_override`` is execution routing, so copying it across a role
    boundary would make the implementer review their own work (#773).
    """
    parent = parent_task.context if isinstance(parent_task.context, dict) else {}
    for key in _LINEAGE_INTENT_FIELDS:
        if key in parent:
            context.setdefault(key, parent[key])
    if parent.get("auto_batch_sources"):
        for key in ("authority_decision_ids", "scope_anchors", "capability_id", "risk_declaration"):
            if key in parent:
                context[key] = parent[key]
    context.setdefault("lineage_root_task_id",
                       parent.get("lineage_root_task_id") or parent_task.task_id)
    choice = parent.get("reviewer_agent" if role == "reviewer" else
                        "implementer_agent" if role == "implementer" else "tester_agent")
    if isinstance(choice, str) and choice.strip():
        context["agent_override"] = choice.strip()


def _review_cascade_contract(queue: TaskQueue, review_task):
    """Use the stricter admission contract when a pipeline review was blocked."""
    standing = _cascade.stored(review_task)
    ctx = review_task.context if isinstance(review_task.context, dict) else {}
    blocked_id = ctx.get("duplicate_review_lineage_from")
    if not isinstance(blocked_id, str):
        return standing
    blocked = queue.get_task(blocked_id)
    if blocked is None or blocked.task_type != "review" or blocked.status != "blocked":
        return standing
    inherited = _cascade.stored(blocked)
    if inherited.enforced and (not standing.enforced or
                               (inherited.tier or 0) > (standing.tier or 0)):
        return inherited
    return standing

#: Automated fix rounds allowed per review lineage (#244). The cap is the
#: whole reason this transition is safe to automate: a reviewer that keeps
#: rejecting would otherwise drive review→fix→review forever, burning quota on
#: a disagreement no additional round will settle. After the cap the loop stops
#: and says so on the PR, because the next move is a human's.
DEFAULT_REVIEW_FIX_MAX_ROUNDS = 3
# The same-role retry budget used by the server's failed-task path and the
# implementer PR-opening retry (#666).
MAX_TASK_RETRIES = 2
CANARY_CONTRACT_MAX_AGE_SECONDS = 24 * 60 * 60
ROUNDS_CAP_RERESOLVE_WINDOW_SECONDS = 60
ROUNDS_CAP_CASCADE_MAX_ATTEMPTS = 3


def _rounds_cap_wait_seconds() -> float:
    """Bound the switch-on wait without changing switch-off's 60s window."""
    try:
        value = float(os.getenv("ROUNDS_CAP_RERESOLVE_WINDOW_SECONDS", "120"))
        return max(0.0, value) if math.isfinite(value) else 120.0
    except ValueError:
        return 120.0


#: Bounds only for the GitHub exhaustion comment.
MAX_EMBEDDED_FINDINGS = 20
MAX_FINDING_CHARS = 1000


#: Marker every automated-exhaustion comment carries, so the cascade can
#: recognise its own prior announcement instead of repeating it (#250).
FIX_EXHAUSTED_MARKER = "[agent_crew] Automated fix rounds exhausted"
#: Announcement kind for the durable one-shot claim (see TaskQueue).
FIX_EXHAUSTED_KIND = "fix_exhausted"

#: Prefix on the stored summary of a result whose PR number disagreed with the
#: one its task was dispatched for (#268). Grep-able on purpose: it is the only
#: trace a human has that the reviewer answered a different question.
PR_MISMATCH_MARKER = "[agent_crew] PR MISMATCH"
MISSING_IMPLEMENT_REF_DETAIL = "result named no commit, branch or pr_number"


def verify_implement_artifact(
    task: TaskRequest, result: TaskResult, *, repo_cwd: str,
) -> tuple[bool, str]:
    """Fail closed unless a completed implementation names pushed new code (#353).

    This is deliberately a git proof, not a trust decision over the worker's
    prose: the result commit must descend from the worktree base (or the
    declared origin rebase target) and be reachable from the reported branch
    on ``origin``. Any unavailable git evidence is indistinguishable from no
    artifact for handoff purposes.
    """
    context = task.context if isinstance(task.context, dict) else {}
    base = str(context.get("worktree_base_sha") or context.get("reviewed_sha") or "").strip()
    has_rebase_target = "rebase_onto" in context
    rebase_target = str(context.get("rebase_onto") or "").strip()
    named_no_ref = not (result.commit or result.branch or result.pr_number)
    branch = (result.branch or task.branch or "").strip()
    base_branch = str(context.get("base_branch") or os.getenv("AGENT_CREW_MAIN_BRANCH") or "main").strip()
    unnamed_base_branch = (named_no_ref and not context.get("crew_run_branch")
                           and branch == base_branch)
    unnamed_base_detail = (f"{MISSING_IMPLEMENT_REF_DETAIL}; task branch "
                           f"{branch!r} is the dispatch base branch")
    commit = (result.commit or "").strip()
    if not repo_cwd:
        return False, "artifact repository unavailable"
    if (not base and not has_rebase_target) or not branch:
        return False, "missing base or branch"
    if has_rebase_target and not rebase_target:
        return False, "rebase_onto target is empty or invalid"
    try:
        ancestor = base
        rebase_tip = ""
        if has_rebase_target:
            target_fetch = git_fetch_origin(repo_cwd, rebase_target)
            if target_fetch.returncode != 0:
                return False, f"rebase_onto target {rebase_target!r} is unavailable on origin"
            resolved_target = subprocess.run(
                ["git", "-C", repo_cwd, "rev-parse", "--verify",
                 f"origin/{rebase_target}^{{commit}}"],
                capture_output=True, text=True, timeout=30,
            )
            rebase_tip = resolved_target.stdout.strip()
            if resolved_target.returncode != 0 or not rebase_tip:
                return False, f"rebase_onto target origin/{rebase_target} is not resolvable"
            # #908: the floor is the target as it was at dispatch. main keeps
            # moving while the worker runs; a rebase onto the dispatch-time tip
            # is still valid after another PR merges. A recorded base that is
            # not on the target's history (e.g. the pre-rebase branch head) is
            # no floor, so fall back to the current tip.
            # A fix round's base is the PR branch head, which is not on the
            # target, so the dispatch-time target SHA recorded at dispatch is
            # the floor when it is still on the target's history.
            def _on_target(sha: str) -> bool:
                return bool(sha) and sha != rebase_tip and subprocess.run(
                    ["git", "-C", repo_cwd, "merge-base", "--is-ancestor", sha, rebase_tip],
                    capture_output=True, text=True, timeout=30,
                ).returncode == 0

            recorded_floor = str(context.get("rebase_onto_floor_sha") or "").strip()
            ancestor = rebase_tip
            if _on_target(recorded_floor):
                ancestor = recorded_floor
            elif _on_target(base):
                ancestor = base

        # Workers should report their full SHA, but a missing typed field must
        # not discard code that origin can prove was pushed.  Deriving only
        # from the reported branch's fetched origin ref keeps this a git proof,
        # never a trust decision over summary prose.
        fetch = git_fetch_origin(repo_cwd, branch)
        derived_commit = False
        if not commit:
            if fetch.returncode != 0:
                if unnamed_base_branch:
                    return False, unnamed_base_detail
                return False, "origin branch unavailable for commit derivation"
            origin_head = subprocess.run(
                ["git", "-C", repo_cwd, "rev-parse", "--verify",
                 f"origin/{branch}^{{commit}}"],
                capture_output=True, text=True, timeout=30,
            )
            commit = origin_head.stdout.strip()
            if origin_head.returncode != 0 or not commit:
                if unnamed_base_branch:
                    return False, unnamed_base_detail
                return False, "origin branch head is not resolvable for commit derivation"
            if unnamed_base_branch:
                # origin/main may have moved because someone else's PR merged.
                # Its head proves no artifact for a result that named no ref.
                if commit == base:
                    return False, (f"{MISSING_IMPLEMENT_REF_DETAIL}; task branch "
                                   f"{branch!r} is still at the dispatch base")
                return False, unnamed_base_detail
            # Persist the independently-derived full SHA so the accepted
            # handoff remains auditable through the normal result path.
            result.commit = commit
            derived_commit = True

        if commit == ancestor or (has_rebase_target and commit == rebase_tip):
            if has_rebase_target:
                return False, "reported commit is the rebase_onto target (no new artifact)"
            if named_no_ref and derived_commit and commit == base:
                return False, (f"{MISSING_IMPLEMENT_REF_DETAIL}; task branch "
                               f"{branch!r} is still at the dispatch base")
            return False, "reported commit is the dispatch base (no new artifact)"
        local_commit = subprocess.run(
            ["git", "-C", repo_cwd, "rev-parse", "--verify", f"{commit}^{{commit}}"],
            capture_output=True, text=True, timeout=30,
        )
        if local_commit.returncode != 0:
            return False, "reported commit is not locally resolvable"
        descends_from_base = subprocess.run(
            ["git", "-C", repo_cwd, "merge-base", "--is-ancestor", ancestor, commit],
            capture_output=True, text=True, timeout=30,
        )
        if descends_from_base.returncode != 0:
            if has_rebase_target:
                return False, "reported commit does not descend from the rebase_onto target"
            return False, "reported commit does not descend from the dispatch base"

        if fetch.returncode == 0:
            reachable = subprocess.run(
                ["git", "-C", repo_cwd, "merge-base", "--is-ancestor", commit,
                 f"origin/{branch}"],
                capture_output=True, text=True, timeout=30,
            )
            if reachable.returncode == 0:
                if derived_commit:
                    return True, "origin branch contains derived commit"
                return True, "origin branch contains reported commit"

        # A PR is an alternate durable handoff artifact: a branch may be
        # unavailable to the worker's remote configuration while GitHub still
        # has an open PR pinned to precisely this commit.  It is not a prose
        # bypass — both the PR number and its immutable head SHA must agree.
        pr_number = result.pr_number or context.get("pr_number")
        if isinstance(pr_number, bool):
            pr_number = None
        if pr_number is not None:
            view = subprocess.run(
                ["gh", "pr", "view", str(pr_number), "--json", "state,headRefOid"],
                cwd=repo_cwd, capture_output=True, text=True, timeout=30,
            )
            if view.returncode == 0:
                try:
                    pr = json.loads(view.stdout)
                    if pr.get("state") == "OPEN" and pr.get("headRefOid") == commit:
                        return True, f"open PR #{pr_number} pins reported commit"
                except (TypeError, ValueError):
                    pass
        return False, "reported commit is not reachable from origin or a linked open PR"
    except Exception as exc:  # git availability is evidence, not a bypass.
        return False, f"artifact verification unavailable: {type(exc).__name__}"


#: Declared completion contracts (#374; owner ruling alfred#51 c5776940407 §4).
#: The artifact a task must hand back depends on what it was asked to do: a
#: rebase rewrites history, so its commit cannot descend from the old dispatch
#: base; a read-only investigation must not commit at all. One commit rule for
#: every task rejected both structurally. `none` is deliberately absent — a
#: task with no artifact has nothing a gate can prove.
ARTIFACT_KIND_CONTEXT_KEY = "artifact_kind"
ARTIFACT_KINDS = ("commit", "rebase", "report", "review", DESIGN_ARTIFACT_KIND)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
#: A ref name git will not read as an option, a range or a path escape.
_SAFE_REF_RE = re.compile(r"^(?!-)(?!.*\.\.)[A-Za-z0-9._/-]+$")


def declared_artifact_kind(task: Optional[TaskRequest]) -> Optional[str]:
    """The contract the task declared, or None when it declared none.

    Returned verbatim — an unsupported value is still "declared", so the gate
    applies and refuses it rather than treating a typo as "no contract".
    """
    context = task.context if task is not None and isinstance(task.context, dict) else {}
    if ARTIFACT_KIND_CONTEXT_KEY not in context:
        return None
    return str(context.get(ARTIFACT_KIND_CONTEXT_KEY) or "").strip().lower()


def artifact_gate_applies(task: Optional[TaskRequest], result: TaskResult) -> bool:
    """Whether a completion must prove its artifact before it is accepted.

    * A declared contract is always checked, whatever the task_type.
    * An undeclared task keeps exactly the #353 rule: an implement task with a
      recorded dispatch base must prove a commit. This change adds contracts;
      it does not loosen the default for anyone who did not declare one.
    """
    if task is None or result.status != "completed":
        return False
    if declared_artifact_kind(task) is not None:
        return True
    context = task.context if isinstance(task.context, dict) else {}
    # #374 (main): a declared `rebase_onto` target is a dispatch base too.
    return task.task_type == "implement" and bool(
        context.get("worktree_base_sha") or context.get("reviewed_sha")
        or "rebase_onto" in context)


class SuccessorDeferred:
    """A gating lookup was unavailable; the caller must retain replay debt.

    Falsy and not a task id, so callers that test for a created successor
    still see none. Only an admitted conflict resolution produces it (#1328):
    there a transient GitHub miss must neither strand nor apply the cascade.
    The pipeline itself never mutates outbox leases: live callers reopen only
    an ``applied`` row, while replay callers release their own lease with an
    owner check.
    """
    __slots__ = ("reason", "stage")

    def __init__(self, reason: str, stage: str = ""):
        self.reason = reason
        self.stage = stage

    def __bool__(self) -> bool:
        return False

    def __repr__(self) -> str:
        return f"SuccessorDeferred({self.reason!r})"


def _is_admitted_resolution(task: Optional[TaskRequest]) -> bool:
    context = task.context if task is not None and isinstance(task.context, dict) else {}
    return "conflict_rebase_admission_id" in context


def is_admitted_resolution_review(queue, review_task: Optional[TaskRequest]) -> bool:
    """Whether ``review_task`` reviews an admitted conflict-rebase resolution."""
    if review_task is None or review_task.task_type != "review":
        return False
    ctx = review_task.context if isinstance(review_task.context, dict) else {}
    if "conflict_rebase_admission_id" in ctx:
        return True
    pinned = (ctx.get("reviewed_sha") or ctx.get("expected_head_sha")
              or ctx.get("head_sha"))
    return bool(queue.conflict_rebase_for_head(
        review_task.project, ctx.get("pr_number"), pinned))


def defer_live_outbox(queue, parent_task_id: str, stage: str, reason: str) -> bool:
    """Reopen a live applied outbox row for replay without touching active replay leases."""
    try:
        reopened = retry_on_sqlite_lock(queue.outbox_reopen_applied, parent_task_id)
        if reopened:
            retry_on_sqlite_lock(queue.record_exec_event, parent_task_id,
                                 "conflict_resolution_deferred", stage=stage, detail=reason)
        return reopened
    except Exception:
        logger.exception("%s: could not reopen live outbox %s after %s",
                         stage, parent_task_id, reason)
        return False


def _defer_successor(queue, parent_task_id: str, stage: str, reason: str) -> SuccessorDeferred:
    """Return a typed deferral so the caller/lease holder retains replay debt safely."""
    logger.warning("%s: %s deferred for replay: %s", stage, parent_task_id, reason)
    return SuccessorDeferred(reason, stage=stage)


def check_task_artifact(
    task: TaskRequest, result: TaskResult, *, repo_cwd: str,
    commit_verifier=None, queue: Optional[TaskQueue] = None,
) -> tuple[bool | None, str]:
    """``verify_task_artifact`` that keeps "unknown" for admitted resolutions.

    None means the evidence was unavailable, not refuted. The transport then
    stores the completed report unverified and the cascade stays pending until
    replay verifies it. Every other contract stays fail-closed.
    """
    if declared_artifact_kind(task) == "rebase" and _is_admitted_resolution(task):
        return check_rebase_artifact(task, result, repo_cwd=repo_cwd, queue=queue)
    return verify_task_artifact(task, result, repo_cwd=repo_cwd,
                                commit_verifier=commit_verifier, queue=queue)


def verify_task_artifact(
    task: TaskRequest, result: TaskResult, *, repo_cwd: str,
    commit_verifier=None, queue: Optional[TaskQueue] = None,
) -> tuple[bool, str]:
    """Check a completion against its declared contract (#374). Fail-closed.

    ``commit_verifier`` is the #353 check; callers pass the name they imported
    so the commit contract stays the one existing function, unchanged.
    """
    kind = declared_artifact_kind(task)
    if kind is None:            # undeclared → the #353 default; "" is declared, and refused
        kind = "commit"
    if kind == "commit":
        return (commit_verifier or verify_implement_artifact)(task, result, repo_cwd=repo_cwd)
    if kind == "rebase":
        return verify_rebase_artifact(task, result, repo_cwd=repo_cwd, queue=queue)
    if kind == "report":
        return verify_report_artifact(task, result, repo_cwd=repo_cwd)
    if kind == "review":
        return verify_review_artifact(task, result)
    if kind == DESIGN_ARTIFACT_KIND:
        return verify_design_artifact(task, result)
    return False, (f"unsupported artifact_kind {kind!r}; declare one of "
                   f"{', '.join(ARTIFACT_KINDS)}")


def _git(repo_cwd: str, *args: str, timeout: int = 30) -> subprocess.CompletedProcess:
    command = ["git", "-C", repo_cwd, *args]
    if args and args[0] == "fetch":
        command = ["git", "-C", repo_cwd, "-c", "gc.auto=0", "-c",
                   "maintenance.auto=false", *args]
        timeout = git_fetch_timeout_s()
    return subprocess.run(command,
                          capture_output=True, text=True, timeout=timeout)


def _patch_ids(repo_cwd: str, rev_range: str) -> Optional[list]:
    """Stable patch-ids of every commit in ``rev_range``, oldest first.

    ``None`` if git cannot say. An empty commit has no patch-id, so it shows
    up as a *missing* id — which is exactly how the equivalence check below
    notices one being added or a real one being dropped.
    """
    revs = _git(repo_cwd, "rev-list", "--reverse", "--no-merges", rev_range)
    if revs.returncode != 0:
        return None
    ids = []
    for sha in revs.stdout.split():
        show = _git(repo_cwd, "show", "--format=", sha)
        if show.returncode != 0:
            return None
        pid = subprocess.run(["git", "-C", repo_cwd, "patch-id", "--stable"],
                             input=show.stdout, capture_output=True, text=True, timeout=30)
        if pid.returncode != 0:
            return None
        ids.append(pid.stdout.split()[0] if pid.stdout.strip() else None)
    return ids


def _diff_patch_id(repo_cwd: str, old: str, new: str) -> Optional[str]:
    """Stable patch-id of the whole change ``old..new`` (None if empty/unknown)."""
    diff = _git(repo_cwd, "diff", old, new)
    if diff.returncode != 0 or not diff.stdout.strip():
        return None
    pid = subprocess.run(["git", "-C", repo_cwd, "patch-id", "--stable"],
                         input=diff.stdout, capture_output=True, text=True, timeout=30)
    return pid.stdout.split()[0] if pid.returncode == 0 and pid.stdout.strip() else None


def _resolution_candidate(repo_cwd, source, onto, commit):
    """Reproduce the squash independently and compare every clean index entry.

    Git cannot prove semantic equivalence inside an unmerged file. Only a
    candidate for independent review may differ there, never on clean paths.
    """
    from agent_crew.script_tester import Checkout, squash_conflicts

    with Checkout(repo_cwd, onto) as checkout:
        conflicts = set(squash_conflicts(checkout, source))
        if not conflicts:
            return False, "could not reproduce the admitted squash conflict"
        diff = _git(checkout, "diff", "--cached", "--name-only", "--no-renames", "-z", commit)
        if diff.returncode:
            return None, "clean squash comparison unavailable"
        if set(diff.stdout.split("\0")) - {""} - conflicts:
            return False, "resolution differs from the clean squash outside conflicted paths"
    changed = _git(repo_cwd, "diff", "--quiet", onto, commit).returncode
    if changed not in (0, 1):
        return None, "resolution diff unavailable"
    if not changed:
        return False, "resolution has no verifiable change from the new base"
    return True, (f"conflict resolution candidate {commit} on {onto} for {source}, "
                  f"{len(conflicts)} conflicted paths require independent review")


def _resolution_admission(queue, task):
    """Recheck the original scope at verification and every cascade boundary."""
    ctx = task.context
    admission = queue and queue.conflict_rebase_admission(
        task.task_id, ctx.get("conflict_rebase_admission_id"))
    if (admission and task.task_type == "implement" and task.branch == admission["branch"]
            and task.project == admission["project"] and ctx.get("repo") == admission["repo"]
            and ctx.get("pr_number") == admission["pr_number"]
            and ctx.get("auto_rebase_of") == ctx.get("prev_task_id") == admission["test_task_id"]
            and ctx.get("rebase_source_sha") == ctx.get("admission_head_sha") == admission["head_sha"]
            and ctx.get("rebase_onto_sha") == admission["base_sha"]
            and ctx.get("rebase_onto") == admission["base_branch"]
            and ctx.get("artifact_kind") == "rebase"):
        return admission
    return None


def verified_artifact(task: TaskRequest, result: TaskResult, detail: str) -> dict:
    """Bind the clean-index proof to the admission and the verified push."""
    artifact = {"kind": declared_artifact_kind(task) or "commit", "detail": detail}
    if artifact["kind"] == "rebase" and "conflict_rebase_admission_id" in task.context:
        artifact.update(commit=result.commit,
                        conflict_rebase_admission_id=task.context["conflict_rebase_admission_id"])
    return artifact


def verify_rebase_artifact(
    task: TaskRequest, result: TaskResult, *, repo_cwd: str, queue: Optional[TaskQueue] = None,
) -> tuple[bool, str]:
    """Live submissions fail closed even when a check is unavailable."""
    ok, detail = check_rebase_artifact(task, result, repo_cwd=repo_cwd, queue=queue)
    return bool(ok), detail


def check_rebase_artifact(
    task: TaskRequest, result: TaskResult, *, repo_cwd: str, queue: TaskQueue | None = None,
) -> tuple[bool | None, str]:
    """Check target ancestry and the pushed artifact for both rebase contracts.

    Return None for unavailable evidence so a leased replay can retry.

    A conflict auto-rebase (#1342) must name the exact new PR head. Its
    independent reviewer checks the resolution, which can change patch IDs.
    For manual rebases location alone is not proof (#374): any new commit on
    top of main passes "descends from origin/main and is pushed", including
    a force-push that threw the dispatched feature away. So:

    * the dispatched head — ``context.rebase_source_sha`` if the coordinator
      pinned one, else ``worktree_base_sha``, which dispatch records as the
      branch head it handed out — defines the change: its commits since it
      forked from the target;
    * the submitted commit must be pushed on ``origin/<branch>``, descend from
      ``origin/<rebase_onto>`` at or after the dispatch-time floor
      (``context.rebase_onto_sha``, #908), and add commits of its own;
    * and those commits must be patch-equivalent to the dispatched ones, one
      for one (``git patch-id --stable``), or — for a squash — the whole
      change must be. An added empty commit or a dropped one breaks the
      one-for-one match; a changed or unrelated diff breaks both.
    #1328 admits changed conflict hunks for independent review only with
    the queue's original admission and a reproduced conflict. Ordinary
    rebases still require patch equivalence.
    """
    context = task.context if isinstance(task.context, dict) else {}
    target = str(context.get("rebase_onto") or "").strip()
    branch = (result.branch or task.branch or "").strip()
    commit = (result.commit or "").strip()
    source = str(context.get("rebase_source_sha") or context.get("worktree_base_sha")
                 or "").strip()
    if not repo_cwd:
        return None, "artifact repository unavailable"
    if not target:
        return False, "rebase contract requires context.rebase_onto"
    if not branch:
        return False, "rebase contract requires the rebased branch"
    if not (_SAFE_REF_RE.match(target) and _SAFE_REF_RE.match(branch)):
        return False, "rebase target or branch is not a plain ref name"
    if branch == target:
        return False, "rebased branch is the rebase target"
    auto = bool(context.get("auto_rebase_of"))
    if auto and branch != task.branch:
        return False, "auto-rebase must update the dispatched PR branch"
    try:
        admission = None
        if "conflict_rebase_admission_id" in context:
            admission = _resolution_admission(queue, task)
            if (not admission or not commit or result.task_id != task.task_id
                    or result.branch != task.branch or result.pr_number != admission["pr_number"]):
                return False, "resolution does not match its conflict rebase admission"
        if _git(repo_cwd, "fetch", "origin", git_fetch_refspec(target), "--quiet").returncode != 0:
            return None, f"rebase target origin/{target} unavailable"
        # Fetching the branch first is what #374's second case lacked: after a
        # force-push the new head is not local until it is fetched.
        if _git(repo_cwd, "fetch", "origin", git_fetch_refspec(branch), "--quiet").returncode != 0:
            return None, f"rebased branch origin/{branch} is not pushed"
        head = _git(repo_cwd, "rev-parse", "--verify", f"origin/{branch}^{{commit}}")
        tip = _git(repo_cwd, "rev-parse", "--verify", f"origin/{target}^{{commit}}")
        if head.returncode != 0 or tip.returncode != 0:
            return None, "rebase refs are not resolvable after fetch"
        head_sha, tip_sha = head.stdout.strip(), tip.stdout.strip()
        if admission:
            from agent_crew.github import PR_HEAD_UNAVAILABLE, pr_head_sha
            from agent_crew.script_tester import pr_base_branch
            repo = admission["repo"]
            if commit != head_sha:
                return False, "resolution must be the exact pushed branch head"
            live = pr_head_sha(result.pr_number, repo=repo)
            if not live:
                return None, PR_HEAD_UNAVAILABLE
            if live != commit:
                return False, "resolution must be the exact pushed PR head"
            base = pr_base_branch(result.pr_number, repo=repo)
            if not base:
                return None, "PR base unavailable"
            if base != target:
                return False, "resolution must use the admitted PR target"
        else:
            # Only publish an inferred SHA on success. On rejection a remote
            # observation alone must never authorize rolling back someone else's push.
            commit = commit or head_sha
            if auto and commit != head_sha:
                return False, "auto-rebase commit is not the pushed PR head"
        if _git(repo_cwd, "rev-parse", "--verify", f"{commit}^{{commit}}").returncode != 0:
            return None, "reported commit is not resolvable after fetching the pushed branch"

        def ancestor(older, newer):
            rc = _git(repo_cwd, "merge-base", "--is-ancestor", older, newer).returncode
            if rc not in (0, 1) and admission:
                raise RuntimeError("ancestry unavailable")
            return rc == 0

        if commit != head_sha and not ancestor(commit, head_sha):
            return False, f"reported commit is not on the pushed branch origin/{branch}"
        if source and commit == source:
            return False, "reported commit is the dispatch base (nothing was rewritten)"
        # #908: the floor is the target as it was at dispatch, not the tip now.
        # Other PRs merge while the worker runs. A pinned floor counts only if
        # it is on origin/<target>'s history; otherwise the current tip is it.
        floor = tip_sha
        for pinned in (context.get("rebase_onto_sha"), context.get("worktree_base_sha")):
            pinned = str(pinned or "").strip()
            if pinned and ancestor(pinned, tip_sha):
                floor = pinned
                break
        if admission and floor != admission["base_sha"]:
            return False, "admitted conflict floor is absent from the target history"
        # The change sits on whichever target commit the worker rebased onto:
        # where it leaves origin/<target>, which must be at or after the floor.
        onto = _git(repo_cwd, "merge-base", commit, tip_sha)
        if onto.returncode not in (0, 1):
            return None, "target merge base unavailable"
        onto_sha = onto.stdout.strip() if onto.returncode == 0 else ""
        if commit == tip_sha:
            return False, f"reported commit is the origin/{target} tip (no artifact)"
        if commit in (floor, onto_sha):
            return False, f"reported commit is on origin/{target} (no artifact)"
        if not onto_sha or not ancestor(floor, onto_sha):
            return False, f"reported commit does not descend from origin/{target}"

        if not source:
            return False, "rebase contract requires the dispatched head (worktree_base_sha)"
        if auto and not admission:
            result.commit = commit
            return True, (f"rebased onto origin/{target} ({onto_sha[:12]}); "
                          f"pushed {commit} to origin/{branch} for independent review")

        # Manual rebases still need #374's same-content proof.
        if _git(repo_cwd, "rev-parse", "--verify", f"{source}^{{commit}}").returncode != 0:
            return None, "dispatched head is not resolvable; cannot prove the same content"
        fork = _git(repo_cwd, "merge-base", source, onto_sha)
        if fork.returncode not in (0, 1):
            return None, "source merge base unavailable"
        if fork.returncode != 0 or not fork.stdout.strip():
            return False, f"dispatched head shares no history with origin/{target}"
        fork_sha = fork.stdout.strip()
        before = _patch_ids(repo_cwd, f"{fork_sha}..{source}")
        after = _patch_ids(repo_cwd, f"{onto_sha}..{commit}")
        if before is None or after is None:
            return None, "patch-ids unavailable; cannot prove the same content"
        if not before or all(p is None for p in before):
            return False, f"dispatched head has no changes beyond origin/{target} to rebase"
        if not after or None in after:
            return False, "rebased range is empty or contains an empty commit"
        # Stable patch IDs discard whitespace, including inside string
        # literals. Neither equivalence shortcut proves clean paths unchanged.
        if admission:
            return _resolution_candidate(repo_cwd, source, onto_sha, commit)
        if after == [p for p in before if p is not None]:
            result.commit = commit
            return True, (f"rebased {len(after)} commit(s) onto origin/{target} ({onto_sha[:12]}), "
                          f"patch-equivalent to dispatched {source[:12]}; pushed to origin/{branch}")
        whole_before = _diff_patch_id(repo_cwd, fork_sha, source)
        whole_after = _diff_patch_id(repo_cwd, onto_sha, commit)
        if whole_before and whole_before == whole_after and len(after) < len(before):
            result.commit = commit
            return True, (f"squashed {len(before)}→{len(after)} commit(s) onto origin/{target}; "
                          f"same total change as dispatched {source[:12]}")
        return False, "rebased commits are not patch-equivalent to the dispatched change"
    except Exception as exc:  # git availability is evidence, not a bypass.
        return None, f"artifact verification unavailable: {type(exc).__name__}"


class RebaseRestoreError(RuntimeError):
    """The original PR head could not safely be restored. Keep the result uncommitted."""


def rebase_restore_before_commit(
    queue: TaskQueue, task: Optional[TaskRequest], result: TaskResult, *, repo_cwd: str,
) -> Optional[ResultBeforeCommit]:
    """Prepare a rollback outside the write lock, push only after result admission.

    A late, refused or replayed result must never roll back another worker's
    head. Pin the lease to the worker's commit, including when the worker
    omitted the SHA but left it checked out in its dispatched worktree.
    """
    if (task is None or declared_artifact_kind(task) != "rebase" or task.task_type != "implement"
            or result.status not in ("failed", "needs_human")
            or task.status not in ("pending", "in_progress")):
        return None
    ctx = task.context
    if "conflict_rebase_admission_id" in ctx and not _resolution_admission(queue, task):
        # Never push a tampered/unverified admission source as a rollback target.
        return None
    branch = task.branch or ""
    if ("conflict_rebase_admission_id" in ctx and result.branch and result.branch != branch
            and isinstance(result.error_info, dict)
            and result.error_info.get("reason") == "no_artifact"):
        return None
    source = str(ctx.get("rebase_source_sha") or ctx.get("worktree_base_sha") or "").strip()
    if (not _SAFE_REF_RE.fullmatch(branch) or branch == str(ctx.get("rebase_onto") or "").strip()
            or not re.fullmatch(r"[0-9a-f]{40}", source)):
        raise RebaseRestoreError("cannot safely identify the dispatched rebase branch and source")
    worktree = (queue.get_attribution(task.task_id) or {}).get("worktree_path")
    cwd = worktree or repo_cwd
    if not cwd:
        raise RebaseRestoreError("rebase repository unavailable")
    ref = f"refs/heads/{branch}"
    try:
        remote = _git(cwd, "ls-remote", "--exit-code", "--refs", "origin", ref)
        head, _, name = remote.stdout.strip().partition("\t")
        if remote.returncode or name != ref or not re.fullmatch(r"[0-9a-f]{40}", head):
            raise RebaseRestoreError(f"cannot verify origin/{branch} before ending rebase")
        if head == source:
            return None
        expected = result.commit or _git(cwd, "rev-parse", "--verify", "HEAD").stdout.strip()
        if expected.lower() != head or (result.branch and result.branch != branch):
            raise RebaseRestoreError(f"origin/{branch} differs from the worker head; refusing restore")
    except (OSError, subprocess.SubprocessError) as exc:
        raise RebaseRestoreError("rebase head lookup failed") from exc

    def restore(conn, _gate, _now):
        if queue._runtime_state_in_txn(conn) != "ACTIVE":
            raise RebaseRestoreError("runtime stopped; rebase restore pending")
        queue.patch_context_in_txn(conn, task.task_id, {"rebase_restored_from": head})
        try:
            pushed = _git(cwd, "push", f"--force-with-lease={ref}:{head}",
                          "origin", f"{source}:{ref}", timeout=8)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RebaseRestoreError("rebase restore push failed") from exc
        if pushed.returncode:
            raise RebaseRestoreError(f"lease-protected restore of origin/{branch} to {source} failed")

    return restore


def verify_report_artifact(
    task: TaskRequest, result: TaskResult, *, repo_cwd: str,
) -> tuple[bool, str]:
    """A report is proven by content the server can hash, not by prose.

    ``result.artifact`` must carry ``sha256`` and either ``body`` (inline) or
    ``path`` (read at the reported commit from git, never from the
    filesystem). The content must be non-empty, match its hash, and match
    ``context.report_format`` (``text`` default, ``markdown``, ``json``).
    """
    context = task.context if isinstance(task.context, dict) else {}
    artifact = result.artifact if isinstance(result.artifact, dict) else None
    if artifact is None:
        return False, "report contract requires result.artifact {body|path, sha256}"
    sha = str(artifact.get("sha256") or "").strip().lower()
    if not _SHA256_RE.match(sha):
        return False, "report artifact requires a 64-hex sha256"
    body = artifact.get("body")
    path = str(artifact.get("path") or "").strip()
    if isinstance(body, str) and body:
        content, source = body, "inline body"
    elif path:
        commit = (result.commit or "").strip()
        branch = (result.branch or task.branch or "").strip()
        if not commit:
            return False, "report path requires the commit it was written at"
        if path.startswith("/") or ".." in path.split("/"):
            return False, "report path must be repository-relative"
        if not repo_cwd:
            return False, "artifact repository unavailable"
        try:
            if branch and _SAFE_REF_RE.match(branch):
                _git(repo_cwd, "fetch", "origin", git_fetch_refspec(branch), "--quiet")
            shown = _git(repo_cwd, "show", f"{commit}:{path}")
        except Exception as exc:
            return False, f"artifact verification unavailable: {type(exc).__name__}"
        if shown.returncode != 0:
            return False, f"report path {path!r} is not present at the reported commit"
        content, source = shown.stdout, f"{path}@{commit[:12]}"
    else:
        return False, "report artifact requires a non-empty body or a path"
    if not content.strip():
        return False, "report is empty"
    if "\x00" in content:
        return False, "report is not text"
    fmt = str(context.get("report_format") or "text").strip().lower()
    if fmt == "markdown":
        if not any(line.lstrip().startswith("#") for line in content.splitlines()):
            return False, "markdown report has no heading"
    elif fmt == "json":
        try:
            json.loads(content)
        except ValueError:
            return False, "json report does not parse"
    elif fmt != "text":
        return False, f"unsupported report_format {fmt!r}"
    if hashlib.sha256(content.encode("utf-8")).hexdigest() != sha:
        return False, "report sha256 does not match its content"
    return True, f"report {len(content)} chars sha256={sha} ({source})"


def verify_design_artifact(task: TaskRequest, result: TaskResult) -> tuple[bool, str]:
    """Require a PR design binding and independent evidence of the reviewed head."""
    if task.task_type != "review":
        return False, "design:review_required"
    context = task.context if isinstance(task.context, dict) else {}
    # HTTP admits design_binding directly. ChatGPT freezes it inside scope,
    # after which mutable context must never substitute for a missing binding.
    frozen = context.get(TaskQueue.FROZEN_REQUEST_KEY)
    if TaskQueue.FROZEN_REQUEST_KEY in context:
        if not isinstance(frozen, dict) or frozen.get("kind") != DESIGN_ARTIFACT_KIND:
            return False, "design:kind_mismatch"
        scope = frozen.get("scope")
        binding = scope.get("design_binding") if isinstance(scope, dict) else None
    else:
        binding = context.get("design_binding")
    if (not isinstance(binding, dict) or binding.get("kind") != "pr"
            or type(binding.get("pr_number")) is not int):
        return False, "design:binding_required"

    pr = binding["pr_number"]
    numbers = [n for n in (task.pr_number, result.pr_number) if n is not None]
    requested = context.get("pr_number")
    if requested is not None:
        numbers.append(normalize_pr_number(requested) if isinstance(requested, str) else requested)
    if frozen is not None:
        numbers.append(frozen.get("pr_number"))
    if pr <= 0 or any(type(n) is not int or n != pr for n in numbers):
        return False, "design:pr_mismatch"

    head = binding.get("head_sha")
    if not isinstance(head, str) or not re.fullmatch(r"[0-9a-f]{40}", head):
        return False, "design:head_required"
    reviewed = context.get("reviewed_sha")
    if frozen is None and not reviewed and not result.commit:
        return False, "design:head_required"
    if ((frozen is not None and frozen.get("sha") != head)
            or (reviewed is not None and reviewed != head)
            or (result.commit and result.commit != head)):
        return False, "design:head_mismatch"
    return verify_review_artifact(task, result)


def verify_review_artifact(task: TaskRequest, result: TaskResult) -> tuple[bool, str]:
    """A review is proven by a verdict bound to a PR.

    request_changes must say what to change, or the fix cascade has nothing
    to act on — that is the empty review the gate exists to catch.
    """
    context = task.context if isinstance(task.context, dict) else {}
    if result.verdict not in ("approve", "request_changes"):
        return False, "review contract requires verdict approve or request_changes"
    if result.pr_number is None and context.get("pr_number") in (None, "", False):
        return False, "review contract requires the reviewed pr_number"
    if result.verdict == "request_changes" and not [f for f in result.findings if str(f).strip()]:
        return False, "request_changes review has no findings"
    return True, f"review verdict {result.verdict}"


#: T5, ADR §11.1 row 10 / fixture CXC-6a.
DISPATCH_BASE_ABSENT_DETAIL = (
    "dispatch base absent: this implement task declares no artifact contract "
    "and carries no worktree_base_sha or reviewed_sha, so its completion "
    "cannot be verified")


def dispatch_base_absent_hold(task: Optional[TaskRequest], result: TaskResult) -> Optional[str]:
    """The T5 "dispatch base absent" rule, shared by HTTP and MCP (#887).

    Returns the hold detail when the result must be held, else ``None``. An
    implement completion with no declared contract and no dispatch base has
    nothing to be checked against: a FAIL, never a pass. Held only under the
    project's enforce mode; under shadow/off it is logged and the result stands.
    """
    context = task.context if task is not None and isinstance(task.context, dict) else {}
    if (task is None or task.task_type != "implement" or result.status != "completed"
            or declared_artifact_kind(task) is not None
            or context.get("worktree_base_sha") or context.get("reviewed_sha")
            or "rebase_onto" in context):
        return None
    if _cea_callsites.enforcing(project=getattr(task, "project", None) or None):
        logger.warning("artifact gate FAILED for %s — %s", task.task_id,
                       DISPATCH_BASE_ABSENT_DETAIL)
        return DISPATCH_BASE_ABSENT_DETAIL
    logger.info("artifact gate would FAIL under enforce for %s — %s (shadow: result stands)",
                task.task_id, DISPATCH_BASE_ABSENT_DETAIL)
    return None


def no_artifact_result(result: TaskResult, detail: str) -> TaskResult:
    """Preserve the worker report while making the absent artifact terminal.

    ⛔``executor_binding`` rides along. This rebuilds the result field by field
      instead of :func:`dataclasses.replace`, so every field it forgets is a
      field the held result loses — and the nonce is the one the P2 RESULT gate
      needs. Dropping it made ``/result`` answer 409 ``NONCE_MISSING`` under
      enforcement, so the held row was never written and the artifact finding
      the gate had just made was thrown away with it. Invisible until step 4i,
      because until then RESULT read the process-wide mode and the projects
      that enforce this gate were enforcing it alone.
    """
    return TaskResult(
        task_id=result.task_id, status="failed",
        summary=f"[no_artifact] {detail}; worker summary: {result.summary}",
        verdict=result.verdict, findings=result.findings, pr_number=result.pr_number,
        branch=result.branch, commit=result.commit,
        error_info={"reason": "no_artifact", "detail": detail}, artifact=result.artifact,
        executor_binding=result.executor_binding,
    )


#: The spelling normaliser lives on the protocol type, because FastAPI has to
#: apply it at the boundary — a helper only this module could reach was one a
#: 422 fired before (review of PR #270). Aliased rather than re-implemented so
#: the endpoint and the cross-check can never drift apart on what "#268" means.
_as_pr_number = normalize_pr_number


def pr_number_mismatch(reported, requested) -> Optional[tuple]:
    """``(requested, reported)`` when the two name different PRs, else ``None``.

    #268 / alpha_engine#5288: a reviewer read PR #N+1, reviewed it honestly, and
    reported `pr_number=N+1` for a task dispatched against PR #N. `submit_result`
    resolved the pair with ``result.pr_number or ctx["pr_number"]`` — the
    result won outright, so the one moment the server could have caught the
    misread produced no signal at all.

    ⛔Silence on either side is *not* disagreement, and this is the load-bearing
      case: an implement task is dispatched with no PR and its result reports
      the PR it just opened. Requiring both sides would hold the most common
      hop in the crew. We only claim a mismatch when both sides actually named
      a PR and named different ones — an unparseable value means we could not
      cross-check, not that we found a conflict.
    """
    a = _as_pr_number(requested)
    b = _as_pr_number(reported)
    if a is None or b is None:
        return None
    return None if a == b else (a, b)


def hold_mismatched_pr_result(task_id: str, result: TaskResult,
                              ctx: Optional[dict]) -> tuple:
    """``(result, mismatch)`` — swap in a held result when the PRs disagree.

    The result is **stored, never rejected**. A 4xx would leave the row to time
    out and throw away the agent's own account of what it read — which is the
    single most useful artifact for diagnosing the misread. What stops is the
    cascade, not the audit trail: the caller sees a non-``None`` mismatch and
    skips the GitHub comment, the fix, the test and the merge.

    The status becomes ``needs_human`` for every reported status, `failed`
    included — rerouting a failure whose result named the wrong PR just spends
    another agent on the same confusion.
    """
    mismatch = pr_number_mismatch(result.pr_number,
                                  (ctx or {}).get("pr_number") if isinstance(ctx, dict) else None)
    if mismatch is None:
        return (result, None)
    requested, reported = mismatch
    logger.error(
        f"{PR_MISMATCH_MARKER}: task {task_id} was dispatched for PR #{requested} "
        f"but its result reports PR #{reported}. Holding the result for a human "
        f"and stopping the cascade — no comment, no fix, no test, no merge (#268). "
        f"requested_pr=#{requested} reported_pr=#{reported} "
        f"reported_status={result.status!r}"
    )
    note = (
        f"{PR_MISMATCH_MARKER}: this task was dispatched for PR #{requested}, "
        f"but the result reports PR #{reported}. The reported status was "
        f"{result.status!r}; held for a human because the two disagree and the "
        f"server cannot tell which PR the findings below are about (#268)."
    )
    return (
        replace(result, status="needs_human",
                summary=f"{note}\n\n{result.summary or ''}".rstrip()),
        mismatch,
    )


def pr_is_actionable(pr_number, *, pr_state_fn=None, repo: str = "",
                     repo_cwd: str = "") -> tuple:
    """``(actionable, state)`` — may the cascade still create work for this PR?

    A round budget bounds ONE lineage; it does not make the work useful. #250
    caught the difference: PR #241 merged at 01:42Z and the cascade kept
    completing reviews and posting "a human needs to decide" for another 13.8
    hours. Nothing produced after the merge could reach the artifact, but it
    still burned provider invocations and polluted the review-outcome metrics.

    Three answers, and the third is the one that needs stating:

      * no `pr_number` — actionable. A task can legitimately precede its PR
        (the first implement → review hop), and "no PR" is not "terminal PR".
      * `open` — actionable, unchanged behaviour.
      * `merged`/`closed`/**`unknown`** — not actionable.

    ⛔`unknown` blocks NEW work on purpose. When GitHub cannot be reached we do
      not know whether the PR is terminal, and #250 asks for deferral over
      speculative work in exactly that case: a skipped cascade is recoverable
      (the result is still persisted, and a human or a later task can resume
      it), whereas work spawned against a merged PR is unrecoverable spend. The
      asymmetry is the whole argument — this is not a general fail-closed rule.
    """
    if not pr_number:
        return (True, "no_pr")
    if pr_state_fn is None and not repo and not repo_cwd:
        logger.warning(
            f"pr_is_actionable: no repo identity for PR #{pr_number} (no explicit repo, "
            f"no worktree) — treating as unknown rather than inferring from process cwd"
        )
        return (False, "unknown")
    try:
        if pr_state_fn is not None:
            state = pr_state_fn(int(pr_number))
        else:
            from agent_crew.github import pr_state as _pr_state

            state = _pr_state(int(pr_number), repo=repo or None, cwd=repo_cwd or None)
    except Exception as e:  # noqa: BLE001 — a lookup never breaks a cascade
        logger.warning(f"pr_is_actionable: lookup failed for PR #{pr_number}: {e}")
        return (False, "unknown")
    if isinstance(state, dict):
        return (state.get("state") == "open", state)
    return (state == "open", state or "unknown")


def _skip_terminal_pr(queue, what: str, task_id: str, pr_number, *, pr_state_fn=None,
                      repo: str = "", repo_cwd: str = "") -> Optional[str]:
    """Shared guard for the cascade entry points.

    Returns the blocking state, or ``None`` when the cascade may proceed.
    """
    actionable, state = pr_is_actionable(pr_number, pr_state_fn=pr_state_fn,
                                         repo=repo, repo_cwd=repo_cwd)
    closer = None
    if isinstance(state, dict):
        closer = state.get("closed_by") or state.get("closedBy")
        state = state.get("state") or "unknown"
    if actionable:
        return None
    if state == "closed":
        stage = what.removeprefix("auto_enqueue_")
        reason = f"cascade_stopped: pr_closed pr={pr_number} stage={stage}"
        if not closer and pr_state_fn is None:
            from agent_crew.github import get_pr_closure_actor
            closer = get_pr_closure_actor(int(pr_number), repo=repo or None, cwd=repo_cwd or None)
        detail = {"cascade_stopped": reason}
        if closer:
            detail["pr_closed_by"] = closer
        queue.mark_needs_human(task_id, reason, detail)
        logger.warning("%s: PR #%s is closed — %s (task=%s, closed_by=%s)",
                       what, pr_number, reason, task_id, closer or "unknown")
        return state
    if state == "unknown":
        # ⛔Louder than the terminal case, deliberately. "The PR is merged" is a
        #   correct, permanent stop; "we could not ask GitHub" is a stop that
        #   nothing retries, so it must be visible rather than look like normal
        #   cascade completion. #250 asks for deferral here, not for silence.
        logger.warning(
            f"{what}: could not determine the state of PR #{pr_number} — deferring "
            f"follow-up work for {task_id} rather than spending it on a "
            f"possibly-terminal PR. The task result is recorded; re-run the cascade "
            f"once GitHub is reachable (#250)."
        )
    else:
        logger.info(
            f"{what}: PR #{pr_number} is {state} — not creating follow-up work for "
            f"{task_id}. The task result is still recorded; only the cascade stops (#250)."
        )
    return state


def review_is_current(review_ctx: dict, pr_number, *, head_sha_fn=None,
                      repo: str = "", repo_cwd: str = "") -> tuple:
    """``(current, reason)`` — is this review's finding still about the PR head?

    A review examines a commit. By the time its result comes back, someone may
    have pushed — including the very fix the finding asks for. #253 measured
    this on PR #251: of seven review rounds, five produced fix tasks for work
    that already existed, each costing a reviewer and an implementer invocation
    to conclude "does not reproduce".

    ⛔The round cap cannot catch it. `AGENT_CREW_REVIEW_FIX_MAX_ROUNDS` counts
      rounds within ONE lineage, and every new review starts a fresh lineage at
      round 1 — two of those duplicates arrived labelled `3/3`, a spent budget,
      while the next review opened a new one. Only comparing the reviewed
      commit against the current head closes it.

    Three answers:

      * no `reviewed_sha` recorded — treated as current. Older tasks and
        producers that never went through worktree prep have none, and refusing
        to act on every one of them would break the pipeline to fix a subset;
      * head matches, or cannot be distinguished — see below;
      * head has moved — stale, and no work is created.
    """
    status, _head, why = review_head_status(
        review_ctx, pr_number, head_sha_fn=head_sha_fn, repo=repo, repo_cwd=repo_cwd)
    return (status in ("current", "unpinned"), why)


#: What a review's pin is, relative to the PR's live head.
#:
#: ``unpinned``  no pin or no PR to compare against — not staleness
#: ``current``   the pin IS the head
#: ``stale``     the head has moved since the review was prepared
#: ``unknown``   the head could not be read — never assumed to be either
ReviewHeadStatus = str


def review_head_status(
    review_ctx: dict | None,
    pr_number,
    *,
    head_sha_fn=None,
    repo: str = "",
    repo_cwd: str = "",
) -> tuple[str, str, str]:
    """Where a review sits relative to its PR's current head (#304).

    Returns ``(status, current_head, why)``. ``current_head`` is ``""`` unless
    the lookup actually produced one — a caller that wants to requeue against
    the new head needs to know it, and must not have to ask twice.

    ⛔One primitive, two call sites. :func:`review_is_current` gates the FIX
      CASCADE and is built on this; :func:`review_publication_decision` gates
      the VERDICT. #304 happened in the gap between them: the cascade gate
      existed and worked, and the verdict was published before anything
      consulted it. Two independent comparisons would drift, and the drift
      would be invisible until one of them published a verdict the other would
      have stopped.

    ⛔``unknown`` is a state, not a synonym for ``current``. Publishing a
      verdict because a head lookup failed is the same error as publishing one
      against a head that moved.
    """
    reviewed = (review_ctx or {}).get("reviewed_sha") or ""
    if not reviewed:
        return ("unpinned", "", "no reviewed_sha recorded")
    if not pr_number:
        return ("unpinned", "", "no pr_number to compare against")

    # ⛔The repository must be named, not inferred from the process's working
    #   directory. The server runs in the instance directory, which belongs to
    #   a DIFFERENT repository — an implicit repository lookup there answers a different slug, so
    #   the head lookup asks the wrong repo about this PR number and returns
    #   nothing (review of PR #255). Same root cause as the reviewer-branch
    #   resolution fixed in PR #251: `gh` inheriting a cwd nobody chose.
    repo = repo or (review_ctx or {}).get("repo") or ""
    if head_sha_fn is None and not repo and not repo_cwd:
        logger.warning(
            f"review_head_status: no repo known for PR #{pr_number} (review context "
            f"has no 'repo' and no worktree was supplied) — cannot compare the "
            f"reviewed commit. Fix the task context or pass repo_cwd."
        )
        return ("unknown", "", "no repo to compare against — cannot verify")
    try:
        if head_sha_fn is not None:
            head = head_sha_fn(int(pr_number)) or ""
        else:
            from agent_crew.github import pr_head_sha

            head = pr_head_sha(int(pr_number), repo=repo or None,
                               cwd=repo_cwd or None) or ""
    except Exception as e:  # noqa: BLE001 — a lookup never breaks a cascade
        logger.warning(f"review_head_status: head lookup failed for PR #{pr_number}: {e}")
        return ("unknown", "", "current head unknown")
    if not head:
        # ⛔Defer rather than guess, the same rule the terminal-PR gate uses: a
        #   skipped cascade is recoverable, and so is an unpublished verdict —
        #   the result itself is still recorded either way.
        return ("unknown", "", "current head unknown")
    if head == reviewed:
        return ("current", head, f"reviewed {reviewed[:9]} is still the head")
    return ("stale", head,
            f"reviewed {reviewed[:9]} but the head is now {head[:9]}")


@dataclass(frozen=True)
class ReviewPublication:
    """Whether a review's verdict may be posted, and what to do instead (#304)."""

    publish: bool
    status: str
    reason: str
    #: The head to requeue a review against, or ``""`` for "do not requeue".
    requeue_head: str = ""
    #: The verified PR head for a current, pinned review.
    reviewed_head_sha: str = ""


def review_publication_decision(
    review_ctx: dict | None,
    pr_number,
    *,
    head_sha_fn=None,
    repo: str = "",
    repo_cwd: str = "",
) -> ReviewPublication:
    """May this verdict be posted to the PR, and against what (#304)?

    Reported downstream 2026-09-14: a review prepared at `5b496a9f` published
    `request_changes` while the PR head was `28419e96`, so a blocker was
    attributed to code the reviewer never read, and the PR moved on again with
    no head-anchored review anywhere.

    ⛔A verdict describes the commit that was READ. Posting it against a
      different one is a false statement about the code, not merely a stale
      one — which is why `stale` suppresses publication rather than annotating
      it.

    ⛔`stale` requeues; `unknown` does not. Not publishing is recoverable — the
      result is still recorded and a later head-anchored round can act on it.
      Requeueing against a head we failed to READ would spend a reviewer on a
      commit nobody can name, so the unverifiable case stops instead of
      guessing. The same asymmetry #253 rests on.
    """
    status, head, why = review_head_status(
        review_ctx, pr_number, head_sha_fn=head_sha_fn, repo=repo, repo_cwd=repo_cwd)
    if status in ("current", "unpinned"):
        return ReviewPublication(publish=True, status=status, reason=why,
                                 reviewed_head_sha=head if status == "current" else "")
    if status == "stale":
        return ReviewPublication(publish=False, status=status, reason=why,
                                 requeue_head=head)
    return ReviewPublication(publish=False, status=status, reason=why)


def stale_review_task_id(pr_number, head_sha: str) -> str:
    """The task id a requeued head-anchored review MUST have.

    ⛔Derived from the PR and the head, never random — the same idempotency
      mechanism as :func:`fix_task_id`. A result POST can arrive twice, and two
      random ids would put two reviewers on one commit. Two results observing
      the SAME new head produce one task; a head that moves again is a genuinely
      different review and gets its own.

    The head is readable in the id on purpose: an opaque hash cannot be traced
    back to the commit it was created for.
    """
    return f"review-{int(pr_number)}-{(head_sha or '')[:12]}"


@dataclass(frozen=True)
class ReviewRoundCapReached:
    reason: str
    provider: str
    count: int
    cap: int
    lineage_root: str


def _approved_test_fix_sha(queue: TaskQueue, fix: TaskRequest) -> str:
    """Return the approved base only for a fix of a failed post-approval test."""
    context = fix.context if isinstance(fix.context, dict) else {}
    fix_round = context.get("fix_round")
    if (type(fix_round) is not int or fix_round < 1
            or fix_round > review_fix_max_rounds()):
        return ""
    parent_id = context.get("prev_task_id")
    test = queue.get_task(parent_id, compact=True) if isinstance(parent_id, str) else None
    if test is None or test.task_type != "test":
        return ""
    test_result = queue.get_result(test.task_id, compact=True)
    if test_result is None or handle_test_result(test_result) != "failed":
        return ""
    test_context = test.context if isinstance(test.context, dict) else {}
    if test_context.get("fix_round", 0) != fix_round - 1:
        return ""
    review_id = test_context.get("prev_task_id")
    review = queue.get_task(review_id) if isinstance(review_id, str) else None
    if review is None or review.task_type != "review":
        return ""
    approval = queue.get_result(review.task_id)
    if approval is None or _resolve_verdict(approval) != "approve":
        return ""
    review_context = review.context if isinstance(review.context, dict) else {}
    approved_sha = test_context.get("reviewed_sha") or review_context.get("reviewed_sha")
    return approved_sha if isinstance(approved_sha, str) and re.fullmatch(
        r"[0-9a-fA-F]{40}", approved_sha) else ""


def _review_round_cap(queue: TaskQueue, predecessor: TaskRequest, review_id: str,
                      provider: str, pr_number, head_sha: str,
                      coordinator_notify_fn=None) -> ReviewRoundCapReached | None:
    """Refuse a review when this provider has spent its lineage round budget."""
    if queue.get_task(review_id) is not None:
        return None  # A result replay must keep the successor it already made.
    key = "AGENT_CREW_REVIEW_MAX_ROUNDS_" + re.sub(r"[^A-Z0-9]", "_", provider.upper())
    raw = os.getenv(key)
    if raw is None:
        return None
    try:
        cap = max(0, int(raw))
    except ValueError:
        logger.warning("%s is invalid; refusing additional %s reviews", key, provider)
        cap = 0
    parent_ctx = predecessor.context if isinstance(predecessor.context, dict) else {}
    ancestors = _ancestor_tasks_by_id(queue, predecessor)
    root = parent_ctx.get("lineage_root_task_id") or _lineage_root_task_id(ancestors, predecessor)
    tasks = {task.task_id: task for task in queue.list_tasks_for_lineage(str(root))}
    count = 0
    for task in tasks.values():
        if task.task_type != "review" or task.status not in ("pending", "in_progress", "completed"):
            continue
        ctx = task.context if isinstance(task.context, dict) else {}
        task_root = ctx.get("lineage_root_task_id") or _lineage_root_task_id(tasks, task)
        if task_root != root:
            continue
        attribution = queue.get_attribution(task.task_id) or {}
        resolved = (attribution.get("agent") or ctx.get("agent_override")
                    or ctx.get("reviewer_agent") or baseline_agent_for_role("reviewer"))
        if resolved == provider:
            count += 1
    if count < cap:
        return None
    # A failed test may require one extra review of a changed approved head.
    # Only the first delta in this lineage may bypass the provider cap.
    prior_delta = any(
        task.task_type == "review" and task.status != "cancelled"
        and isinstance(task.context, dict) and task.context.get("delta_review") is True
        and (task.context.get("lineage_root_task_id")
             or _lineage_root_task_id(tasks, task)) == root
        for task in tasks.values()
    )
    approved_sha = (_approved_test_fix_sha(queue, predecessor)
                    if predecessor.task_type == "implement" else "")
    if (not prior_delta and approved_sha and isinstance(head_sha, str)
            and re.fullmatch(r"[0-9a-fA-F]{40}", head_sha)
            and head_sha.lower() != approved_sha.lower()):
        return None
    outcome = ReviewRoundCapReached("review_round_cap", provider, count, cap, str(root))
    queue.patch_context(predecessor.task_id, {
        "review_blocked_reason": outcome.reason,
        "review_blocked_provider": provider,
        "review_blocked_count": count,
        "review_blocked_cap": cap,
    })
    _record_successor_refused(
        queue, predecessor.task_id, outcome.reason,
        f"lineage_root={root} pr_number={pr_number or ''} head_sha={head_sha or ''} "
        f"provider={provider} count={count} cap={cap}", coordinator_notify_fn)
    return outcome


def requeue_review_at_head(queue: TaskQueue, review_task_id: str, pr_number, head: str,
                           ctx, *, project: str, reviewer_provider: str = "",
                           coordinator_notify_fn=None) -> str | ReviewRoundCapReached | None:
    """Enqueue one head-anchored review for a PR whose head moved (#304).

    Shared by the HTTP and MCP result transports (#887): a stale approval
    suppressed on one transport but not requeued on the other would strand the
    lineage with no review of the head that is actually open.

    ⛔The task id is derived from the PR and the new head, so two results
      observing the same move produce ONE review rather than two reviewers
      on one commit. A head that moves again is a genuinely different review
      and gets its own id.

    Returns the successor id, or ``None`` if it could not be enqueued. A STOP
    reopens the parent's outbox and re-raises, so replay restores it.
    """
    new_id = stale_review_task_id(pr_number, head)
    base = ctx if isinstance(ctx, dict) else {}
    if "conflict_rebase_admission_id" in base:
        _record_successor_refused(queue, review_task_id, "conflict_resolution_head_changed",
                                  f"unverified replacement head {head}", coordinator_notify_fn)
        return None
    context = {k: v for k, v in base.items()
               if k in ("pr_number", "repo", "project", "no_tester",
                        "coordinator_managed", "checklist_layers",
                        "findings_only", "agent_override", "reviewer_agent", "implementer_agent",
                        "lineage_root_task_id")}
    # Keep the origin of a temporary Codex preference so the dispatcher can
    # revisit it at the new head instead of treating it as an explicit pin.
    binding = base.get("independent_review_binding")
    if isinstance(binding, dict) and binding.get("replaced") == "chatgpt":
        context["independent_review_binding"] = binding
    context.update({"pr_number": int(pr_number), "superseded_review": review_task_id,
                    "expected_head_sha": head, "prev_task_id": review_task_id})
    inherited_tier = base.get("risk_tier")
    if (isinstance(inherited_tier, int) and not isinstance(inherited_tier, bool)
            and 0 <= inherited_tier <= 3):
        context["risk_tier"] = inherited_tier
    try:
        predecessor = queue.get_task(review_task_id)
        if predecessor is None:
            return None
        prior_attribution = queue.get_attribution(review_task_id) or {}
        provider = (base.get("agent_override") or base.get("reviewer_agent")
                    or reviewer_provider or prior_attribution.get("agent")
                    or baseline_agent_for_role("reviewer"))
        blocked = _review_round_cap(queue, predecessor, new_id, provider,
                                    pr_number, head, coordinator_notify_fn)
        if blocked is not None:
            return blocked
        queue.enqueue(TaskRequest(
            task_id=new_id,
            task_type="review",
            description=f"Review PR #{pr_number} at {head[:12]} "
                        f"(re-dispatched: {review_task_id} reviewed an older head)",
            branch=base.get("branch") or "main",
            context=context,
            # s4j: a re-dispatched review is the same project as the review
            # it supersedes.
            project=project,
        ),
                      ingress="watchdog.stale_review",
                      _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
        logger.info(
            f"requeue_review_at_head: enqueued {new_id} for PR #{pr_number} at "
            f"{head[:12]}, superseding {review_task_id} (#304)")
        return new_id
    except TaskAlreadyExistsError:
        logger.info(
            f"requeue_review_at_head: {new_id} already exists — another result "
            f"observed the same head; not duplicating it (#304)")
        return new_id
    except PausedError:
        # #314 §4 P0: STOP race — reopen the parent (review) outbox so a
        # result-carrying replay after resume recovers this re-dispatch.
        try:
            retry_on_sqlite_lock(queue.outbox_reopen, review_task_id)
        except Exception:
            logger.exception(f"requeue_review_at_head: outbox_reopen({review_task_id}) failed")
        raise
    except Exception:  # noqa: BLE001
        logger.exception(
            f"requeue_review_at_head: could not requeue a review for PR "
            f"#{pr_number} at {head[:12]}")
        return None


def review_fix_max_rounds() -> int:
    """Cap on automated fix rounds. ``0`` disables the transition entirely.

    Read at call time rather than import time so an operator can change the
    limit (or switch the whole feature off) without restarting the server.
    """
    raw = (os.getenv("AGENT_CREW_REVIEW_FIX_MAX_ROUNDS") or "").strip()
    if not raw:
        return DEFAULT_REVIEW_FIX_MAX_ROUNDS
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning(
            f"AGENT_CREW_REVIEW_FIX_MAX_ROUNDS={raw!r} is not an integer — "
            f"using default {DEFAULT_REVIEW_FIX_MAX_ROUNDS}"
        )
        return DEFAULT_REVIEW_FIX_MAX_ROUNDS


#: Per-task opt-out for the review→fix transition (#457). A review dispatched
#: as a red-team / audit pass reports findings for a human to triage; a
#: ``request_changes`` verdict from it is not a request for an implementer.
FINDINGS_ONLY_KEY = "findings_only"


def _normalize_branch(name) -> str:
    ref = str(name or "").strip()
    for prefix in ("refs/heads/", "refs/remotes/origin/", "origin/"):
        if ref.startswith(prefix):
            ref = ref[len(prefix):]
    return ref


def _repo_default_branch(repo: str) -> str:
    """Ask GitHub for the named repository's default, without using process cwd."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo or ""):
        return ""
    try:
        result = subprocess.run(
            ["gh", "repo", "view", repo, "--json", "defaultBranchRef"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            return _normalize_branch((json.loads(result.stdout or "{}")
                                      .get("defaultBranchRef") or {}).get("name"))
    except (OSError, subprocess.TimeoutExpired, ValueError, AttributeError):
        logger.debug("_repo_default_branch: lookup failed for %s", repo)
    return ""


def _default_branches(review_ctx: dict, repo_cwd: str = "", *,
                      repo: str = "", require_repo_default: bool = False) -> Optional[set]:
    """Branches an automated fix must never target (#457).

    The same sources the dispatcher already trusts for "the base": the
    configured ``AGENT_CREW_MAIN_BRANCH`` (default ``main``), the task's own
    ``base_branch``, and — when a checkout is available — the remote's
    advertised ``origin/HEAD``. MCP has no checkout, so it requires the
    named repository's GitHub default branch and fails closed if unavailable.
    """
    names = {_normalize_branch(os.getenv("AGENT_CREW_MAIN_BRANCH") or "main"),
             _normalize_branch(review_ctx.get("base_branch"))}
    if repo_cwd:
        try:
            head = _git(repo_cwd, "symbolic-ref", "--quiet", "--short",
                        "refs/remotes/origin/HEAD", timeout=10)
            if head.returncode == 0:
                names.add(_normalize_branch(head.stdout))
        except Exception:
            logger.debug("_default_branches: origin/HEAD lookup failed in %s", repo_cwd)
    # MCP has no checkout. Its explicit repository identity must supply a
    # verified default branch; assuming `main` would allow a fix on `trunk`.
    if require_repo_default:
        remote_default = _repo_default_branch(repo)
        if not remote_default:
            return None
        names.add(remote_default)
    names.discard("")
    return names


def _record_risk_tier_shadow(queue: TaskQueue, task, actual_action: str) -> None:
    """Append a best-effort counterfactual receipt without changing work.

    A thin relay: the recorder itself lives in ``cea.cascade_contract`` so this
    file has no reason to reach for ``risk_tier``.
    """
    _cascade.record_shadow(queue, task, actual_action, review_fix_max_rounds())


def _lineage_root_task_id(tasks_by_id: dict, task) -> str:
    """Walk ``prev_task_id`` back to the task this lineage started from.

    quota-core publishes one decision per ORIGINATING task, so every round of
    a review↔fix lineage has to cite the same root decision — cite the review
    instead and round 2's recommendation is simply absent, which reads as "the
    contract said nothing" rather than "we looked in the wrong place".

    ``seen`` is not defensive dressing: contexts are operator-writable JSON, so
    a cycle is reachable without a code bug, and this runs inside the cascade.
    """
    current = task
    seen = {current.task_id}
    while True:
        ctx = current.context if isinstance(current.context, dict) else {}
        prev = ctx.get("prev_task_id")
        if not isinstance(prev, str) or prev in seen or prev not in tasks_by_id:
            return current.task_id
        seen.add(prev)
        current = tasks_by_id[prev]


#: Per-lineage budget of automated fix rounds (#1039). Set by the coordinator on
#: the implement task from the #44 row or Quota grant; successors carry it along.
FIX_ROUND_GRANT_KEY = "fix_round_grant"


def lineage_inherited_fix_rounds(tasks_by_id: dict, task) -> int:
    """Fix rounds the lineage root inherited from the PR it supersedes (#1216).

    Admission stamps ``cap_inherited_from`` on a superseding root; the rounds
    its predecessor lineage already spent are subtracted from this lineage's
    cap so a fresh root is not a cap reset. ``0`` for an ordinary lineage.
    """
    current = task
    seen: set = set()
    while current is not None and current.task_id not in seen:
        seen.add(current.task_id)
        ctx = current.context if isinstance(current.context, dict) else {}
        inherited = ctx.get("cap_inherited_from")
        if isinstance(inherited, dict):
            rounds = inherited.get("fix_rounds")
            if type(rounds) is not int or rounds < 0:
                raise MalformedStoredRow(
                    f"malformed cap_inherited_from for task {current.task_id}")
            return rounds
        prev = ctx.get("prev_task_id")
        current = tasks_by_id.get(prev) if isinstance(prev, str) else None
    return 0


def lineage_fix_round_grant(tasks_by_id: dict, task) -> Optional[int]:
    """Smallest ``fix_round_grant`` anywhere on the lineage, or ``None`` (#1039).

    The grant is narrow-only: a successor carrying a larger value cannot widen
    what the root was granted, so the minimum over every ancestor wins. An
    absent key on every ancestor means today's behaviour (the port ceiling).
    Contexts are operator-writable JSON, so a malformed value is reported the
    same way as a malformed ``fix_round`` rather than silently widened.
    """
    grant: Optional[int] = None
    current = task
    seen: set = set()
    while current is not None and current.task_id not in seen:
        seen.add(current.task_id)
        ctx = current.context if isinstance(current.context, dict) else {}
        if FIX_ROUND_GRANT_KEY in ctx:
            raw = ctx[FIX_ROUND_GRANT_KEY]
            if type(raw) is not int or raw < 0:
                raise MalformedStoredRow(
                    f"malformed {FIX_ROUND_GRANT_KEY} for task {current.task_id}")
            grant = raw if grant is None else min(grant, raw)
        prev = ctx.get("prev_task_id")
        current = tasks_by_id.get(prev) if isinstance(prev, str) else None
    return grant


def _ancestor_tasks_by_id(queue: TaskQueue, task, *, eligible_only: bool = False) -> dict:
    """Load only the requested task's lineage, never unrelated stored rows."""
    tasks = {}
    current = task
    while current is not None and current.task_id not in tasks:
        tasks[current.task_id] = current
        ctx = current.context if isinstance(current.context, dict) else {}
        prev = ctx.get("prev_task_id")
        if not isinstance(prev, str) or prev in tasks:
            break
        current = (queue.get_eligible_task(prev) if eligible_only
                   else queue.get_task(prev, compact=True))
    return tasks


def _latest_lineage_implement(tasks_by_id: dict, task):
    """Return the most recent implement/fix ancestor of a review."""
    current = task
    seen = set()
    while current.task_id not in seen:
        seen.add(current.task_id)
        if current.task_type == "implement":
            return current
        ctx = current.context if isinstance(current.context, dict) else {}
        previous = ctx.get("prev_task_id")
        if not isinstance(previous, str) or previous not in tasks_by_id:
            break
        current = tasks_by_id[previous]
    return None


def _inherit_root_risk(tasks_by_id: dict, parent_task, context: dict) -> None:
    """Carry the root tier and explicit facts through every cascade stage."""
    root_id = _lineage_root_task_id(tasks_by_id, parent_task)
    root = tasks_by_id.get(root_id)
    root_context = root.context if root and isinstance(root.context, dict) else {}
    declaration = root_context.get("risk_declaration")
    tier = root_context.get("risk_tier")
    if isinstance(tier, int) and not isinstance(tier, bool) and 0 <= tier <= 3:
        context["risk_tier"] = tier
    if (isinstance(declaration, dict)
            and declaration.get("declaration_source") == "explicit"
            and any(isinstance(declaration.get(field), bool) for field in (
                "safety_or_live_change", "broad_architecture_change",
                "bounded_routine_fix", "human_gate_required"))):
        context["risk_declaration"] = {
            **declaration,
            "inherited_from": declaration.get("inherited_from") or root_id,
        }


def _enqueue_with_inherited_risk(queue: TaskQueue, task: TaskRequest,
                                 tasks_by_id: dict, parent_task, *,
                                 ingress: str, successor_provenance=None,
                                 coordinator_notify_fn=None) -> None:
    """Keep inherited risk out of the broker payload, then record it (#578)."""
    inherited: dict = {}
    _inherit_root_risk(tasks_by_id, parent_task, inherited)
    if "risk_tier" in inherited:
        tier = inherited["risk_tier"]
        if task.context.get("auto_batch_sources"):
            tier = max(tier, task.context.get("risk_tier", tier))
        task.context = {**task.context, "risk_tier": tier}
    elif isinstance(task.context, dict) and "risk_tier" not in task.context:
        parent_context = parent_task.context if isinstance(parent_task.context, dict) else {}
        tier = parent_context.get("risk_tier")
        if isinstance(tier, int) and not isinstance(tier, bool) and 0 <= tier <= 3:
            task.context["risk_tier"] = tier
    for attempt in range(3):
        try:
            queue.enqueue(task, ingress=ingress,
                          _successor_provenance=successor_provenance)
            break
        except sqlite3.OperationalError as exc:
            if exception_failure_kind(exc) != FailureKind.TRANSIENT:
                raise
            if attempt < 2:
                time.sleep(0.05 * (2 ** attempt))
                continue
            step = ingress.rsplit(".", 1)[-1]
            parent_context = parent_task.context if isinstance(parent_task.context, dict) else {}
            lineage = parent_context.get("lineage_root_task_id") or parent_task.task_id
            failure = {
                "reason": "database is locked", "missing_step": step,
                "lineage_task_id": parent_task.task_id,
                "lineage_root_task_id": lineage,
                "successor_task_id": task.task_id,
            }
            try:
                retry_on_sqlite_lock(
                    queue.merge_task_context, parent_task.task_id,
                    {"cascade_enqueue_failure": failure})
            except Exception:
                logger.exception("cascade lock marker failed for %s", parent_task.task_id)
            from agent_crew.server import coordinator_notice_once
            coordinator_notice_once(
                queue, parent_task.task_id, f"cascade_enqueue_locked_{step}",
                f"lineage={lineage} missing_step={step} successor={task.task_id} "
                "reason=database is locked",
                coordinator_notify_fn,
                fallback_on_claim_lock=True,
            )
            raise
    if "risk_declaration" in inherited and not task.context.get("auto_batch_sources"):
        try:
            context = task.context if isinstance(task.context, dict) else {}
            retry_on_sqlite_lock(
                queue.patch_context, task.task_id, {"risk_declaration": risk_declaration(
                    task.description, {**context, **inherited})})
        except Exception:
            logger.exception("inherited risk telemetry failed for %s", task.task_id)


def _record_successor_refused(queue: TaskQueue, task_id: str, reason: str,
                              detail: str, coordinator_notify_fn=None) -> None:
    """Make a refused successor visible instead of ending the lineage silently (#914).

    Records the terminal reason and sends one durable notice per outcome
    (#864). Best effort: a refusal must never crash the cascade.
    """
    terminal = f"successor_refused: {reason}"
    try:
        retry_on_sqlite_lock(queue.record_successor_refusal, task_id, reason)
        if queue.has_successor(task_id):
            return  # Keep refusal evidence, but the lineage already continued.
    except Exception as exc:
        logger.exception("successor refusal marker failed for %s", task_id)
        record_cascade_enqueue_failure(queue, task_id, "refusal", exc,
                                       coordinator_notify_fn)
        return
    try:
        from agent_crew.server import coordinator_notice_once
        coordinator_notice_once(queue, task_id, f"successor_refused:{reason}",
                                f"{terminal} {detail} — successor not enqueued",
                                coordinator_notify_fn)
    except Exception:
        logger.exception("successor refusal notice failed for %s", task_id)


def record_cascade_enqueue_failure(queue: TaskQueue, task_id: str, step: str,
                                   exc: Exception, coordinator_notify_fn=None) -> None:
    """Keep a failed successor visible on its predecessor and in the notice sink."""
    try:
        if queue.has_successor(task_id):
            return  # A later side effect failed; the lineage itself continued.
    except Exception:
        logger.exception("cascade successor lookup failed for %s", task_id)
    locked = False
    try:
        context = queue.get_task_context(task_id)
        locked = isinstance(context, dict) and bool(context.get("cascade_enqueue_failure"))
    except Exception:
        logger.exception("cascade lock marker lookup failed for %s", task_id)
    try:
        retry_on_sqlite_lock(
            queue.annotate_error_info, task_id, {
                "kind": exception_failure_kind(exc).value,
                "reason": "cascade_enqueue_failed",
                "cascade_step": step,
                "cascade_error_type": type(exc).__name__,
            }, cascade_outcome=f"cascade_enqueue_failed:{step}:{type(exc).__name__}")
        if not locked:  # The lock path already sent its one coordinator notice.
            from agent_crew.server import notify_lineage_end
            notify_lineage_end(queue, task_id, notify_fn=coordinator_notify_fn)
    except Exception:
        logger.exception("cascade failure marker or notice failed for %s", task_id)


def _round_cap_pinned(tasks_by_id: dict, review_task, queue: TaskQueue,
                      server_project: Optional[str] = None) -> bool:
    return _tokenomics_canary._is_pinned(
        review_task, _tokenomics_canary.canary_pin(),
        project=_successor_project(queue, review_task, server_project),
        lineage_root=_lineage_root_task_id(tasks_by_id, review_task))


def _contract_time(value) -> Optional[datetime]:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.astimezone(timezone.utc) if parsed.tzinfo else None
    except (TypeError, ValueError, OverflowError):
        return None


def _shadow_rounds_citation(tasks_by_id: dict, review_task,
                            queue: Optional[TaskQueue] = None) -> dict:
    """Cite the latest quota-core decision available at cascade evaluation."""
    # The review verdict is the freshness *floor*, not the citation ceiling.
    # A contract emitted after the verdict but before this evaluation is valid.
    decision_at = datetime.now(timezone.utc) if queue else None
    current = review_task
    seen = set()
    candidates = []
    while current.task_id not in seen:
        seen.add(current.task_id)
        shadow = shadow_recommendation_for_task_id(current.task_id)
        produced = _contract_time(shadow.get("produced_at"))
        if shadow.get("produced_at") is None and shadow.get("contract_mtime") is not None:
            try:
                produced = datetime.fromtimestamp(shadow["contract_mtime"], timezone.utc)
                shadow = {**shadow, "produced_at": produced.isoformat()}
            except (TypeError, ValueError, OverflowError, OSError):
                produced = None
        if (shadow.get("decision_source") == "quota_core_contract" and produced
                and decision_at and produced <= decision_at):
            candidates.append((produced, current.task_id, shadow))
        if queue:
            receipt = queue.get_tokenomics_shadow_receipt(current.task_id)
            if receipt and receipt.get("shadow_decision_source") == "quota_core_contract":
                try:
                    stored = json.loads(receipt.get("shadow_recommendation_json") or "null")
                except (TypeError, ValueError, OverflowError):
                    stored = None
                produced_at = (_contract_time(stored.get("produced_at"))
                               if isinstance(stored, dict) else None)
                recommendation = (stored.get("recommendation")
                                  if isinstance(stored, dict) else None)
                if (produced_at and decision_at and produced_at <= decision_at
                        and isinstance(recommendation, dict)
                        # E3 shadow citations are observations about an
                        # ancestor, not this row's own rounds-cap decision.
                        and stored.get("cited_task_id") in (None, current.task_id)):
                    candidates.append((produced_at, current.task_id, {
                        "decision_source": "quota_core_contract",
                        "produced_at": produced_at.isoformat(),
                        "contract_sha": receipt.get("shadow_contract_sha"),
                        "recommendation": recommendation,
                        "reason": receipt.get("shadow_reason"),
                    }))
        ctx = current.context if isinstance(current.context, dict) else {}
        previous = ctx.get("prev_task_id")
        if not isinstance(previous, str) or previous not in tasks_by_id:
            break
        current = tasks_by_id[previous]
    # Untimed and legacy receipts cannot establish when quota-core decided.
    cited_task_id = current.task_id
    shadow = shadow_recommendation_for_task_id(cited_task_id)
    if candidates:
        produced, cited_task_id, shadow = max(candidates, key=lambda item: item[0])
    else:
        # No eligible contract may supply a recommended value in baseline
        # telemetry, whether it is untimed or outside this decision window.
        shadow = {"decision_source": "baseline", "recommendation": None,
                  "reason": "contract_missing_or_stale"}
    recommendation = shadow.get("recommendation")
    recommendation = recommendation if isinstance(recommendation, dict) else {}
    recommended = recommendation.get("recommended_max_review_fix_rounds")
    if isinstance(recommended, bool) or not isinstance(recommended, int):
        recommended = None
    return {
        "cited_task_id": cited_task_id,
        "recommended_max_review_fix_rounds": recommended,
        "decision_source": shadow.get("decision_source") if candidates else "baseline",
        "produced_at": shadow.get("produced_at") if candidates else None,
        "contract_sha": shadow.get("contract_sha"),
        "rationale": recommendation.get("rationale") or shadow.get("reason"),
    }


def _canary_round_cap(tasks_by_id: dict, review_task,
                      baseline_cap: int, queue: TaskQueue,
                      server_project: Optional[str] = None) -> tuple[int, Optional[dict], str]:
    """Compute the pinned lineage's cap, including when enforcement is off."""
    if not _round_cap_pinned(tasks_by_id, review_task, queue, server_project):
        return baseline_cap, None, "not_pinned"
    try:
        citation = _shadow_rounds_citation(tasks_by_id, review_task, queue)
    except Exception:
        logger.exception("quota-core rounds citation unavailable for %s", review_task.task_id)
        return baseline_cap, None, "contract_missing_or_stale"
    recommended = citation["recommended_max_review_fix_rounds"]
    reason = "cap_not_reached"
    try:
        produced = _contract_time(citation["produced_at"])
        decision_at = datetime.now(timezone.utc)
        current = produced is not None and decision_at is not None
        if current:
            age = (decision_at - produced).total_seconds()
            current = 0 <= age <= CANARY_CONTRACT_MAX_AGE_SECONDS
    except (ValueError, TypeError):
        current = False
    if citation["decision_source"] != "quota_core_contract" or not current:
        reason = "contract_missing_or_stale"
    elif (latest := _latest_lineage_implement(tasks_by_id, review_task)) is None:
        reason = "contract_predates_latest_fix"
    elif citation["cited_task_id"] != latest.task_id:
        reason = "contract_predates_latest_fix"
    elif not (latest_state := queue.get_exec_state(latest.task_id)):
        reason = "contract_predates_latest_fix"
    elif not isinstance(latest_state.get("result_posted_at"), (int, float)):
        reason = "contract_predates_latest_fix"
    elif produced.timestamp() <= latest_state["result_posted_at"]:
        reason = "contract_predates_latest_fix"
    elif not isinstance((review_state := queue.get_exec_state(review_task.task_id)), dict) \
            or not isinstance(review_state.get("result_posted_at"), (int, float)):
        reason = "contract_predates_latest_result"
    elif any(
        isinstance((state := queue.get_exec_state(task.task_id)), dict)
        and isinstance(state.get("result_posted_at"), (int, float))
        and produced.timestamp() <= state["result_posted_at"]
        for task in _lineage_tasks(tasks_by_id, review_task)
    ):
        reason = "contract_predates_latest_result"
    elif recommended is None or recommended < 1:
        reason = "invalid_recommendation"
    elif recommended >= baseline_cap:
        reason = "recommendation_does_not_narrow"
    else:
        return recommended, citation, reason
    return baseline_cap, citation, reason


def _lineage_tasks(tasks_by_id: dict, task):
    """Yield this task and its known ancestors, stopping on malformed cycles."""
    seen = set()
    while task.task_id not in seen:
        seen.add(task.task_id)
        yield task
        ctx = task.context if isinstance(task.context, dict) else {}
        previous = ctx.get("prev_task_id")
        if not isinstance(previous, str) or previous not in tasks_by_id:
            break
        task = tasks_by_id[previous]


def _resume_pending_rounds_cap(queue: TaskQueue, row: dict,
                               counterfactual: dict, raw: str, *,
                               pane_map: Optional[dict] = None,
                               on_fix_enqueued=None,
                               first_settle: bool = False) -> None:
    """Replay the idempotent cascade with a durable retry bound."""
    review_id = counterfactual["review_task_id"]
    created = auto_enqueue_fix(queue, review_id,
                     pane_map=pane_map,
                     server_project=counterfactual.get("server_project"),
                     repo=counterfactual.get("repo") or "",
                     repo_cwd=counterfactual.get("repo_cwd") or "",
                     require_repo_default=bool(counterfactual.get("require_repo_default")),
                     suppress_side_effects=not first_settle)
    if created and on_fix_enqueued is not None:
        on_fix_enqueued("implementer")
    fix_id = fix_task_id(review_id, counterfactual["round"])
    receipt = queue.get_tokenomics_shadow_receipt(row["task_id"])
    if queue.get_task(fix_id) or (receipt and receipt.get("canary_applied") == 1):
        queue.mark_rounds_cap_cascade_complete(row["task_id"], raw)
    elif queue.note_rounds_cap_cascade_attempt(
            row["task_id"], raw, max_attempts=ROUNDS_CAP_CASCADE_MAX_ATTEMPTS):
        logger.warning("rounds-cap cascade %s did not enqueue after %s attempts",
                       review_id, ROUNDS_CAP_CASCADE_MAX_ATTEMPTS)


def reresolve_pending_rounds_caps(queue: TaskQueue, *, now: Optional[float] = None,
                                 pane_map: Optional[dict] = None,
                                 on_fix_enqueued=None) -> int:
    """Settle pending citations and resume switch-on fixes after the wait."""
    now = datetime.now(timezone.utc).timestamp() if now is None else now
    settled = 0
    for row in queue.pending_rounds_cap_reresolutions():
        raw = row["canary_counterfactual"]
        try:
            counterfactual = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if not isinstance(counterfactual, dict):
            continue
        verdict_at = counterfactual.get("verdict_at")
        review_id = counterfactual.get("review_task_id")
        if not isinstance(verdict_at, (int, float)) or not isinstance(review_id, str):
            continue
        switch_on = counterfactual.get("switch_on") is True
        if switch_on and not counterfactual.get("pending_reresolve"):
            _resume_pending_rounds_cap(queue, row, counterfactual, raw,
                                       pane_map=pane_map, on_fix_enqueued=on_fix_enqueued)
            continue
        window = (_rounds_cap_wait_seconds() if switch_on
                  else ROUNDS_CAP_RERESOLVE_WINDOW_SECONDS)
        expired = now > verdict_at + window
        citation = None
        cap = counterfactual["baseline_cap"]
        allowed_task_ids = set()
        if not expired:
            tasks_by_id = {}
            current = queue.get_task(review_id)
            while current and current.task_id not in tasks_by_id:
                tasks_by_id[current.task_id] = current
                previous = (current.context or {}).get("prev_task_id")
                current = queue.get_task(previous) if isinstance(previous, str) else None
            review = tasks_by_id.get(review_id)
            if review and _round_cap_pinned(
                    tasks_by_id, review, queue, counterfactual.get("server_project")):
                allowed_task_ids = {task.task_id for task in _lineage_tasks(tasks_by_id, review)}
                citation_task = review
                fix_round = counterfactual.get("round")
                if isinstance(fix_round, int) and not isinstance(fix_round, bool):
                    fix = queue.get_task(fix_task_id(review_id, fix_round))
                    fix_context = fix.context if fix and isinstance(fix.context, dict) else {}
                    if (fix and fix.task_type == "implement"
                            and fix_context.get("prev_task_id") == review_id):
                        tasks_by_id[fix.task_id] = fix
                        allowed_task_ids.add(fix.task_id)
                        citation_task = fix
                citation = _shadow_rounds_citation(tasks_by_id, citation_task, queue)
        produced = _contract_time((citation or {}).get("produced_at"))
        fresh = (not expired and produced is not None
                 and verdict_at < produced.timestamp() <= min(
                     now, verdict_at + window)
                 and (citation or {}).get("decision_source") == "quota_core_contract"
                 and (citation or {}).get("cited_task_id") in allowed_task_ids)
        if not fresh and not expired:
            continue
        if fresh:
            recommended = citation["recommended_max_review_fix_rounds"]
            if isinstance(recommended, int) and 1 <= recommended < cap:
                cap = recommended
        counterfactual.update({
            "pending_reresolve": False,
            **({"cascade_pending": True} if switch_on else {}),
            "counterfactual_cap": cap if fresh else counterfactual["baseline_cap"],
            "would_fire": bool(fresh and cap < counterfactual["baseline_cap"]
                               and counterfactual["round"] > cap
                               and counterfactual["round"] <= counterfactual["baseline_cap"]),
        })
        if queue.resolve_pending_rounds_cap(
            row["task_id"], expected_counterfactual=raw,
            decision_source=(citation or {}).get("decision_source", "baseline") if fresh else "baseline",
            recommendation=(citation or {}) if fresh else {}, counterfactual=counterfactual,
            reason=("switch_on:fresh_reresolved" if fresh else "contract_wait_timeout")
                   if switch_on else ("switch_off:fresh_reresolved" if fresh
                                      else f"switch_off:{counterfactual['stale_reason']}"),
        ):
            settled += 1
            if switch_on:
                _resume_pending_rounds_cap(queue, row, counterfactual,
                                           json.dumps(counterfactual), pane_map=pane_map,
                                           on_fix_enqueued=on_fix_enqueued, first_settle=True)
    return settled


def fix_task_id(review_task_id: str, fix_round: int) -> str:
    """The task id a given review round's fix MUST have.

    ⛔Derived, not random, and that is the entire idempotency mechanism. A
      result POST can arrive twice — a retried submission, a duplicate delivery,
      an operator re-posting — and the cascade runs again in full each time. A
      random id made every replay a NEW task, so two implementers could be
      handed the same branch and the same findings concurrently (review of
      PR #245).

    Deriving the id puts the guard on the `tasks` PRIMARY KEY, where a race
    cannot slip through it. A "does one already exist?" check cannot do that
    job: two concurrent submissions both read "no" and both insert. Same
    reasoning as the #224 claim ledger, where the GitHub label could not be the
    mutex because `--add-label` is idempotent.

    ⛔The review id goes in VERBATIM, not as a truncated hash. The first
      version used `sha256(review_task_id)[:8]`, and 32 bits collide by
      birthday at roughly 65k reviews — at which point two unrelated reviews
      share a key and the second one's fix is silently skipped as "already
      exists". That is strictly worse than the duplicate this key was added to
      prevent: a duplicate is visible, a dropped fix is not (review of PR #245,
      round 2).

      Verbatim makes the mapping injective rather than merely improbable.
      `int()` renders the round as digits only, so the trailing `-r<digits>` is
      unambiguous and no two (review, round) pairs can produce the same string
      — `"-"` and `"r"` are not digits, so a shorter round cannot be misread as
      part of a longer one. Nothing constrains `task_id` length (TEXT PRIMARY
      KEY), and a longer id that is always correct beats a short one that is
      usually correct. It also reads: `fix-review-4be7401c-r1` says which
      review it came from without a lookup.
    """
    return f"fix-{review_task_id}-r{int(fix_round)}"


def _findings_block(findings: list) -> str:
    """Keep every actionable finding verbatim in fix and follow-up review tasks."""
    return "\n".join(f"- {finding}" for finding in findings if str(finding).strip())


#: Root-context keys that state how the work is accepted. A fix round is judged
#: by the same contract as its root, so they are copied unchanged (#1040).
ROOT_ACCEPTANCE_CONTEXT_KEYS = ("acceptance_verbatim", "verification_contract",
                                "test_gate", "ops_deps")
_ACCEPTANCE_MARKER = re.compile(
    r"^(acceptance|done when|test gate|full suite|out of scope)\b", re.IGNORECASE)
_FULL_SUITE_COMMAND = re.compile(r"\bpytest\b.*\stests\b")
_MD_HEADING = re.compile(r"^(#{1,6})\s")
_LIST_OR_CONTINUATION = re.compile(r"^(\s+\S|\s*([-*+]|\d+[.)]|[A-Za-z][.)])\s)")


def _is_fix_round(task) -> bool:
    ctx = task.context if isinstance(task.context, dict) else {}
    return "fix_round" in ctx or task.task_id.startswith("fix-")


def _lineage_root_implement(queue: TaskQueue, review_task, tasks_by_id: dict):
    """Return the implement task a fix lineage started from, or ``None``.

    ``context.lineage_root_task_id`` wins when it names a stored, non-fix
    implement task. Otherwise ``prev_task_id`` is walked back and the EARLIEST
    non-fix implement task is the root — the nearest one is usually the
    previous fix round, whose description is not the contract (#1040).
    ``tasks_by_id`` comes from ``_ancestor_tasks_by_id``, which already stops
    on a missing row or a cycle.
    """
    ctx = review_task.context if isinstance(review_task.context, dict) else {}
    root_id = ctx.get("lineage_root_task_id")
    if isinstance(root_id, str) and root_id:
        root = tasks_by_id.get(root_id) or queue.get_task(root_id)
        if root is not None and root.task_type == "implement" and not _is_fix_round(root):
            return root
    found = None
    current, seen = review_task, set()
    while current is not None and current.task_id not in seen:
        seen.add(current.task_id)
        if current.task_type == "implement" and not _is_fix_round(current):
            found = current
        cur_ctx = current.context if isinstance(current.context, dict) else {}
        prev = cur_ctx.get("prev_task_id")
        current = tasks_by_id.get(prev) if isinstance(prev, str) else None
    return found


def _fix_implementer_binding(queue: TaskQueue, review_task, tasks_by_id: dict,
                             implementer_agent) -> Optional[str]:
    """Return the implementer binding a fix row inherits when its lineage has none (#1411).

    Without one the fix row is unbound and the claimer used to rank it behind
    every override-tagged row. Only implementer-side sources are read: the
    lineage's ``implementer_agent``, else the nearest implement row's
    ``agent_override``, else whoever was attributed with running it. A
    reviewer's binding never lands on a fix row (#773).
    """
    if isinstance(implementer_agent, str) and implementer_agent.strip():
        return implementer_agent.strip()
    current, seen = review_task, set()
    while current is not None and current.task_id not in seen:
        seen.add(current.task_id)
        if current.task_type == "implement":
            ctx = current.context if isinstance(current.context, dict) else {}
            override = ctx.get("agent_override")
            if isinstance(override, str) and override.strip():
                return override.strip()
            attribution = queue.get_attribution(current.task_id) or {}
            agent = attribution.get("agent")
            if (isinstance(agent, str) and agent.strip()
                    and attribution.get("role") in (None, "", "implementer")):
                return agent.strip()
            return None
        cur_ctx = current.context if isinstance(current.context, dict) else {}
        prev = cur_ctx.get("prev_task_id")
        current = (tasks_by_id.get(prev) or queue.get_task(prev)) if isinstance(prev, str) else None
    return None


def extract_acceptance_sections(description: str) -> str:
    """Copy the acceptance and test-gate sections of ``description`` verbatim.

    A section starts at a marker line: a line whose text, after any leading
    ``#``/``*``/``-``/``>`` and whitespace, starts with ``Acceptance``,
    ``Done when``, ``Test gate``, ``Full suite`` or ``Out of scope``
    (case-insensitive).

      * A markdown heading marker runs until the next heading of the same or a
        higher level.
      * Any other marker runs until the next heading, or until a blank line
        followed by a line that is neither a list item (``-``, ``*``, ``+``,
        ``1.``, ``A.``, ``a)``) nor indented.

    A paragraph (blank-line delimited) holding a full-suite pytest command
    (``pytest ... tests``) is a section too. Overlapping sections are merged,
    output keeps source order, and lines are never altered. With no marker the
    whole description is returned — copying too much is recoverable, a fix
    round without its gate is not.
    """
    lines = description.split("\n")
    n = len(lines)
    keep = [False] * n

    def _heading_level(line: str) -> int:
        m = _MD_HEADING.match(line)
        return len(m.group(1)) if m else 0

    for i, line in enumerate(lines):
        text = re.sub(r"^[\s#*>\-]+", "", line)
        if _ACCEPTANCE_MARKER.match(text):
            level = _heading_level(line)
            end = i + 1
            while end < n:
                nxt = lines[end]
                nxt_level = _heading_level(nxt)
                if nxt_level and (not level or nxt_level <= level):
                    break
                if not level and not nxt.strip():
                    after = end
                    while after < n and not lines[after].strip():
                        after += 1
                    if after >= n or not _LIST_OR_CONTINUATION.match(lines[after]):
                        break
                end += 1
            for j in range(i, end):
                keep[j] = True
        if _FULL_SUITE_COMMAND.search(line):
            start = i
            while start > 0 and lines[start - 1].strip():
                start -= 1
            end = i
            while end < n and lines[end].strip():
                end += 1
            for j in range(start, end):
                keep[j] = True

    if not any(keep):
        return description.strip("\n")
    sections, current = [], []
    for line, kept in zip(lines, keep):
        if kept:
            current.append(line)
        elif current:
            sections.append(current)
            current = []
    if current:
        sections.append(current)
    blocks = []
    for section in sections:
        while section and not section[-1].strip():
            section.pop()
        if section:
            blocks.append("\n".join(section))
    return "\n\n".join(blocks)


def auto_enqueue_fix(
    queue: TaskQueue,
    review_task_id: str,
    *,
    pane_map: Optional[dict] = None,
    server_project: Optional[str] = None,
    comment_fn=None,
    pr_state_fn=None,
    already_announced_fn=None,
    head_sha_fn=None,
    repo: str = "",
    repo_cwd: str = "",
    require_repo_default: bool = False,
    suppress_side_effects: bool = False,
    coordinator_notify_fn=None,
) -> Optional[str]:
    """Create the fix task after an actionable review or test failure (#244, #795).

    #314 §4 P0: ``suppress_side_effects`` (replay 경로) 시 fix-budget 소진 PR comment 게시
    (_announce_fix_budget_exhausted)를 skip한다. pr_announcements claim이 동시 중복엔 강하나
    comment 성공→posted_at 기록 전 crash 구간은 exactly-once가 아니므로, GitHub feedback이 root
    cause에 포함된 이번 사고에서는 replay에서 announcement를 아예 수행하지 않는다. fix task enqueue
    (결정론 id, 멱등)는 durable transition이므로 계속 수행된다.

    The cascade had transitions for `implement completed → review` and
    `review approve → test`, but the rejection path just ended. Every
    multi-round review therefore needed an operator to hand-enqueue the fix
    with the findings pasted in — `crew triage --watch` automated the first
    claim and nothing after it.

    Returns the new implement task_id, or ``None`` when no fix is created.
    The ``None`` cases are deliberate and each closes a different way this
    transition could misbehave:

      * the review task itself failed — `_resolve_verdict` maps a crashed or
        timed-out review to `request_changes` so a broken review can never
        silently approve (#100), but that is not a fix request: there are no
        findings, and the failure path already retries or falls back. Spawning
        a fix here would double-handle it AND hand an agent nothing to do;
      * the reviewer requested changes without stating anything actionable;
      * cross-project, as in `auto_enqueue_review`;
      * the round cap is reached;
      * a fix task for this review round already exists. The transition is
        idempotent per review round: a replayed result POST produces no second
        task, and the caller gets ``None`` because nothing NEW was created.
        Note this holds regardless of the existing task's state — including a
        cancelled one, so an operator's explicit cancel is not quietly undone
        by a duplicate delivery.

    Callers swallow the ``None`` — auto-enqueue must never crash a result
    submission.
    """
    from agent_crew.lineage_human_gate import LineageSiblingActiveError

    try:
        review_task = queue.get_task(review_task_id)
        if review_task is None:
            raise LookupError(f"missing predecessor {review_task_id}")

        review_result = queue.get_result(review_task_id)
        if not review_result:
            raise LookupError(f"missing result for {review_task_id}")
        failed_test = review_task.task_type == "test"
        if failed_test:
            script = (review_result.error_info or {}).get("script_test") if isinstance(
                review_result.error_info, dict) else None
            if handle_test_result(review_result) != "failed":
                return None  # This result belongs to another transition.
            if not (review_result.findings or
                    (isinstance(script, dict) and script.get("new_failures"))):
                _record_successor_refused(queue, review_task_id, "no_actionable_findings",
                                          "failed test supplied no findings", coordinator_notify_fn)
                return None
        if not failed_test and _resolve_verdict(review_result) != "request_changes":
            return None

        review_ctx = review_task.context if isinstance(review_task.context, dict) else {}
        if review_ctx.get("auto_batch_abandoned"):
            _record_successor_refused(queue, review_task_id, "integration_wait_expired",
                                      "source tests resumed; no duplicate union suite", coordinator_notify_fn)
            return None
        cascade_branch = (review_ctx.get("cascade_branch")
                          if review_ctx.get("duplicate_review_lineage_from") else None)
        cascade_branch = cascade_branch or review_task.branch
        review_project = review_task.project
        if review_project and server_project and review_project != server_project:
            logger.warning(
                f"auto_enqueue_fix: skipping cross-project fix — review "
                f"project={review_project!r}, server project={server_project!r}"
            )
            _record_successor_refused(queue, review_task_id, "cross_project",
                                      "successor belongs to another project", coordinator_notify_fn)
            return None

        # #457: a findings-only review (red-team / audit) reports; it does not
        # commission a fix. Checked before any gate with side effects so such a
        # review neither spends a round nor announces budget exhaustion.
        if review_ctx.get(FINDINGS_ONLY_KEY):
            logger.info(
                f"auto_enqueue_fix: {review_task_id} is findings_only — findings "
                f"recorded, no automated fix (#457)"
            )
            _record_successor_refused(queue, review_task_id, "findings_only",
                                      "fix successor stopped", coordinator_notify_fn)
            return None
        # #457: a fix commits to the reviewed branch. On the default branch that
        # would be an unreviewed direct push, so never automate it.
        default_branches = _default_branches(
            review_ctx, repo_cwd, repo=repo,
            require_repo_default=require_repo_default)
        if default_branches is None:
            logger.warning(
                "auto_enqueue_fix: %s cannot verify default branch for %r — "
                "not creating an automated fix (#457)", review_task_id, repo)
            _record_successor_refused(
                queue, review_task_id, "default_branch_unverified",
                f"repo={repo!r}", coordinator_notify_fn)
            return None
        if _normalize_branch(cascade_branch) in default_branches:
            logger.warning(
                f"auto_enqueue_fix: {review_task_id} reviewed default branch "
                f"{cascade_branch!r} — not creating an automated fix (#457)"
            )
            _record_successor_refused(
                queue, review_task_id, "default_branch",
                f"branch={cascade_branch!r}", coordinator_notify_fn)
            return None

        pr_number = review_result.pr_number or review_ctx.get("pr_number")
        # #250: a terminal PR ends the cascade regardless of the round budget.
        # Checked before the budget so a terminal PR records its own reason.
        if (pr_stop := _skip_terminal_pr(queue, "auto_enqueue_fix", review_task_id, pr_number,
                             pr_state_fn=pr_state_fn, repo=repo, repo_cwd=repo_cwd)):
            _record_successor_refused(queue, review_task_id, f"pr_{pr_stop}",
                                      "fix successor stopped", coordinator_notify_fn)
            return None

        # #253: the finding has to be about the CURRENT code, not about a state
        # that has already been fixed. Checked before the round budget so a
        # stale review neither spends a round nor announces anything.
        current, why = review_is_current(
            review_ctx, pr_number, head_sha_fn=head_sha_fn,
            repo=repo or "", repo_cwd=repo_cwd or "")
        if not current:
            logger.info(
                f"auto_enqueue_fix: {review_task_id} reviewed a state that is no longer "
                f"current ({why}) — not creating follow-up work. The review result is "
                f"still recorded; only the cascade stops (#253)."
            )
            _record_successor_refused(queue, review_task_id, "stale_finding",
                                      "fix successor stopped", coordinator_notify_fn)
            return None

        # The operator ceiling remains the baseline. The quota-core citation
        # below may narrow it only for the pinned canary lineage.
        contract = _review_cascade_contract(queue, review_task)
        if not contract.enforced:
            _record_risk_tier_shadow(queue, review_task, "fix_legacy_cap")
        baseline_cap = contract.fix_round_cap(review_fix_max_rounds())
        tasks_by_id = _ancestor_tasks_by_id(queue, review_task)
        lineage_root_id = _lineage_root_task_id(tasks_by_id, review_task)
        # #1039: a per-lineage grant narrows the port ceiling, never widens it.
        # The canary below narrows again, so the cap in force is the minimum
        # of all three.
        fix_round_grant = lineage_fix_round_grant(tasks_by_id, review_task)
        if fix_round_grant is not None:
            baseline_cap = min(baseline_cap, fix_round_grant)
        # #1216: a superseding root counts against the lineage it replaced.
        inherited_rounds = lineage_inherited_fix_rounds(tasks_by_id, review_task)
        if inherited_rounds:
            baseline_cap = max(0, baseline_cap - inherited_rounds)
        # A prior evaluation may already have held this lineage at the canary
        # cap. That decision is durable: replay must not recompute against a
        # newer clock or a changed/missing contract and enqueue the held fix.
        held = queue.get_tokenomics_shadow_receipt(lineage_root_id)
        if (held and held.get("canary_applied") == 1
                and held.get("canary_reason") == "round_cap_reached"
                and held.get("canary_cea_receipt_id")):
            logger.info(
                "auto_enqueue_fix: lineage %s already has held canary fix %s; "
                "not re-evaluating review %s",
                lineage_root_id, held["canary_cea_receipt_id"], review_task_id)
            _record_successor_refused(queue, review_task_id, "owner_gate:canary_HELD",
                                      "canary continuation held", coordinator_notify_fn)
            return None
        try:
            prior_counterfactual = json.loads((held or {}).get("canary_counterfactual") or "null")
        except (TypeError, ValueError):
            prior_counterfactual = None
        same_review_observation = (
            isinstance(prior_counterfactual, dict)
            and "pending_reresolve" in prior_counterfactual
            and prior_counterfactual.get("review_task_id") == review_task_id)
        prior_switch_on = (same_review_observation
                           and prior_counterfactual.get("switch_on") is True)
        if prior_switch_on and prior_counterfactual.get("pending_reresolve"):
            _record_successor_refused(queue, review_task_id, "canary_pending_reresolve",
                                      "canary continuation held", coordinator_notify_fn)
            return None
        counterfactual_cap, canary_citation, canary_reason = _canary_round_cap(
            tasks_by_id, review_task, baseline_cap, queue, server_project)
        switch_enabled = _tokenomics_canary.rounds_cap_enabled()
        canary_pinned = _round_cap_pinned(tasks_by_id, review_task, queue, server_project)
        if prior_switch_on and not prior_counterfactual.get("pending_reresolve"):
            # #1039: the saved cap predates any grant that narrowed the lineage
            # since (review of PR #1072). The restored decision is durable, but
            # it may only narrow the cap in force, never widen it past the grant.
            counterfactual_cap = min(prior_counterfactual["counterfactual_cap"], baseline_cap)
            canary_citation = json.loads((held or {}).get("canary_recommendation_json") or "{}")
            canary_reason = (held or {}).get("canary_reason") or canary_reason
        max_rounds = counterfactual_cap if switch_enabled and canary_pinned else baseline_cap
        if canary_pinned:
            try:
                retry_on_sqlite_lock(
                    queue.record_shadow_rounds_vs_cap,
                    lineage_root_id,
                    recommended=(canary_citation or {}).get(
                        "recommended_max_review_fix_rounds"),
                    actual_cap=max_rounds)
            except Exception:
                logger.exception("auto_enqueue_fix: canary rounds citation failed for %s", lineage_root_id)
        # The lineage counter rides in the task context, so it survives a
        # server restart and counts ROUNDS rather than tasks. An in-memory
        # per-task_id counter (the transient-retry shape) could not work here:
        # every round mints new task ids, so it would always read zero.
        fix_round = review_ctx.get("fix_round", 0)
        if type(fix_round) is not int or fix_round < 0:
            raise MalformedStoredRow(f"malformed fix_round for task {review_task_id}")
        fix_round += 1
        if (switch_enabled and canary_pinned and not prior_switch_on
                and fix_round <= baseline_cap
                and canary_reason in ("contract_predates_latest_result",
                                      "contract_predates_latest_fix")):
            verdict_state = queue.get_exec_state(review_task_id)
            verdict_at = (verdict_state or {}).get("result_posted_at")
            if isinstance(verdict_at, (int, float)):
                retry_on_sqlite_lock(
                    queue.record_tokenomics_canary_receipt,
                    lineage_root_id,
                    decision_source=(canary_citation or {}).get("decision_source") or "baseline",
                    recommendation=canary_citation or {}, applied=False,
                    counterfactual=json.dumps({
                        "baseline_cap": baseline_cap, "counterfactual_cap": baseline_cap,
                        "round": fix_round, "would_fire": False,
                        "pending_reresolve": True, "switch_on": True,
                        "verdict_at": verdict_at, "review_task_id": review_task_id,
                        "stale_reason": canary_reason, "server_project": server_project,
                        "repo": repo, "repo_cwd": repo_cwd,
                        "require_repo_default": require_repo_default,
                    }), reason="switch_on:pending_reresolve", preserve_applied=True)
                _record_successor_refused(queue, review_task_id, "canary_pending_reresolve",
                                          "canary continuation held", coordinator_notify_fn)
                return None
        would_fire = (canary_pinned and counterfactual_cap < baseline_cap
                      and fix_round > counterfactual_cap and fix_round <= baseline_cap)
        if canary_pinned and not switch_enabled and not same_review_observation:
            try:
                pending = canary_reason in (
                    "contract_predates_latest_result", "contract_predates_latest_fix")
                verdict_state = queue.get_exec_state(review_task_id) if pending else None
                verdict_at = (verdict_state or {}).get("result_posted_at")
                pending = pending and isinstance(verdict_at, (int, float))
                shadow_counterfactual = {
                    "baseline_cap": baseline_cap,
                    "counterfactual_cap": counterfactual_cap,
                    "round": fix_round, "would_fire": would_fire,
                }
                if pending:
                    shadow_counterfactual.update({
                        "pending_reresolve": True, "verdict_at": verdict_at,
                        "review_task_id": review_task_id,
                        "stale_reason": canary_reason,
                        "server_project": server_project,
                    })
                retry_on_sqlite_lock(
                    queue.record_tokenomics_canary_receipt,
                    lineage_root_id,
                    decision_source=(canary_citation or {}).get("decision_source") or "baseline",
                    recommendation=canary_citation or {}, applied=False,
                    counterfactual=json.dumps(shadow_counterfactual),
                    reason="switch_off:pending_reresolve" if pending
                    else f"switch_off:{canary_reason}", preserve_applied=True)
            except Exception:
                logger.exception("auto_enqueue_fix: switch-off shadow receipt failed for %s", lineage_root_id)
        canary_fired = (switch_enabled and canary_pinned and max_rounds < baseline_cap
                        and fix_round > max_rounds and fix_round <= baseline_cap)
        if canary_fired and any(t.task_id == fix_task_id(review_task_id, fix_round)
                                for t in tasks_by_id.values()):
            # A switch turned on after baseline enqueue cannot retrospectively
            # claim it suppressed work that already exists.
            retry_on_sqlite_lock(
                queue.record_tokenomics_canary_receipt,
                lineage_root_id, decision_source="quota_core_contract",
                recommendation=canary_citation or {}, applied=False,
                counterfactual="", reason="fix_already_enqueued",
                preserve_applied=True)
            return None
        if switch_enabled and canary_pinned and not canary_fired and not prior_switch_on:
            try:
                retry_on_sqlite_lock(
                    queue.record_tokenomics_canary_receipt,
                    lineage_root_id, decision_source=(canary_citation or {}).get(
                        "decision_source") or "baseline",
                    recommendation=canary_citation or {}, applied=False,
                    counterfactual="", reason=(
                        "baseline_cap_reached" if fix_round > baseline_cap
                        else canary_reason), preserve_applied=True)
            except Exception:
                logger.exception("auto_enqueue_fix: canary shadow receipt failed for %s", review_task_id)
        if max_rounds <= 0 or fix_round > max_rounds:
            if canary_fired:
                counterfactual = {
                    "baseline_cap": baseline_cap, "effective_cap": max_rounds,
                    "round": fix_round, "would_have_enqueued_fix": True,
                }
                try:
                    queue.hold_tokenomics_canary_fix(
                        review_task, receipt_task_id=lineage_root_id,
                        fix_round=fix_round,
                        recommendation=canary_citation or {},
                        counterfactual=counterfactual)
                except Exception:
                    logger.exception("auto_enqueue_fix: canary HUMAN_GATE failed for %s", review_task_id)
                    try:
                        retry_on_sqlite_lock(
                            queue.record_tokenomics_canary_receipt,
                            lineage_root_id, decision_source="quota_core_contract",
                            recommendation=canary_citation or {}, applied=False,
                            counterfactual=json.dumps(counterfactual),
                            reason="human_gate_failed", preserve_applied=True)
                    except Exception:
                        logger.exception("auto_enqueue_fix: canary failure receipt failed for %s", lineage_root_id)
                    raise
            logger.warning(
                f"auto_enqueue_fix: review {review_task_id} requested changes but "
                f"the automated fix budget is spent (round {fix_round} > "
                f"max {max_rounds}) — stopping, this needs a human"
            )
            # #914: the PR comment needs a PR and is skipped on replay; the
            # durable marker and notice do not. Canary reasons cannot authorize
            # an extra round; only durable cap refusals can.
            grant_exhausted = (fix_round_grant is not None
                               and fix_round > fix_round_grant)
            # Reviews and failed tests share the same durable refusal contract.
            if not canary_fired:
                if grant_exhausted and not review_ctx.get("lineage_terminal_reason"):
                    # #1039: the typed event tells the lineage's grant apart
                    # from the port ceiling in GET /tasks/{id} and tasks.db.
                    # The marker below is durable, so a replayed result POST
                    # records the event once, like the comment and the notice.
                    try:
                        retry_on_sqlite_lock(
                            queue.record_exec_event,
                            review_task_id, "fix_grant_exhausted",
                            grant=fix_round_grant, round=fix_round, max=max_rounds)
                    except Exception:
                        logger.exception(
                            "auto_enqueue_fix: fix_grant_exhausted event failed for %s",
                            review_task_id)
                _record_successor_refused(
                    queue, review_task_id,
                    "fix_grant_exhausted" if grant_exhausted else "fix_rounds_exhausted",
                    f"round={fix_round} max={max_rounds}"
                    + (f" grant={fix_round_grant}" if fix_round_grant is not None else "")
                    + (f" inherited_rounds={inherited_rounds}" if inherited_rounds else ""),
                    coordinator_notify_fn)
            if canary_fired:
                _record_successor_refused(queue, review_task_id, "owner_gate:canary_HELD",
                                          "canary continuation held", coordinator_notify_fn)
            if failed_test:
                # A failed test has no reviewer comment to publish.
                return None
            # #314 §4 P0: replay 중에는 exhaustion PR comment를 게시하지 않는다(중복 방지).
            if suppress_side_effects:
                logger.debug(f"auto_enqueue_fix: replay 중 — fix-budget exhaustion comment skip "
                             f"(review {review_task_id})")
                return None
            # #314 재리뷰: fix-budget comment도 GitHub 외부 mutation → merge/review comment와 동일한
            # 원자 STOP admission. external_op_reserve가 같은 txn에서 runtime_stop 확인 후 admit할 때만
            # 게시(STOP이 먼저 linearize되면 차단). receipt(done)로 게시→기록 전 crash 중복도 방지.
            _cop = f"comment:fixbudget:{review_task_id}"
            _cresv = queue.external_op_reserve(
                _cop, pr_number=pr_number if isinstance(pr_number, int) else None)
            if not _cresv.get("admitted"):
                logger.warning(f"auto_enqueue_fix: fix-budget comment 억제 — STOP admission 거부 "
                               f"(review {review_task_id}, {_cresv.get('state')})")
            elif _cresv.get("state") == "done":
                logger.info(f"auto_enqueue_fix: fix-budget comment 이미 done(receipt) — skip")
            else:
                _announce_fix_budget_exhausted(
                    pr_number=pr_number, review_task_id=review_task_id,
                    max_rounds=max_rounds, findings=review_result.findings or [],
                    comment_fn=comment_fn, already_announced_fn=already_announced_fn,
                    queue=queue, repo=repo, repo_cwd=repo_cwd)
                try:
                    retry_on_sqlite_lock(queue.external_op_mark, _cop, "done")
                except Exception:
                    logger.exception(f"auto_enqueue_fix: external_op_mark({_cop}) 실패")
            return None

        findings = list(review_result.findings or [])
        if failed_test:
            script = (review_result.error_info or {}).get("script_test") if isinstance(
                review_result.error_info, dict) else None
            if isinstance(script, dict):
                for node_id in script.get("new_failures") or []:
                    finding = f"new failure: {node_id}"
                    if finding not in findings:
                        findings.append(finding)
        findings_text = _findings_block(findings)
        summary = (review_result.summary or "").strip()
        if not findings_text and not summary:
            logger.warning(
                f"auto_enqueue_fix: review {review_task_id} requested changes with "
                f"neither findings nor a summary — nothing to act on, skipping"
            )
            _record_successor_refused(queue, review_task_id, "no_actionable_findings",
                                      "fix successor stopped", coordinator_notify_fn)
            return None

        where = (f"PR #{pr_number}" if pr_number
                 else f"branch {cascade_branch!r}")
        parts = [
            f"Fix {where} per {review_task_id} "
            f"{'test failure' if failed_test else 'request_changes'} "
            f"(automated fix round {fix_round}/{max_rounds}).",
        ]
        for label, key in (("Source request", "chatgpt_request"),
                           ("Review reply", "chatgpt_reply")):
            source = review_ctx.get(f"{key}_url") or review_ctx.get(f"{key}_comment_id")
            if source:
                parts.append(f"{label}: {source}")
        if review_ctx.get("reviewed_sha"):
            parts.append(f"Reviewed head: {review_ctx['reviewed_sha']}")
        if summary:
            parts.append(f"\nReviewer summary: {summary}")
        if findings_text:
            parts.append(f"\nFindings to address:\n{findings_text}")
        parts.append(
            f"\nCommit to the SAME branch {cascade_branch!r} — do not open a "
            f"new PR. Reproduce each finding before fixing it, and say so if one "
            f"does not reproduce."
        )
        # #1040: the root's acceptance and test gate ride along verbatim and
        # untruncated. Every round reads the ROOT, so r2+ do not duplicate it.
        root_task = _lineage_root_implement(queue, review_task, tasks_by_id)
        if root_task is None:
            logger.warning(
                f"auto_enqueue_fix: no root implement task found for "
                f"{review_task_id} — fix description carries findings only (#1040)")
        elif (root_task.description or "").strip():
            parts.append(
                f"\nParent acceptance and test gate (verbatim from "
                f"{root_task.task_id}):\n"
                f"{extract_acceptance_sections(root_task.description)}")

        fix_context: dict = {
            "prev_task_id": review_task_id,
            "fix_round": fix_round,
            "review_findings": findings,
        }
        root_ctx = (root_task.context if root_task is not None
                    and isinstance(root_task.context, dict) else {})
        for key in ROOT_ACCEPTANCE_CONTEXT_KEYS:
            if key in root_ctx:
                fix_context[key] = root_ctx[key]
        if failed_test:
            fix_context["feedback"] = findings_text
        if fix_round_grant is not None:
            # Carried as the lineage minimum, so a successor never widens it.
            fix_context[FIX_ROUND_GRANT_KEY] = fix_round_grant
        inherited_tier = review_ctx.get("risk_tier")
        if type(inherited_tier) is int and 0 <= inherited_tier <= 3:
            fix_context["risk_tier"] = inherited_tier
        if pr_number is not None:
            # #186: lets the dispatcher check out the PR head for this task.
            fix_context["pr_number"] = pr_number
        for key in ("no_tester", "issue", "issue_title", "issue_body",
                    "issue_url", "repo"):
            if review_ctx.get(key) is not None:
                fix_context[key] = review_ctx[key]
        # #1411 review: the lineage's own implementer (explicit, else the
        # nearest implement row) is resolved before the pane_map default, and
        # only it may pin the fix row -- a pane_map role holder is not a
        # lineage fact and can name the reviewer.
        inherited = _fix_implementer_binding(queue, review_task, tasks_by_id,
                                             review_ctx.get("implementer_agent"))
        implementer_agent = (
            inherited
            or (default_agent_for_role("implementer", pane_map) if pane_map else None)
        )
        if implementer_agent:
            fix_context["implementer_agent"] = implementer_agent
        _carry_lineage_intent(fix_context, review_task, "implementer")
        if not fix_context.get("agent_override") and inherited:
            fix_context["agent_override"] = inherited

        # EGD Step 2 (#51): carry the contract's recommended round budget next
        # to the cap actually in force, so the gap between them is measurable
        # before anyone proposes enforcing it. Guarded separately from the
        # outer handler because that one returns None — losing an observation
        # must not read as "no fix task was created".
        citation = None
        try:
            citation = _shadow_rounds_citation(tasks_by_id, review_task, queue)
            fix_context["tokenomics_shadow"] = citation
        except Exception:
            logger.exception(
                f"auto_enqueue_fix: shadow rounds citation failed for "
                f"{review_task_id} — cascade continues on the stored contract")

        fix_id = fix_task_id(review_task_id, fix_round)
        # Cheap early-out with a legible log. It is NOT the guard — the
        # `enqueue` below is, because only the PRIMARY KEY is atomic.
        existing = queue.get_task(fix_id)
        if existing is not None:
            logger.info(
                f"auto_enqueue_fix: {fix_id} already exists for {review_task_id} "
                f"(status={existing.status!r}) — this review round already has "
                f"its fix task, not enqueueing another"
            )
            return None
        try:
            _enqueue_with_inherited_risk(queue, TaskRequest(
                task_id=fix_id,
                task_type="implement",  # type: ignore[arg-type]
                description="\n".join(parts),
                branch=cascade_branch,
                context=fix_context,
                project=_successor_project(queue, review_task, server_project),
            ), tasks_by_id, review_task, ingress="cascade.fix",
                successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE,
                coordinator_notify_fn=coordinator_notify_fn)
        except LineageSiblingActiveError as exc:
            _record_successor_refused(
                queue, review_task_id, exc.reason, str(exc), coordinator_notify_fn)
            return None
        except (sqlite3.IntegrityError, TaskAlreadyExistsError):
            if queue.get_task(fix_id) is None:
                raise  # An integrity failure without a winner is a real error.
            # A concurrent submission (or replay 재실행) won the insert. That is the
            # mechanism working, not an error: exactly one fix task exists.
            logger.info(
                f"auto_enqueue_fix: {fix_id} was created concurrently for "
                f"{review_task_id} — leaving the winner in place"
            )
            return None
        if citation is not None:
            try:
                retry_on_sqlite_lock(
                    queue.record_shadow_rounds_vs_cap,
                    fix_id,
                    recommended=citation["recommended_max_review_fix_rounds"],
                    actual_cap=max_rounds)
            except Exception:
                logger.exception(
                    f"auto_enqueue_fix: shadow_rounds_vs_cap receipt failed for "
                    f"{fix_id} — the fix task itself stands")
        logger.info(
            f"auto_enqueue_fix: enqueued {fix_id} for {review_task_id} "
            f"(round {fix_round}/{max_rounds})"
        )
        return fix_id
    except PausedError:
        # #314 §4 P0-2: STOP race — 부모(review) outbox reopen + 전파.
        try:
            retry_on_sqlite_lock(queue.outbox_reopen, review_task_id)
        except Exception:
            logger.exception(f"auto_enqueue_fix: outbox_reopen({review_task_id}) 실패")
        _record_successor_refused(queue, review_task_id, "owner_gate:runtime_STOP",
                                  "outbox reopened for resume", coordinator_notify_fn)
        raise
    except MalformedStoredRow as exc:
        record_cascade_enqueue_failure(queue, review_task_id, "fix", exc,
                                       coordinator_notify_fn)
        raise
    except AdmissionRefused as exc:
        _record_successor_refused(queue, review_task_id, f"admission:{exc.gate.reason}",
                                  str(exc), coordinator_notify_fn)
        return None
    except LineageHumanGateError as exc:
        logger.warning("auto_enqueue_fix: successor refused: %s", exc)
        _record_successor_refused(queue, review_task_id, exc.reason, str(exc),
                                  coordinator_notify_fn)
        return None
    except Exception as e:
        logger.warning(f"auto_enqueue_fix: unexpected error: {e}")
        record_cascade_enqueue_failure(queue, review_task_id, "fix", e,
                                       coordinator_notify_fn)
        return None


def _announce_fix_budget_exhausted(*, pr_number, review_task_id: str,
                                   max_rounds: int, findings: list,
                                   comment_fn=None, already_announced_fn=None,
                                   queue=None, repo: str = "", repo_cwd: str = "") -> None:
    """Say on the PR that automation has stopped. Best-effort, never raises.

    ⛔A silent stop is the worst outcome available here: the PR would simply go
      quiet after a rejection and look like it was still being worked on.

    ⛔Said ONCE per PR. #250 found 25 of these on PR #241, seven inside three
      minutes: every late or duplicate review result whose lineage was already
      over budget announced the same exhaustion again. The message is about the
      PR, not about the individual review task, so repeating it adds nothing and
      buries the one that mattered. When we cannot check (GitHub unreachable) we
      post — a missing escalation is worse than a duplicate one, and unlike
      spawning work a comment costs no provider invocation.
    """
    if not pr_number:
        return
    pr_number = int(pr_number)
    from agent_crew.github import get_repo
    _fix_repo = repo or (get_repo(cwd=repo_cwd) if repo_cwd else "") or ""

    # ⛔The claim comes FIRST, and it is a row, not a question. Asking GitHub
    #   "is the notice already there?" and then posting is check-then-act: two
    #   results completing together both read "no" and both post. Reproduced
    #   before fixing — two notices for one PR. This is the same reasoning that
    #   made the fix task id derived rather than checked in #244, applied to the
    #   thing #250 added right next to it.
    claim_token = ""
    claimed = True
    if queue is not None:
        try:
            claim_token = queue.claim_pr_announcement(
                pr_number, FIX_EXHAUSTED_KIND, claimed_by=review_task_id) or ""
            claimed = bool(claim_token)
        except Exception as e:  # noqa: BLE001 — telemetry never breaks a cascade
            logger.warning(f"auto_enqueue_fix: announcement claim failed: {e}")
            claim_token = ""
            claimed = True          # fall back to best-effort, never go silent
    if not claimed:
        logger.info(
            f"auto_enqueue_fix: another result already owns the exhaustion notice "
            f"for PR #{pr_number} — not repeating it for {review_task_id} (#250)"
        )
        return

    # Second line of defence, and the only one that sees OTHER crews: the claim
    # table is per-database, so a separate crew sharing this PR would not be in
    # it. Best-effort by nature — `None` means "could not tell", and we post.
    try:
        if already_announced_fn is not None:
            seen = already_announced_fn(pr_number, FIX_EXHAUSTED_MARKER)
        else:
            from agent_crew.github import pr_has_comment_containing

            seen = pr_has_comment_containing(pr_number, FIX_EXHAUSTED_MARKER, repo=_fix_repo)
    except Exception as e:  # noqa: BLE001
        # ⛔A failing best-effort check must not swallow the escalation. It is
        #   the same rule as `None`: when we cannot tell, we post.
        logger.warning(f"auto_enqueue_fix: prior-notice check failed for PR "
                       f"#{pr_number}: {e}")
        seen = None
    if seen is True:
        logger.info(
            f"auto_enqueue_fix: PR #{pr_number} already carries an exhaustion notice "
            f"— not repeating it for {review_task_id} (#250)"
        )
        # Keep the claim and mark it done: someone posted, so nobody should
        # post again, and releasing here would re-open the race on the next result.
        if queue is not None and claim_token:
            try:
                queue.mark_pr_announcement_posted(
                    pr_number, FIX_EXHAUSTED_KIND, claim_token)
            except Exception:  # noqa: BLE001
                pass
        return
    body = (
        f"{FIX_EXHAUSTED_MARKER} "
        f"(AGENT_CREW_REVIEW_FIX_MAX_ROUNDS={max_rounds}).\n\n"
        f"The reviewer still requests changes after {max_rounds} automated "
        f"round(s), so the loop has stopped rather than spend another one. "
        f"Latest review task: `{review_task_id}`.\n\n"
        + ("**Outstanding findings:**\n"
           + "\n".join(f"- {str(f)[:MAX_FINDING_CHARS]}" for f in findings[:MAX_EMBEDDED_FINDINGS])
           if findings else "")
        + "\n\nA human needs to decide the next move."
    )
    # ⛔Last check before the external side effect. Everything above may have
    #   taken time — a GitHub read, a large findings render — and a lease that
    #   expired in the meantime means someone else now owns this notice. A
    #   comment cannot be un-posted, so a worker that has lost the claim must
    #   not post at all, rather than post and discover the loss afterwards.
    if queue is not None and claim_token:
        try:
            if not queue.owns_pr_announcement(pr_number, FIX_EXHAUSTED_KIND, claim_token):
                logger.warning(
                    f"auto_enqueue_fix: lost the exhaustion-notice claim for PR "
                    f"#{pr_number} before posting (lease taken over) — not posting "
                    f"for {review_task_id}"
                )
                return
        except Exception:  # noqa: BLE001
            pass            # cannot verify ownership → fall through and post

    if not _fix_repo:
        logger.warning(
            f"auto_enqueue_fix: canonical repo identity unresolved — not posting the "
            f"fix-budget notice for PR #{pr_number}, mutation 0"
        )
        if queue is not None and claim_token:
            try:
                queue.release_pr_announcement(pr_number, FIX_EXHAUSTED_KIND, claim_token)
            except Exception:  # noqa: BLE001
                pass
        return

    try:
        if comment_fn is not None:
            comment_fn(pr_number, body)
        else:
            from agent_crew.github import post_pr_comment

            if not post_pr_comment(pr_number, body, repo=_fix_repo):
                raise RuntimeError(
                    f"post_pr_comment returned False for PR #{pr_number} "
                    f"(gh not installed, repo unresolved, or gh exited non-zero)"
                )
    except Exception as e:  # noqa: BLE001
        # ⛔Give the claim back. A failed post that kept its claim would
        #   suppress the escalation forever — the PR would go quiet, which is
        #   the outcome this notice exists to prevent.
        logger.warning(f"auto_enqueue_fix: could not comment on PR #{pr_number}: {e}")
        if queue is not None and claim_token:
            try:
                queue.release_pr_announcement(
                    pr_number, FIX_EXHAUSTED_KIND, claim_token)
            except Exception:  # noqa: BLE001
                pass
        return
    if queue is not None and claim_token:
        try:
            if not queue.mark_pr_announcement_posted(
                    pr_number, FIX_EXHAUSTED_KIND, claim_token):
                # We posted, but the row is no longer ours. Say so: this is the
                # one case where a duplicate notice can still reach the PR, and
                # a silent log would hide it from whoever investigates.
                logger.warning(
                    f"auto_enqueue_fix: posted the exhaustion notice for PR "
                    f"#{pr_number} but the claim had already been taken over — "
                    f"a duplicate notice is possible"
                )
        except Exception:  # noqa: BLE001
            pass


def _successor_project(queue, parent_task, server_project: Optional[str] = None) -> str:
    """The project a cascade successor is admitted under (§7.1 step 2, s4j).

    The parent row is the queue identity that actually applies: a successor
    belongs to the same project as the task that produced it, which is also
    what the cross-project guards above compare against. The queue's own
    directory identity is the fallback for a parent row admitted before
    ``project`` was populated; the server's project is preferred over that
    because it was configured rather than inferred.
    """
    for candidate in (getattr(parent_task, "project", "") or "",
                      str(server_project or ""),
                      getattr(queue, "project_identity", "") or ""):
        named = str(candidate).strip()
        if named:
            return named
    return ""


def _resolution_scope(impl_ctx, pushed_commit):
    return (
        f" Independently compare the approved change at {impl_ctx.get('rebase_source_sha')} "
        f"with the resolution at {pushed_commit} on base {impl_ctx.get('rebase_onto_sha')}. "
        "Check every resolved hunk against both sides before approving equivalence. "
        "Return request_changes for any behaviour change."
    )


def _verified_resolution(queue, parent, head):
    """The admission, transactional artifact and original submission must agree."""
    if not parent or parent.task_type != "implement" or parent.status != "completed" or not head:
        return False
    ctx = parent.context
    event_id = ctx.get("conflict_rebase_admission_id")
    admission = _resolution_admission(queue, parent)
    proof = ctx.get("result_artifact")
    outbox = queue.outbox_get(parent.task_id) or {}
    if outbox.get("state") not in ("applied", "replaying"):
        return False
    submitted = json.loads(outbox.get("result_json") or "{}")
    return bool(admission and isinstance(proof, dict)
                and proof.get("kind") == "rebase" and proof.get("commit") == head
                and proof.get("conflict_rebase_admission_id") == event_id
                and submitted.get("status") == "completed" and submitted.get("commit") == head
                and submitted.get("task_id") == parent.task_id
                and submitted.get("branch") == parent.branch
                and submitted.get("pr_number") == admission["pr_number"])


def resolution_review_matches(queue, review, head):
    """A marker alone cannot confer review scope on a standing verdict."""
    from agent_crew.lineage_human_gate import _checked_review_sha

    ctx = review.context
    parent = queue.get_task(ctx.get("prev_task_id", ""), compact=True)
    return (_verified_resolution(queue, parent, head)
            and review.project == parent.project and review.branch == parent.branch
            and not ctx.get("no_tester") and _checked_review_sha(ctx, expected_pr=review.pr_number) == head
            and all(ctx.get(k) == parent.context.get(k)
                    for k in ("conflict_rebase_admission_id", "repo", "pr_number"))
            and _resolution_scope(parent.context, head) in review.description)


def _existing_successor(queue, requested, existing_id, notify):
    """Replay only the same bound task. Never adopt a different reservation."""
    ctx = requested.context
    if "conflict_rebase_admission_id" not in ctx:
        return existing_id
    existing = queue.get_task(existing_id)
    if (existing and existing_id == requested.task_id and existing.task_type == requested.task_type
            and existing.project == requested.project and existing.branch == requested.branch
            and existing.description == requested.description
            and all(existing.context.get(k) == ctx.get(k) for k in (
                "prev_task_id", "conflict_rebase_admission_id", "reviewed_sha", "repo",
                "pr_number", "no_tester", "test_scope", "base_branch"))):
        if existing.status in ("pending", "in_progress"):
            return existing_id
        if existing.status == "completed":
            if existing.task_type == "review":
                from agent_crew.github import PR_HEAD_UNAVAILABLE, independent_review_for_head
                head, _, _, reason = independent_review_for_head(
                    queue, ctx["pr_number"], ctx["repo"], existing_id)
                if not head and reason == PR_HEAD_UNAVAILABLE:
                    return _defer_successor(queue, ctx["prev_task_id"],
                                            "auto_enqueue_review", reason)
                if head == ctx["reviewed_sha"] and resolution_review_matches(queue, existing, head):
                    return existing_id
            else:
                record = (existing.error_info or {}).get("script_test") or {}
                if (record.get("effective_test_scope") == "full_suite"
                        and record.get("head_sha") == ctx["reviewed_sha"]
                        and record.get("outcome") == "PASSED"):
                    return existing_id
    _record_successor_refused(queue, ctx["prev_task_id"], "conflict_resolution_duplicate",
                              f"cannot reuse {existing_id} for {requested.task_id}", notify)
    return None


def auto_enqueue_review(
    queue: TaskQueue,
    impl_task_id: str,
    pr_number: Optional[int] = None,
    *,
    pane_map: Optional[dict] = None,
    server_project: Optional[str] = None,
    pr_state_fn=None,
    result=None,
    repo_cwd: str = "",
    coordinator_notify_fn=None,
    reviewer_provider: str = "",
    reopen_on_pause: bool = True,
) -> str | ReviewRoundCapReached | SuccessorDeferred | None:
    """Create the review task that follows a completed impl task.

    ``result`` is the implementer's own report (#305). When it names a branch
    that differs from the task's, THAT is where the work is and the review is
    routed there — see ``_review_target`` below.

    Returns the new review task_id, or ``None`` when no review is created.
    Unexpected failures are recorded on the predecessor and noticed.
    """
    try:
        impl_task = queue.get_task(impl_task_id)
        if impl_task is None:
            raise LookupError(f"missing predecessor {impl_task_id}")
        impl_ctx = impl_task.context if isinstance(impl_task.context, dict) else {}
        # The whole review/test contract, as admission decided it (§11.2 #14).
        # Everything below reads this; nothing below classifies anything.
        contract = _cascade.stored(impl_task)
        enforce_risk_tier = contract.enforced
        risk = dict(contract.metadata)
        if not enforce_risk_tier:
            _record_risk_tier_shadow(queue, impl_task, "review_enqueued")
        # The gate itself is admission's decision; whether it has been resolved
        # is durable state on the row, which is a read, not a judgement.
        if enforce_risk_tier and contract.human_gate_required and not impl_ctx.get("tier3_gate_approved"):
            gate_id = f"risk-tier3-{impl_task_id}"
            if not any(g.id == gate_id for g in queue.list_gates()):
                queue.create_gate(GateRequest(
                    id=gate_id, type="approval",
                    kind="review", target_task_id=impl_task_id,
                    message=(f"Tier 3 human/independent gate for {impl_task_id}: "
                             "irreversible or external work must be explicitly approved "
                             "before review/test continuation."),
                ))
            logger.warning("auto_enqueue_review: Tier 3 task %s held at %s", impl_task_id, gate_id)
            _record_successor_refused(queue, impl_task_id, "HUMAN_GATE:tier3",
                                      "review successor stopped", coordinator_notify_fn)
            return None
        from agent_crew.github import get_repo
        _impl_repo = (impl_ctx.get("repo") or "") or (
            get_repo(cwd=repo_cwd) if repo_cwd else "") or ""

        # #305: route to where the implementer actually pushed, not to the
        # branch the TASK happened to name.
        # ⛔A watch-ingested issue task carries `branch: main` and no PR,
        #   because an issue has no branch. The implementer creates one and
        #   says so; before this the cascade never looked, so the reviewer was
        #   told to `gh pr list --head main`, found nothing, and returned an
        #   accurate `request_changes` about routing that then drove a fix
        #   round against `main` (measured 2026-09-14, review-9aeb0354).
        #
        # ⛔Only overrides what the result actually reports. No existing agent
        #   fills these fields — they did not exist until #305 — so a result
        #   that says nothing must leave routing byte-for-byte as it was.
        _pushed_branch = (getattr(result, "branch", "") or "").strip()
        _pushed_commit = (getattr(result, "commit", "") or "").strip()
        if "conflict_rebase_admission_id" in impl_ctx and (
                not _verified_resolution(queue, impl_task, _pushed_commit)
                or _pushed_branch != impl_task.branch
                or pr_number not in (None, impl_ctx.get("pr_number"))):
            _record_successor_refused(queue, impl_task_id, "conflict_resolution_unverified",
                                      "no matching verified push", coordinator_notify_fn)
            return None
        if _pushed_branch and _pushed_branch != impl_task.branch:
            logger.info(
                f"auto_enqueue_review: {impl_task_id} pushed to {_pushed_branch!r} "
                f"but its task named {impl_task.branch!r} — routing the review to "
                f"the pushed branch (#305)"
            )
            impl_task = replace(impl_task, branch=_pushed_branch)

        # ⛔The PR this task is about is not necessarily the one the RESULT
        #   names. Both transports pass `result.pr_number`, and an agent may
        #   simply omit it — while the task context has carried the PR since it
        #   was created. Gating on the argument alone therefore read "no PR"
        #   for a task whose PR was merged, and cheerfully queued a review of
        #   a closed artifact (review of PR #251). Resolve the effective PR
        #   once, and use that everywhere below: the gate, the freshness
        #   directive, and the review context the next hop is gated on.
        if pr_number is None:
            ctx_pr = impl_ctx.get("pr_number")
            if isinstance(ctx_pr, int) or (isinstance(ctx_pr, str) and ctx_pr.isdigit()):
                pr_number = int(ctx_pr)
                logger.info(
                    f"auto_enqueue_review: {impl_task_id} reported no pr_number; "
                    f"using #{pr_number} from the task context"
                )

        # Keep cross-project tasks out of this server's review and notice path.
        impl_project = impl_task.project
        if impl_project and server_project and impl_project != server_project:
            logger.warning(
                f"auto_enqueue_review: skipping cross-project review — "
                f"impl project={impl_project!r}, server project={server_project!r}"
            )
            _record_successor_refused(queue, impl_task_id, "cross_project",
                                      "successor belongs to another project", coordinator_notify_fn)
            return None

        # #1022: a declared report has no PR by contract, so there is nothing
        # to review and no PR to ask a retry for.
        if declared_artifact_kind(impl_task) == "report":
            logger.info(
                f"auto_enqueue_review: {impl_task_id} declared artifact_kind=report "
                f"— no review, no PR-opening retry (#1022)"
            )
            _record_successor_refused(queue, impl_task_id, "artifact_report",
                                      "review successor stopped", coordinator_notify_fn)
            return None

        # A crew-run branch's CLI may open the PR after this result (#666).
        # All other pushed branches need a PR before a reviewer is enqueued.
        if (pr_number is None and impl_task.branch
                and impl_ctx.get("crew_run_branch") is not True):
            from agent_crew.github import pr_number_for_branch

            found_pr = pr_number_for_branch(
                impl_task.branch, repo=_impl_repo or None, state="open"
            )
            if found_pr is not None and pr_is_actionable(
                found_pr, pr_state_fn=pr_state_fn, repo=_impl_repo, repo_cwd=repo_cwd
            )[0]:
                pr_number = found_pr
            else:
                reason = "no_pr_for_review"
                retry_on_sqlite_lock(queue.patch_context, impl_task_id, {
                    "review_blocked_reason": reason,
                    "review_target_branch": impl_task.branch,
                })
                try:
                    retry_attempt = int(impl_ctx.get("retry_attempt") or 0)
                except (TypeError, ValueError):
                    retry_attempt = MAX_TASK_RETRIES
                retry_id = ""
                if retry_attempt < MAX_TASK_RETRIES:
                    retry_id = f"retry-{impl_task_id}-a{retry_attempt + 1}"
                    retry_context = successor_context(impl_ctx)
                    retry_context.update({
                        "prev_task_id": impl_task_id,
                        "original_task_id": impl_task_id,
                        "retry_of": impl_task_id,
                        "retry_attempt": retry_attempt + 1,
                        "retry_reason": reason,
                        "lineage_root_task_id": (
                            impl_ctx.get("lineage_root_task_id") or impl_task_id),
                    })
                    _carry_lineage_intent(retry_context, impl_task, "implementer")
                    retry_task = TaskRequest(
                        task_id=retry_id, task_type="implement",
                        description=(
                            f"Open a PR for pushed branch {impl_task.branch!r} "
                            f"and report its pr_number. Do not reimplement the code.\n\n"
                            f"Original task: {impl_task.description}"
                        ),
                        branch=impl_task.branch,
                        priority=DefaultPriority.for_retry(impl_task.priority),
                        context=retry_context,
                        project=_successor_project(queue, impl_task, server_project),
                    )
                    try:
                        _enqueue_with_inherited_risk(
                            queue, retry_task,
                            _ancestor_tasks_by_id(queue, impl_task),
                            impl_task, ingress="retry.failed_task",
                            successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE,
                            coordinator_notify_fn=coordinator_notify_fn,
                        )
                    except TaskAlreadyExistsError:
                        pass  # The same result was replayed.
                    else:
                        logger.info("auto_enqueue_review: %s will open the PR", retry_id)
                if retry_id and queue.get_task(retry_id) is not None:
                    retry_on_sqlite_lock(
                        queue.patch_context, impl_task_id, {"review_retry_task_id": retry_id})
                from agent_crew.server import coordinator_notice_once

                notice_kind = reason if retry_id else "no_pr_for_review_exhausted"
                if not retry_id:
                    _record_successor_refused(queue, impl_task_id, notice_kind,
                                              "retry cap exhausted; open a PR for the pushed branch", coordinator_notify_fn)
                    retry_on_sqlite_lock(queue.patch_context, impl_task_id, {
                        "review_blocked_reason": notice_kind,
                    })
                if retry_id:
                    coordinator_notice_once(
                        queue, impl_ctx.get("lineage_root_task_id") or impl_task_id,
                        notice_kind,
                        f"reason={reason} branch={impl_task.branch} implementer_retry={retry_id}",
                        coordinator_notify_fn,
                    )
                logger.warning(
                    "auto_enqueue_review: %s has no open PR for branch %s",
                    impl_task_id, impl_task.branch,
                )
                return None

        # #250: reviewing a merged/closed PR cannot change the artifact.
        if (pr_stop := _skip_terminal_pr(queue, "auto_enqueue_review", impl_task_id, pr_number,
                             pr_state_fn=pr_state_fn, repo=_impl_repo, repo_cwd=repo_cwd)):
            if pr_stop == "unknown" and _is_admitted_resolution(impl_task):
                # #1328: the one admitted resolution is not refused by a miss.
                return _defer_successor(queue, impl_task_id, "auto_enqueue_review",
                                        "PR state unknown")
            _record_successor_refused(queue, impl_task_id, f"pr_{pr_stop}",
                                      "review successor stopped", coordinator_notify_fn)
            return None

        # #161: no-PR guard — if the impl task has neither a branch nor a
        # pr_number, there is nothing for the reviewer to locate. Retrying
        # will also fail, creating an unbounded loop. Skip auto-review
        # and log so the operator can investigate.
        if not impl_task.branch and pr_number is None:
            logger.warning(
                f"auto_enqueue_review: skipping — impl task {impl_task_id} has "
                f"no branch and no pr_number; reviewer has nothing to find (#161)"
            )
            _record_successor_refused(
                queue, impl_task_id, "no_branch_no_pr",
                "implementer reported neither a branch nor a PR",
                coordinator_notify_fn)
            return None

        # Build a freshness directive that is unambiguous about reviewing
        # the live PR HEAD, not a stale local copy or an earlier round.
        if pr_number is not None:
            pr_directive = (
                f"\n\nFRESHNESS: review PR #{pr_number} at its CURRENT head. "
                f"Run `gh pr diff {pr_number}` (and/or "
                f"`gh pr view {pr_number} --json commits`) FIRST. Do NOT "
                f"reuse line numbers from any earlier review round — they "
                f"reference the prior commit. Pin every finding to the "
                f"latest commit's file:line."
            )
        else:
            pr_directive = (
                f"\n\nFRESHNESS: identify the PR for branch "
                f"{impl_task.branch!r} via `gh pr list --head "
                f"{impl_task.branch}`, then `gh pr diff <num>` to fetch "
                f"the live head before pinning findings. Do NOT review "
                f"from a stale local copy."
            )

        # A role-default implementation may have neither an override nor a
        # pane (headless dispatcher). Use the worker that actually ran it.
        implementer_agent = (
            (queue.get_attribution(impl_task_id) or {}).get("agent")
            or impl_ctx.get("agent_override")
            or impl_ctx.get("implementer_agent")
            or (default_agent_for_role("implementer", pane_map) if pane_map else None)
        )

        review_context = {
            "checklist_layers": ["test_quality", "code_quality", "business_gap"],
            "reviewer_rejects_happy_path_only": True,
            "instructions": (
                "3-layer review: "
                "1) test_quality — coverage, edge cases, mocks; "
                "2) code_quality — naming, error handling, SOLID; "
                "3) business_gap — requirements met, logging, observability."
                + pr_directive
            ),
            "prev_task_id": impl_task_id,
            "pr_number": pr_number,
        }
        prior_fix_round = impl_ctx.get("fix_round", 0)
        if type(prior_fix_round) is not int or prior_fix_round < 0:
            raise MalformedStoredRow(f"malformed fix_round for task {impl_task_id}")
        if prior_fix_round > 0:
            prior_review = next((
                task for candidate in (impl_ctx.get("prev_task_id"),
                                       impl_ctx.get("review_task_id"))
                if isinstance(candidate, str) and candidate
                if (task := queue.get_task(candidate)) is not None
                and task.task_type == "review"
            ), None)
            if prior_review is not None:
                prior_result = queue.get_result(prior_review.task_id)
                if prior_result is not None:
                    round_no = max(1, prior_fix_round)
                    review_context["prior_review_task_id"] = prior_review.task_id
                    review_context["instructions"] += (
                        f"\n\nPRIOR REVIEW FINDINGS (round {round_no}, from "
                        f"{prior_review.task_id}) - verify each is resolved at the "
                        "current head; state per finding resolved/unresolved:\n"
                        + _findings_block(prior_result.findings or [])
                    )
        if enforce_risk_tier:
            review_context.update(risk)
        # The duplicate-review survivor needs the parent's declared tier even
        # when CEA admission is observing in shadow mode. The review may be
        # refused before a blocked row exists, leaving only this context to
        # hand its tier to the survivor.
        parent_tier = impl_ctx.get("risk_tier")
        if type(parent_tier) is int and 0 <= parent_tier <= 3:
            review_context.setdefault("risk_tier", parent_tier)
        if enforce_risk_tier and impl_ctx.get("tier3_gate_approved"):
            review_context["tier3_gate_approved"] = True
        if enforce_risk_tier and contract.review_mode:
            review_context["review_mode"] = contract.review_mode
            review_context["instructions"] += "\n\nTier 2: perform an adversarial independent review; actively seek regression and safety gaps."
        if implementer_agent:
            review_context["implementer_agent"] = implementer_agent
        if impl_ctx.get("no_tester"):
            review_context["no_tester"] = True
        # #244: carry the fix-round counter along the lineage. Without this the
        # counter resets every time a fix task produces a fresh review, and the
        # cap that makes review→fix safe to automate would never be reached.
        for key in ("fix_round", "issue", "issue_title", "issue_body", "issue_url"):
            if impl_ctx.get(key) is not None:
                review_context[key] = impl_ctx[key]
        if _impl_repo:
            review_context["repo"] = _impl_repo
        _carry_lineage_intent(review_context, impl_task, "reviewer")

        # #305: pin the review to the commit the implementer actually pushed.
        # ⛔Only when it is a real object id — `TaskResult` normalises anything
        #   else away, so a report of `"HEAD"` leaves the task's own pin alone
        #   rather than replacing it with a string no consumer can compare.
        #   #304 compares `reviewed_sha` for equality against a live head, and
        #   a junk pin there would read as "the head moved" forever.
        if _pushed_commit:
            review_context["reviewed_sha"] = _pushed_commit

        if impl_ctx.get("auto_rebase_of"):
            review_context["instructions"] += (
                f"\n\nCheck the conflict resolution against the original PR head "
                f"{impl_ctx.get('rebase_source_sha')} and origin/{impl_ctx.get('rebase_onto')}. "
                "Request changes if the new head drops either side's intent."
            )

        approved_sha = _approved_test_fix_sha(queue, impl_task)
        if (not impl_ctx.get("auto_batch_sources") and approved_sha and _pushed_commit
                and _pushed_commit.lower() != approved_sha.lower()):
            review_context["delta_review"] = True
            review_context["approved_sha"] = approved_sha
            review_context["instructions"] += (
                f"\n\nReview only the delta {approved_sha}..{_pushed_commit}. "
                "Verify the test fix and its "
                "regression risk; the earlier approval covers the unchanged code."
            )

        # #164: compact review description — avoid re-injecting the full
        # original spec into the reviewer's context. The reviewer should
        # use get_task(prev_task_id) when the full spec is needed.
        if pr_number is not None:
            compact_desc = f"Review PR #{pr_number} for task {impl_task_id}."
        else:
            compact_desc = (
                f"Review branch {impl_task.branch!r} for task {impl_task_id}."
            )
        if impl_ctx.get("artifact_kind") == "rebase" and impl_ctx.get("auto_rebase_of"):
            # The ChatGPT carrier includes explicit scope from the description.
            compact_desc += _resolution_scope(impl_ctx, _pushed_commit)
            if "conflict_rebase_admission_id" in impl_ctx:
                review_context["conflict_rebase_admission_id"] = impl_ctx["conflict_rebase_admission_id"]
                review_context["no_tester"] = False

        # #314 §4 P0-1: 결정론 successor id(stable transition key) — UUID 금지. crash 후 replay가
        # 같은 (impl parent, review, fix_round)에 대해 동일 id를 만들어 PK dedup으로 at-most-once.
        _round = prior_fix_round
        review_id = f"review-{impl_task_id}-r{_round}"
        review_req = TaskRequest(
            task_id=review_id,
            task_type="review",  # type: ignore[arg-type]
            priority=impl_task.priority,
            description=compact_desc,
            branch=impl_task.branch,
            context=review_context,
            project=_successor_project(queue, impl_task, server_project),
        )
        provider = (review_context.get("agent_override")
                    or review_context.get("reviewer_agent") or reviewer_provider
                    or (default_agent_for_role("reviewer", pane_map) if pane_map else None)
                    or baseline_agent_for_role("reviewer"))
        blocked = _review_round_cap(queue, impl_task, review_id, provider,
                                    pr_number, review_context.get("reviewed_sha", ""),
                                    coordinator_notify_fn)
        if blocked is not None:
            return blocked
        try:
            _enqueue_with_inherited_risk(
                queue, review_req, _ancestor_tasks_by_id(queue, impl_task),
                impl_task, ingress="cascade.review",
                successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE,
                coordinator_notify_fn=coordinator_notify_fn)
        except TaskAlreadyExistsError:
            # 이미 생성됨(replay 재실행/중복 cascade) → 멱등 no-op.
            return _existing_successor(queue, review_req, review_id, coordinator_notify_fn)
        except DuplicateReviewError as exc:
            return _existing_successor(queue, review_req, exc.existing_task_id, coordinator_notify_fn)
        return review_id
    except PausedError:
        # #314 §4 P0-2: STOP race — successor enqueue가 원자 거부됨. 부모(impl) outbox를 reopen해
        # 재개 후 result-carrying replay로 이 review를 복구하고, PausedError를 전파(handler suppressed 200).
        if reopen_on_pause:
            try:
                reopen_fn = (queue.outbox_reopen_applied
                             if _is_admitted_resolution(impl_task) else queue.outbox_reopen)
                retry_on_sqlite_lock(reopen_fn, impl_task_id)
            except Exception:
                logger.exception(f"auto_enqueue_review: outbox_reopen({impl_task_id}) 실패")
        _record_successor_refused(queue, impl_task_id, "owner_gate:runtime_STOP",
                                  "outbox reopened for resume", coordinator_notify_fn)
        raise
    except MalformedStoredRow as exc:
        record_cascade_enqueue_failure(queue, impl_task_id, "review", exc,
                                       coordinator_notify_fn)
        raise
    except AdmissionRefused as exc:
        _record_successor_refused(queue, impl_task_id, f"admission:{exc.gate.reason}",
                                  str(exc), coordinator_notify_fn)
        return None
    except LineageHumanGateError as exc:
        logger.warning("auto_enqueue_review: successor refused: %s", exc)
        _record_successor_refused(queue, impl_task_id, exc.reason, str(exc),
                                  coordinator_notify_fn)
        return None
    except Exception as e:
        logger.warning(f"auto_enqueue_review: unexpected error: {e}")
        record_cascade_enqueue_failure(queue, impl_task_id, "review", e,
                                       coordinator_notify_fn)
        return None


def auto_enqueue_test(
    queue: TaskQueue,
    review_task_id: str,
    *,
    pane_map: Optional[dict] = None,
    server_project: Optional[str] = None,
    pr_state_fn=None,
    repo: str = "",
    repo_cwd: str = "",
    tester_agent: Optional[str] = None,
    coordinator_notify_fn=None,
    reopen_on_pause: bool = True,
) -> str | SuccessorDeferred | None:
    """Create the test task that follows an approved review.

    ``tester_agent`` is the tester role's agent (default: the role-mapping
    default). A script tester (#772) calls no provider, so no provider
    cooldown can skip its stage.

    Returns the new test task_id, or ``None`` when no test is created
    (review missing/rejected, exception).
    """
    try:
        review_task = queue.get_task(review_task_id)
        if review_task is None:
            raise LookupError(f"missing predecessor {review_task_id}")

        # Use the defensive verdict resolver from loop.py so reviewers that
        # post `verdict=null` with empty findings still trip the auto-test
        # (#100).
        review_result = queue.get_result(review_task_id)
        if not review_result:
            raise LookupError(f"missing result for {review_task_id}")
        if _resolve_verdict(review_result) != "approve":
            return None

        # Propagate upstream agent identities so review/test fallback can
        # avoid self-review and self-test (#117).
        review_ctx = review_task.context if isinstance(review_task.context, dict) else {}
        if review_ctx.get("auto_batch_abandoned"):
            _record_successor_refused(queue, review_task_id, "integration_wait_expired",
                                      "source tests resumed; no duplicate union suite", coordinator_notify_fn)
            return None
        cascade_branch = (review_ctx.get("cascade_branch")
                          if review_ctx.get("duplicate_review_lineage_from") else None)
        cascade_branch = cascade_branch or review_task.branch
        contract = _review_cascade_contract(queue, review_task)
        tasks_by_id = _ancestor_tasks_by_id(queue, review_task)
        if (_tokenomics_canary.rounds_cap_enabled()
                and _round_cap_pinned(tasks_by_id, review_task, queue, server_project)):
            try:
                _, citation, reason = _canary_round_cap(
                    tasks_by_id, review_task,
                    contract.fix_round_cap(review_fix_max_rounds()), queue, server_project)
                retry_on_sqlite_lock(
                    queue.record_tokenomics_canary_receipt,
                    _lineage_root_task_id(tasks_by_id, review_task),
                    decision_source=(citation or {}).get(
                        "decision_source") or "baseline",
                    recommendation=citation or {}, applied=False,
                    counterfactual="", reason=(
                        "cap_not_reached" if reason == "cap_not_reached" else reason),
                    preserve_applied=True)
            except Exception:
                logger.exception("auto_enqueue_test: canary receipt failed for %s", review_task_id)
        enforce_risk_tier = contract.enforced
        if not enforce_risk_tier:
            _record_risk_tier_shadow(queue, review_task, "test_enqueued")
        # An approved Tier 3 test gate replays this exact transition.  The
        # durable receipt lives on the reviewed task, so a restart/replay does
        # not create a second gate or strand the already-approved lineage.
        if (enforce_risk_tier and contract.human_gate_required
                and not review_ctx.get("tier3_gate_approved")):
            gate_id = f"risk-tier3-test-{review_task_id}"
            if not any(g.id == gate_id for g in queue.list_gates()):
                queue.create_gate(GateRequest(
                    id=gate_id, type="approval",
                    kind="test", target_task_id=review_task_id,
                    message=(f"Tier 3 human/independent gate for {review_task_id}: "
                             "approve before test continuation."),
                ))
            _record_successor_refused(queue, review_task_id, "HUMAN_GATE:tier3",
                                      "test continuation held", coordinator_notify_fn)
            return None
        from agent_crew.github import get_repo
        def lineage_field(field: str) -> str:
            current = review_task
            seen: set[str] = set()
            while current is not None and current.task_id not in seen:
                seen.add(current.task_id)
                current_ctx = current.context if isinstance(current.context, dict) else {}
                value = current_ctx.get(field)
                if isinstance(value, str) and value.strip():
                    return value.strip()
                parent_id = current_ctx.get("prev_task_id")
                current = tasks_by_id.get(parent_id) if isinstance(parent_id, str) else None
            return ""

        _test_repo = repo or lineage_field("repo") or (
            get_repo(cwd=repo_cwd) if repo_cwd else "") or ""
        _test_base_branch = lineage_field("base_branch")
        admitted_resolution = is_admitted_resolution_review(queue, review_task)
        if admitted_resolution:
            from agent_crew.github import PR_HEAD_UNAVAILABLE, independent_review_for_head
            head, _, _, reason = independent_review_for_head(
                queue, review_ctx["pr_number"], _test_repo, review_task_id)
            if not head and reason == PR_HEAD_UNAVAILABLE:
                # Unknown is neither an approval nor a refusal of this head.
                return _defer_successor(queue, review_task_id, "auto_enqueue_test", reason)
            if (not head or review_ctx.get("repo") != _test_repo
                    or not resolution_review_matches(queue, review_task, head)):
                _record_successor_refused(queue, review_task_id, "conflict_resolution_unverified",
                                          reason if not head else "review scope or admission mismatch",
                                          coordinator_notify_fn)
                return None
        implementer_agent = review_ctx.get("implementer_agent")
        reviewer_agent = (
            review_ctx.get("agent_override")
            or (default_agent_for_role("reviewer", pane_map) if pane_map else None)
        )

        pr_number = review_ctx.get("pr_number")
        # #250: same gate — a merged PR does not need testing on our account.
        if (pr_stop := _skip_terminal_pr(queue, "auto_enqueue_test", review_task_id, pr_number,
                             pr_state_fn=pr_state_fn, repo=_test_repo, repo_cwd=repo_cwd)):
            if pr_stop == "unknown" and admitted_resolution:
                # #1328: transient PR-state miss defers the mandatory full test.
                return _defer_successor(queue, review_task_id, "auto_enqueue_test",
                                        "PR state unknown")
            _record_successor_refused(queue, review_task_id, f"pr_{pr_stop}",
                                      "test successor stopped", coordinator_notify_fn)
            return None
        test_id = f"test-{review_task_id}"
        existing_test = queue.get_task(test_id)
        if existing_test and "conflict_rebase_admission_id" not in review_ctx:
            return test_id
        tester_agent = tester_agent or baseline_agent_for_role("tester")
        test_context: dict = {"prev_task_id": review_task_id}
        inherited_tier = review_ctx.get("risk_tier")
        if type(inherited_tier) is int and 0 <= inherited_tier <= 3:
            test_context["risk_tier"] = inherited_tier
        # Test the exact revision approved by the reviewer. This is also the
        # artifact component of the test's CEA intent identity.
        if review_ctx.get("reviewed_sha"):
            test_context["reviewed_sha"] = review_ctx["reviewed_sha"]
        elif review_ctx.get("expected_head_sha"):
            test_context["expected_head_sha"] = review_ctx["expected_head_sha"]
        if review_ctx.get("fix_round") is not None:
            test_context["fix_round"] = review_ctx["fix_round"]
        if "conflict_rebase_admission_id" in review_ctx:
            test_context["conflict_rebase_admission_id"] = review_ctx["conflict_rebase_admission_id"]
        if enforce_risk_tier:
            test_context.update({
                "risk_tier": inherited_tier,
                "risk_tier_source": review_ctx.get("risk_tier_source", "metadata"),
            })
        if (enforce_risk_tier and contract.test_scope
                and contract.test_scope_source != "risk_tier"):
            # Preserve independently admitted scope while refusing a legacy
            # risk-tier treatment that weakens the baseline test requirement.
            test_context["test_scope"] = contract.test_scope
            test_context["test_scope_source"] = contract.test_scope_source or "risk_tier"
        if pr_number is not None:
            test_context["pr_number"] = pr_number  # #171: propagate for post-test merge
        if _test_repo:
            test_context["repo"] = _test_repo
        if _test_base_branch:
            test_context["base_branch"] = _test_base_branch
        if implementer_agent:
            test_context["implementer_agent"] = implementer_agent
        if reviewer_agent:
            test_context["reviewer_agent"] = reviewer_agent
        _carry_lineage_intent(test_context, review_task, "tester")

        # #164: compact test description — reviewer can fetch full spec via
        # get_task(prev_task_id) chain if needed.
        if pr_number is not None:
            compact_desc = f"Test PR #{pr_number} for reviewed task {review_task_id}."
        else:
            compact_desc = (
                f"Test branch {cascade_branch!r} for reviewed task {review_task_id}."
            )

        # #314 §4 P0-1: 결정론 successor id — review당 test 1개(review id는 이미 round별 결정론).
        test_req = TaskRequest(
            task_id=test_id,
            task_type="test",  # type: ignore[arg-type]
            priority=review_task.priority,
            description=compact_desc,
            branch=cascade_branch,
            context=test_context,
            project=_successor_project(queue, review_task, server_project),
        )
        if existing_test:
            return _existing_successor(queue, test_req, test_id, coordinator_notify_fn)
        try:
            _enqueue_with_inherited_risk(
                queue, test_req, tasks_by_id, review_task,
                ingress="cascade.test",
                successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE,
                coordinator_notify_fn=coordinator_notify_fn)
        except TaskAlreadyExistsError:
            return _existing_successor(queue, test_req, test_id, coordinator_notify_fn)
        except DuplicateReviewError as exc:
            return _existing_successor(queue, test_req, exc.existing_task_id, coordinator_notify_fn)
        return test_id
    except PausedError:
        # #314 §4 P0-2: STOP race — 부모(review) outbox reopen + 전파.
        if reopen_on_pause:
            try:
                reopen_fn = (queue.outbox_reopen_applied
                             if is_admitted_resolution_review(queue, review_task)
                             else queue.outbox_reopen)
                retry_on_sqlite_lock(reopen_fn, review_task_id)
            except Exception:
                logger.exception(f"auto_enqueue_test: outbox_reopen({review_task_id}) 실패")
        _record_successor_refused(queue, review_task_id, "owner_gate:runtime_STOP",
                                  "outbox reopened for resume", coordinator_notify_fn)
        raise
    except AdmissionRefused as exc:
        _record_successor_refused(queue, review_task_id, f"admission:{exc.gate.reason}",
                                  str(exc), coordinator_notify_fn)
        return None
    except LineageHumanGateError as exc:
        logger.warning("auto_enqueue_test: successor refused: %s", exc)
        _record_successor_refused(queue, review_task_id, exc.reason, str(exc),
                                  coordinator_notify_fn)
        return None
    except Exception as e:
        logger.warning(f"auto_enqueue_test: unexpected error: {e}")
        record_cascade_enqueue_failure(queue, review_task_id, "test", e,
                                       coordinator_notify_fn)
        return None


def resume_tier3_gate(queue: TaskQueue, gate_id: str, *,
                      server_project: Optional[str] = None, pr_state_fn=None) -> Optional[str]:
    """Resume the exact Tier 3 successor held by an approved approval gate."""
    gate = next((item for item in queue.list_gates() if item.id == gate_id), None)
    if gate is None or gate.status != "approved":
        return None
    if gate.kind == "test" and gate.target_task_id:
        review_task_id = gate.target_task_id
        queue.patch_context(review_task_id, {"tier3_gate_approved": True})
        return auto_enqueue_test(queue, review_task_id, server_project=server_project,
                                 pr_state_fn=pr_state_fn)
    if gate.kind == "review" and gate.target_task_id:
        impl_task_id = gate.target_task_id
        queue.patch_context(impl_task_id, {"tier3_gate_approved": True})
        return auto_enqueue_review(queue, impl_task_id, server_project=server_project,
                                   pr_state_fn=pr_state_fn)
    return None


def auto_fallback_failed_task(
    queue: TaskQueue,
    task_id: str,
    result: TaskResult,
    task_type: str,
    *,
    pane_map: Optional[dict] = None,
    state_path: Optional[str] = None,
    fallback_disabled: bool = False,
    suppress_side_effects: bool = False,
) -> bool:
    """Keep a failed task on its role; #308 forbids provider substitution.

    Returning False lets the existing same-role retry path run. Its pending
    task is held by dispatch while the role's provider has an active cooldown.
    The legacy signature remains for HTTP and MCP callers.
    """
    return False
