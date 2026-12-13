"""Opt-in host-slot integration formation (#1229).

The slot owner may hand off its *not yet started* suite to a pinned union
review. Other executors are never cancelled: only pending rows are covered by
#1148. No suite result is fabricated during this handoff.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew import union_tests

logger = logging.getLogger(__name__)
ENV = "AGENT_CREW_AUTO_BATCH"
SHA = re.compile(r"[0-9a-f]{40}")
MAX_BATCH = 8


class BatchHandoff(RuntimeError):
    """The waiting executor has handed its work to a durable union review."""


def enabled() -> bool:
    """Typed, fail-closed boolean. Rollout is deliberately default OFF."""
    value = os.getenv(ENV, "false").strip().lower()
    if value not in {"true", "false", "1", "0"}:
        logger.warning("invalid %s=%r; batching disabled", ENV, value)
    return value in {"true", "1"}


def _git(repo, *args, check=True):
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                            text=True, timeout=180)
    if check and result.returncode:
        raise RuntimeError(result.stderr[-500:])
    return result


def _gh(repo, *args):
    result = subprocess.run(["gh", *args, "--repo", repo], capture_output=True,
                            text=True, timeout=60)
    if result.returncode:
        raise RuntimeError(result.stderr[-500:])
    return result.stdout.strip()


def notice(queue, task, message):
    from agent_crew.server import coordinator_notice_once
    coordinator_notice_once(queue, task.task_id, "auto_batch:" + hashlib.sha256(
        message.encode()).hexdigest()[:16], message)


def candidates(queue, owner):
    """Require a successful pinned approval, the same repo/project, and waiting."""
    repo = owner.context.get("repo")
    if owner.project != "agent_crew" or not repo or owner.context.get("constituent_prs"):
        return []
    selected, seen = [], set()
    rows = [queue.get_task(owner.task_id), *queue.list_tasks(status="pending")]
    for row in rows:
        if row is None:
            continue
        ctx = row.context
        pr = row.pr_number or ctx.get("pr_number")
        head = union_tests._head(ctx).lower()
        parent = queue.get_task(ctx.get("prev_task_id", ""))
        if (row.task_id in seen or row.task_type != "test"
                or row.project != owner.project or ctx.get("repo") != repo
                or ctx.get("constituent_prs") or ctx.get("base_branch", "main") != "main"
                or (row.status != "pending" and not (
                    row.task_id == owner.task_id and row.status == "in_progress"))
                or type(pr) is not int or not SHA.fullmatch(head)
                or parent is None or parent.task_type != "review"
                or parent.project != owner.project or parent.status != "completed"
                or parent.verdict != "approve"
                or (parent.context.get("reviewed_sha") or "").lower() != head
                or (ctx.get("reviewed_sha") and ctx["reviewed_sha"].lower() != head)
                or parent.context.get("repo") != repo):
            continue
        seen.add(row.task_id)
        if any(entry["pr"] == pr for _, entry in selected):
            continue
        selected.append((row, {"pr": pr, "head_sha": head}))
        if len(selected) == MAX_BATCH:
            break
    # Never redirect an executor whose own approval could not be established.
    return selected if selected and selected[0][0].task_id == owner.task_id else []


def build(repo_path, entries, publish):
    """Merge exact approved objects on current main; abort conflicts, never resolve.

    ``publish`` runs while the isolated worktree exists. Fetch and checkout
    reuse the same helpers as the existing conflict-rebase / script stage.
    """
    from agent_crew.pipeline import git_fetch_origin
    from agent_crew.script_tester import Checkout
    fetched = git_fetch_origin(repo_path, "main")
    if fetched.returncode:
        raise RuntimeError("cannot fetch current main")
    base = _git(repo_path, "rev-parse", "origin/main").stdout.strip()
    included, dropped = [], []
    with Checkout(repo_path, base) as worktree:
        for entry in entries:
            sha = entry["head_sha"]
            if not SHA.fullmatch(sha) or type(entry["pr"]) is not int:
                raise ValueError("unpinned constituent")
            # Fetch by object id. A moved PR ref must never substitute a new SHA.
            if _git(worktree, "cat-file", "-e", f"{sha}^{{commit}}", check=False).returncode:
                _git(worktree, "fetch", "origin", sha)
            before = _git(worktree, "rev-parse", "HEAD").stdout.strip()
            merged = _git(worktree, "-c", "rerere.enabled=false", "-c", "commit.gpgsign=false",
                          "merge", "--no-ff", "--no-edit", sha, check=False)
            if merged.returncode:
                _git(worktree, "merge", "--abort", check=False)
                _git(worktree, "reset", "--hard", before)
                dropped.append(entry)
                continue
            _git(worktree, "merge-base", "--is-ancestor", sha, "HEAD")
            included.append(entry)
        if not included:
            return None, dropped
        head = _git(worktree, "rev-parse", "HEAD").stdout.strip()
        for entry in included:
            _git(worktree, "merge-base", "--is-ancestor", entry["head_sha"], head)
        return publish(worktree, head, included), dropped


def publish_review(queue, owner, repo_path, entries, *, attempt=0):
    """Create a union PR and a normal ChatGPT review → script test lineage."""
    repo = owner.context["repo"]
    # Verify a trusted checkout, not a repository path supplied in context.
    from agent_crew.anomaly import _extract_repo_from_url
    if _extract_repo_from_url(_git(repo_path, "remote", "get-url", "origin").stdout.strip()) != repo:
        raise RuntimeError("batch repository mismatch")
    eligible = []
    for entry in entries:
        data = json.loads(_gh(repo, "pr", "view", str(entry["pr"]),
                              "--json", "state,baseRefName"))
        if data["state"] == "OPEN" and data["baseRefName"] == "main":
            eligible.append(entry)
        else:
            notice(queue, owner, f"Batch omitted terminal/non-main PR #{entry['pr']}; re-enqueue if needed.")
    if not eligible:
        return None, []

    def publish(worktree, head, included):
        digest = hashlib.sha256(json.dumps([owner.task_id, attempt, included],
                                           sort_keys=True).encode()).hexdigest()[:20]
        branch = f"agent/integration-{digest}"
        review_id = f"review-integration-{digest}"
        existing = queue.get_task(review_id)
        if existing:
            if existing.status not in ("pending", "in_progress"):
                raise RuntimeError("existing integration review is terminal; re-enqueue constituents")
            return existing
        reservation = queue.external_op_reserve(f"auto_batch:{digest}")
        if not reservation.get("admitted"):
            raise RuntimeError("batch publication refused by runtime gate")
        # No force push: a retry cannot overwrite a union already reviewed.
        _git(worktree, "push", "origin", f"{head}:refs/heads/{branch}")
        body = ("Integration-of: " + " ".join(f"#{e['pr']}@{e['head_sha']}" for e in included)
                + "\n\nresult: Exact approved heads merged onto current main.\n\n"
                + "\n".join(f"Refs #{e['pr']}" for e in included))
        prs = json.loads(_gh(repo, "pr", "list", "--head", branch, "--state", "open", "--json", "number"))
        if prs:
            pr = prs[0]["number"]
        else:
            with tempfile.TemporaryDirectory(prefix="crew-batch-body-") as tmp:
                path = Path(tmp) / "body.txt"
                path.write_text(body)
                url = _gh(repo, "pr", "create", "--head", branch, "--base", "main",
                          "--title", "[agent: script] Integration batch " + digest,
                          "--body-file", str(path))
                pr = int(url.rstrip("/").split("/")[-1])
        # Record the deterministic builder as a real implementation artifact.
        # This retains ordinary conformance and independent-author merge gates.
        build_id = f"build-integration-{digest}"
        if queue.get_task(build_id) is None:
            queue.enqueue(TaskRequest(
                task_id=build_id, task_type="implement", project=owner.project,
                branch=branch, priority=owner.priority, pr_number=pr,
                description=body, context={"repo": repo, "pr_number": pr,
                    "base_branch": "main", "risk_tier": 2, "agent_override": "script",
                    "worktree_base_sha": _git(worktree, "rev-parse", "origin/main").stdout.strip()}))
            claimed = queue.dequeue(agent="script", role="implementer",
                claimed_via="integration_builder", claim_source="integration_builder",
                skip_task_ids={t.task_id for t in queue.list_tasks() if t.task_id != build_id})
            if claimed is None or claimed.task_id != build_id:
                if claimed is not None:
                    queue.requeue(claimed.task_id, reason="integration_builder_claim_mismatch")
                raise RuntimeError("integration builder claim refused")
            nonce = queue.record_dispatch(build_id, channel="api", agent="script",
                                          target="integration_builder")
            started = queue.start_execution(build_id, nonce, presenter="script")
            if not started.get("go"):
                raise RuntimeError("integration builder receipt refused")
            queue.record_attribution(task_id=build_id, project=owner.project,
                agent="script", role="implementer", task_type="implement",
                worktree_path=repo_path, git_branch=branch, status="in_progress",
                provider_session_id=None, started_at=time.time())
            queue.submit_result(build_id, TaskResult(task_id=build_id,
                status="completed", summary=body, branch=branch, commit=head, pr_number=pr),
                nonce=nonce, presenter="script")
        if queue.get_task(build_id).status != "completed":
            raise RuntimeError("integration builder has no completed artifact")
        review = TaskRequest(
            task_id=review_id, task_type="review", project=owner.project,
            branch=branch, priority=owner.priority, pr_number=pr,
            description=f"Review the complete union PR #{pr} at {head}. {body}",
            context={"repo": repo, "pr_number": pr, "base_branch": "main",
                     "prev_task_id": build_id, "implementer_agent": "script",
                     "reviewed_sha": head, "expected_head_sha": head,
                     "agent_override": "chatgpt", "reviewer_agent": "chatgpt",
                     "constituent_prs": included, "auto_batch_attempt": attempt,
                     "risk_tier": max(2, owner.context.get("risk_tier", 2)),
                     "auto_batch_source_tasks": owner.context.get("auto_batch_source_tasks", [owner.task_id])})
        queue.enqueue(review)
        queue.external_op_mark(f"auto_batch:{digest}", "done")
        queue.record_exec_event(owner.task_id, "integration_batch_formed",
                                union_review=review_id, head_sha=head, constituent_prs=included)
        return review

    return build(repo_path, eligible, publish)


def at_acquire(queue, owner, repo_path):
    """Called only by the owner's executor, under the host lock before its suite."""
    if not enabled():
        return
    selected = candidates(queue, owner)
    if len(selected) < 2:
        return
    owner.context["auto_batch_source_tasks"] = [row.task_id for row, _ in selected]
    owner.priority = min(row.priority for row, _ in selected)
    try:
        review, dropped = publish_review(queue, owner, repo_path, [e for _, e in selected])
        for entry in dropped:
            notice(queue, owner, f"Batch merge conflict: PR #{entry['pr']} dropped without resolution; "
                   "its test remains queued. Re-enqueue after resolving and reviewing the conflict.")
        if review is None:
            return
        # #1148 handles pending cancellation with head/status CAS and notices.
        # This one executor knows that its own suite has not started yet.
        covered = {(e["pr"], e["head_sha"]) for e in review.context["constituent_prs"]}
        own_covered = (owner.pr_number or owner.context.get("pr_number"),
                       union_tests._head(owner.context).lower()) in covered
        if own_covered:
            queue.requeue(owner.task_id, reason=f"integration_handoff:{review.task_id}")
        coverage = TaskRequest(task_id=review.task_id, task_type="test", description="Union review handoff",
                               project=review.project, context=review.context)
        try:
            union_tests.supersede(queue, coverage)
        finally:
            if own_covered:
                # Requeue ended our dispatch even if supersession fails.
                raise BatchHandoff(review.task_id)
    except BatchHandoff:
        raise
    except Exception as exc:
        logger.exception("integration formation failed")
        notice(queue, owner, f"Batch formation failed: {exc}. Original tests remain queued; "
               f"check/re-enqueue {', '.join(row.task_id for row, _ in selected)} if interrupted.")


def failed(queue, task, repo_path):
    """One conservative drop-and-retest. Never assert an unproven culprit."""
    entries = task.context.get("constituent_prs", [])
    if "auto_batch_attempt" not in task.context:
        return False
    ids = task.context.get("auto_batch_source_tasks", [])
    notice(queue, task, f"Union PR #{task.pr_number or task.context.get('pr_number')} failed. "
           f"Re-enqueue uncovered constituent tests: {', '.join(ids)}; "
           f"PRs {', '.join(str(e['pr']) for e in entries)}. They are not revived automatically.")
    if task.context["auto_batch_attempt"] != 0 or len(entries) < 2:
        return True
    # Without per-PR failure attribution, remove the last merge as a bounded
    # isolation attempt. The new subset still needs its own review and suite.
    dropped = entries[-1]
    notice(queue, task, f"Isolation attempt: dropping PR #{dropped['pr']} (not proven culpable); "
           "re-enqueue it separately. Retesting the remaining union once.")
    try:
        publish_review(queue, task, repo_path, entries[:-1], attempt=1)
    except Exception as exc:
        notice(queue, task, f"Union retry could not be created: {exc}; re-enqueue {', '.join(ids)}.")
    return True


def close_superseded(queue, task):
    """Called only after the existing pinned merge gate succeeds."""
    if "auto_batch_attempt" not in task.context:
        return
    repo = task.context["repo"]
    for entry in task.context["constituent_prs"]:
        try:
            data = json.loads(_gh(repo, "pr", "view", str(entry["pr"]), "--json", "state,headRefOid"))
            if data["state"] != "OPEN":
                continue
            if data["headRefOid"] != entry["head_sha"]:
                notice(queue, task, f"PR #{entry['pr']} moved after approval; left open for re-review.")
                continue
            key = f"auto_batch_close:{task.task_id}:{entry['pr']}"
            if not queue.external_op_reserve(key).get("admitted"):
                continue
            _gh(repo, "pr", "close", str(entry["pr"]), "--comment",
                f"result: Superseded by integration PR #{task.context['pr_number']}. "
                f"Refs #{task.context['pr_number']}; approved head {entry['head_sha']}.")
            queue.external_op_mark(key, "done")
        except Exception as exc:
            notice(queue, task, f"Could not close superseded PR #{entry['pr']}: {exc}")
