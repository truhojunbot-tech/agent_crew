"""Declared union coverage of pending post-review tests (#1148)."""
import json
import logging
import os
import re
import subprocess

logger = logging.getLogger(__name__)
_SHA = re.compile(r"[0-9a-fA-F]{40}")


class InvalidConstituentsError(ValueError):
    code = "invalid_constituent_prs"


def validate(queue, task, context):
    """Validate before admission, including when CEA enforcement is off."""
    if "constituent_prs" not in context:
        return
    entries = context["constituent_prs"]
    if not isinstance(entries, list):
        raise InvalidConstituentsError("constituent_prs must be a list")
    seen = set()
    for entry in entries:
        if (not isinstance(entry, dict) or set(entry) != {"pr", "head_sha"}
                or type(entry["pr"]) is not int or entry["pr"] <= 0
                or not isinstance(entry["head_sha"], str)
                or not _SHA.fullmatch(entry["head_sha"])
                or entry["pr"] in seen):
            raise InvalidConstituentsError("constituent_prs requires unique PRs and full head SHAs")
        seen.add(entry["pr"])
    if task.project and task.project != queue.queue_project:
        raise InvalidConstituentsError("constituent_prs project mismatch")
    repo = context.get("repo")
    if repo and queue._project_repos and repo not in queue._project_repos:
        raise InvalidConstituentsError("constituent_prs repository mismatch")


def _repo_path(queue, repo):
    # Never accept a repository path from the enqueued task.
    path = os.path.join(os.path.dirname(os.path.abspath(queue._db_path)), "state.json")
    expected = repo or (queue._project_repos[0] if len(queue._project_repos) == 1 else "")
    if not expected:
        return ""
    try:
        with open(path) as fh:
            worktrees = json.load(fh).get("worktrees", {})
        for path in worktrees.values():
            if isinstance(path, str) and os.path.exists(os.path.join(path, ".git")):
                from agent_crew.anomaly import _extract_repo_from_url
                remote = subprocess.run(
                    ["git", "-C", path, "remote", "get-url", "origin"],
                    capture_output=True, text=True, timeout=5)
                if remote.returncode == 0 and _extract_repo_from_url(remote.stdout.strip()) == expected:
                    return path
    except (OSError, ValueError, AttributeError, subprocess.TimeoutExpired):
        pass
    return ""


def _head(context):
    value = context.get("expected_head_sha") or context.get("reviewed_sha") or ""
    return value if isinstance(value, str) else ""


def supersede(queue, task):
    """Cancel pending constituents this union proves; returns their task ids."""
    cancelled = []
    context = task.context
    if (task.task_type != "test" or task.status not in ("pending", "in_progress")
            or not context.get("constituent_prs")):
        return cancelled
    if context.get("auto_batch_sources"):
        from agent_crew.auto_batch import accepted_review
        actual = queue.get_task(task.task_id)
        review = queue.get_task(context.get("prev_task_id", ""))
        if (actual is None or actual.task_type != "test" or actual.context != context
                or context.get("auto_batch_abandoned")
                or not accepted_review(queue, review, task.pr_number or context.get("pr_number"),
                                       _head(context), context.get("repo"))):
            return cancelled
    head = _head(context)
    repo_path = _repo_path(queue, context.get("repo"))
    if not _SHA.fullmatch(head) or not repo_path:
        logger.warning("union %s: missing pinned head or project repository; no supersession", task.task_id)
        return cancelled
    declared = {entry["pr"]: entry["head_sha"].lower() for entry in context["constituent_prs"]}
    ancestry = {}
    for candidate in queue.list_tasks(status="pending"):
        ctx = candidate.context
        if context.get("auto_batch_sources"):
            from agent_crew.auto_batch import source_proof
            proof = next((s for s in context["auto_batch_sources"] if s["task_id"] == candidate.task_id), None)
            if proof is None or source_proof(queue, candidate) != proof:
                continue
        sha = declared.get(candidate.pr_number or ctx.get("pr_number"))
        parent = queue.get_task(ctx.get("prev_task_id")) if ctx.get("prev_task_id") else None
        if (candidate.task_type != "test" or candidate.task_id == task.task_id
                or candidate.project != task.project or not sha
                or (context.get("repo") and ctx.get("repo") != context["repo"])
                or _head(ctx).lower() != sha
                or parent is None or parent.task_type != "review"
                or parent.project != task.project):
            continue
        if sha not in ancestry:
            try:
                result = subprocess.run(
                    ["git", "-C", repo_path, "merge-base", "--is-ancestor", sha, head],
                    capture_output=True, text=True, timeout=10)
                ancestry[sha] = result.returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                ancestry[sha] = False
        if not ancestry[sha]:
            logger.warning("union %s: constituent %s head %s not proven ancestor of %s",
                           task.task_id, candidate.task_id, sha, head)
            queue.record_exec_event(task.task_id, "union_constituent_skipped",
                                    constituent_task_id=candidate.task_id, reason="ancestry_not_proven")
            continue
        reason = f"superseded_by_union:{task.task_id}"
        if queue.cancel(candidate.task_id, expected_status="pending", reason=reason,
                        expected_head_sha=sha):
            cancelled.append(candidate.task_id)
            from agent_crew.server import coordinator_notice_once
            coordinator_notice_once(
                queue, candidate.task_id, "superseded_by_union",
                f"{candidate.task_id} (PR #{candidate.pr_number or ctx.get('pr_number')}, {sha}) "
                f"superseded by union test {task.task_id}. If that union test fails or is "
                f"cancelled, re-enqueue {candidate.task_id}; it will not be revived automatically.")
    return cancelled
