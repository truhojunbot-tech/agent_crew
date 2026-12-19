"""Opt-in host-slot integration formation (#1229).

The slot owner may hand off its *not yet started* suite to a pinned union
review. Other executors are never cancelled: only pending rows are covered by
#1148. No suite result is fabricated during this handoff.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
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


# ── #1179 A06B seam ────────────────────────────────────────────────────────
# Batch eligibility needs the agent of the attempt whose result/HEAD was
# accepted, for the author and for the reviewer of one specific result. That
# is the authenticated accepted attempt/result/HEAD contract of #1179 A06B
# (the A06A outer transaction), and this repository does not serve it yet.
# Nothing here infers it: the dispatch counter and the task-level attribution
# row are rewritten by retries and name a task, not a result. Until the
# served reader is wired to ``ACCEPTED_ATTEMPT_READER``, ``accepted_attempt``
# returns None, every source is ineligible with ``ACCEPTED_ATTEMPT_UNPROVEN``
# and keeps its normal test path. Wiring that reader is the only change that
# may ever make a source eligible (ChatGPT review c7664935416, P1 #1).
ACCEPTED_ATTEMPT_READER = None

UNPINNED_SOURCE = "UNPINNED_SOURCE"
APPROVAL_NOT_BOUND = "APPROVAL_NOT_BOUND"
APPROVAL_WITHDRAWN = "APPROVAL_WITHDRAWN"
ACCEPTED_ATTEMPT_UNPROVEN = "ACCEPTED_ATTEMPT_UNPROVEN"
AUTHOR_RESULT_NOT_BOUND = "AUTHOR_RESULT_NOT_BOUND"
REVIEWER_NOT_INDEPENDENT = "REVIEWER_NOT_INDEPENDENT"


def accepted_attempt(queue, task_id):
    """Agent of the accepted attempt for ``task_id`` under #1179 A06B, else None.

    ``None`` is the fail-closed answer: the result's producing attempt is
    unproven. No fallback to ``dispatch_attempt`` or attribution rows exists.
    """
    if ACCEPTED_ATTEMPT_READER is None:
        return None
    return ACCEPTED_ATTEMPT_READER(queue, task_id) or None


def _bind_review(queue, review, pr, head, repo):
    """Bind approval to the committed result, admitted artifact and author.

    Returns ``(proof, None)`` or ``(None, typed_reason)``.
    """
    from agent_crew.role_mapping import provider_family
    if (review is None or review.task_type != "review" or review.status != "completed"
            or review.project != queue.queue_project or review.pr_number != pr
            or review.context.get("pr_number") != pr
            or review.context.get("repo") != repo
            or review.context.get("reviewed_sha") != head or review.verdict != "approve"):
        return None, APPROVAL_NOT_BOUND
    outbox = queue.outbox_get(review.task_id)
    if not outbox:
        return None, APPROVAL_NOT_BOUND
    result = json.loads(outbox["result_json"])
    if (result.get("status") != "completed" or result.get("verdict") != "approve"
            or result.get("pr_number") != pr or result.get("findings")):
        return None, APPROVAL_NOT_BOUND
    with queue._connect() as conn:
        receipt_id, receipt = queue._cea_receipt_for_task_on(conn, review.task_id)
    identity = ((receipt or {}).get("provenance") or {}).get("intent_identity") or {}
    target = identity.get("target") or {}
    if (identity.get("project") != review.project or target.get("repo") != repo
            or f"commit:{head}" not in target.get("scope_anchors", [])):
        return None, APPROVAL_NOT_BOUND
    # The approval must still be the standing verdict on this exact artifact:
    # a later verdict on the same commit, or a review that superseded this
    # one, withdraws it (#1229 r2).
    standing = queue.standing_request_changes_review(pr_number=pr, reviewed_sha=head)
    if (not standing or standing["task_id"] != review.task_id
            or standing["verdict"] != "approve" or queue.has_superseding_review(review.task_id)):
        return None, APPROVAL_WITHDRAWN
    current, seen = review, set()
    author_task = None
    while current and current.task_id not in seen:
        seen.add(current.task_id)
        current = queue.get_task(current.context.get("prev_task_id", ""))
        if current and current.task_type == "implement":
            author_task = current
            break
    if author_task is None:
        return None, AUTHOR_RESULT_NOT_BOUND
    # Author AND reviewer of this specific result must be proven by the
    # #1179 A06B contract; nothing is inferred when it is absent.
    reviewer = accepted_attempt(queue, review.task_id)
    author = accepted_attempt(queue, author_task.task_id)
    if not reviewer or not author:
        return None, ACCEPTED_ATTEMPT_UNPROVEN
    accepted = queue.outbox_get(author_task.task_id)
    author_result = json.loads(accepted["result_json"]) if accepted else {}
    if (author_result.get("status") != "completed" or author_result.get("commit") != head
            or author_result.get("pr_number") != pr):
        return None, AUTHOR_RESULT_NOT_BOUND
    if provider_family(reviewer) == provider_family(author):
        return None, REVIEWER_NOT_INDEPENDENT
    return {"review_id": review.task_id, "receipt_id": receipt_id,
            "result_hash": hashlib.sha256(outbox["result_json"].encode()).hexdigest(),
            "identity": identity}, None


def accepted_review(queue, review, pr, head, repo):
    """Proof dict for an accepted, independent, standing approval; else None."""
    return _bind_review(queue, review, pr, head, repo)[0]


def eligibility(queue, row):
    """``(proof, None)`` when ``row`` may join a batch, else ``(None, typed_reason)``."""
    if row is None:
        return None, UNPINNED_SOURCE
    ctx = row.context
    pr, head, repo = row.pr_number, union_tests._head(ctx).lower(), ctx.get("repo")
    if (type(pr) is not int or not SHA.fullmatch(head)
            or ctx.get("reviewed_sha") != head or ctx.get("pr_number") != pr):
        return None, UNPINNED_SOURCE
    proof, reason = _bind_review(queue, queue.get_task(ctx.get("prev_task_id", "")), pr, head, repo)
    if proof is None:
        return None, reason
    return {**proof, "task_id": row.task_id, "pr": pr, "head_sha": head}, None


def source_proof(queue, row):
    return eligibility(queue, row)[0]


def candidates(queue, owner):
    """Only unstarted same-repo work with an independently accepted artifact."""
    repo = owner.context.get("repo")
    if owner.project != "agent_crew" or not repo or owner.context.get("constituent_prs"):
        return []
    selected, seen = [], set()
    for row in [queue.get_task(owner.task_id), *queue.list_tasks(status="pending")]:
        if row is None or row.task_id in seen:
            continue
        seen.add(row.task_id)
        ctx = row.context
        if (row.task_type != "test" or row.project != owner.project or ctx.get("repo") != repo
                or ctx.get("constituent_prs") or ctx.get("auto_batch_wait") or ctx.get("auto_batch_producer")
                or ctx.get("base_branch", "main") != "main"
                or (row.status != "pending" and not (
                    row.task_id == owner.task_id and row.status == "in_progress"))):
            continue
        proof = source_proof(queue, row)
        if not proof or any(e["pr"] == proof["pr"] for _, e in selected):
            continue
        selected.append((row, {"pr": proof["pr"], "head_sha": proof["head_sha"]}))
        if len(selected) == MAX_BATCH:
            break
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


def _pr(repo, pr):
    proc = subprocess.run(["gh", "api", f"repos/{repo}/pulls/{pr}"],
                          capture_output=True, text=True, timeout=30, check=True)
    return json.loads(proc.stdout)


def _body(entries):
    return ("Integration-of: " + " ".join(f"#{e['pr']}@{e['head_sha']}" for e in entries)
            + "\n\nresult: Exact approved heads merged onto current main.\n\n"
            + "\n".join(f"Refs #{e['pr']}" for e in entries))


def _remote_matches(repo, branch, artifact, pr):
    data = _pr(repo, pr)
    return (data.get("state") == "open" and not data.get("merged")
            and data.get("head", {}).get("sha") == artifact["head"]
            and data.get("head", {}).get("ref") == branch
            and data.get("base", {}).get("ref") == "main"
            and data.get("base", {}).get("repo", {}).get("full_name") == repo
            and data.get("body") == _body(artifact["entries"]))


def _scope(queue, owner, sources):
    """Union the source scopes; keep the existing lineage and strongest limits."""
    from agent_crew.pipeline import _ancestor_tasks_by_id, _lineage_root_task_id
    ancestors = _ancestor_tasks_by_id(queue, owner)
    contexts = []
    for proof in sources:
        row = queue.get_task(proof["task_id"])
        contexts.extend(t.context for t in _ancestor_tasks_by_id(queue, row).values())
        contexts.append(row.context)
    contexts.extend(t.context for t in ancestors.values())
    contexts.append(owner.context)
    tiers = [c.get("risk_tier") for c in contexts]
    if any(type(t) is not int or not 0 <= t <= 3 for t in tiers):
        raise ValueError("batch source risk is not established")
    capabilities = {s["identity"].get("capability_id") for s in sources} - {None, ""}
    if len(capabilities) > 1:
        raise ValueError("batch spans distinct capabilities; cannot weaken authority")
    context = {k: owner.context[k] for k in (
        "issue", "issue_number", "coordinator_managed", "coordinator_generation",
        "external_operation_id", "fix_round_grant") if k in owner.context}
    context.update(prev_task_id=owner.task_id,
        parent_receipt_id=queue.task_receipt_id(owner.task_id),
        lineage_root_task_id=_lineage_root_task_id(ancestors, owner),
        fix_round=max(c.get("fix_round", 0) for c in contexts), risk_tier=max(tiers),
        scope_anchors=sorted({a for s in sources for a in s["identity"]["target"]["scope_anchors"]}),
        authority_decision_ids=sorted({a for s in sources for a in s["identity"].get("authority_decision_ids", [])}))
    grants = [c["fix_round_grant"] for c in contexts if "fix_round_grant" in c]
    if grants:
        if any(type(g) is not int or g < 0 for g in grants):
            raise ValueError("invalid source round grant")
        context["fix_round_grant"] = min(grants)
    context["coordinator_managed"] = any(c.get("coordinator_managed") for c in contexts)
    if capabilities:
        context["capability_id"] = capabilities.pop()
    declarations = [c.get("risk_declaration", {}) for c in contexts]
    context["risk_declaration"] = {
        key: any(d.get(key) is True for d in declarations) for key in
        ("safety_or_live_change", "broad_architecture_change", "human_gate_required")}
    context["risk_declaration"].update(bounded_routine_fix=all(
        d.get("bounded_routine_fix") is True for d in declarations),
        declaration_source="inherited", confidence="high")
    return context


def _review_for_artifact(queue, producer, artifact, repo_path):
    from agent_crew.pipeline import auto_enqueue_review
    outbox = queue.outbox_get(producer.task_id)
    result = TaskResult(**json.loads(outbox["result_json"])) if outbox else None
    if (producer.status != "completed" or not result or result.status != "completed" or result.commit != artifact["head"]
            or result.pr_number != artifact["pr"] or result.branch != producer.branch
            or not _remote_matches(producer.context["repo"], producer.branch, artifact, artifact["pr"])):
        raise RuntimeError("existing union artifact does not match its accepted producer result")
    review_id = auto_enqueue_review(queue, producer.task_id, artifact["pr"], result=result,
        repo_cwd=repo_path, server_project=producer.project, reviewer_provider="chatgpt")
    review = queue.get_task(review_id) if isinstance(review_id, str) else None
    if (review is None or review.status not in ("pending", "in_progress", "completed")
            or review.context.get("prev_task_id") != producer.task_id
            or review.pr_number != artifact["pr"] or review.branch != producer.branch
            or review.context.get("reviewed_sha") != artifact["head"]
            or review.context.get("constituent_prs") != artifact["entries"]
            or review.context.get("auto_batch_sources") != producer.context["auto_batch_sources"]
            or review.context.get("auto_batch_abandoned")):
        raise RuntimeError("normal union review cascade refused or has mismatched coverage")
    return review


def publish_review(queue, owner, repo_path, entries, *, attempt=0):
    """Admit and start the real producer before checkout, merge or publication."""
    from agent_crew.anomaly import _extract_repo_from_url
    from agent_crew.pipeline import verify_task_artifact
    from agent_crew.queue import _CEA_SYSTEM_SUCCESSOR_PROVENANCE
    repo = owner.context["repo"]
    if _extract_repo_from_url(_git(repo_path, "remote", "get-url", "origin").stdout.strip()) != repo:
        raise RuntimeError("batch repository mismatch")
    sources = owner.context.get("auto_batch_sources") or []
    wanted = {(e["pr"], e["head_sha"]) for e in entries}
    sources = [s for s in sources if (s["pr"], s["head_sha"]) in wanted]
    if len(sources) != len(entries) or any(
            source_proof(queue, queue.get_task(s["task_id"])) != s for s in sources):
        raise RuntimeError("source approval/authority changed before admission")
    context = _scope(queue, owner, sources)
    digest = hashlib.sha256(json.dumps([owner.task_id, attempt, sources], sort_keys=True).encode()).hexdigest()[:20]
    build_id, branch = f"build-integration-{digest}", f"agent/integration-{digest}"
    producer = queue.get_task(build_id)
    if producer:
        artifact = producer.context.get("auto_batch_artifact")
        if artifact and not artifact.get("pr"):
            prs = json.loads(_gh(repo, "pr", "list", "--head", branch, "--state", "all", "--json", "number"))
            if len(prs) == 1 and _remote_matches(repo, branch, artifact, prs[0]["number"]):
                artifact["pr"] = prs[0]["number"]
                queue.patch_context(build_id, {"auto_batch_artifact": artifact})
        if artifact and artifact.get("pr"):
            # Readback is mandatory even for an interrupted attempt. Never
            # manufacture completion for another attempt's remote artifact.
            if not _remote_matches(repo, branch, artifact, artifact["pr"]):
                raise RuntimeError("existing remote integration artifact changed")
            if producer.status == "completed":
                return _review_for_artifact(queue, producer, artifact, repo_path), []
        raise RuntimeError("prior producer incomplete; reconcile its exact remote artifact, do not rebuild")
    context.update(repo=repo, base_branch="main", agent_override="script",
        implementer_agent="script", reviewer_agent="chatgpt", auto_batch_attempt=attempt,
        auto_batch_sources=sources, auto_batch_source_tasks=[s["task_id"] for s in sources],
        constituent_prs=entries)
    producer = TaskRequest(task_id=build_id, task_type="implement", description=_body(entries),
        branch=branch, project=owner.project,
        priority=min(queue.get_task(s["task_id"]).priority for s in sources), context=context)
    queue.enqueue(producer, ingress="cascade.integration", _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
    claimed = queue.dequeue(agent="script", role="implementer", override_task_type="implement",
        claimed_via="integration_builder", claim_source="integration_builder",
        skip_task_ids={t.task_id for t in queue.list_tasks() if t.task_id != build_id})
    if claimed is None or claimed.task_id != build_id:
        if claimed is not None:
            queue.requeue(claimed.task_id, reason="integration_builder_claim_mismatch")
        raise RuntimeError("integration producer claim refused")
    nonce = queue.record_dispatch(build_id, channel="api", agent="script", target="integration_builder",
                                  raise_on_error=True, raise_on_locked=True)
    if not queue.start_execution(build_id, nonce, presenter="script").get("go"):
        raise RuntimeError("integration producer start refused")
    for source in sources:
        queue.patch_context(source["task_id"], {"auto_batch_producer": build_id})
    queue.record_attribution(task_id=build_id, project=owner.project, agent="script",
        role="implementer", task_type="implement", worktree_path=repo_path, git_branch=branch,
        status="in_progress", provider_session_id=None, started_at=time.time())

    def publish(worktree, head, included):
        # Pin the recovery identity before the first ambiguous remote write.
        artifact = {"head": head, "entries": included,
                    "base": _git(worktree, "rev-parse", "origin/main").stdout.strip()}
        queue.patch_context(build_id, {"auto_batch_artifact": artifact, "constituent_prs": included,
                                      "worktree_base_sha": artifact["base"]})
        for entry in included:
            data = _pr(repo, entry["pr"])
            if data.get("state") != "open" or data.get("base", {}).get("ref") != "main":
                raise RuntimeError("constituent is no longer open on main")
        if not queue.external_op_reserve(f"auto_batch_push:{digest}").get("admitted"):
            raise RuntimeError("batch push refused by runtime gate")
        _git(worktree, "push", "origin", f"{head}:refs/heads/{branch}")
        if not queue.external_op_reserve(f"auto_batch_pr:{digest}").get("admitted"):
            raise RuntimeError("batch PR refused by runtime gate")
        prs = json.loads(_gh(repo, "pr", "list", "--head", branch, "--state", "all", "--json", "number"))
        if not prs:
            try:
                with tempfile.TemporaryDirectory(prefix="crew-batch-body-") as tmp:
                    path = Path(tmp) / "body.txt"
                    path.write_text(_body(included))
                    _gh(repo, "pr", "create", "--head", branch, "--base", "main",
                        "--title", "[agent: script] Integration batch " + digest, "--body-file", str(path))
            except (RuntimeError, subprocess.SubprocessError):
                pass  # A timeout is not proof that creation failed.
            prs = json.loads(_gh(repo, "pr", "list", "--head", branch, "--state", "all", "--json", "number"))
        if len(prs) != 1:
            raise RuntimeError("remote PR creation ambiguous; original tests retained")
        artifact["pr"] = prs[0]["number"]
        queue.patch_context(build_id, {"auto_batch_artifact": artifact})
        if not _remote_matches(repo, branch, artifact, artifact["pr"]):
            raise RuntimeError("remote union PR does not match prepared artifact")
        result = TaskResult(task_id=build_id, status="completed", summary=_body(included),
                            branch=branch, commit=head, pr_number=artifact["pr"])
        current = queue.get_task(build_id)
        ok, reason = verify_task_artifact(current, result, repo_cwd=repo_path)
        if not ok:
            raise RuntimeError(f"union artifact refused: {reason}")
        queue.submit_result(build_id, result, nonce=nonce, presenter="script",
                            expected_status="in_progress", worker_entry=True)
        queue.merge_task_context(build_id, {"result_branch": branch, "result_commit": head,
                                           "result_artifact": {"kind": "commit", "detail": reason}})
        review = _review_for_artifact(queue, queue.get_task(build_id), artifact, repo_path)
        queue.record_exec_event(owner.task_id, "integration_batch_formed", producer=build_id,
                                union_review=review.task_id, head_sha=head, constituent_prs=included)
        return review

    return build(repo_path, entries, publish)


WAIT_SECONDS = 600


def bound_wait_review(source, wait, get_task):
    """Verify persisted membership without requiring fresh approval to resume a suite.

    The queue also calls this with a transaction-local reader before changing
    either row. Live approval and ancestry are checked separately by #1148.
    """
    ctx = source.context
    if source.task_type != "test" or not isinstance(wait, dict):
        return None
    review_id, expires = wait.get("review_id"), wait.get("expires_at")
    producer_id = ctx.get("auto_batch_producer")
    if (not isinstance(review_id, str) or not review_id
            or not isinstance(producer_id, str) or not producer_id
            or type(expires) not in (int, float) or expires < 0
            or (isinstance(expires, float) and not math.isfinite(expires))):
        return None
    producer, review = get_task(producer_id), get_task(review_id)
    if (not producer or producer.task_type != "implement" or producer.status != "completed"
            or not review or review.task_type != "review" or review.branch != producer.branch
            or not source.project or source.project != producer.project or source.project != review.project):
        return None
    build, union = producer.context, review.context
    artifact, sources = build.get("auto_batch_artifact"), build.get("auto_batch_sources")
    if (not isinstance(artifact, dict) or not isinstance(sources, list)
            or not ctx.get("repo") or ctx["repo"] != build.get("repo") or ctx["repo"] != union.get("repo")
            or union.get("prev_task_id") != producer_id or union.get("auto_batch_sources") != sources
            or not isinstance(build.get("auto_batch_source_tasks"), list)
            or source.task_id not in build["auto_batch_source_tasks"]
            or build["auto_batch_source_tasks"] != union.get("auto_batch_source_tasks")
            or type(artifact.get("pr")) is not int or artifact["pr"] != review.pr_number
            or artifact["pr"] != producer.pr_number or artifact["pr"] != union.get("pr_number")
            or not isinstance(artifact.get("head"), str) or not SHA.fullmatch(artifact["head"])
            or artifact["head"] != union.get("reviewed_sha")
            or artifact["head"] != union_tests._head(union)
            or artifact["head"] != build.get("result_commit")
            or not isinstance(artifact.get("entries"), list)
            or artifact["entries"] != union.get("constituent_prs")
            or artifact["entries"] != build.get("constituent_prs")):
        return None
    head = union_tests._head(ctx).lower()
    entry = {"pr": source.pr_number, "head_sha": head}
    if (type(source.pr_number) is not int or source.pr_number != ctx.get("pr_number")
            or not SHA.fullmatch(head) or head != ctx.get("reviewed_sha")
            or entry not in artifact["entries"]):
        return None
    for proof in sources:
        if (isinstance(proof, dict) and proof.get("task_id") == source.task_id
                and proof.get("pr") == source.pr_number and proof.get("head_sha") == head
                and proof.get("review_id") and proof["review_id"] == ctx.get("prev_task_id")):
            return review
    return None


def _recover_wait(queue, source):
    wait = source.context["auto_batch_wait"]
    review = bound_wait_review(source, wait, queue.get_task)
    if review is None:
        queue.hold_integration_wait(source, "INVALID_INTEGRATION_WAIT")
        return
    test = queue.get_task(f"test-{review.task_id}")
    if test and test.status in ("pending", "in_progress"):
        # Never run supersession for a coincidentally named, unrelated task.
        if (test.task_type != "test" or test.project != review.project
                or test.pr_number != review.pr_number
                or test.context.get("prev_task_id") != review.task_id
                or test.context.get("repo") != review.context["repo"]
                or union_tests._head(test.context) != review.context["reviewed_sha"]
                or test.context.get("auto_batch_sources") != review.context["auto_batch_sources"]
                or test.context.get("constituent_prs") != review.context["constituent_prs"]):
            queue.hold_integration_wait(source, "INVALID_INTEGRATION_REPLACEMENT")
            return
        if source.task_id in union_tests.supersede(queue, test):
            return
        if queue.release_integration_wait(source.task_id, review.task_id, replacement_unusable=True):
            notice(queue, source, f"Union test {test.task_id} does not cover source "
                   f"{source.task_id}; original testing resumes.")
        return
    if (review.status not in ("pending", "in_progress", "completed")
            or review.context.get("auto_batch_abandoned")
            or (review.status == "completed" and review.verdict != "approve")
            or wait["expires_at"] <= time.time()):
        if queue.release_integration_wait(source.task_id, review.task_id):
            notice(queue, source, f"Union review/test unavailable; source {source.task_id} remains queued. "
                   "No replacement test was accepted; original testing resumes.")
    elif (source.context.get("push_refusal_reason") != "integration_review"
          or source.context.get("push_not_before") != wait["expires_at"]):
        # A future wait without its matching backoff would be claimed and
        # requeued again on every iteration of the same drain.
        queue.hold_integration_wait(source, "INVALID_INTEGRATION_WAIT")


def recover_waits(queue):
    """Reconcile existing deferrals independently, even after rollout is disabled."""
    for source in queue.list_tasks(status="pending"):
        if "auto_batch_wait" not in source.context:
            continue
        try:
            _recover_wait(queue, source)
        except Exception:
            logger.exception("Integration recovery failed for %s", source.task_id)
            queue.hold_integration_wait(source, "INTEGRATION_RECOVERY_FAILED")


def at_acquire(queue, owner, repo_path):
    """Called by the slot owner before launching any suite."""
    if owner.context.get("constituent_prs"):
        union_tests.supersede(queue, queue.get_task(owner.task_id))
        return
    if "auto_batch_wait" in owner.context:
        queue.requeue(owner.task_id, reason="integration_wait_reconcile")
        recover_waits(queue)
        raise BatchHandoff(owner.task_id)
    if not enabled():
        return
    recover_waits(queue)
    if owner.context.get("auto_batch_producer"):
        # A source claimed during formation reaches this only before its own
        # suite. It can join the same handoff; never mint a new producer/root.
        producer = queue.get_task(owner.context["auto_batch_producer"])
        try:
            if producer and producer.status == "completed":
                artifact = producer.context["auto_batch_artifact"]
                # Rejoin needs the same proof the producer was admitted with,
                # re-established now: a released source whose proof no longer
                # holds must not re-enter the wait it was released from
                # (ChatGPT review c7664935416, P1 #2). Membership of the
                # artifact alone is not that proof.
                proof, reason = eligibility(queue, queue.get_task(owner.task_id))
                admitted = producer.context.get("auto_batch_sources") or []
                covered = {(e["pr"], e["head_sha"]) for e in artifact["entries"]}
                if proof is None or proof not in admitted:
                    queue.record_exec_event(owner.task_id, "integration_rejoin_refused",
                                            producer=producer.task_id,
                                            reason=reason or "SOURCE_NOT_ADMITTED")
                    return
                if (proof["pr"], proof["head_sha"]) in covered:
                    review = _review_for_artifact(queue, producer, artifact, repo_path)
                    wait = {"review_id": review.task_id, "expires_at": time.time() + WAIT_SECONDS}
                    if queue.defer_integration_wait(owner.task_id, wait, expected_status="in_progress",
                                                   expected_head_sha=proof["head_sha"]):
                        queue.requeue(owner.task_id, reason="integration_wait_join")
                        raise BatchHandoff(review.task_id)
        except BatchHandoff:
            raise
        except Exception as exc:
            notice(queue, owner, f"Integration recovery held: {exc}; original test continues.")
        return
    proof, reason = eligibility(queue, queue.get_task(owner.task_id))
    if proof is None:
        # Typed, traceable disposition; the owner's own suite proceeds untouched.
        queue.record_exec_event(owner.task_id, "integration_batch_ineligible", reason=reason)
        return
    selected = candidates(queue, owner)
    if len(selected) < 2:
        return
    owner.context["auto_batch_sources"] = [source_proof(queue, row) for row, _ in selected]
    try:
        review, dropped = publish_review(queue, owner, repo_path, [e for _, e in selected])
        for entry in dropped:
            notice(queue, owner, f"Merge conflict: PR #{entry['pr']} omitted without resolution; original test retained.")
        if review is None:
            return
        coverage = {(e["pr"], e["head_sha"]) for e in review.context["constituent_prs"]}
        wait = {"review_id": review.task_id, "expires_at": time.time() + WAIT_SECONDS}
        handed_off = False
        for row, entry in selected:
            if (entry["pr"], entry["head_sha"]) not in coverage:
                continue
            if queue.defer_integration_wait(row.task_id, wait, expected_status=row.status,
                                            expected_head_sha=entry["head_sha"]):
                if row.task_id == owner.task_id:
                    queue.requeue(owner.task_id, reason=f"integration_wait:{review.task_id}")
                    handed_off = True
        if handed_off:
            raise BatchHandoff(review.task_id)
    except BatchHandoff:
        raise
    except Exception as exc:
        logger.exception("integration formation failed")
        notice(queue, owner, f"Batch formation held: {exc}. Original tests retained: "
               + ", ".join(row.task_id for row, _ in selected))


def failed(queue, task, repo_path, result=None):
    """Only actual pinned union test failures permit one diagnostic isolation."""
    from agent_crew.loop import handle_test_result
    if "auto_batch_attempt" not in task.context:
        return False
    result = result or queue.get_result(task.task_id)
    info = result.error_info if result and isinstance(result.error_info, dict) else {}
    script = info.get("script_test") or {}
    ids = task.context.get("auto_batch_source_tasks", [])
    notice(queue, task, "Union did not pass. Recover/re-enqueue exact source tests: " + ", ".join(ids))
    if (task.task_type != "test" or result is None or handle_test_result(result) != "failed"
            or script.get("outcome") != "FAILED" or script.get("reason") != "new_failures"
            or not script.get("new_failures")
            or script.get("head_sha") != union_tests._head(task.context)
            or script.get("head", {}).get("timed_out")
            or script.get("head", {}).get("exit_code") != 1):
        return False  # keep ordinary infra/authority recovery, never spend isolation
    entries = task.context.get("constituent_prs", [])
    if task.context["auto_batch_attempt"] != 0 or len(entries) < 2:
        return True
    dropped = entries[-1]
    omitted = [s["task_id"] for s in task.context["auto_batch_sources"] if s["pr"] == dropped["pr"]]
    notice(queue, task, f"Diagnostic isolation, not causal blame: omit PR #{dropped['pr']}; "
           f"re-enqueue {', '.join(omitted)}. One subset review/suite is allowed by this batch.")
    try:
        publish_review(queue, task, repo_path, entries[:-1], attempt=1)
    except Exception as exc:
        notice(queue, task, f"Subset admission/publication held: {exc}; re-enqueue {', '.join(ids)}.")
    return True


def close_superseded(queue, task, repo_path=""):
    """Prove the actual merged artifact and receipt before closing anything."""
    from agent_crew.pipeline import git_fetch_origin
    from agent_crew.script_tester import validate_receipt
    if "auto_batch_attempt" not in task.context:
        return False
    context = task.context
    repo, pr = context["repo"], context["pr_number"]
    try:
        evidence = context.get("auto_batch_merge_evidence") or {}
        expected = evidence.get("expected") or {}
        head = union_tests._head(context)
        result = queue.get_result(task.task_id)
        record = (result.error_info or {}).get("script_test", {}) if result else {}
        if (not repo_path or not expected or expected.get("head_sha") != head
                or not result or result.status != "completed" or result.pr_number != pr
                or validate_receipt(record, expected)
                or evidence.get("receipt_digest") != record.get("receipt", {}).get("digest")
                or not accepted_review(queue, queue.get_task(context.get("prev_task_id", "")), pr, head, repo)):
            raise RuntimeError("no accepted pinned union merge evidence")
        merged = _pr(repo, pr)
        merge_sha = merged.get("merge_commit_sha") or ""
        if (not merged.get("merged") or merged.get("head", {}).get("sha") != head
                or not SHA.fullmatch(merge_sha) or merged.get("base", {}).get("ref") != "main"
                or merged.get("base", {}).get("repo", {}).get("full_name") != repo):
            raise RuntimeError("actual merged union differs from tested head")
        if git_fetch_origin(repo_path, "main").returncode:
            raise RuntimeError("main unavailable for coverage proof")
        _git(repo_path, "merge-base", "--is-ancestor", head, merge_sha)
        _git(repo_path, "merge-base", "--is-ancestor", merge_sha, "origin/main")
        for entry in context["constituent_prs"]:
            _git(repo_path, "merge-base", "--is-ancestor", entry["head_sha"], head)
        for entry in context["constituent_prs"]:
            data = _pr(repo, entry["pr"])
            if data.get("head", {}).get("sha") != entry["head_sha"]:
                notice(queue, task, f"PR #{entry['pr']} moved; retained for independent review.")
                continue
            if data.get("state") != "open":
                continue
            key = f"auto_batch_close:{task.task_id}:{entry['pr']}"
            if not queue.external_op_reserve(key).get("admitted"):
                return False
            try:
                _gh(repo, "pr", "close", str(entry["pr"]), "--comment",
                    f"result: Superseded by integration PR #{pr}. Refs #{pr}; head {entry['head_sha']}.")
            except (RuntimeError, subprocess.SubprocessError):
                pass  # Reconcile ambiguous closure; never mark done on an exit code.
            after = _pr(repo, entry["pr"])
            if after.get("head", {}).get("sha") != entry["head_sha"]:
                if after.get("state") == "closed" and not after.get("merged"):
                    if not queue.external_op_reserve(key + ":restore").get("admitted"):
                        return False
                    _gh(repo, "pr", "reopen", str(entry["pr"]))
                    after = _pr(repo, entry["pr"])
                notice(queue, task, f"PR #{entry['pr']} moved during close; state={after.get('state')}; review required.")
                return False
            if after.get("state") != "closed":
                return False
            queue.external_op_mark(key, "done")
        return True
    except Exception as exc:
        notice(queue, task, f"Constituent closure held: {exc}")
        return False
