import json
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

import click

from agent_crew.protocol import GateRequest, TaskRequest, TaskResult, normalize_pr_number
from agent_crew.tokenomics_canary import REUSED_FROM_KEY, SUPPRESSED_REASON

DEFAULT_MAX_ITER: int = 5
_TASK_POST_TIMEOUT_S = 30
_TASK_POST_RETRY_TIMEOUT_S = 60
_TASK_CONFIRM_TIMEOUT_S = 10


def _post_task_http(port: int, req: TaskRequest) -> str:
    """POST a TaskRequest to the running server so its push_fn fires.

    Direct queue.enqueue() inserts into SQLite without triggering the server's
    tmux push path (see server.py::post_task). Any CLI caller that wants the
    agent pane to actually receive the task must route through HTTP.
    """
    payload = json.dumps({
        "task_id": req.task_id,
        "task_type": req.task_type,
        "description": req.description,
        "branch": req.branch,
        "priority": req.priority,
        "pr_number": req.pr_number,
        "context": req.context,
        # s4j: the project rides over the wire too. Dropping it here made the
        # `--port` variant of these helpers admit project-less through
        # `http.tasks` even once the in-process variant named one.
        "project": req.project,
    }).encode()
    http_req = urllib.request.Request(
        f"http://127.0.0.1:{port}/tasks",
        data=payload,
        headers={"Content-Type": "application/json",
                 "X-Agent-Crew-Project": req.project},
        method="POST",
    )
    def confirmed() -> bool:
        check = urllib.request.Request(
            f"http://127.0.0.1:{port}/tasks/{urllib.parse.quote(req.task_id, safe='')}",
            headers={"X-Agent-Crew-Project": req.project}, method="GET")
        try:
            with urllib.request.urlopen(check, timeout=_TASK_CONFIRM_TIMEOUT_S) as resp:
                return json.loads(resp.read()).get("task_id") == req.task_id
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError):
            return False

    try:
        with urllib.request.urlopen(http_req, timeout=_TASK_POST_TIMEOUT_S) as resp:
            return json.loads(resp.read())["task_id"]
    except (TimeoutError, urllib.error.URLError) as exc:
        # urllib wraps some socket timeouts in URLError. Leave every other
        # transport failure to the caller; a retry is only for an ambiguous
        # timeout after the server may already have committed this task id.
        if not (isinstance(exc, TimeoutError)
                or isinstance(getattr(exc, "reason", None), TimeoutError)):
            raise
    if confirmed():
        return req.task_id
    try:
        with urllib.request.urlopen(http_req, timeout=_TASK_POST_RETRY_TIMEOUT_S) as resp:
            return json.loads(resp.read())["task_id"]
    except urllib.error.HTTPError as exc:
        # Preserve successor-target 409s for enqueue_review/test's existing
        # adoption path. Only this same task id proves the retry succeeded.
        if exc.code == 409 and confirmed():
            return req.task_id
        raise
    except (TimeoutError, urllib.error.URLError) as exc:
        if (isinstance(exc, TimeoutError)
                or isinstance(getattr(exc, "reason", None), TimeoutError)) and confirmed():
            return req.task_id
        raise

_TDD_CONTEXT = {
    "tdd": True,
    "instructions": "Write tests first (RED), then implement (GREEN), then refactor.",
}

_REVIEW_CONTEXT = {
    "checklist_layers": ["test_quality", "code_quality", "business_gap"],
    "reviewer_rejects_happy_path_only": True,
    "instructions": (
        "3-layer review: "
        "1) test_quality — coverage, edge cases, mocks; "
        "2) code_quality — naming, error handling, SOLID; "
        "3) business_gap — requirements met, logging, observability."
    ),
}


def _adapter_project(queue, project: str = "") -> str:
    """The project a loop task is admitted under (§7.1 step 2).

    The caller's own name wins — `crew run` knows it from `--project`/state.
    Otherwise it is the queue's own identity (`<base>/<project>/tasks.db`).
    Before s4j these three helpers named no project at all and admission raised
    a frozen-contract violation out of every one of them.
    """
    named = str(project or "").strip()
    if named:
        return named
    ident = getattr(queue, "project_identity", "")
    return ident.strip() if isinstance(ident, str) else ""


def enqueue_implement(queue, task_desc: str, branch: str, context: dict = {}, port: int = 0,
                      project: str = "", priority: int | None = None) -> str:
    from agent_crew.queue import (
        has_lineage_link,
        inherited_successor_priority,
        project_non_system_lineage_context,
    )

    merged_context = {**_TDD_CONTEXT, **(context or {})}
    admitted_context = project_non_system_lineage_context(merged_context)
    resolved_project = _adapter_project(queue, project)
    if priority is not None:
        resolved_priority = priority
    elif has_lineage_link(admitted_context):
        resolved_priority = inherited_successor_priority(
            queue, context=admitted_context, project=resolved_project,
        )
    else:
        resolved_priority = 3
    req = TaskRequest(
        task_id=f"impl-{uuid.uuid4().hex[:8]}",
        task_type="implement",
        description=task_desc,
        branch=branch,
        priority=resolved_priority,
        context=merged_context,
        project=resolved_project,
    )
    if port:
        return _post_task_http(port, req)
    return queue.enqueue(req, ingress="loop.implement")


#: How many times a review that failed to RUN is re-dispatched before the loop
#: gives up. Bounded on purpose (#302): the measured cause was not transient —
#: four consecutive `exit_1` reviews came from a branch that does not exist in
#: this repo (#301) — and an unbounded retry would spin exactly the loop that
#: fix exists to stop, with review tasks instead of implement tasks. Two covers
#: a genuinely transient dispatch failure and gives up on a structural one.
#: Statuses that mean the review stopped without reviewing anything.
_DEAD_REVIEW_STATUSES = frozenset({"failed", "timed_out", "blocked"})

REVIEW_RETRY_MAX = 2


def next_review_action(outcome: str, attempts: int,
                       max_attempts: int = REVIEW_RETRY_MAX) -> str:
    """What to do about a review that did not complete: retry, or give up.

    Returns `""` for every other outcome — a real verdict is never retried.
    Re-reviewing approved work would spin #244's fix cascade a second time for
    one finding, which is the same waste from the other direction.
    """
    if outcome != "review_failed":
        return ""
    return "retry" if attempts < max_attempts else "give_up"


_SAFE_ADOPTED_REVIEW_PATCH_KEYS = frozenset({
    "reviewed_sha",
    "no_tester",
    "agent_override",
    "reviewer_agent",
    "implementer_agent",
    "instructions",
    "checklist_layers",
    "reviewer_rejects_happy_path_only",
    "coordinator_managed",
    "issue_title",
    "issue_body",
    "issue_url",
    "base_branch",
    "sync_landed_bases",
})


def _safe_adopted_review_patch(context: dict | None) -> dict:
    if not isinstance(context, dict):
        return {}
    return {
        key: value
        for key, value in context.items()
        if key in _SAFE_ADOPTED_REVIEW_PATCH_KEYS
    }


def _can_adopt_successor(
    queue,
    existing,
    task_type: str,
    prev_task_id: str,
    context: dict | None = None,
    *,
    project: str = "",
    admitted_context: dict | None = None,
) -> bool:
    """Validate project, parent, head, PR, and lineage alignment before adoption."""
    from agent_crew.queue import (
        _LINEAGE_PRIORITY_LINK_KEYS,
        _LINEAGE_PRIORITY_PARENT_KEYS,
        _LINEAGE_PRIORITY_ROOT_KEYS,
        project_non_system_lineage_context,
        verified_lineage_root_id,
    )

    if existing is None or getattr(existing, "task_type", None) != task_type:
        return False

    raw_existing_project = getattr(existing, "project", "")
    existing_project = (
        raw_existing_project.strip() if isinstance(raw_existing_project, str) else ""
    )
    expected_project = project.strip() if isinstance(project, str) else ""
    if (existing_project or expected_project) and existing_project != expected_project:
        return False

    old = existing.context if isinstance(getattr(existing, "context", None), dict) else {}
    if old.get("prev_task_id") != prev_task_id:
        return False

    raw_ctx = context if isinstance(context, dict) else {}
    projected = (
        admitted_context
        if isinstance(admitted_context, dict)
        else project_non_system_lineage_context(raw_ctx)
    )

    expected_sha = projected.get("reviewed_sha") or raw_ctx.get("reviewed_sha")
    if expected_sha and old.get("reviewed_sha") not in (None, expected_sha):
        return False

    expected_pr = normalize_pr_number(projected.get("pr_number"))
    old_pr = (
        normalize_pr_number(getattr(existing, "pr_number", None))
        or normalize_pr_number(old.get("pr_number"))
    )
    if expected_pr is not None and old_pr is not None and expected_pr != old_pr:
        return False

    expected_repo = projected.get("repo")
    old_repo = old.get("repo")
    if (isinstance(expected_repo, str) and expected_repo.strip()
            and isinstance(old_repo, str) and old_repo.strip()
            and expected_repo.strip().lower() != old_repo.strip().lower()):
        return False

    if ("fix_round" in projected and "fix_round" in old
            and projected.get("fix_round") != old.get("fix_round")):
        return False

    cached_verified_root = None
    root_checked = False
    for key in _LINEAGE_PRIORITY_LINK_KEYS:
        if key not in projected:
            continue
        val = projected[key]
        if not isinstance(val, str) or not val.strip() or val != val.strip():
            return False
        if key == "prev_task_id":
            if val != prev_task_id:
                return False
            continue
        if key in old and old[key] not in (None, ""):
            if old[key] != val:
                return False
            continue
        if key in _LINEAGE_PRIORITY_PARENT_KEYS:
            if val != prev_task_id:
                return False
        elif key in _LINEAGE_PRIORITY_ROOT_KEYS:
            existing_roots = {
                old[rk] for rk in _LINEAGE_PRIORITY_ROOT_KEYS
                if isinstance(old.get(rk), str) and old[rk].strip()
            }
            if existing_roots:
                if existing_roots != {val}:
                    return False
            else:
                if not root_checked:
                    cached_verified_root = verified_lineage_root_id(
                        queue, prev_task_id,
                        project=existing_project or expected_project or None,
                    )
                    root_checked = True
                if cached_verified_root != val:
                    return False

    return True


def _existing_successor_id(queue, task_type: str, prev_task_id: str,
                           context: dict | None = None,
                           *, project: str = "",
                           admitted_context: dict | None = None) -> str | None:
    """Find the server's successor using the same lineage match as the CLI."""
    if task_type == "test" and not prev_task_id:
        return None
    try:
        for task in queue.list_tasks():
            if not _can_adopt_successor(
                queue, task, task_type, prev_task_id, context,
                project=project, admitted_context=admitted_context,
            ):
                continue
            if task_type == "review":
                # A failed review cannot satisfy a retry (#302).
                try:
                    if queue.get_task_status(task.task_id) in _DEAD_REVIEW_STATUSES:
                        continue
                except Exception:
                    return None  # Status unknown: never adopt a possibly dead review.
                try:
                    _patch_adopted_review_context(queue, task.task_id, context)
                except Exception:
                    continue
            return task.task_id
    except Exception:
        pass  # The HTTP path may still create or reveal the successor.
    return None


def wait_for_pipeline_successor(queue, task_type: str, prev_task_id: str,
                                timeout: float) -> str:
    """Follow a server-created successor without writing another task row."""
    deadline = time.monotonic() + timeout
    while True:
        matches = [
            task for task in queue.list_tasks()
            if task.task_type == task_type
            and isinstance(task.context, dict)
            and task.context.get("prev_task_id") == prev_task_id
        ]
        live = [task for task in matches
                if task.status not in _DEAD_REVIEW_STATUSES]
        if len(live) > 1:
            raise click.ClickException(
                f"Multiple {task_type} successors for {prev_task_id!r}; "
                "refusing to choose one")
        if live:
            return live[0].task_id
        if len(matches) == 1:
            return matches[0].task_id
        if matches:
            raise click.ClickException(
                f"Multiple terminal {task_type} successors for {prev_task_id!r}; "
                "refusing to choose one")
        if time.monotonic() >= deadline:
            raise click.ClickException(
                f"Server did not create a {task_type} successor for "
                f"{prev_task_id!r} within {timeout:g}s")
        time.sleep(min(0.1, max(0, deadline - time.monotonic())))


def _patch_adopted_review_context(queue, task_id: str,
                                  context: dict | None) -> None:
    safe = _safe_adopted_review_patch(context)
    if safe:
        queue.patch_context(task_id, safe)


def _adopt_duplicate_successor(queue, existing_task_id: str, task_type: str,
                               prev_task_id: str, context: dict | None = None,
                               *, project: str = "",
                               admitted_context: dict | None = None) -> str | None:
    """Adopt the row that won the admission race, after checking lineage alignment."""
    try:
        existing = queue.get_task(existing_task_id)
        if not _can_adopt_successor(
            queue, existing, task_type, prev_task_id, context,
            project=project, admitted_context=admitted_context,
        ):
            return None
        if task_type == "review":
            if getattr(existing, "status", None) in _DEAD_REVIEW_STATUSES:
                return None
            _patch_adopted_review_context(queue, existing_task_id, context)
        return existing_task_id
    except (AttributeError, KeyError):
        return None


def _adopt_http_duplicate(queue, exc: urllib.error.HTTPError, task_type: str,
                          prev_task_id: str, context: dict | None = None,
                          *, project: str = "",
                          admitted_context: dict | None = None) -> str | None:
    try:
        body = json.loads(exc.read())
        existing_id = body.get("detail", {}).get("existing_task_id", "")
        if existing_id:
            adopted = _adopt_duplicate_successor(
                queue, existing_id, task_type, prev_task_id, context,
                project=project, admitted_context=admitted_context,
            )
            if adopted:
                return adopted
            existing = queue.get_task(existing_id) if hasattr(queue, "get_task") else None
            if existing is not None:
                return None
    except (AttributeError, TypeError, ValueError):
        pass
    return _successor_after_conflict(
        queue, task_type, prev_task_id, context,
        project=project, admitted_context=admitted_context,
    )


def _raise_http_admission_error(exc: urllib.error.HTTPError, task_type: str) -> None:
    try:
        detail = json.loads(exc.read()).get("detail", "")
    except (AttributeError, TypeError, ValueError):
        detail = ""
    suffix = f": {detail}" if isinstance(detail, str) and detail else ""
    raise click.ClickException(
        f"{task_type.capitalize()} successor rejected (HTTP 422; check PR number and task metadata){suffix}"
    ) from exc


def _successor_after_conflict(queue, task_type: str, prev_task_id: str,
                              context: dict | None = None,
                              *, project: str = "",
                              admitted_context: dict | None = None) -> str | None:
    """Give a competing server cascade about five seconds to become visible."""
    deadline = time.monotonic() + 5
    for attempt in range(6):
        existing = _existing_successor_id(
            queue, task_type, prev_task_id, context,
            project=project, admitted_context=admitted_context,
        )
        if existing:
            return existing
        if attempt == 5:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(1, remaining))
    return None


def enqueue_review(queue, task_desc: str, branch: str, prev_task_id: str, context: dict = {},
                   port: int = 0, project: str = "", priority: int | None = None) -> str:
    from agent_crew.queue import (
        DuplicateReviewError,
        inherited_successor_priority,
        project_non_system_lineage_context,
    )

    merged_context = {**_REVIEW_CONTEXT, "prev_task_id": prev_task_id, **(context or {})}
    admitted_context = project_non_system_lineage_context(merged_context)
    resolved_project = _adapter_project(queue, project)
    effective_prev = (
        admitted_context["prev_task_id"].strip()
        if isinstance(admitted_context.get("prev_task_id"), str)
        else ""
    )
    # Check if a review task already exists for this impl task (auto-transition case).
    # This makes enqueue_review idempotent when the server has auto-created a review.
    existing = _existing_successor_id(
        queue, "review", effective_prev, context,
        project=resolved_project, admitted_context=admitted_context,
    )
    if existing:
        return existing

    resolved_priority = (
        priority if priority is not None
        else inherited_successor_priority(
            queue, context=admitted_context, project=resolved_project,
        )
    )
    req = TaskRequest(
        task_id=f"review-{uuid.uuid4().hex[:8]}",
        task_type="review",
        description=task_desc,
        branch=branch,
        priority=resolved_priority,
        context=merged_context,
        pr_number=normalize_pr_number(merged_context.get("pr_number")),
        project=resolved_project,
    )
    if port:
        try:
            return _post_task_http(port, req)
        except urllib.error.HTTPError as exc:
            if exc.code == 409:
                existing = _adopt_http_duplicate(
                    queue, exc, "review", effective_prev, context,
                    project=resolved_project, admitted_context=admitted_context,
                )
                if existing:
                    return existing
            if exc.code == 422:
                _raise_http_admission_error(exc, "review")
            raise
    try:
        return queue.enqueue(req, ingress="loop.review")
    except DuplicateReviewError as exc:
        existing = _adopt_duplicate_successor(
            queue, exc.existing_task_id, "review", effective_prev, context,
            project=resolved_project, admitted_context=admitted_context,
        )
        if existing:
            return existing
        raise


def enqueue_test(queue, task_desc: str, branch: str, prev_task_id: str = "", context: dict = {},
                 port: int = 0, project: str = "", priority: int | None = None) -> str:
    from agent_crew.queue import (
        DuplicateReviewError,
        has_lineage_link,
        inherited_successor_priority,
        project_non_system_lineage_context,
    )

    merged_context = (
        {"prev_task_id": prev_task_id, **(context or {})}
        if prev_task_id else dict(context or {})
    )
    admitted_context = project_non_system_lineage_context(merged_context)
    resolved_project = _adapter_project(queue, project)
    effective_prev = (
        admitted_context["prev_task_id"].strip()
        if isinstance(admitted_context.get("prev_task_id"), str)
        else ""
    )
    # Check if a test task already exists for this review task (auto-transition case).
    # This makes enqueue_test idempotent when the server has auto-created a test.
    existing = _existing_successor_id(
        queue, "test", effective_prev, context,
        project=resolved_project, admitted_context=admitted_context,
    )
    if existing:
        return existing

    if priority is not None:
        resolved_priority = priority
    elif has_lineage_link(admitted_context):
        resolved_priority = inherited_successor_priority(
            queue, context=admitted_context, project=resolved_project,
        )
    else:
        resolved_priority = 3
    req = TaskRequest(
        task_id=f"test-{uuid.uuid4().hex[:8]}",
        task_type="test",
        description=task_desc,
        branch=branch,
        priority=resolved_priority,
        context=merged_context,
        pr_number=normalize_pr_number(merged_context.get("pr_number")),
        project=resolved_project,
    )
    if port:
        try:
            return _post_task_http(port, req)
        except urllib.error.HTTPError as exc:
            if exc.code == 409:
                existing = _adopt_http_duplicate(
                    queue, exc, "test", effective_prev, context,
                    project=resolved_project, admitted_context=admitted_context,
                )
                if existing:
                    return existing
            if exc.code == 422:
                _raise_http_admission_error(exc, "test")
            raise
    try:
        return queue.enqueue(req, ingress="loop.test")
    except DuplicateReviewError as exc:
        existing = _adopt_duplicate_successor(
            queue, exc.existing_task_id, "test", effective_prev, context,
            project=resolved_project, admitted_context=admitted_context,
        )
        if existing:
            return existing
        raise


_KNOWN_LAYERS = {"test_quality", "code_quality", "business_gap"}


#: Returned when the review result violates the contract. Not a verdict.
INVALID_REVIEW_RESULT = "invalid_review_result"


def _resolve_verdict(result: TaskResult) -> str:
    """Map a TaskResult to an explicit verdict or a typed failure.

    Reviewer agents have been observed posting ``verdict=None`` with empty
    ``findings`` when they have nothing to flag. The literal CLI rule
    ``verdict == "approve"`` interprets that as a rejection and forces a
    re-implementation round (issue #100 — codex, after a clean pass, sent
    null/[] and the loop ran 4 unnecessary iterations).

    Fail-closed contract (owner 2026-09-23):
    - dispatcher failure (timeout/exit_X/no_result) → ``review_failed``
    - explicit ``approve`` with no findings → ``approve``
    - explicit ``request_changes`` with at least one finding → ``request_changes``
    - anything else → ``invalid_review_result``: missing/None/unknown verdict,
      ``approve`` carrying findings, ``request_changes`` carrying none.

    ``invalid_review_result`` is not a verdict. Callers must stop on it:
    no merge, test enqueue, or fix round. A malformed review says nothing
    about the work, so it cannot authorize a successor.
    """
    status = getattr(result, "status", None)
    if status == "blocked" and getattr(result, "summary", None) == SUPPRESSED_REASON:
        # Legacy canary rows carry the reused rejection in this typed marker.
        return "request_changes"
    if status and status != "completed":
        return "review_failed"

    findings = result.findings or []
    verdict = result.verdict

    # ⛔The reviewer's intent is NOT inferred any more (owner 2026-09-23).
    #   The previous fallbacks — `null + no findings -> approve` and
    #   `null + findings -> request_changes` — both invented a verdict the
    #   reviewer never gave. Measured cost on alpha_engine PR #5676: three
    #   rounds came back `verdict=None` with provenance lines parked in
    #   `findings` (`provider=codex; model=...; task_id=...`), so the second
    #   fallback stamped `request_changes` on a review whose own prose said
    #   the change was fine, and each stamp auto-spawned a fix -> retry-fix ->
    #   retry-retry-fix chain that could never succeed.
    if verdict not in ("approve", "request_changes"):
        return INVALID_REVIEW_RESULT

    # ⛔Contract, not heuristics: `findings` carries requested changes only.
    #   Provenance, scope limits and runtime caveats belong in `summary`/`notes`,
    #   so anything sitting in `findings` is read as a requested change.
    if verdict == "approve" and findings:
        return INVALID_REVIEW_RESULT
    if verdict == "request_changes" and not findings:
        return INVALID_REVIEW_RESULT
    return verdict


def _parent_risk_tier(queue, parent_task_id: str) -> int | None:
    """Read a valid risk_tier (0-3) from a stored parent task, fail-soft."""
    if not parent_task_id or queue is None or not hasattr(queue, "get_task"):
        return None
    try:
        parent = queue.get_task(parent_task_id, compact=True)
    except TypeError:
        try:
            parent = queue.get_task(parent_task_id)
        except Exception:  # noqa: BLE001
            return None
    except Exception:  # noqa: BLE001
        return None
    ctx = getattr(parent, "context", None) if parent is not None else None
    tier = ctx.get("risk_tier") if isinstance(ctx, dict) else None
    if type(tier) is int and 0 <= tier <= 3:
        return tier
    return None


def handle_review_result(
    result: TaskResult,
    iteration: int,
    max_iter: int,
    no_tester: bool = False,
    queue=None,
    task_desc: str = "",
    branch: str = "",
    port: int = 0,
    project: str = "",
) -> str:
    verdict = _resolve_verdict(result)
    if verdict == "review_failed":
        return verdict
    if verdict == INVALID_REVIEW_RESULT:
        # A malformed review authorizes no successor or escalation round.
        return INVALID_REVIEW_RESULT
    if iteration >= max_iter and verdict != "approve":
        if queue is not None:
            gate = GateRequest(
                id=f"gate-escalation-{uuid.uuid4().hex[:8]}",
                type="escalation",
                message=f"Review loop exceeded {max_iter} iterations",
            )
            queue.create_gate(gate)
        return "escalate"
    if verdict == "approve":
        if queue is not None and not no_tester and task_desc and branch:
            prev_id = str(getattr(result, "task_id", "") or "").strip()
            test_ctx: dict = {}
            if prev_id:
                parent_risk = _parent_risk_tier(queue, prev_id)
                if parent_risk is not None:
                    test_ctx["risk_tier"] = parent_risk
            enqueue_test(
                queue, task_desc, branch,
                prev_task_id=prev_id, context=test_ctx, port=port, project=project,
            )
        return "approved"
    return "request_changes"


def enqueue_implement_with_feedback(
    queue, task_desc: str, branch: str, review_result: TaskResult, port: int = 0,
    project: str = "",
) -> str:
    feedback = build_feedback(review_result)
    ctx: dict = {"feedback": feedback}
    prev_id = str(getattr(review_result, "task_id", "") or "").strip()
    if prev_id:
        ctx["prev_task_id"] = prev_id
        parent_risk = _parent_risk_tier(queue, prev_id)
        if parent_risk is not None:
            ctx["risk_tier"] = parent_risk
    return enqueue_implement(queue, task_desc, branch, context=ctx, port=port, project=project)


def handle_test_result(result: TaskResult) -> str:
    if result.status == "completed":
        return "passed"
    info = result.error_info if isinstance(result.error_info, dict) else {}
    if result.status == "needs_human":
        return "not_run" if info.get("kind") == "timeout" else "needs_human"
    return "failed" if (result.status == "failed"
                        and info.get("kind") == "test_failure") else "not_run"


def _split_text_finding(text: str) -> tuple[str, str]:
    parts = str(text).split(":", 1)
    layer = parts[0].strip() if len(parts) == 2 and parts[0].strip() in _KNOWN_LAYERS else "unknown"
    return layer, (parts[1].strip() if layer != "unknown" else str(text))


def build_feedback(result: TaskResult) -> str:
    lines = [f"Review feedback (task {result.task_id}):"]
    for finding in result.findings:
        if isinstance(finding, dict):
            layer = finding.get("layer", "unknown")
            issue = finding.get("issue", str(finding))
            if layer not in _KNOWN_LAYERS:
                # A dict without a layer of its own may still carry the
                # "<layer>: issue" text — a canary-reused string finding is
                # wrapped in a dict so the provenance stamp has somewhere to
                # live, and dropping to "unknown" would lose what the original
                # reviewer said about it.
                layer, issue = _split_text_finding(
                    issue if isinstance(issue, str) else str(finding))
        else:
            layer, issue = _split_text_finding(finding)
        reused_from = finding.get(REUSED_FROM_KEY) if isinstance(finding, dict) else None
        origin = f" (standing finding reused from {reused_from})" if reused_from else ""
        lines.append(f"- [{layer}] {issue}{origin}")
    return "\n".join(lines)
