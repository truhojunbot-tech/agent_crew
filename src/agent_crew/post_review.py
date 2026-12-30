"""Notices about approved PRs that have no test row of their own (#1329).

``pipeline.auto_enqueue_test`` records one of two outcomes on the review instead
of a row. Neither says the PR was tested:

- ``awaiting_batch``: the project tests in batches (``post_review_test: "batch"``).
  The entry is open until its PR landed at that head, the PR was closed or
  another head of the PR was approved later.
- ``covered_by_union``: a union test proves this head. If that test is lost, the
  PR is untested again.

:func:`tick` runs on the watchdog thread. It reads GitHub only when an entry is
overdue that no earlier notice named, and never holds a lock while it does.
"""
import logging
import time

from agent_crew import testing_policy, union_tests

logger = logging.getLogger(__name__)

AWAITING = "awaiting_batch"
COVERED = "covered_by_union"
CLOSED = "awaiting_batch_closed"
LISTED = "awaiting_batch_listed"
SWITCH_LISTED = "batch_switch_listed"

OVERDUE_S = 24 * 3600.0
#: GitHub reads of one tick stop after this long; what is left counts as open.
READ_BUDGET_S = 30.0
#: An overdue entry that must not be listed now is read again after this long.
RECHECK_S = 3600.0
#: Room for the PR list in a notice. A PR cut off here stays unlisted, so the
#: next tick sends it in a notice of its own.
LIST_LIMIT = 500
LIST_KINDS = frozenset({"awaiting_batch_overdue", "batch_switch_pending", "union_coverage_lost"})


def tick(queue, project, notify, *, now, state):
    for step in (_overdue, _switched_on, _coverage_lost):
        try:
            step(queue, project, notify, now, state)
        except Exception:
            logger.exception("post-review tick: %s failed", step.__name__)


def _token(pr, head):
    return f"#{pr}@{(head or 'unknown')[:8]}"


def _send_list(queue, notify, carrier, kind, lead, items, listed_event):
    """Send one notice on ``carrier`` and mark the items it really names as listed."""
    notify(carrier, kind, f"{lead}: " + " ".join(token + "," for _, token in items))
    saved = queue.coordinator_notice_detail(carrier, kind) or ""
    for task_id, token in items:
        if token + "," in saved:
            queue.record_exec_event(task_id, listed_event)


def _superseded(queue, entry):
    """True when the PR's latest completed review approved another head."""
    review = queue.latest_completed_review_for_pr(entry["pr"])
    if review is None:
        return False
    head, repo = union_tests._head(review.context).lower(), review.context.get("repo")
    if (not head or head == entry.get("head")
            or (repo and entry.get("repo") and repo != entry["repo"])):
        return False
    from agent_crew.loop import _resolve_verdict
    result = queue.get_result(review.task_id)
    return bool(result) and _resolve_verdict(result) == "approve"


def _entry_state(queue, entry, tips):
    """``landed``, ``closed``, ``moved`` (open at another head), ``open`` or ``unread``."""
    from agent_crew.github import (
        landing_base_tip,
        pr_landing_metadata,
        verified_landing_at,
    )
    repo, pr, head = entry.get("repo"), entry["pr"], entry.get("head")
    if not union_tests.owns_repo(queue, repo):
        return "unread"
    meta = pr_landing_metadata(pr, repo=repo, timeout=5.0, open_pull=True)
    if meta["state"] == "unknown":
        return "unread"
    if meta["head_sha"] == head:
        branch = ((meta.get("pull") or {}).get("base") or {}).get("ref")
        if (repo, branch) not in tips:
            tips[repo, branch] = landing_base_tip(repo, branch)
        if verified_landing_at(repo, pr, meta, branch, tips[repo, branch]):
            return "landed"
    if meta["state"] != "open":
        return "closed"
    return "open" if not head or meta["head_sha"] == head else "moved"


def _open_entries(queue):
    """The open entries as one list per PR, all of its latest head, oldest first.

    Entries of an earlier head are closed here: left open, one would stand for
    the PR again as soon as the later head's entry is closed.
    """
    groups = {}
    for entry in queue.list_exec_events(AWAITING, without=CLOSED):
        group = groups.setdefault((entry.get("repo"), entry["pr"]), [])
        if group and group[-1].get("head") != entry.get("head"):
            _close(queue, group, "superseded")
            group.clear()
        group.append(entry)
    return list(groups.values())


def _close(queue, group, reason):
    for entry in group:
        queue.record_exec_event(entry["task_id"], CLOSED, reason=reason)


def _overdue(queue, project, notify, now, state):
    # A second approval of the same head neither restarts the clock ...
    groups = {g[-1]["task_id"]: g for g in _open_entries(queue) if now - g[0]["at"] >= OVERDUE_S}
    if not groups:
        return
    overdue = [group[-1] for group in groups.values()]
    # ... nor makes the PR and head new on the list.
    marked = {e["task_id"] for e in queue.list_exec_events(LISTED)}
    listed = {(e.get("repo"), e["pr"], e.get("head"))
              for e in queue.list_exec_events(AWAITING) if e["task_id"] in marked}
    recheck = state.setdefault("recheck", {})
    fresh = [e for e in overdue if (e.get("repo"), e["pr"], e.get("head")) not in listed]
    if not any(recheck.get(e["task_id"], 0) <= now for e in fresh):
        return
    deadline, tips, waiting = time.monotonic() + READ_BUDGET_S, {}, []
    for entry in fresh + [e for e in overdue if e not in fresh]:
        task_id = entry["task_id"]
        if _superseded(queue, entry):
            found = "superseded"
        else:
            found = _entry_state(queue, entry, tips) if time.monotonic() < deadline else "unread"
        if found in ("landed", "closed", "superseded"):
            _close(queue, groups[task_id], found)
        elif found == "moved" or (found == "unread" and task_id in recheck):
            # Seen at another head before: a failed read does not make it open again.
            recheck[task_id] = now + RECHECK_S
        else:
            recheck.pop(task_id, None)
            waiting.append(entry)
    if waiting and waiting[0] in fresh:
        _send_list(queue, notify, waiting[0]["task_id"], "awaiting_batch_overdue",
                   f"{len(waiting)} approved PRs without a test or landing for over 24 h",
                   [(e["task_id"], _token(e["pr"], e.get("head"))) for e in waiting], LISTED)


def _switched_on(queue, project, notify, now, state):
    """List the rows an earlier ``row`` setting left pending. None is cancelled."""
    if testing_policy.post_review_test(project) != "batch":
        state["switch_done"] = False
        return
    if state.get("switch_done"):
        return
    listed = {e["task_id"] for e in queue.list_exec_events(SWITCH_LISTED)}
    # Only the cascade gives a row this id, and it creates none under ``batch``.
    rows = [(t.task_id, _token(t.pr_number or t.context.get("pr_number"),
                               union_tests._head(t.context)))
            for t in queue.list_tasks(status="pending")
            if t.task_type == "test" and t.task_id not in listed
            and t.task_id == f"test-{t.context.get('prev_task_id')}"]
    if not rows:
        state["switch_done"] = True
        return
    _send_list(queue, notify, rows[0][0], "batch_switch_pending",
               f"batch is on and {len(rows)} post-review test rows are still pending",
               rows, SWITCH_LISTED)


def _coverage_lost(queue, project, notify, now, state):
    # A union that passed, or lost only entries with nothing to report, by entry count.
    settled, unions = state.setdefault("settled", set()), {}
    for entry in queue.list_exec_events(COVERED):
        unions.setdefault(entry["union_task_id"], []).append(entry)
    for union_id, entries in unions.items():
        if (union_id, len(entries)) in settled:
            continue
        if not union_tests.is_lost(queue, union_id):
            task = queue.get_task(union_id, compact=True)
            if task is not None and task.status == "completed":
                settled.add((union_id, len(entries)))
            continue
        if queue.coordinator_notice_detail(union_id, "union_coverage_lost") is not None:
            continue
        names = sorted({_token(e["pr"], e.get("head")) for e in entries
                        if not queue.has_successor(e["task_id"]) and not _superseded(queue, e)})
        if not names:
            settled.add((union_id, len(entries)))
        else:
            notify(union_id, "union_coverage_lost",
                   f"union test did not pass; {len(names)} PRs are untested: " + ", ".join(names))
