"""#1411: rank eligible tasks by priority within a role.

A priority-1 unbound fix row used to wait behind every priority-2..5 row
tagged for the same agent, because stage 2 (unbound rows) only ran when stage
1 (override rows) found nothing. The fix successor also now inherits the
implementer's binding when its lineage names none.
"""

import time

from agent_crew.pipeline import auto_enqueue_fix, auto_enqueue_review
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue


def _enqueue(queue, task_id, task_type="implement", priority=3, **context):
    queue.enqueue(TaskRequest(task_id, task_type, f"work {task_id}",
                              priority=priority, context=context))
    time.sleep(0.002)  # distinct created_at for FIFO assertions


def test_unbound_priority_one_fix_beats_tagged_priority_two(tmp_db):
    queue = TaskQueue(tmp_db)
    for n in range(3):
        _enqueue(queue, f"tagged-{n}", priority=2, agent_override="claude")
    _enqueue(queue, "fix-unbound", priority=1)

    claimed = queue.dequeue(agent="claude", role="implementer")

    assert claimed.task_id == "fix-unbound"


def test_tagged_row_still_wins_on_better_priority(tmp_db):
    queue = TaskQueue(tmp_db)
    _enqueue(queue, "unbound", priority=2)
    _enqueue(queue, "tagged", priority=1, agent_override="claude")

    assert queue.dequeue(agent="claude", role="implementer").task_id == "tagged"


def test_override_row_of_other_task_type_still_ranked(tmp_db):
    queue = TaskQueue(tmp_db)
    _enqueue(queue, "unbound-impl", priority=3)
    _enqueue(queue, "tagged-test", task_type="test", priority=1, agent_override="claude")

    assert queue.dequeue(agent="claude", role="implementer").task_id == "tagged-test"


def test_override_review_precedes_higher_priority_default_implement(tmp_db):
    queue = TaskQueue(tmp_db)
    _enqueue(queue, "default-impl", priority=1)
    _enqueue(queue, "override-review", task_type="review", priority=2,
             agent_override="codex", implementer_agent="claude")

    assert queue.dequeue(agent="codex", role="implementer").task_id == "override-review"
    assert queue.dequeue(agent="codex", role="implementer").task_id == "default-impl"


def test_row_tagged_for_another_agent_is_never_claimed(tmp_db):
    queue = TaskQueue(tmp_db)
    _enqueue(queue, "codex-only", priority=1, agent_override="codex")
    _enqueue(queue, "tagged", priority=4, agent_override="claude")

    assert queue.dequeue(agent="claude", role="implementer").task_id == "tagged"
    assert queue.dequeue(agent="claude", role="implementer") is None
    assert queue.get_task("codex-only").status == "pending"


def test_review_for_implementer_family_is_never_claimed_by_that_family(tmp_db):
    queue = TaskQueue(tmp_db)
    _enqueue(queue, "own-review", task_type="review", priority=1,
             implementer_agent="claude")
    _enqueue(queue, "tagged-review", task_type="review", priority=3,
             agent_override="claude", implementer_agent="claude")
    _enqueue(queue, "other-review", task_type="review", priority=4,
             implementer_agent="codex")

    assert queue.dequeue(agent="claude", role="reviewer").task_id == "other-review"
    assert queue.dequeue(agent="claude", role="reviewer") is None


def test_equal_priority_is_fifo_across_tagged_and_unbound(tmp_db):
    queue = TaskQueue(tmp_db)
    _enqueue(queue, "unbound-first", priority=2)
    _enqueue(queue, "tagged-second", priority=2, agent_override="claude")
    _enqueue(queue, "unbound-third", priority=2)

    order = [queue.dequeue(agent="claude", role="implementer").task_id for _ in range(3)]

    assert order == ["unbound-first", "tagged-second", "unbound-third"]


def test_gemini_override_only_implement_still_skips_unbound_rows(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_GEMINI_IMPLEMENTER_ALLOWED", "1")
    queue = TaskQueue(tmp_db)
    _enqueue(queue, "unbound", priority=1)
    _enqueue(queue, "gemini-tagged", priority=3, agent_override="gemini")

    claimed = queue.dequeue(agent="gemini", role="implementer")

    assert claimed is None or claimed.task_id == "gemini-tagged"
    assert queue.get_task("unbound").status == "pending"


def test_role_bound_provider_claims_only_its_role_type(tmp_db):
    queue = TaskQueue(tmp_db)
    roles = {"implementer": "codex", "reviewer": "claude_cloud", "tester": "script"}
    _enqueue(queue, "bound-impl", priority=1, agent_override="claude_cloud")
    _enqueue(queue, "unbound-review", task_type="review", priority=2,
             implementer_agent="codex")

    claimed = queue.dequeue(agent="claude_cloud", role="reviewer", role_to_agent=roles)

    assert claimed.task_id == "unbound-review"
    assert queue.get_task("bound-impl").status == "pending"
    assert queue.dequeue(agent="claude_cloud", role_to_agent=roles) is None


def test_independent_review_claim_never_falls_through_to_unbound_rows(tmp_db):
    # Review of PR #1413: the independent claim used to join stage 2, which
    # has no independence filter, and took a better-priority unbound review.
    queue = TaskQueue(tmp_db)
    _enqueue(queue, "unbound-p1", task_type="review", priority=1)
    _enqueue(queue, "bound-p2", task_type="review", priority=2,
             agent_override="claude_cloud",
             independent_review_binding={"provider": "claude_cloud"})

    claimed = queue.dequeue(agent="claude_cloud", role="reviewer",
                            independent_review_only=True)

    assert claimed.task_id == "bound-p2"
    assert queue.get_task("unbound-p1").status == "pending"
    assert queue.dequeue(agent="claude_cloud", role="reviewer",
                         independent_review_only=True) is None
    assert queue.dequeue(role="reviewer", independent_review_only=True) is None
    assert queue.get_task("unbound-p1").status == "pending"


# ── (b) fix successor inherits the implementer binding ──────────────────────

def _review_round(queue, impl_context):
    queue.enqueue(TaskRequest("impl-1411", "implement", "do work",
                              branch="agent/1411-x", context=impl_context))
    queue.submit_result("impl-1411", TaskResult("impl-1411", "completed", "done",
                                                pr_number=1411))
    review = auto_enqueue_review(queue, "impl-1411", 1411, pr_state_fn=lambda _: "open")
    assert review
    queue.submit_result(review, TaskResult(review, "completed", "fix", verdict="request_changes",
                                           findings=["fix this"], pr_number=1411))
    fix = auto_enqueue_fix(queue, review, pr_state_fn=lambda _: "open", repo="owner/repo")
    assert fix
    return queue.get_task(review), queue.get_task(fix)


def test_fix_inherits_implement_row_override_when_lineage_has_none(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = TaskQueue(tmp_db)
    review, fix = _review_round(queue, {"repo": "owner/repo", "base_branch": "main",
                                        "agent_override": "claude",
                                        "reviewer_agent": "codex"})

    assert fix.context.get("agent_override") == "claude"
    assert review.context.get("agent_override") != "claude"


def test_fix_inherits_attributed_implementer(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = TaskQueue(tmp_db)
    real_submit = queue.submit_result

    def submit(task_id, result, *a, **kw):
        if task_id == "impl-1411":
            queue.record_attribution("impl-1411", agent="claude", role="implementer",
                                     task_type="implement")
        return real_submit(task_id, result, *a, **kw)

    monkeypatch.setattr(queue, "submit_result", submit)
    _, fix = _review_round(queue, {"repo": "owner/repo", "base_branch": "main"})

    assert fix.context.get("agent_override") == "claude"


def test_fix_never_takes_reviewer_binding(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = TaskQueue(tmp_db)
    review, fix = _review_round(queue, {"repo": "owner/repo", "base_branch": "main",
                                        "reviewer_agent": "codex"})

    assert review.context.get("agent_override") == "codex"
    assert fix.context.get("agent_override") != "codex"


def test_lineage_implementer_agent_still_wins(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = TaskQueue(tmp_db)
    _, fix = _review_round(queue, {"repo": "owner/repo", "base_branch": "main",
                                   "implementer_agent": "codex", "agent_override": "codex",
                                   "reviewer_agent": "claude"})

    assert fix.context.get("agent_override") == "codex"


def _direct_review_round(queue, impl_context, attributed=None, pane_map=None):
    # A review row created outside auto_enqueue_review (e.g. a PR-only review)
    # carries no implementer_agent -- the observed pr740 fix row's lineage.
    queue.enqueue(TaskRequest("impl-1411", "implement", "do work",
                              branch="agent/1411-x", context=impl_context))
    if attributed:
        queue.record_attribution("impl-1411", agent=attributed, role="implementer",
                                 task_type="implement")
    queue.submit_result("impl-1411", TaskResult("impl-1411", "completed", "done",
                                                pr_number=1411))
    queue.enqueue(TaskRequest("review-1411", "review", "review it", branch="agent/1411-x",
                              context={"repo": "owner/repo", "base_branch": "main",
                                       "prev_task_id": "impl-1411", "pr_number": 1411,
                                       "agent_override": "codex"}))
    queue.submit_result("review-1411", TaskResult("review-1411", "completed", "fix",
                                                  verdict="request_changes",
                                                  findings=["fix this"], pr_number=1411))
    fix = auto_enqueue_fix(queue, "review-1411", pr_state_fn=lambda _: "open",
                           repo="owner/repo", pane_map=pane_map)
    assert fix
    return queue.get_task(fix)


def test_fix_of_unattributed_review_inherits_implement_override(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = TaskQueue(tmp_db)
    fix = _direct_review_round(queue, {"repo": "owner/repo", "base_branch": "main",
                                       "agent_override": "claude"})

    assert fix.context.get("agent_override") == "claude"


def test_fix_of_unattributed_review_inherits_attributed_implementer(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = TaskQueue(tmp_db)
    fix = _direct_review_round(queue, {"repo": "owner/repo", "base_branch": "main"},
                               attributed="claude")

    assert fix.context.get("agent_override") == "claude"


def test_fix_of_unattributed_review_never_takes_reviewer_binding(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = TaskQueue(tmp_db)
    fix = _direct_review_round(queue, {"repo": "owner/repo", "base_branch": "main"})

    assert fix.context.get("agent_override") is None


# Review of PR #1413: the pane_map role holder is not a lineage fact. With the
# reviewer occupying the implementer's pane it used to pin the fix row to the
# reviewer, ahead of the nearest implement row.
_PANE_MAP = {"implementer": "%1", "codex": "%1", "reviewer": "%2", "claude": "%2"}


def test_pane_map_default_never_preempts_implement_row_override(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = TaskQueue(tmp_db)
    fix = _direct_review_round(queue, {"repo": "owner/repo", "base_branch": "main",
                                       "agent_override": "claude"}, pane_map=_PANE_MAP)

    assert fix.context.get("agent_override") == "claude"
    assert fix.context.get("implementer_agent") == "claude"


def test_pane_map_default_never_pins_fix_without_implementer(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = TaskQueue(tmp_db)
    fix = _direct_review_round(queue, {"repo": "owner/repo", "base_branch": "main"},
                               pane_map=_PANE_MAP)

    assert fix.context.get("agent_override") is None
