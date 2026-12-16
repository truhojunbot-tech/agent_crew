"""#301 — a review that never ran is not a review that rejected.

Measured on this host 2026-09-13 12:38–12:53 KST. Five implement dispatches and
four failed reviews in fifteen minutes, zero changes requested and zero needed —
the deliverable was byte-identical throughout:

    impl-7b107cef    implement  completed    12:38:06
    review-f20ceaf8  review     failed       12:49:02  {"reason": "exit_1", …}
    impl-97a68b18    implement  completed    12:49:09
    review-21141d30  review     failed       12:50:29  {"reason": "exit_1", …}
    impl-8837285a    implement  needs_human  12:50:34
    review-f3cdffe9  review     failed       12:51:58  {"reason": "exit_1", …}
    impl-44cb468b    implement  needs_human  12:52:06
    review-24669f71  review     failed       12:53:…   {"reason": "exit_1", …}

Three defects, each tested separately below:

1. `_resolve_verdict` maps ANY non-completed status to `request_changes`, so a
   reviewer that crashed is indistinguishable from a reviewer that rejected.
   `build_feedback` then produces the header and nothing else, because there are
   no findings — the literal string `"Review feedback (task <id>):"` observed in
   every re-dispatch. An implementer that takes that at face value re-implements
   correct work: #253's failure mode, reached with no finding in play at all.

2. The same conflation on the server's own cascade (`_auto_enqueue_fix`).

3. Reviewer/tester worktree prep falls back to `origin/main` with a warning when
   the task's branch does not resolve here. #289 already refused exactly this
   for a PR head that cannot be resolved; a branch that resolves nowhere in this
   repo is the same hazard with a shorter path to it.

⛔The round cap does not help. `AGENT_CREW_REVIEW_FIX_MAX_ROUNDS` bounds `fix`
  lineages, and these were never fix rounds — no review ever returned
  `request_changes`, because no review ever returned anything.

⚠️CAUSE, CORRECTED. My first report (#301) blamed the reviewer's worktree for
  not having the branch — a quota-ops branch was indeed dispatched on the
  agent_crew queue, and `git ls-remote` confirms it resolves nowhere here. That
  observation is true and it is NOT what happened. `dispatch_reviewer.log` has
  the actual answer for all four reviews:

      TASK review-f20ceaf8 | reviewer | 2026-09-13 12:49:05
      [codex error] You've hit your usage limit. …try again at 3:18 PM.
      [codex turn.failed] You've hit your usage limit. …

  The reviewer died inside codex on a provider quota limit, before the worktree
  was ever the question. I inferred causation from a true but unrelated fact
  instead of reading the log that names the cause. #301 was rightly closed as an
  inaccurate diagnosis; #302 re-reports the one mechanism it got right, which is
  what defect 1 below fixes.

  Defect 3 survives on its own merits — silently reviewing main under another
  branch's name is wrong whatever triggers it, and #289 already settled that
  argument — but it was latent here, not causal, and is no longer claimed to be.
"""

import pytest

from agent_crew.loop import INVALID_REVIEW_RESULT, build_feedback, handle_review_result
from agent_crew.protocol import TaskResult


def _review(status="failed", verdict=None, findings=None, task_id="review-f20ceaf8"):
    return TaskResult(task_id=task_id, status=status, summary="",
                      verdict=verdict, findings=findings if findings is not None else [])


# ── 1. the coordinator's decision ─────────────────────────────────────


def test_a_failed_review_is_not_a_rejection():
    """★★The reported bug. `exit_1` became `request_changes` became a new
    implement task carrying no findings."""
    assert handle_review_result(_review(status="failed"), iteration=1, max_iter=3) \
        == "review_failed"


@pytest.mark.parametrize("status", ["failed", "timed_out", "needs_human", "blocked"])
def test_no_status_other_than_completed_speaks_for_the_reviewer(status):
    assert handle_review_result(_review(status=status), iteration=1, max_iter=3) \
        == "review_failed"


def test_a_real_rejection_still_requests_changes():
    """⛔The control. #244's auto-fix cascade is the whole reason the reject path
    exists; a fix that silenced it would trade one waste for a worse one."""
    outcome = handle_review_result(
        _review(status="completed", verdict="request_changes",
                findings=["code_quality: real problem"]),
        iteration=1, max_iter=3)
    assert outcome == "request_changes"


def test_an_approval_is_untouched():
    assert handle_review_result(_review(status="completed", verdict="approve"),
                                iteration=1, max_iter=3) == "approved"


def test_a_clean_review_with_nothing_to_say_is_no_longer_inferred_as_approval():
    """⛔REVERSED by the owner decision of 2026-09-23 (was #208's rule).

    `verdict=None` + no findings used to be read as an approval. It is not: the
    reviewer said nothing, and inferring a verdict from silence is what let a
    malformed result drive merges and fix rounds. It now resolves to
    `invalid_review_result`; the CLI must stop without merging, testing, or
    spawning a fix round. This preserves #100 without inventing approval.

    The reviewer's obligation is to set `verdict` explicitly; see
    `tests/unit/test_review_result_contract.py` for the full contract.
    """
    assert handle_review_result(_review(status="completed", verdict=None, findings=[]),
                                iteration=1, max_iter=3) == INVALID_REVIEW_RESULT


def test_a_failed_review_does_not_consume_an_escalation_round():
    """⛔A crashed reviewer must not push the lineage toward the max-iteration
    escalation either — that would convert an infrastructure fault into a
    verdict about the work."""
    assert handle_review_result(_review(status="failed"), iteration=99, max_iter=3) \
        == "review_failed"


def test_the_empty_feedback_string_is_exactly_what_was_observed():
    """Pins the symptom so the regression is recognisable: with no findings,
    `build_feedback` yields the bare header seen in every re-dispatch."""
    assert build_feedback(_review()) == "Review feedback (task review-f20ceaf8):"


# ── 2. the server's own cascade ───────────────────────────────────────


def test_the_server_does_not_enqueue_a_fix_for_a_review_that_failed():
    """The same conflation lives on the result-submission path, where a failed
    review that DOES post a result would enqueue a fix carrying no findings."""
    from agent_crew.server import _review_result_is_actionable

    assert _review_result_is_actionable(_review(status="failed")) is False
    assert _review_result_is_actionable(
        _review(status="completed", verdict="request_changes",
                findings=["code_quality: x"])) is True


# ── 3. prep must not review a branch this repo does not have ──────────


def _prepare(role, branch, *, resolvable):
    """Run prep with every git call stubbed; `resolvable` lists refs that exist."""
    from unittest.mock import MagicMock, patch

    from agent_crew.server import _prepare_worktree_for_task

    cmds = []

    def fake_run(cmd, **_kw):
        cmds.append(cmd)
        if "rev-parse" in cmd and "--verify" in cmd:
            ref = cmd[-1].replace("^{commit}", "")
            if ref in resolvable:
                return MagicMock(returncode=0, stdout="a" * 40 + "\n", stderr="")
            return MagicMock(returncode=1, stdout="", stderr="unknown revision")
        if "rev-parse" in cmd:
            return MagicMock(returncode=0, stdout="a" * 40 + "\n", stderr="")
        return MagicMock(returncode=0, stdout="", stderr="")

    with patch("agent_crew.server.subprocess.run", side_effect=fake_run):
        _prepare_worktree_for_task("/wt/codex", "review-f20ceaf8", branch, role)
    return cmds


@pytest.mark.parametrize("role", ["reviewer", "tester"])
def test_a_branch_this_repo_does_not_have_is_refused(role):
    """★★The crash, at its cause. `fix/idle-gate-hard-floor-alert-49` exists only
    in quota-ops. Prep resolved `origin/main` from the fallback list and prepared
    the reviewer there — so the review was about main, not about the task — and
    said so in a warning nobody reads. #289 refused exactly this for an
    unresolvable PR head; the argument does not change because the name arrived
    as a branch instead."""
    from agent_crew.server import WorktreeTargetUnresolved

    with pytest.raises(WorktreeTargetUnresolved) as exc:
        _prepare(role, "fix/idle-gate-hard-floor-alert-49",
                 resolvable={"origin/main", "main"})
    assert "fix/idle-gate-hard-floor-alert-49" in str(exc.value)


@pytest.mark.parametrize("role", ["reviewer", "tester"])
def test_a_branch_that_does_resolve_is_prepared_normally(role):
    """⛔The control. Refusing must key on "this repo does not have it", not on
    "reviewing a branch", or every review stops working."""
    cmds = _prepare(role, "feat/real-branch",
                    resolvable={"origin/feat/real-branch", "origin/main", "main"})
    assert any("checkout" in c and "--detach" in c for c in cmds)


def test_the_implementer_may_still_name_a_branch_that_does_not_exist_yet():
    """⛔The other control, and the reason this is scoped to reviewer/tester. An
    implementer routinely names a branch nobody has created yet — that is what
    it is for. Refusing there would break every new feature branch."""
    cmds = _prepare("implementer", "agent/brand-new", resolvable={"origin/main", "main"})
    assert cmds, "implementer prep raised instead of falling back"


# ── 4. the loop that actually runs ────────────────────────────────────


def test_both_cli_loops_stop_instead_of_re_implementing():
    """⛔The fix is inert unless the callers honour the new outcome. Both loops
    fall through to `enqueue_implement(...context={"feedback": ...})` for any
    outcome they do not recognise, so a new outcome nobody checks would keep
    the cascade running exactly as measured."""
    import inspect

    from agent_crew import cli

    source = inspect.getsource(cli)
    # ⛔Counted into locals first. A backslash inside an f-string expression is a
    #   SyntaxError before Python 3.12, and `pyproject.toml` supports >=3.10 —
    #   so the escaped quote this used to interpolate aborted the whole file at
    #   COLLECTION on a supported interpreter, taking every test in it down
    #   before one could run (review of PR #303).
    stop_guards = source.count('outcome == "review_failed"')
    invalid_guards = source.count('outcome == INVALID_REVIEW_RESULT')
    successor_follows = source.count("wait_for_pipeline_successor(")

    assert stop_guards == 2, (
        f"each review loop must stop on a review that did not run; "
        f"found {stop_guards} guard(s)")
    assert invalid_guards == 2, (
        f"each review loop must stop before enqueuing a fix for an invalid review; "
        f"found {invalid_guards} guard(s)")
    # #935: the server owns review retries. Both CLI loops follow its row;
    # neither creates a second review or retries a failed review itself.
    assert successor_follows >= 2
    assert "next_review_action(" not in source
    assert "enqueue_review(" not in source
    assert "enqueue_test(" not in source


def test_the_new_outcome_is_not_silently_one_of_the_old_ones():
    """`review_failed` has to be distinguishable from `request_changes` at the
    call site, or the guard above would be checking a string that never
    occurs."""
    outcomes = {
        handle_review_result(_review(status=s), iteration=1, max_iter=3)
        for s in ("failed", "timed_out", "needs_human", "blocked")
    }
    assert outcomes == {"review_failed"}
    assert handle_review_result(
        _review(status="completed", verdict="request_changes",
                findings=["code_quality: x"]),
        iteration=1, max_iter=3) == "request_changes"


# ── 5. #302: retry the review, bounded ────────────────────────────────
#
# #302 is the same defect reported independently, and asks for one thing #301
# did not do: when the review itself failed to run, RETRY THE REVIEW — as with
# any other transient dispatch failure — rather than stopping.
#
# ⛔Bounded. The measured cause — codex usage-limit exhaustion, quota exhausted
#   until 3:18 PM — is transient in principle but lasted well past four retries
#   in practice. An unbounded retry would have spun the same loop with review
#   tasks instead of implement tasks, against a provider that was going to
#   refuse every one of them. Retry absorbs a brief blip; the cap stops the rest
#   and leaves a human to read the reason.


def test_a_failed_review_is_retried_then_given_up_on():
    from agent_crew.loop import REVIEW_RETRY_MAX, next_review_action

    assert REVIEW_RETRY_MAX >= 1, "a retry budget of zero is just #301's stop"
    for attempts in range(REVIEW_RETRY_MAX):
        assert next_review_action("review_failed", attempts) == "retry"
    assert next_review_action("review_failed", REVIEW_RETRY_MAX) == "give_up"


@pytest.mark.parametrize("outcome", ["approved", "request_changes", "escalate"])
def test_an_outcome_that_is_not_a_failure_is_never_retried(outcome):
    """⛔The control. Retrying a real verdict would re-review approved work and
    spin #244's fix cascade a second time for one finding."""
    from agent_crew.loop import next_review_action

    assert next_review_action(outcome, 0) == ""


def test_the_retry_budget_cannot_be_unbounded():
    from agent_crew.loop import REVIEW_RETRY_MAX, next_review_action

    assert next_review_action("review_failed", REVIEW_RETRY_MAX + 50) == "give_up"


def test_a_failed_review_is_not_reused_so_the_retry_can_actually_happen(tmp_db):
    """★★Without this the retry is a no-op. `enqueue_review` is idempotent on
    `prev_task_id` so the server's auto-created review is not duplicated — but it
    matched the FAILED review too, handing the retry back the same dead task id
    forever. Idempotence is about a review still in flight, not about one that
    already died."""
    from agent_crew.loop import enqueue_review
    from agent_crew.protocol import TaskRequest, TaskResult
    from agent_crew.queue import TaskQueue

    q = TaskQueue(tmp_db)
    q.enqueue(TaskRequest(task_id="review-dead", task_type="review", description="d",
                          branch="main", context={"prev_task_id": "impl-1", "risk_tier": 1}))
    q.submit_result("review-dead", TaskResult(task_id="review-dead", status="failed",
                                              summary="exit_1"))

    retry_id = enqueue_review(q, "d", "main", prev_task_id="impl-1",
                              context={"risk_tier": 1})
    assert retry_id != "review-dead", "the retry reused the review that just died"


def test_a_live_review_is_still_reused(tmp_db):
    """⛔The control for the same line: idempotence must survive. The server
    auto-creates a review on implement completion, and duplicating it means two
    reviewers on one commit."""
    from agent_crew.loop import enqueue_review
    from agent_crew.protocol import TaskRequest
    from agent_crew.queue import TaskQueue

    q = TaskQueue(tmp_db)
    q.enqueue(TaskRequest(task_id="review-live", task_type="review", description="d",
                          branch="main", context={"prev_task_id": "impl-1"}))
    assert enqueue_review(q, "d", "main", prev_task_id="impl-1") == "review-live"


def test_a_completed_review_is_still_reused(tmp_db):
    from agent_crew.loop import enqueue_review
    from agent_crew.protocol import TaskRequest, TaskResult
    from agent_crew.queue import TaskQueue

    q = TaskQueue(tmp_db)
    q.enqueue(TaskRequest(task_id="review-done", task_type="review", description="d",
                          branch="main", context={"prev_task_id": "impl-1"}))
    q.submit_result("review-done", TaskResult(task_id="review-done", status="completed",
                                              summary="ok", verdict="approve"))
    assert enqueue_review(q, "d", "main", prev_task_id="impl-1") == "review-done"


def test_the_failed_review_never_reaches_enqueue_implement_with_feedback():
    """#302's stated regression, at the decision that guards it: a
    status=failed / verdict=None / findings=[] review resolves to an outcome
    that is neither request_changes nor approve, so neither loop can fall
    through to the feedback enqueue."""
    result = _review(status="failed", verdict=None, findings=[])
    assert handle_review_result(result, iteration=1, max_iter=3) == "review_failed"
    assert build_feedback(result) == "Review feedback (task review-f20ceaf8):", \
        "the vacuous feedback still exists — it just must never be enqueued"


def test_the_feedback_enqueue_is_guarded_where_production_actually_calls_it():
    """⚠️#302 words the regression as "must not reach
      `enqueue_implement_with_feedback`". That helper has no production caller —
      only `tests/integration/test_loop_integration.py` uses it. The live path
      is `cli.py` calling `enqueue_implement(..., context={"feedback": ...})`
      with `build_feedback`'s output.

      So the regression is enforced where the call actually happens: the outcome
      is `review_failed`, and both loops check it before they can fall through.
      Asserted here so a later reader does not "fix" the unused helper and
      believe the path is closed."""
    import inspect

    from agent_crew import cli, loop

    assert "enqueue_implement_with_feedback" not in inspect.getsource(cli), \
        "production now calls the helper — guard it there too"
    # the helper still exists and still builds vacuous feedback; that is fine,
    # because nothing in production reaches it with a failed review.
    assert callable(loop.enqueue_implement_with_feedback)
    source = inspect.getsource(cli)
    assert 'context={"feedback": feedback, "risk_tier": risk_tier}' not in source, \
        "an unlinked feedback enqueue appeared (must reconcile via _await_review_fix / parent binding)"
    assert source.count("_await_review_fix(") >= 2, \
        "both CLI review loops must follow the server/pipeline fix by lineage"
