"""#1008 + alfred#405 RCA4: a ChatGPT review request carries the review's own
scope — the fix round under review and a coordinator's scope — not only the
lineage root's acceptance and the PR body's (possibly stale) suite counts."""

import pytest

from agent_crew import chatgpt_review as chatgpt
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from tests.unit.test_issue_1000_chatgpt_reviewer import FakeGh

HEAD = "a" * 40
OLD = "e" * 40
OLDER = "f" * 40
BASE = "c" * 40
PR = 1008
REPO = "owner/repo"
ROOT_SPEC = "Acceptance: (1) root spec T46 (2) 808 passed"
PR_BODY = "## Tests\nfull suite: 808 passed, 0 failed\n"
FILES = ["src/agent_crew/chatgpt_review.py"]
PULL = {"base": {"sha": BASE}, "head": {"sha": HEAD}, "body": PR_BODY, "state": "open",
        "html_url": f"https://github.com/{REPO}/pull/{PR}"}


@pytest.fixture
def queue(tmp_db):
    return TaskQueue(tmp_db)


def _add(queue, task_id, task_type, description, **context):
    queue.enqueue(TaskRequest(task_id=task_id, task_type=task_type, description=description,
                              branch="agent/x", project="agent_crew",
                              context={"repo": REPO, **context}))


def _finish(queue, task_id, summary, agent="claude"):
    queue.dequeue(agent=agent, role="implementer")
    queue.record_dispatch(task_id, channel="tmux", agent=agent, target="%1")
    queue.submit_result(task_id, TaskResult(task_id=task_id, status="completed",
                                            summary=summary, commit=HEAD, branch="agent/x",
                                            pr_number=PR))


def _body(queue, task_id):
    task = queue.get_task(task_id)
    return chatgpt._request_body(queue, task, REPO, PR, HEAD, PULL, FILES)


def _auto_review(queue, task_id, prev, sha, implement_id, **extra):
    _add(queue, task_id, "review", f"Review PR #{PR} for task {implement_id}.",
         prev_task_id=prev, pr_number=PR, reviewed_sha=sha, **extra)


def _chain(queue, fixes):
    """impl -> review r0 -> (fix -> review)*; returns the last review id."""
    _add(queue, "impl-1008", "implement", ROOT_SPEC)
    review, sha = "review-impl-1008-r0", OLDER if fixes == 2 else OLD
    _auto_review(queue, review, "impl-1008", sha, "impl-1008")
    shas = [OLD, HEAD] if fixes == 2 else [HEAD]
    for n in range(1, fixes + 1):
        fix = f"fix-{review}-r{n}"
        _add(queue, fix, "implement", f"Fix per {review}", prev_task_id=review,
             fix_round=n, implementer_agent="claude")
        _finish(queue, fix, f"fix {n}: tests/unit/test_fix.py 12 passed")
        review = f"review-{fix}-r{n}"
        _auto_review(queue, review, fix, shas[n - 1], fix, fix_round=n)
    return review


def test_root_only_request_is_unchanged_apart_from_label(queue):
    review = _chain(queue, 0)
    body = _body(queue, review)
    assert "## Root acceptance (lineage root impl-1008)\n" + ROOT_SPEC in body
    assert "## Acceptance (from the implement task)" not in body
    assert "## This correction" not in body
    assert "## Coordinator scope" not in body
    assert "## Full-suite counts (from the PR body)\nfull suite: 808 passed" in body
    assert "may predate this head" not in body


def test_fix_round_successor_carries_its_correction(queue):
    review = _chain(queue, 1)
    fix = "fix-review-impl-1008-r0-r1"
    body = _body(queue, review)
    correction = body.split("## This correction\n", 1)[1].split("\n## Root acceptance", 1)[0]
    assert f"- task: {fix} (dispatch_attempt 1, agent claude)" in correction
    assert f"- previous reviewed sha: {OLD}" in correction
    assert f"- current head: {HEAD}" in correction
    assert "fix 1: tests/unit/test_fix.py 12 passed" in correction
    # The root spec stays, under its label; the PR-body counts are labelled stale.
    assert "## Root acceptance (lineage root impl-1008)\n" + ROOT_SPEC in body
    assert ("## Full-suite counts from the PR body (may predate this head)\n"
            "full suite: 808 passed") in body
    assert "## Full-suite counts (from the PR body)" not in body


def test_two_fix_chain_shows_the_latest_correction(queue):
    review = _chain(queue, 2)
    body = _body(queue, review)
    latest = "fix-review-fix-review-impl-1008-r0-r1-r1-r2"
    assert f"- task: {latest} (" in body
    assert "fix 2: tests/unit/test_fix.py 12 passed" in body
    assert "fix 1:" not in body
    assert "- task: fix-review-impl-1008-r0-r1 (" not in body
    # previous reviewed sha is the review the latest fix answered, not the root review.
    assert f"- previous reviewed sha: {OLD}" in body and OLDER not in body
    assert "## Root acceptance (lineage root impl-1008)\n" + ROOT_SPEC in body


def test_coordinator_enqueued_review_shows_its_own_scope(queue):
    _chain(queue, 0)
    scope = "Re-review only the merge-main delta; T52 replaces T46."
    _add(queue, "review-coord-1", "review", scope, prev_task_id="impl-1008", pr_number=PR,
         reviewed_sha=HEAD, allow_duplicate_review=True)
    body = _body(queue, "review-coord-1")
    assert "## Coordinator scope for this review (task review-coord-1)\n" + scope in body
    assert "## Root acceptance (lineage root impl-1008)\n" + ROOT_SPEC in body


def test_allow_duplicate_review_alone_shows_scope_even_with_template_text(queue):
    _chain(queue, 0)
    _auto_review(queue, "review-dup", "impl-1008", HEAD, "impl-1008",
                 allow_duplicate_review=True)
    assert "## Coordinator scope for this review (task review-dup)" in _body(queue, "review-dup")


@pytest.mark.parametrize("description", [
    f"Review PR #{PR} for task impl-1008.",
    "Review branch 'agent/x' for task impl-1008.",
    f"Review PR #{PR} at {HEAD[:12]} (re-dispatched: review-impl-1008-r0 reviewed an older head)",
])
def test_auto_generated_review_has_no_coordinator_scope(queue, description):
    _chain(queue, 0)
    _add(queue, "review-auto", "review", description, prev_task_id="impl-1008",
         pr_number=PR, reviewed_sha=HEAD)
    assert "## Coordinator scope" not in _body(queue, "review-auto")


def test_repost_body_equals_dispatch_body(queue, monkeypatch):
    """dispatch and the #1011 re-post both build from _request_body."""
    review = _chain(queue, 1)
    # r0 is still pending in this fixture; only the successor is ChatGPT's to claim.
    queue.patch_context("review-impl-1008-r0", {"agent_override": "codex"})
    gh = FakeGh()
    gh.pull_body = PR_BODY
    gh.pull = lambda repo, number: {**PULL, "head": {"sha": HEAD}}
    gh.pull_files = lambda repo, number: list(FILES)
    monkeypatch.setenv(chatgpt._ENV_CARRIER, "pr")
    monkeypatch.setenv(chatgpt._ENV_REPOST_S, "1000")
    monkeypatch.setenv(chatgpt._ENV_TIMEOUT_S, "5000")
    monkeypatch.setattr("agent_crew.server.coordinator_notice_once", lambda *a, **kw: None)
    outcome = chatgpt.dispatch_chatgpt_review(
        queue, role_to_agent={"implementer": "claude", "reviewer": "chatgpt",
                              "tester": "script"}, gh=gh, now=1000.0)  # type: ignore[arg-type]
    assert outcome.action == "dispatched", outcome
    chatgpt.reconcile_chatgpt_reviews(queue, gh=gh, now=2000.0,  # type: ignore[arg-type]
                                      submit_review_result_fn=lambda *a: pytest.fail("no reply"))
    assert len(gh.posted) == 2
    (_, _, dispatched), (_, _, reposted) = gh.posted
    assert reposted == dispatched == _body(queue, review)
    assert "## This correction" in dispatched
