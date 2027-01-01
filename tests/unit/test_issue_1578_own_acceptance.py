"""#1578: an approved predecessor can belong to a different item on the same issue."""
# ruff: noqa: F811  # Imported pytest fixtures
import time
from contextlib import closing

import pytest

from agent_crew import chatgpt_review as chatgpt
from agent_crew.protocol import TaskRequest
from tests.unit.test_issue_1000_chatgpt_reviewer import (  # noqa: F401
    OTHER_SHA,
    REPO,
    SHA,
    _dispatch,
    _reply,
    gh,
    notices,
    queue,
)
from tests.unit.test_issue_1036_sibling_reply_adoption import _reconcile

TAPE = "agent/cross-asset-tape"
MACRO = "agent/macro-table"
OLD_SPEC = "Add the cross-asset tape."
NEW_SPEC = "Build the macro table."
OLD_SHA = "d" * 40


@pytest.fixture(autouse=True)
def carrier(monkeypatch):
    monkeypatch.setenv(chatgpt._ENV_CARRIER, "pr")


def _ancestor(queue, name, prev, branch, pr, description, *, verdict=None, sha=None,
              status="completed", **extra):
    """Seed historical rows, including legacy PR numbers stored only in context."""
    context = dict(repo=REPO, **extra)
    if prev:
        context["prev_task_id"] = prev
    if sha:
        context["reviewed_sha"] = sha
    kind = "review" if verdict else "implement"
    queue.enqueue(TaskRequest(name, kind, description, branch=branch, project="agent_crew",
                              context=context, pr_number=pr))
    with closing(queue._connect()) as conn, conn:
        conn.execute("UPDATE tasks SET status=?, verdict=?, pr_number=?, result_posted_at=? "
                     "WHERE task_id=?", (status, verdict, pr, time.time(), name))


def _tape(queue, verdict="approve", **kwargs):
    _ancestor(queue, "tape", None, TAPE, 592, OLD_SPEC)
    _ancestor(queue, "review-tape", "tape", TAPE, 592, "Review tape",
              verdict=verdict, sha=OLD_SHA, **kwargs)


def _post(queue, gh, prev, branch=MACRO, pr=1899, name="review-macro", **extra):
    context = dict(repo=REPO, pr_number=pr, reviewed_sha=SHA, prev_task_id=prev,
                   implementer_agent="claude", **extra)
    queue.enqueue(TaskRequest(name, "review", f"Review PR #{pr} for task {prev}.",
                              branch=branch, project="agent_crew", context=context))
    outcome = _dispatch(queue, gh)
    assert outcome.action == "dispatched", outcome
    assert gh.posted[-1][:2] == (REPO, pr)
    return gh.posted[-1][2]


@pytest.mark.parametrize("branch,pr", [(MACRO, 1899), (TAPE, 1899), (MACRO, 592)])
def test_first_review_after_approval_uses_own_acceptance(queue, gh, branch, pr):
    _tape(queue)
    _ancestor(queue, "macro", "review-tape", branch, pr, NEW_SPEC)
    body = _post(queue, gh, "macro", branch, pr)
    assert f"## Root acceptance (lineage root macro)\n{NEW_SPEC}" in body
    assert OLD_SPEC not in body and OLD_SHA not in body
    assert "## This correction" not in body


@pytest.mark.parametrize("branch,pr,previous", [
    (MACRO, 1899, OTHER_SHA),
    (TAPE, 592, OTHER_SHA),  # Compare the approval with macro, even if the fix moved back.
    (MACRO, 1899, None),  # No fallback to the old item's SHA.
])
def test_fix_round_after_approval_stays_with_macro_table(queue, gh, branch, pr, previous):
    _tape(queue)
    _ancestor(queue, "macro", "review-tape", MACRO, 1899, NEW_SPEC)
    _ancestor(queue, "review-r0", "macro", MACRO, 1899, "Review macro",
              verdict="request_changes", sha=previous)
    _ancestor(queue, "fix", "review-r0", branch, pr, "Correct column order.")
    body = _post(queue, gh, "fix", branch, pr)
    assert f"## Root acceptance (lineage root macro)\n{NEW_SPEC}" in body
    assert OLD_SPEC not in body and OLD_SHA not in body
    assert "- task: fix" in body
    assert f"- previous reviewed sha: {previous or '(not recorded)'}" in body


def test_same_pr_fix_after_request_changes_keeps_root(queue, gh):
    _tape(queue, "request_changes")
    _ancestor(queue, "fix", "review-tape", TAPE, 592, "Correct the tape.")
    body = _post(queue, gh, "fix", TAPE, 592)
    assert f"## Root acceptance (lineage root tape)\n{OLD_SPEC}" in body
    assert f"- previous reviewed sha: {OLD_SHA}" in body


def test_replacement_after_request_changes_keeps_root(queue, gh):
    _tape(queue, "request_changes")
    _ancestor(queue, "replacement", "review-tape", MACRO, 1899, "Move the change.")
    body = _post(queue, gh, "replacement")
    assert f"## Root acceptance (lineage root tape)\n{OLD_SPEC}" in body
    assert f"- previous reviewed sha: {OLD_SHA}" in body


@pytest.mark.parametrize("different", [False, True])
def test_sibling_adoption_requires_matching_item_acceptance(queue, gh, notices, different):
    _tape(queue)
    _ancestor(queue, "macro", "review-tape", MACRO, 1899, NEW_SPEC)
    first = _post(queue, gh, "macro")
    assert NEW_SPEC in first
    gh.reply(REPO, 1899, _reply(task_id="review-macro"))
    outcomes, _ = _reconcile(queue, gh, "review-macro", now=time.time())
    assert [o.action for o in outcomes] == ["review_completed"]
    posted = queue.get_exec_state("review-macro")["result_posted_at"]
    gh.reply(REPO, 1899, _reply(task_id="review-macro", verdict="VERDICT: approve", text=""),
             created_at=posted + 10)
    prev = "review-macro"
    if different:
        prev = "other-item"
        _ancestor(queue, prev, "review-tape", MACRO, 1899, "Build another table.")
    second = _post(queue, gh, prev, name="retry", allow_duplicate_review=True)
    assert ("Build another table." if different else NEW_SPEC) in second
    outcomes, submitted = _reconcile(queue, gh, "retry", now=posted + 20)
    if different:
        assert [o.action for o in outcomes] == ["still_waiting"]
        assert not submitted
    else:
        assert [o.action for o in outcomes] == ["review_completed"]
        retry = queue.get_task("retry")
        assert retry.verdict == "approve"
        assert retry.context["chatgpt_sibling_reply_adopted"]["sibling_task_id"] == "review-macro"


def test_stored_request_keeps_original_body_and_digests(queue, gh, notices):
    _tape(queue, "request_changes")
    _ancestor(queue, "macro", "review-tape", MACRO, 1899, NEW_SPEC)
    body = _post(queue, gh, "macro")
    assert OLD_SPEC in body
    frozen = queue.review_request_state("review-macro", SHA)[1]
    # A fresh walk would now stop at the approval and print NEW_SPEC.
    with closing(queue._connect()) as conn, conn:
        conn.execute("UPDATE tasks SET verdict='approve' WHERE task_id='review-tape'")
    queue.requeue("review-macro", reason="recover")
    assert _dispatch(queue, gh).action == "request_adopted"
    assert gh.posted == [(REPO, 1899, body)]
    assert queue.review_request_state("review-macro", SHA)[1] == frozen


@pytest.mark.parametrize("status,branch,pr,expected", [
    ("completed", TAPE, "#592", OLD_SPEC),
    ("completed", TAPE, None, OLD_SPEC),
    ("completed", TAPE, "#1899", NEW_SPEC),
    ("failed", MACRO, "#1899", OLD_SPEC),
])
def test_approval_status_and_context_pr(queue, gh, status, branch, pr, expected):
    _tape(queue, status=status)
    _ancestor(queue, "macro", "review-tape", branch, None, NEW_SPEC, pr_number=pr)
    body = _post(queue, gh, "macro", branch)
    assert expected in body
