"""#1336: replay the edited reply and unedited correction on athena#1418."""

import pytest

from agent_crew import chatgpt_review as chatgpt
from agent_crew import pipeline
from agent_crew.queue import TaskQueue
from tests.unit.test_issue_1000_chatgpt_reviewer import (
    FINDING,
    OTHER_SHA,
    PR,
    REPO,
    SHA,
    FakeGh,
    _dispatch,
    _enqueue,
    _iso,
    _reply,
)

EDITED = 7868420508
REPOST = 7869083674
EDITED_KIND = "kind=chatgpt_review_reply_edited "


@pytest.fixture
def queue(tmp_db):
    return TaskQueue(tmp_db)


@pytest.fixture
def gh():
    return FakeGh()


@pytest.fixture
def messages(monkeypatch):
    sent = []
    monkeypatch.setattr("agent_crew.server._deliver_coordinator_notice",
                        lambda message: sent.append(message) or True)
    return sent


def _comment(gh, comment_id, body, *, edited=False):
    gh.next_id = comment_id - 1
    gh.reply(REPO, PR, body, created_at=1100 if edited else 1200)
    row = gh.threads[REPO, PR][-1]
    row["html_url"] = f"https://github.com/{REPO}/pull/{PR}#issuecomment-{comment_id}"
    if edited:
        row["updated_at"] = _iso(1146)
    return row


@pytest.fixture
def review(queue, gh, messages, monkeypatch):
    monkeypatch.setenv(chatgpt._ENV_CARRIER, "pr")
    monkeypatch.setenv(chatgpt._ENV_TIMEOUT_S, "1200")
    monkeypatch.setenv(chatgpt._ENV_POLL_S, "300")
    name = _enqueue(queue)
    assert _dispatch(queue, gh, now=1000).action == "dispatched"
    _comment(gh, EDITED, _reply(text="Untrusted edited finding"), edited=True)
    return name


def _poll(queue, gh, now=1300, submit=None):
    outcome, = chatgpt.reconcile_chatgpt_reviews(
        queue, gh=gh, now=now, submit_review_result_fn=submit or queue.submit_result)
    return outcome


def _accepted_ids(queue, name):
    return [event["reply_comment_id"] for event in queue.get_exec_state(name)["events"]
            if event["event"] == chatgpt.REVIEW_REPLY_ACCEPTED_EVENT]


def test_unedited_repost_supplies_the_fix_round(queue, gh, review, messages):
    repost = _comment(gh, REPOST, _reply())
    edited = gh.threads[REPO, PR][1]
    assert edited["body"].splitlines()[0] == repost["body"].splitlines()[0]

    def submit(task_id, result, *, before_commit):
        queue.submit_result(task_id, result, before_commit=before_commit)
        pipeline.auto_enqueue_fix(queue, task_id, pr_state_fn=lambda _: "open",
                                  head_sha_fn=lambda _: SHA)

    assert _poll(queue, gh, submit=submit).action == "review_completed"
    assert _accepted_ids(queue, review) == [REPOST]
    assert queue.get_result(review).verdict == "request_changes"
    fix = queue.get_task(pipeline.fix_task_id(review, 1))
    assert fix.context["review_findings"] == [FINDING]
    assert repost["html_url"] in fix.description
    repost["updated_at"] = _iso(1400)
    assert chatgpt.reconcile_chatgpt_reviews(queue, gh=gh, now=1600) == []
    assert _accepted_ids(queue, review) == [REPOST]
    notice, = messages
    assert EDITED_KIND in notice and edited["html_url"] in notice


def test_edited_only_holds_until_timeout_and_notifies_once(queue, gh, review, messages):
    for now in (1300, 1600):
        outcome = _poll(queue, gh, now)
        assert (outcome.action, outcome.detail) == ("still_waiting", "edited review reply")
        assert queue.get_task(review).status == "in_progress"
    assert _poll(queue, gh, 2201).action == "timed_out"
    assert not _accepted_ids(queue, review)
    assert sum(EDITED_KIND in message for message in messages) == 1


def test_each_edited_comment_has_its_own_notice(queue, gh, review, messages):
    _comment(gh, REPOST, _reply(), edited=True)
    for now in (1300, 1600):
        assert _poll(queue, gh, now).action == "still_waiting"
    assert len(messages) == 2
    for message, comment_id in zip(messages, (EDITED, REPOST)):
        assert EDITED_KIND in message and f"#issuecomment-{comment_id}" in message


@pytest.mark.parametrize("reason", [
    "sha mismatch", "request id mismatch", "missing VERDICT",
])
def test_edited_verdict_cannot_rescue_invalid_repost(queue, gh, review, messages, reason):
    repost = _comment(gh, REPOST, _reply())
    rid = queue.review_request_state(review, SHA)[1]["rid"]
    old, new = {
        "sha mismatch": (SHA, OTHER_SHA),
        "request id mismatch": (rid, "0" * 16),
        "missing VERDICT": ("VERDICT: request_changes", ""),
    }[reason]
    repost["body"] = repost["body"].replace(old, new)
    outcome = _poll(queue, gh)
    assert outcome.action == "needs_human"
    assert reason in outcome.detail and repost["html_url"] in outcome.detail
    assert "kind=chatgpt_review_reply_rejected " in messages[-1]
    assert not queue.get_result(review).verdict
    assert not _accepted_ids(queue, review)


def test_first_unedited_reply_still_wins(queue, gh, review):
    _comment(gh, REPOST, _reply(verdict="VERDICT: approve"))
    _comment(gh, REPOST + 1, _reply())
    assert _poll(queue, gh).action == "review_completed"
    assert queue.get_result(review).verdict == "approve"
    assert _accepted_ids(queue, review) == [REPOST]


def test_unknown_edit_state_still_blocks_later_reply(queue, gh, review, messages):
    del gh.threads[REPO, PR][1]["updated_at"]
    _comment(gh, REPOST, _reply())
    assert _poll(queue, gh).detail == "reply edit state unknown"
    assert not _accepted_ids(queue, review)
    assert not messages
