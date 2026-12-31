"""#1555: replies on a frozen request that are not crew verdicts."""
# ruff: noqa: F811  # Imported pytest fixtures

import pytest

from agent_crew import chatgpt_review as cr
from tests.unit.test_issue_1000_chatgpt_reviewer import (
    PR,
    REPO,
    SHA,
    _dispatch,
    _enqueue,
    _iso,
)
from tests.unit.test_issue_1336_edited_reply import (  # noqa: F401
    _poll,
    gh,
    messages,
    queue,
)

FIELDS = "task={task_id} sha={sha} req={rid}"
TECH = "[CHATGPT][TECHNICAL-REVIEW] " + FIELDS
EVIDENCE = "[CHATGPT][REVIEW-EVIDENCE] " + FIELDS
APPROVE = "[CHATGPT][CREW-REVIEW] " + FIELDS + "\nVERDICT: approve"
HUMAN = "chatgpt_review_reply_without_verdict"
ASK = "chatgpt_review_evidence_requested"


@pytest.fixture(autouse=True)
def env(monkeypatch, messages):
    monkeypatch.setenv(cr._ENV_CARRIER, "pr")
    monkeypatch.setenv(cr._ENV_TIMEOUT_S, "5000")
    monkeypatch.setenv(cr._ENV_REPOST_S, "2000")
    monkeypatch.setenv(cr._ENV_POLL_S, "300")
    monkeypatch.setenv("AGENT_CREW_NOTICE_WAKE_POLICY", "1")


@pytest.fixture
def review(queue, gh):
    name = _enqueue(queue)
    assert _dispatch(queue, gh, now=1000).action == "dispatched"
    return queue.review_request_state(name, SHA)[1]


def _comment(gh, review, body, at=1200):
    # Set the literal body after FakeGh.reply, which auto-adds missing req fields.
    gh.reply(REPO, PR, "", created_at=at)
    row = gh.threads[REPO, PR][-1]
    row["body"] = body.format(**review)
    row["html_url"] = f"https://github.com/{REPO}/pull/{PR}#issuecomment-{row['id']}"
    return row


@pytest.mark.parametrize("body,kind", [
    pytest.param(TECH + " — findings follow", HUMAN, id="technical"),
    pytest.param("[CHATGPT][TECHNICAL REVIEW, assignment validity unverified] #1801 " + FIELDS,
                 HUMAN, id="unverified"),
    pytest.param(TECH + "\nVERDICT: approve", HUMAN, id="prose-approval"),
    pytest.param(EVIDENCE + "\nVERDICT: approve", ASK, id="evidence-prose-approval"),
    pytest.param(TECH.replace("{task_id}", "other"), None, id="other-task"),
    pytest.param(TECH.replace("{sha}", "b" * 40), None, id="other-sha"),
    pytest.param(TECH.replace("{rid}", "0" * 16), None, id="other-req"),
    pytest.param(TECH.removesuffix(" req={rid}"), None, id="missing-req"),
    pytest.param(TECH + " task=other", None, id="conflicting-task"),
    pytest.param(TECH.replace("{task_id}", "{task_id}-r1"), None, id="task-prefix"),
    pytest.param(TECH.replace(" req=", "\nreq="), None, id="second-line-req"),
    pytest.param("Coordinator quotes " + TECH, None, id="coordinator"),
    pytest.param("[CHATGPT][DUPLICATE_REQUEST_DISPOSITION] " + FIELDS + "\nDUPLICATE_OF task=old",
                 None, id="disposition"),
])
def test_reply_forms(queue, gh, review, messages, body, kind):
    row = _comment(gh, review, body)
    outcome = _poll(queue, gh)
    task = queue.get_task(review["task_id"])
    assert not task.verdict
    if kind == HUMAN:
        assert outcome.action == task.status == "needs_human"
        assert row["html_url"] in outcome.detail
        assert queue.get_result(task.task_id).error_info["reason"] == HUMAN
    else:
        assert outcome.action == "still_waiting" and task.status == "in_progress"
    if kind:
        notice, = messages
        assert f"kind={kind} " in notice and row["html_url"] in notice
        assert "wake=coordinator" in notice
    else:
        assert not messages


def test_evidence_once_per_comment_then_approval(queue, gh, review, messages):
    first = _comment(gh, review, EVIDENCE)
    for now in (1300, 1600, 1900):
        assert _poll(queue, gh, now).action == "still_waiting"
    assert len(messages) == 1
    second = _comment(gh, review, EVIDENCE, at=2000)
    assert _poll(queue, gh, 2200).action == "still_waiting"
    assert len(messages) == 2
    for notice, row in zip(messages, (first, second)):
        assert f"kind={ASK} " in notice and row["html_url"] in notice
        assert "wake=coordinator" in notice
    _comment(gh, review, APPROVE, at=2300)
    assert _poll(queue, gh, 2500).action == "review_completed"
    assert queue.get_result(review["task_id"]).verdict == "approve"
    assert len(messages) == 2


@pytest.mark.parametrize("bodies", [(TECH, APPROVE), (APPROVE, TECH)], ids=["last", "first"])
def test_verdict_wins(queue, gh, review, messages, bodies):
    for body in bodies:
        _comment(gh, review, body)
    assert _poll(queue, gh).action == "review_completed"
    assert queue.get_result(review["task_id"]).verdict == "approve"
    assert not messages


def test_outside_request(queue, gh, review, messages):
    _comment(gh, review, TECH, at=1000)["id"] = gh.threads[REPO, PR][0]["id"] - 1
    _comment(gh, review, TECH, at=999)
    _comment(gh, review, TECH, at=review["deadline_at"] + 1)
    _comment(gh, review, TECH)["issue_url"] = f"https://api.github.com/repos/{REPO}/issues/1"
    assert _poll(queue, gh).action == "still_waiting"
    assert not messages


@pytest.mark.parametrize("edited,unknown,body", [
    pytest.param(False, True, TECH, id="unknown-technical"),
    pytest.param(False, True, EVIDENCE, id="unknown-evidence"),
    pytest.param(True, False, EVIDENCE, id="edited-evidence"),
    pytest.param(True, True, EVIDENCE, id="edited-then-unknown"),
])
def test_review_edit_hold(queue, gh, review, messages, monkeypatch, edited, unknown, body):
    monkeypatch.setattr(cr, "_adoptable_sibling_reply",
                        lambda *_: pytest.fail("edit hold must block sibling adoption"))
    if edited:
        _comment(gh, review, APPROVE)["updated_at"] = _iso(1201)
    other = _comment(gh, review, body, at=1202)
    if unknown:
        reply = _comment(gh, review, APPROVE, at=1203)
        del reply["updated_at"]

    outcome = _poll(queue, gh, 3100)
    assert outcome.action == "still_waiting"
    assert queue.get_task(review["task_id"]).status == "in_progress"
    assert len(gh.posted) == 1
    if edited:
        assert "kind=chatgpt_review_reply_edited " in messages[0]
    if unknown:
        assert outcome.detail == "reply edit state unknown"
        assert len(messages) == int(edited)
        reply["updated_at"] = reply["created_at"]
        assert _poll(queue, gh, 3400).action == "review_completed"
        assert queue.get_result(review["task_id"]).verdict == "approve"
        assert len(messages) == int(edited)
    else:
        assert outcome.detail == "edited review reply"
        assert len(messages) == 2
        assert f"kind={ASK} " in messages[-1] and other["html_url"] in messages[-1]


def test_deadline_in_frozen_request(gh, review):
    lines = review["body"].splitlines()
    assert lines[2].startswith("PR: ") and lines[3].startswith("Issue: ")
    assert lines[4] == f"This assignment is valid until {_iso(review['deadline_at'])}."
    assert cr._valid_request(review)
    assert gh.posted[0][2] == review["body"]


def test_old_request_recovered_reposted_and_answered(queue, gh, messages, monkeypatch):
    name = _enqueue(queue)
    render = cr.build_request_comment

    def old_format(**kwargs):
        return "\n".join(line for line in render(**kwargs).split("\n")
                         if not line.startswith("This assignment is valid until "))

    with monkeypatch.context() as m:
        m.setattr(cr, "build_request_comment", old_format)
        assert _dispatch(queue, gh, now=1000).action == "dispatched"
    review = queue.review_request_state(name, SHA)[1]
    assert "This assignment is valid until " not in review["body"] and cr._valid_request(review)
    queue.requeue(name, reason="recover")
    assert _dispatch(queue, gh, now=1200).action == "request_adopted"
    assert _poll(queue, gh, 3100).action == "still_waiting"
    assert gh.posted == [(REPO, PR, review["body"])] * 2
    row = _comment(gh, review, TECH, at=review["deadline_at"])
    assert _poll(queue, gh, review["deadline_at"] + 1).action == "needs_human"
    assert row["html_url"] in messages[-1] and f"kind={HUMAN} " in messages[-1]
