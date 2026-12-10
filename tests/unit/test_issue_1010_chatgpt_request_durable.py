"""#1010 (alfred#405 incident 18771): a posted ChatGPT review request is never
invisible to the reconciler, and a re-dispatch never posts it twice.

Each case runs the real ``dispatch_chatgpt_review`` / ``reconcile_chatgpt_review``
against a real sqlite queue; the named write raises ``database is locked``."""

import sqlite3
import time

import pytest

from agent_crew import chatgpt_review as chatgpt
from agent_crew.queue import TaskQueue
from tests.unit.test_issue_1000_chatgpt_reviewer import (  # noqa: F401 (fixtures)
    FINDING, OTHER_SHA, PR, REPO, SHA, _dispatch, _enqueue, _reply, gh, notices, queue,
)

pytestmark = pytest.mark.usefixtures("env")


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv(chatgpt._ENV_CARRIER, "pr")
    monkeypatch.setenv(chatgpt._ENV_DISPATCH_GRACE_S, "120")
    monkeypatch.setenv(chatgpt._ENV_POLL_S, "300")


def _locked(*_a, **_k):
    raise sqlite3.OperationalError("database is locked")


def _lock_patch_when(monkeypatch, key):
    """Every ``patch_context`` writing ``key`` raises; returns the switch."""
    real = TaskQueue.patch_context
    armed = {"on": True, "hits": 0}

    def patch(self, task_id, extra):
        if armed["on"] and key in extra:
            armed["hits"] += 1
            _locked()
        return real(self, task_id, extra)
    monkeypatch.setattr(TaskQueue, "patch_context", patch)
    return armed


def _submits():
    seen = []

    def submit(task_id, result):
        seen.append((task_id, result))
        return {"ok": True}
    return seen, submit


def _reconcile(queue, gh, now, submit=None):
    return chatgpt.reconcile_chatgpt_reviews(queue, gh=gh, now=now,
                                             submit_review_result_fn=submit)


def _requests(gh):
    return [body for _, _, body in gh.posted if body.startswith(chatgpt.REQUEST_PREFIX)]


# Already fixed on main by #1185 -- kept as regressions -----------------------

def test_record_dispatch_locked_requeues_and_posts_nothing(queue, gh, notices, monkeypatch):
    task_id = _enqueue(queue)
    monkeypatch.setattr(TaskQueue, "record_dispatch", _locked)
    outcome = _dispatch(queue, gh, now=time.time())
    assert outcome.action == "record_dispatch_locked"
    assert gh.posted == []
    assert queue.get_task(task_id).status == "pending"


def test_record_attribution_locked_requeues_and_posts_nothing(queue, gh, notices, monkeypatch):
    task_id = _enqueue(queue)
    monkeypatch.setattr(TaskQueue, "record_attribution", _locked)
    outcome = _dispatch(queue, gh, now=time.time())
    assert outcome.action == "attribution_unrecorded"
    assert gh.posted == []
    assert queue.get_task(task_id).status == "pending"


# Pre-post intent write ------------------------------------------------------

def test_intent_write_locked_requeues_and_posts_nothing(queue, gh, notices, monkeypatch):
    task_id = _enqueue(queue)
    armed = _lock_patch_when(monkeypatch, "chatgpt_request_pending_at")
    outcome = _dispatch(queue, gh, now=time.time())
    assert outcome.action == "request_intent_locked"
    assert armed["hits"] == 3  # retried, then gave up
    assert gh.posted == []
    row = queue.get_task(task_id)
    assert row.status == "pending"
    assert "chatgpt_request_pending_at" not in row.context


def test_intent_write_non_lock_error_ends_typed_and_posts_nothing(queue, gh, notices,
                                                                  monkeypatch):
    task_id = _enqueue(queue)
    real = TaskQueue.patch_context

    def patch(self, tid, extra):
        if "chatgpt_request_pending_at" in extra:
            raise RuntimeError("disk on fire")
        return real(self, tid, extra)
    monkeypatch.setattr(TaskQueue, "patch_context", patch)
    outcome = _dispatch(queue, gh, now=time.time())
    assert outcome.action == "failed"
    assert gh.posted == []
    assert queue.get_task(task_id).status == "failed"
    assert [k for _, k, _ in notices] == ["chatgpt_review_request_intent_failed"]


def test_intent_marker_is_committed_before_the_post(queue, gh, notices):
    task_id = _enqueue(queue)
    original = gh.post_comment
    seen = {}

    def post(repo, number, body):
        seen.update(queue.get_task(task_id).context)
        return original(repo, number, body)
    gh.post_comment = post
    now = time.time()
    assert _dispatch(queue, gh, now=now).action == "dispatched"
    assert seen["chatgpt_request_pending_at"] == now
    assert seen["chatgpt_request_pending_sha"] == SHA
    assert seen["chatgpt_request_pending_thread"] == {"repo": REPO, "number": PR}
    assert "chatgpt_request_comment_id" not in seen


# Post-post state write lost -------------------------------------------------

def _dispatch_losing_request_state(queue, gh, monkeypatch, now):
    armed = _lock_patch_when(monkeypatch, "chatgpt_request_comment_id")
    outcome = _dispatch(queue, gh, now=now)
    armed["on"] = False
    return outcome, armed


def test_lost_request_state_is_adopted_by_the_reconciler(queue, gh, notices, monkeypatch):
    task_id = _enqueue(queue)
    t0 = time.time()
    outcome, armed = _dispatch_losing_request_state(queue, gh, monkeypatch, t0)
    assert outcome.action == "request_state_unrecorded"
    assert armed["hits"] == 3
    row = queue.get_task(task_id)
    assert row.status == "in_progress"  # neither ended nor requeued
    assert "chatgpt_request_comment_id" not in row.context
    request_id = gh.next_id
    gh.reply(REPO, PR, _reply(task_id))

    # Inside the grace the row still waits, exactly as before.
    assert [o.action for o in _reconcile(queue, gh, t0 + 5)] == ["still_waiting"]
    # Past the grace the request is found by its intent marker and the reply read.
    seen, submit = _submits()
    outcomes = _reconcile(queue, gh, t0 + 121, submit)
    assert [(o.action, o.detail) for o in outcomes] == [("review_completed", "request_changes")]
    assert [(tid, r.verdict, r.findings) for tid, r in seen] == [
        (task_id, "request_changes", [FINDING])]
    context = queue.get_task(task_id).context
    assert context["chatgpt_request_comment_id"] == request_id
    assert context["chatgpt_thread"] == {"repo": REPO, "number": PR}
    assert context["chatgpt_requested_at"] == t0
    assert context["chatgpt_request_adopted_at"] == t0 + 121
    assert len(_requests(gh)) == 1
    assert "chatgpt_review_timed_out" not in [k for _, k, _ in notices]
    assert "chatgpt_review_state_missing" not in [k for _, k, _ in notices]


def test_lost_request_state_without_reply_keeps_waiting(queue, gh, notices, monkeypatch):
    task_id = _enqueue(queue)
    t0 = time.time()
    _dispatch_losing_request_state(queue, gh, monkeypatch, t0)
    assert [o.action for o in _reconcile(queue, gh, t0 + 121)] == ["still_waiting"]
    assert queue.get_task(task_id).status == "in_progress"
    assert queue.get_task(task_id).context["chatgpt_request_comment_id"] == gh.next_id
    assert notices == []


def test_marker_without_a_posted_request_ends_state_missing(queue, gh, notices, monkeypatch):
    """The post never landed (process died after the intent write): no
    request on the thread, so past the grace the row ends as today."""
    task_id = _enqueue(queue)
    t0 = time.time()
    gh.post_comment = lambda *a: (_ for _ in ()).throw(SystemExit("killed mid-post"))
    with pytest.raises(SystemExit):
        _dispatch(queue, gh, now=t0)
    assert queue.get_task(task_id).context["chatgpt_request_pending_sha"] == SHA
    assert [o.action for o in _reconcile(queue, gh, t0 + 5)] == ["still_waiting"]
    assert [o.action for o in _reconcile(queue, gh, t0 + 121)] == ["needs_human"]
    assert [k for _, k, _ in notices] == ["chatgpt_review_state_missing"]


def test_reconciler_waits_when_the_marker_thread_is_unreadable(queue, gh, notices,
                                                               monkeypatch):
    task_id = _enqueue(queue)
    t0 = time.time()
    _dispatch_losing_request_state(queue, gh, monkeypatch, t0)
    gh.comments = lambda repo, number: None
    assert [(o.action, o.detail) for o in _reconcile(queue, gh, t0 + 121)] == [
        ("still_waiting", "thread read unavailable")]
    assert queue.get_task(task_id).status == "in_progress"


def test_reconciler_never_adopts_decoys_or_an_older_request(queue, gh, notices, monkeypatch):
    task_id = _enqueue(queue)
    t0 = time.time()
    gh.post_comment = lambda *a: (_ for _ in ()).throw(SystemExit("killed mid-post"))
    with pytest.raises(SystemExit):
        _dispatch(queue, gh, now=t0)
    # Posted before the marker (dispatch itself would adopt it; the reconciler
    # only trusts a request at or after its own intent).
    gh.reply(REPO, PR, f"[REVIEW REQUEST][crew:agent_crew] task={task_id} pr=#{PR} "
             f"sha={SHA} base={'c' * 40}", created_at=t0 - 3600)
    for body in (f"see task={task_id} sha={SHA} -- [REVIEW REQUEST] quoted in prose",
                 f"[REVIEW REQUEST][crew:agent_crew] task={task_id} pr=#{PR} "
                 f"sha={OTHER_SHA} base={'c' * 40}",
                 f"[REVIEW REQUEST][crew:agent_crew] task={task_id}-r1 pr=#{PR} "
                 f"sha={SHA} base={'c' * 40}",
                 f"> [REVIEW REQUEST][crew:agent_crew] task={task_id} pr=#{PR} "
                 f"sha={SHA} base={'c' * 40}"):
        gh.reply(REPO, PR, body, created_at=t0 + 1)
    assert [o.action for o in _reconcile(queue, gh, t0 + 121)] == ["needs_human"]
    assert "chatgpt_request_comment_id" not in queue.get_task(task_id).context


# Re-dispatch ----------------------------------------------------------------

def test_redispatch_after_lost_state_adopts_request_and_reply(queue, gh, notices, monkeypatch):
    """The incident: state lost after the post, then recover?force re-dispatched."""
    task_id = _enqueue(queue)
    t0 = time.time()
    _dispatch_losing_request_state(queue, gh, monkeypatch, t0)
    request_id = gh.next_id
    gh.reply(REPO, PR, _reply(task_id))
    queue.requeue(task_id, reason="recover")
    assert queue.get_task(task_id).status == "pending"

    outcome = _dispatch(queue, gh, now=t0 + 9000)
    assert outcome.action == "request_adopted"
    assert len(_requests(gh)) == 1  # no second post
    context = queue.get_task(task_id).context
    assert context["chatgpt_request_comment_id"] == request_id
    seen, submit = _submits()
    assert [o.action for o in _reconcile(queue, gh, t0 + 9001, submit)] == ["review_completed"]
    assert [r.verdict for _, r in seen] == ["request_changes"]


def test_redispatch_with_intact_state_adopts_and_posts_nothing(queue, gh, notices):
    task_id = _enqueue(queue)
    t0 = time.time()
    assert _dispatch(queue, gh, now=t0).action == "dispatched"
    request_id = gh.next_id
    queue.requeue(task_id, reason="recover")
    assert _dispatch(queue, gh, now=t0 + 60).action == "request_adopted"
    assert len(_requests(gh)) == 1
    assert queue.get_task(task_id).context["chatgpt_request_comment_id"] == request_id
    assert queue.get_task(task_id).status == "in_progress"


def test_redispatch_with_a_different_sha_posts_a_new_request(queue, gh, notices):
    task_id = _enqueue(queue)
    t0 = time.time()
    assert _dispatch(queue, gh, now=t0).action == "dispatched"
    queue.requeue(task_id, reason="recover")
    queue.patch_context(task_id, {"reviewed_sha": OTHER_SHA})
    assert _dispatch(queue, gh, now=t0 + 60).action == "dispatched"
    requests = _requests(gh)
    assert len(requests) == 2
    assert f"sha={OTHER_SHA}" in requests[1].splitlines()[0]
    assert queue.get_task(task_id).context["chatgpt_request_comment_id"] == gh.next_id


def test_quoting_comments_are_never_adopted_at_dispatch(queue, gh, notices):
    task_id = _enqueue(queue)
    for body in (f"task={task_id} sha={SHA} please look",
                 f"[REVIEW REQUEST][crew:agent_crew] task={task_id} pr=#{PR} "
                 f"sha={OTHER_SHA} base={'c' * 40}",
                 f"[REVIEW REQUEST][crew:agent_crew] task=other-task pr=#{PR} "
                 f"sha={SHA} base={'c' * 40}"):
        gh.reply(REPO, PR, body)
    assert _dispatch(queue, gh, now=time.time()).action == "dispatched"
    assert len(_requests(gh)) == 1


def test_unreadable_thread_at_dispatch_requeues_and_posts_nothing(queue, gh, notices):
    task_id = _enqueue(queue)
    gh.comments = lambda repo, number: None
    outcome = _dispatch(queue, gh, now=time.time())
    assert outcome.action == "github_unavailable"
    assert gh.posted == []
    assert queue.get_task(task_id).status == "pending"


# #1010 original race --------------------------------------------------------

def test_tick_inside_the_post_window_still_waits(queue, gh, notices):
    task_id = _enqueue(queue)
    t0 = time.time()
    original = gh.post_comment
    seen = []

    def post(repo, number, body):
        seen.extend(_reconcile(queue, gh, t0 + 1))
        return original(repo, number, body)
    gh.post_comment = post
    assert _dispatch(queue, gh, now=t0).action == "dispatched"
    assert [(o.action, o.detail) for o in seen] == [("still_waiting", "dispatch in progress")]
    assert queue.get_task(task_id).status == "in_progress"
    assert notices == []
