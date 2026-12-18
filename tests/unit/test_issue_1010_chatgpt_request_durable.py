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
    """Every durable context write of ``key`` raises; returns the switch.

    The intent marker is written by ``freeze_review_request`` together with
    the frozen request artifact (#1216 rev3.1 D2); other state still goes
    through ``patch_context``. Both are the same durable write for this test."""
    real = TaskQueue.patch_context
    real_bind = TaskQueue.bind_review_request

    def bind(self, task_id, **kwargs):
        if armed["on"] and key == "chatgpt_request_comment_id":
            armed["hits"] += 1
            _locked()
        return real_bind(self, task_id, **kwargs)

    monkeypatch.setattr(TaskQueue, "bind_review_request", bind)
    real_freeze = TaskQueue.freeze_review_request
    armed = {"on": True, "hits": 0}

    def patch(self, task_id, extra):
        if armed["on"] and key in extra:
            armed["hits"] += 1
            _locked()
        return real(self, task_id, extra)

    def freeze(self, task_id, **kwargs):
        if armed["on"] and key in (kwargs.get("extra") or {}):
            armed["hits"] += 1
            _locked()
        return real_freeze(self, task_id, **kwargs)
    monkeypatch.setattr(TaskQueue, "patch_context", patch)
    monkeypatch.setattr(TaskQueue, "freeze_review_request", freeze)
    return armed


def _submits():
    seen = []

    def submit(task_id, result, *, before_commit):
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
    real = TaskQueue.freeze_review_request

    def freeze(self, tid, **kwargs):
        if "chatgpt_request_pending_at" in kwargs["extra"]:
            raise RuntimeError("disk on fire")
        return real(self, tid, **kwargs)
    monkeypatch.setattr(TaskQueue, "freeze_review_request", freeze)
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


# Request identity (review of PR #1193, P1) ----------------------------------

BASE = "c" * 40


def _header(task_id, *, crew="agent_crew", pr=PR, sha=SHA, base=BASE):
    return f"[REVIEW REQUEST][crew:{crew}] task={task_id} pr=#{pr} sha={sha} base={base}"


@pytest.mark.parametrize("decoy", [
    {"body": {"crew": "athena"}},
    {"body": {"pr": PR + 1}},
    {"user": "someone-else"},
], ids=["wrong_crew", "wrong_pr", "wrong_producer"])
def test_another_requests_header_never_suppresses_ours_at_dispatch(queue, gh, notices, decoy):
    task_id = _enqueue(queue)
    gh.reply(REPO, PR, _header(task_id, **decoy.get("body", {})),
             user=decoy.get("user", gh.login))
    outcome = _dispatch(queue, gh, now=time.time())
    assert outcome.action == "dispatched"
    assert len(_requests(gh)) == 1
    context = queue.get_task(task_id).context
    assert context["chatgpt_request_comment_id"] == gh.next_id  # ours, not the decoy
    assert context["chatgpt_request_producer"] == gh.login
    assert "chatgpt_request_adopted_at" not in context


@pytest.mark.parametrize("row", [
    {"body": {"base": "d" * 40}},
    {"user": None},
], ids=["wrong_base", "unreadable_producer"])
def test_ambiguous_request_identity_is_unknown_at_dispatch(queue, gh, notices, row):
    task_id = _enqueue(queue)
    gh.reply(REPO, PR, _header(task_id, **row.get("body", {})), user=row.get("user", gh.login))
    outcome = _dispatch(queue, gh, now=time.time())
    assert outcome.action == "needs_human"
    assert gh.posted == []  # neither adopted nor posted over
    assert queue.get_task(task_id).status == "needs_human"
    assert "chatgpt_request_comment_id" not in queue.get_task(task_id).context
    assert [k for _, k, _ in notices] == ["chatgpt_review_request_identity_unknown"]


def test_unreadable_producer_login_requeues_and_posts_nothing(queue, gh, notices):
    task_id = _enqueue(queue)
    gh.login = None
    outcome = _dispatch(queue, gh, now=time.time())
    assert outcome.action == "github_unavailable"
    assert gh.posted == []
    assert queue.get_task(task_id).status == "pending"


def _killed_after_intent(queue, gh, t0):
    original = gh.post_comment
    gh.post_comment = lambda *a: (_ for _ in ()).throw(SystemExit("killed mid-post"))
    with pytest.raises(SystemExit):
        _dispatch(queue, gh, now=t0)
    gh.post_comment = original


def test_intent_marker_binds_base_and_producer(queue, gh, notices):
    task_id = _enqueue(queue)
    _killed_after_intent(queue, gh, time.time())
    context = queue.get_task(task_id).context
    assert context["chatgpt_request_pending_base"] == BASE
    assert context["chatgpt_request_pending_producer"] == gh.login


@pytest.mark.parametrize("decoy", [
    {"body": {"crew": "athena"}},
    {"body": {"pr": PR + 1}},
    {"user": "someone-else"},
], ids=["wrong_crew", "wrong_pr", "wrong_producer"])
def test_reconciler_never_adopts_another_requests_header(queue, gh, notices, decoy):
    task_id = _enqueue(queue)
    t0 = time.time()
    _killed_after_intent(queue, gh, t0)
    gh.reply(REPO, PR, _header(task_id, **decoy.get("body", {})),
             user=decoy.get("user", gh.login), created_at=t0 + 1)
    assert [o.action for o in _reconcile(queue, gh, t0 + 121)] == ["needs_human"]
    assert "chatgpt_request_comment_id" not in queue.get_task(task_id).context
    assert [k for _, k, _ in notices] == ["chatgpt_review_state_missing"]


@pytest.mark.parametrize("row", [
    {"body": {"base": "d" * 40}},
    {"user": None},
], ids=["wrong_base", "unreadable_producer"])
def test_reconciler_treats_ambiguous_identity_as_unknown(queue, gh, notices, row):
    task_id = _enqueue(queue)
    t0 = time.time()
    _killed_after_intent(queue, gh, t0)
    gh.reply(REPO, PR, _header(task_id, **row.get("body", {})),
             user=row.get("user", gh.login), created_at=t0 + 1)
    assert [o.action for o in _reconcile(queue, gh, t0 + 121)] == ["needs_human"]
    assert "chatgpt_request_comment_id" not in queue.get_task(task_id).context
    assert [k for _, k, _ in notices] == ["chatgpt_review_request_identity_unknown"]


def test_reconciler_refuses_a_marker_off_the_canonical_thread(queue, gh, notices):
    task_id = _enqueue(queue)
    t0 = time.time()
    _killed_after_intent(queue, gh, t0)
    queue.patch_context(task_id, {"chatgpt_request_pending_thread": {"repo": "owner/other",
                                                                     "number": 9}})
    gh.reply("owner/other", 9, _header(task_id), created_at=t0 + 1)
    assert [o.action for o in _reconcile(queue, gh, t0 + 121)] == ["needs_human"]
    assert [k for _, k, _ in notices] == ["chatgpt_review_request_identity_unknown"]


# Post accepted, response lost (review of PR #1193, P1) ----------------------

def _accepted_then_none(gh):
    """GitHub stores the comment; the client sees no response."""
    original = gh.post_comment

    def post(repo, number, body):
        original(repo, number, body)
        return None
    gh.post_comment = post


def test_lost_post_response_is_read_back_and_its_reply_consumed(queue, gh, notices):
    task_id = _enqueue(queue)
    t0 = time.time()
    _accepted_then_none(gh)
    outcome = _dispatch(queue, gh, now=t0)
    assert outcome.action == "dispatched"
    request_id = gh.next_id
    row = queue.get_task(task_id)
    assert row.status == "in_progress"
    assert row.context["chatgpt_request_comment_id"] == request_id
    gh.reply(REPO, PR, _reply(task_id))
    seen, submit = _submits()
    assert [o.action for o in _reconcile(queue, gh, t0 + 1, submit)] == ["review_completed"]
    assert [(tid, r.verdict) for tid, r in seen] == [(task_id, "request_changes")]
    assert len(_requests(gh)) == 1  # no duplicate post
    assert notices == []


def test_lost_post_response_unreadable_thread_is_recovered_by_the_reconciler(queue, gh,
                                                                            notices):
    task_id = _enqueue(queue)
    t0 = time.time()
    _accepted_then_none(gh)
    original_comments = gh.comments
    reads = {"n": 0}

    def comments(repo, number):
        reads["n"] += 1
        return None if reads["n"] == 2 else original_comments(repo, number)  # the readback
    gh.comments = comments
    outcome = _dispatch(queue, gh, now=t0)
    assert outcome.action == "request_unconfirmed"
    gh.comments = original_comments
    request_id = gh.next_id
    row = queue.get_task(task_id)
    assert row.status == "in_progress"  # not ended needs_human
    assert "chatgpt_request_comment_id" not in row.context
    gh.reply(REPO, PR, _reply(task_id))

    assert [o.action for o in _reconcile(queue, gh, t0 + 5)] == ["still_waiting"]
    seen, submit = _submits()
    assert [(o.action, o.detail) for o in _reconcile(queue, gh, t0 + 121, submit)] == [
        ("review_completed", "request_changes")]
    assert [(tid, r.findings) for tid, r in seen] == [(task_id, [FINDING])]
    assert queue.get_task(task_id).context["chatgpt_request_comment_id"] == request_id
    assert len(_requests(gh)) == 1  # no duplicate post
    assert notices == []


def test_post_that_never_landed_ends_only_after_the_grace(queue, gh, notices):
    task_id = _enqueue(queue)
    t0 = time.time()
    attempts = []
    gh.post_comment = lambda *a: attempts.append(a) and None
    assert _dispatch(queue, gh, now=t0).action == "request_unconfirmed"
    assert queue.get_task(task_id).status == "in_progress"
    assert [o.action for o in _reconcile(queue, gh, t0 + 5)] == ["still_waiting"]
    assert [o.action for o in _reconcile(queue, gh, t0 + 121)] == ["needs_human"]
    assert len(attempts) == 1  # never retried blind
    assert [k for _, k, _ in notices] == ["chatgpt_review_state_missing"]


# Re-dispatch with a pending intent marker (review c7594251812) ---------------

def _accepted_but_invisible(gh):
    """The post is accepted, its response is lost and the comment is not
    visible to reads until ``show()`` is called."""
    hidden = []
    original_comments = gh.comments
    original_post = gh.post_comment

    def post(repo, number, body):
        original_post(repo, number, body)
        hidden.append(gh.next_id)
        return None

    def comments(repo, number):
        rows = original_comments(repo, number)
        return None if rows is None else [r for r in rows if r["id"] not in hidden]
    gh.post_comment = post
    gh.comments = comments
    return hidden


def _lost_post_then_recover(queue, gh, t0):
    task_id = _enqueue(queue)
    hidden = _accepted_but_invisible(gh)
    assert _dispatch(queue, gh, now=t0).action == "request_unconfirmed"
    marker = {k: v for k, v in queue.get_task(task_id).context.items()
              if k.startswith("chatgpt_request_pending_")}
    assert marker["chatgpt_request_pending_at"] == t0
    queue.requeue(task_id, reason="recover")
    assert queue.get_task(task_id).status == "pending"
    return task_id, hidden, marker


def _marker(queue, task_id):
    return {k: v for k, v in queue.get_task(task_id).context.items()
            if k.startswith("chatgpt_request_pending_")}


def test_redispatch_with_pending_marker_never_posts_again(queue, gh, notices):
    t0 = time.time()
    task_id, hidden, marker = _lost_post_then_recover(queue, gh, t0)
    request_id = hidden[0]

    outcome = _dispatch(queue, gh, now=t0 + 30)
    assert outcome.action == "request_unconfirmed"
    assert len(_requests(gh)) == 1  # no second post
    assert _marker(queue, task_id) == marker  # original intent retained
    assert queue.get_task(task_id).status == "in_progress"

    # Visible only now: the canonical reconcile path adopts the exact request.
    hidden.clear()
    gh.reply(REPO, PR, _reply(task_id))
    assert [o.action for o in _reconcile(queue, gh, t0 + 35)] == ["still_waiting"]
    seen, submit = _submits()
    assert [o.action for o in _reconcile(queue, gh, t0 + 30 + 121, submit)] == [
        "review_completed"]
    context = queue.get_task(task_id).context
    assert context["chatgpt_request_comment_id"] == request_id
    assert context["chatgpt_requested_at"] == t0
    assert len(_requests(gh)) == 1
    assert notices == []


def test_redispatch_with_pending_marker_adopts_once_visible(queue, gh, notices):
    t0 = time.time()
    task_id, hidden, marker = _lost_post_then_recover(queue, gh, t0)
    request_id = hidden[0]
    reads = {"n": 0}
    original = gh.comments

    def comments(repo, number):
        reads["n"] += 1
        if reads["n"] > 1:  # visible after the dispatch's first thread read
            hidden.clear()
        return original(repo, number)
    gh.comments = comments
    outcome = _dispatch(queue, gh, now=t0 + 30)
    assert outcome.action == "request_adopted"
    assert len(_requests(gh)) == 1
    context = queue.get_task(task_id).context
    assert context["chatgpt_request_comment_id"] == request_id
    assert context["chatgpt_requested_at"] == t0
    assert _marker(queue, task_id) == marker


def test_redispatch_with_pending_marker_never_visible_ends_typed(queue, gh, notices):
    t0 = time.time()
    task_id, _hidden, marker = _lost_post_then_recover(queue, gh, t0)
    assert _dispatch(queue, gh, now=t0 + 30).action == "request_unconfirmed"
    assert [o.action for o in _reconcile(queue, gh, t0 + 35)] == ["still_waiting"]
    assert [o.action for o in _reconcile(queue, gh, t0 + 30 + 121)] == ["needs_human"]
    assert [k for _, k, _ in notices] == ["chatgpt_review_state_missing"]
    assert len(_requests(gh)) == 1  # never re-posted


def test_redispatch_with_pending_marker_unreadable_readback_fails_closed(queue, gh, notices):
    t0 = time.time()
    task_id, _hidden, marker = _lost_post_then_recover(queue, gh, t0)
    original = gh.comments
    reads = {"n": 0}

    def comments(repo, number):
        reads["n"] += 1
        return original(repo, number) if reads["n"] == 1 else None  # the marker readback
    gh.comments = comments
    outcome = _dispatch(queue, gh, now=t0 + 30)
    assert outcome.action == "request_unconfirmed"
    assert "thread read unavailable" in outcome.detail
    assert len(_requests(gh)) == 1
    assert _marker(queue, task_id) == marker
    assert queue.get_task(task_id).status == "in_progress"


def test_redispatch_with_pending_marker_after_producer_change_posts_nothing(queue, gh,
                                                                            notices):
    t0 = time.time()
    task_id, hidden, marker = _lost_post_then_recover(queue, gh, t0)
    gh.login = "someone-else"
    outcome = _dispatch(queue, gh, now=t0 + 30)
    assert outcome.action == "request_unconfirmed"
    assert len(_requests(gh)) == 1
    assert _marker(queue, task_id) == marker  # producer not rewritten
    assert marker["chatgpt_request_pending_producer"] == "truhojunbot-tech"


def test_pending_marker_for_another_sha_still_posts(queue, gh, notices):
    t0 = time.time()
    task_id, _hidden, _marker_ = _lost_post_then_recover(queue, gh, t0)
    queue.patch_context(task_id, {"reviewed_sha": OTHER_SHA})
    assert _dispatch(queue, gh, now=t0 + 30).action == "request_unconfirmed"
    requests = _requests(gh)
    assert len(requests) == 2
    assert f"sha={OTHER_SHA}" in requests[1].splitlines()[0]
    assert _marker(queue, task_id)["chatgpt_request_pending_sha"] == OTHER_SHA
