"""#1216 D2. All accepted evidence comes from dispatch and the real result transaction."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from agent_crew import chatgpt_review as cr
from scripts.runtime_swap import review_inventory
from tests.unit.test_issue_1000_chatgpt_reviewer import (  # noqa: F401
    BASE,
    PR,
    REPO,
    SHA,
    _dispatch,
    _enqueue,
    _iso,
    _reply,
    gh,
    notices,
    queue,
)

pytestmark = pytest.mark.usefixtures("env")


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv(cr._ENV_CARRIER, "pr")
    monkeypatch.setenv(cr._ENV_TIMEOUT_S, "5000")
    monkeypatch.setenv(cr._ENV_REPOST_S, "1000")


def poll(queue, gh, now=1500, submit=None):
    result, = cr.reconcile_chatgpt_reviews(
        queue, gh=gh, now=now, submit_review_result_fn=submit or queue.submit_result)
    return result


def accepted(queue, name):
    return [e for e in queue.get_exec_state(name)["events"]
            if e["event"] == cr.REVIEW_REPLY_ACCEPTED_EVENT]


def test_freeze_race_and_binding(queue, gh, notices, monkeypatch):
    name = _enqueue(queue)
    gh.pull_body = "13 passed req={CREW_RID}"
    freeze = queue.freeze_review_request
    seen = []

    def race(task_id, **kwargs):
        assert poll(queue, gh, 1001).action == "still_waiting"
        with pytest.raises(cr.StaleDispatch):
            freeze(task_id, **dict(kwargs, attempt=0))
        second = cr._request_body(queue, queue.get_task(name), REPO, PR, SHA,
                                  gh.pull(REPO, PR), ["other"], dict(repo=REPO, number=PR),
                                  gh.login, 1000)
        start = Barrier(2, timeout=10)

        def compete(candidate):
            start.wait()
            try:
                return freeze(task_id, **dict(kwargs, request=candidate))
            except cr.RequestBindingConflict:
                return "conflict", None

        with ThreadPoolExecutor(2) as pool:
            results = dict(pool.map(compete, [kwargs["request"], second]))
        assert set(results) == {"newly_created", "conflict"}
        winner = results["newly_created"]
        assert freeze(task_id, **dict(kwargs, request=winner)) == ("existing", winner)
        seen.append(winner)
        return "newly_created", winner

    monkeypatch.setattr(queue, "freeze_review_request", race)
    assert _dispatch(queue, gh, now=1000).action == "dispatched"
    artifact, request, binding = queue.review_request_state(name, SHA)
    assert seen == [request]
    assert gh.posted == [(REPO, PR, request["body"])]
    assert request["body"].count("req=" + request["rid"]) == 2
    assert "13 passed req={CREW_RID}" in request["body"]
    template = request["body"].replace("req=" + request["rid"], "req={CREW_RID}")
    assert hashlib.sha256(template.encode()).hexdigest() == request["payload_digest"]
    identity = {k: v for k, v in request.items()
                if k not in ("rid", "body", "body_digest", "identity_digest")}
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(encoded).hexdigest() == request["identity_digest"]
    assert request["rid"] == request["identity_digest"][:16]
    assert hashlib.sha256(request["body"].encode()).hexdigest() == binding["body_digest"]
    observed = cr._observed(gh.comments(REPO, PR)[0], request["thread"])
    queue.patch_context(name, {"chatgpt_request_comment_id": -1})
    assert queue.bind_review_request(name, sha=SHA, attempt=1, via="recover", row=observed) == binding
    assert queue.get_task(name).context["chatgpt_request_comment_id"] == gh.next_id
    with pytest.raises(cr.StaleDispatch):
        queue.bind_review_request(name, sha=SHA, attempt=2, via="recover", row=observed)
    with pytest.raises(cr.RequestBindingConflict):
        queue.bind_review_request(name, sha=SHA, attempt=1, via="recover",
                                  row=dict(observed, request_comment_id=gh.next_id + 1))
    assert queue.review_request_state(name, SHA) == (artifact, request, binding)


@pytest.mark.parametrize("change", ["carrier", "producer", "digest", "rid", "late", "edited"])
def test_wrong_post_does_not_bind(queue, gh, notices, change):
    name = _enqueue(queue)
    post = gh.post_comment

    def wrong(*args):
        row = post(*args)
        row.update({
            "carrier": dict(issue_url=f"https://api.github.com/repos/{REPO}/issues/1"),
            "producer": dict(user="someone-else"), "digest": dict(body=row["body"] + "!"),
            "rid": dict(body=row["body"].replace("req=", "req=f", 1)),
            "late": dict(created_at=_iso(6100), updated_at=_iso(6100)),
            "edited": dict(updated_at=_iso(1010)),
        }[change])
        return row

    gh.post_comment = wrong
    assert _dispatch(queue, gh, now=1000).action == "needs_human"
    assert not queue.review_request_state(name, SHA)[2]
    assert not accepted(queue, name)


@pytest.mark.parametrize("change", ["deleted", "edited", "changed", "unknown", "reply_unknown",
                                    "reply_edited", "wrong_rid", "absent_rid", "projection"])
def test_only_verified_original_and_reply_commit(queue, gh, notices, change):
    name = _enqueue(queue)
    assert _dispatch(queue, gh, now=1000).action == "dispatched"
    gh.reply(REPO, PR, _reply(), created_at=1200)
    original, reply = gh.comments(REPO, PR)
    if change == "deleted":
        gh.threads[REPO, PR].remove(original)
    elif change == "changed":
        original["body"] += " changed"
    elif change in ("edited", "reply_edited"):
        (reply if change.startswith("reply") else original)["updated_at"] = _iso(1210)
    elif change in ("unknown", "reply_unknown"):
        (reply if change.startswith("reply") else original)["updated_at"] = "?"
    elif change == "absent_rid":
        reply["body"] = _reply()
    elif change == "wrong_rid":
        reply["body"] = reply["body"].replace(
            queue.review_request_state(name, SHA)[1]["rid"], hashlib.sha256(b"changed").hexdigest()[:16])

    def submit(task_id, result, **kwargs):
        assert change == "projection"
        queue.patch_context(name, {"chatgpt_request_comment_id": reply["id"]})
        return queue.submit_result(task_id, result, **kwargs)

    action = poll(queue, gh, submit=submit).action
    if change in ("edited", "changed", "wrong_rid", "absent_rid"):
        assert action == "needs_human"
    else:
        assert action == "still_waiting"
        assert queue.get_task(name).status == "in_progress"
        assert poll(queue, gh, 6001).action == ("needs_human" if change == "deleted" else "timed_out")
    assert not accepted(queue, name)
    assert not queue.get_task(name).verdict


def test_repost_and_late_poll_use_original_bytes_and_deadline(queue, gh, notices, monkeypatch):
    name = _enqueue(queue)
    assert _dispatch(queue, gh, now=1000).action == "dispatched"
    gh.pull_body = "222 passed"
    monkeypatch.setenv(cr._ENV_TIMEOUT_S, "25")
    monkeypatch.setattr(cr, "_request_body", lambda *_: pytest.fail("second rendering"))
    assert poll(queue, gh, 2001).action == "still_waiting"
    assert gh.posted[0] == gh.posted[1]
    gh.reply(REPO, PR, _reply(), created_at=3000)
    assert poll(queue, gh, 6010).action == "review_completed"
    event, = accepted(queue, name)
    assert event["request_comment_id"] == gh.comments(REPO, PR)[0]["id"]


def legacy_post(gh, name):
    body = cr.build_request_comment(project="agent_crew", task_id=name, pr_number=PR,
                                    pr_url="url", head_sha=SHA, base_sha=BASE, issue_link="",
                                    acceptance="legacy", files=[], suite_counts=[])
    gh.now = 1000
    return gh.post_comment(REPO, PR, body)


@pytest.mark.parametrize("kind", ["b", "c", "d", "e"])
def test_legacy_inventory_and_no_retrospective_freeze(queue, gh, notices, monkeypatch, kind):
    name = _enqueue(queue)
    freeze = queue.freeze_review_request

    class Interrupted(BaseException):
        pass

    def old_dispatch(task_id, **kwargs):
        if kind == "b":
            freeze(task_id, **{k: v for k, v in kwargs.items() if k != "request"})
        elif kind == "c":
            queue.patch_context(task_id, kwargs["extra"])
        if kind in ("b", "d"):
            legacy_post(gh, name)
        raise Interrupted

    with monkeypatch.context() as m:
        m.setattr(queue, "freeze_review_request", old_dispatch)
        with pytest.raises(Interrupted):
            _dispatch(queue, gh, now=1000)
    assert review_inventory(queue._db_path, gh)[0]["classification"] == kind
    queue.requeue(name, reason="recover")
    queue.patch_context(name, {"push_not_before": 1001})
    assert review_inventory(queue._db_path, gh)[0]["classification"] == kind
    outcome = _dispatch(queue, gh, now=1030)
    if kind == "e":
        assert outcome.action == "dispatched"
        assert review_inventory(queue._db_path, gh)[0]["classification"] == "a"
        return
    if kind == "c":
        assert outcome.action == "request_unconfirmed" and not gh.posted
        legacy_post(gh, name)
    else:
        assert outcome.action == "request_adopted"
    if kind == "b":
        artifact = queue.review_request_state(name, SHA)[0]
        candidate = cr._request_body(queue, queue.get_task(name), REPO, PR, SHA,
                                     gh.pull(REPO, PR), [], dict(repo=REPO, number=PR),
                                     gh.login, 1030)
        assert freeze(name, event=cr.REVIEW_REQUEST_FROZEN_EVENT, artifact=artifact,
                      sha=SHA, request=candidate, attempt=2, extra={}) == ("legacy", None)
    gh.reply(REPO, PR, _reply(), created_at=1400)
    assert poll(queue, gh).action == "needs_human"
    assert notices[-1][1] == "chatgpt_review_legacy_request"
    assert len(gh.posted) == 1 and not accepted(queue, name)
    assert queue.review_request_state(name, SHA)[1] is None
    assert not review_inventory(queue._db_path, gh)


@pytest.mark.parametrize("unknown", [True, False])
def test_legacy_deadline(queue, gh, notices, unknown):
    name = _enqueue(queue)
    original = legacy_post(gh, name)
    if unknown:
        original.pop("created_at")
    assert _dispatch(queue, gh, now=1100).action == "request_adopted"
    assert poll(queue, gh, 6001).action == ("needs_human" if unknown else "timed_out")
    assert notices[-1][1] == ("chatgpt_review_legacy_deadline_unknown" if unknown
                              else "chatgpt_review_timed_out")
    assert len(gh.posted) == 1 and not accepted(queue, name)


def test_base_change_skips_frozen_reminder(queue, gh, notices):
    name = _enqueue(queue)
    assert _dispatch(queue, gh, now=1000).action == "dispatched"
    pull = gh.pull
    gh.pull = lambda *args: dict(pull(*args), base={"sha": "b" * 40})
    assert poll(queue, gh, 2100).action == "still_waiting"
    assert len(gh.posted) == 1
    assert "base moved" in queue.get_task(name).context["chatgpt_repost_skipped"]


def test_legacy_sibling_has_no_authority(queue, gh, notices):
    from tests.unit.test_issue_1036_sibling_reply_adoption import R1, _open_r1

    name = _enqueue(queue)
    legacy_post(gh, name)
    assert _dispatch(queue, gh, now=1000).action == "request_adopted"
    assert poll(queue, gh, 6100).action == "timed_out"
    at = queue.get_exec_state(name)["result_posted_at"]
    gh.reply(REPO, PR, _reply(name, verdict="VERDICT: approve"), created_at=at + 10)
    _open_r1(queue, gh, now=at + 50)
    assert poll(queue, gh, at + 100).action == "needs_human"
    assert notices[-1][1] == "chatgpt_review_sibling_legacy"
    assert not accepted(queue, R1)


@pytest.mark.parametrize("unreadable", [False, True])
def test_pre_upgrade_pending_unconfirmed(queue, gh, notices, monkeypatch, unreadable):
    name = _enqueue(queue)

    class LostPost(BaseException):
        pass

    def old_dispatch(task_id, **kwargs):
        queue.patch_context(task_id, kwargs["extra"])
        legacy_post(gh, task_id)
        raise LostPost

    with monkeypatch.context() as m:
        m.setattr(queue, "freeze_review_request", old_dispatch)
        with pytest.raises(LostPost):
            _dispatch(queue, gh, now=1000)
    queue.requeue(name, reason="recover")
    gh.comments = lambda *_: []
    assert _dispatch(queue, gh, now=1030).action == "request_unconfirmed"
    if unreadable:
        gh.comments = lambda *_: None
        assert poll(queue, gh, 1200).action == "still_waiting"
        gh.comments = lambda *_: []
    assert poll(queue, gh, 1500).action == "needs_human"
    assert notices[-1][1] == "chatgpt_review_state_missing"
    assert len(gh.posted) == 1 and not accepted(queue, name)


def test_sibling_lineage_changed_during_submit_rolls_back(queue, gh, notices):
    from tests.unit.test_issue_1036_sibling_reply_adoption import (
        R0,
        R1,
        _adopted_events,
        _close_r0_request_changes,
        _open_r1,
    )

    at = _close_r0_request_changes(queue, gh, "pr")
    gh.reply(REPO, PR, _reply(R0, verdict="VERDICT: approve"), created_at=at + 100)
    _open_r1(queue, gh, now=at + 200)

    def submit(task_id, result, **kwargs):
        queue.patch_context(R0, {"parent_task_id": "missing"})
        return queue.submit_result(task_id, result, **kwargs)

    result = poll(queue, gh, at + 300, submit)
    assert result.action == "still_waiting" and "sibling evidence changed" in result.detail
    assert queue.get_task(R1).status == "in_progress"
    assert not _adopted_events(queue) and not accepted(queue, R1)


@pytest.mark.parametrize("lost", ["response", "binding"])
def test_recovery_preserves_original_and_canonical_repo(queue, gh, notices, monkeypatch, lost):
    import sqlite3

    name = _enqueue(queue, repo="")
    template = cr._request_body
    rendered = []

    def render(*args):
        rendered.append(template(*args))
        return rendered[-1]

    monkeypatch.setattr(cr, "_request_body", render)
    post = gh.post_comment
    with monkeypatch.context() as m:
        if lost == "response":
            def uncertain(*args):
                post(*args)
                return None
            m.setattr(gh, "post_comment", uncertain)
        else:
            def locked(*args, **kwargs):
                raise sqlite3.OperationalError("database is locked")
            m.setattr(queue, "bind_review_request", locked)
        result = _dispatch(queue, gh, repo=f"https://github.com/{REPO}.git", now=1000)
        assert result.action == ("dispatched" if lost == "response" else "request_state_unrecorded")
    gh.reply(REPO, PR, _reply(), created_at=1300)
    assert poll(queue, gh).action == "review_completed"
    artifact, request, binding = queue.review_request_state(name, SHA)
    assert rendered == [request]
    assert artifact["scope"]["repo"] == request["repo"] == queue.get_task(name).context["repo"] == REPO
    assert binding["via"] == ("readback" if lost == "response" else "recover")
    assert gh.posted == [(REPO, PR, request["body"])]
    assert accepted(queue, name)[0]["rid"] == request["rid"]


def test_failure_after_sibling_evidence_rolls_back_both_events(queue, gh, notices, monkeypatch):
    from tests.unit.test_issue_1036_sibling_reply_adoption import (
        R0, R1, _adopted_events, _close_r0_request_changes, _open_r1,
    )

    at = _close_r0_request_changes(queue, gh, "pr")
    gh.reply(REPO, PR, _reply(R0, verdict="VERDICT: approve"), created_at=at + 100)
    _open_r1(queue, gh, now=at + 200)
    append = queue._append_exec_event_on

    def fail(conn, name, event, ts, **fields):
        if event == cr.REVIEW_REPLY_ACCEPTED_EVENT:
            raise RuntimeError("failed acceptance write")
        return append(conn, name, event, ts, **fields)

    with monkeypatch.context() as m:
        m.setattr(type(queue), "_append_exec_event_on", staticmethod(fail))
        result = poll(queue, gh, at + 300)
        assert result.action == "still_waiting" and "failed acceptance write" in result.detail
        assert not accepted(queue, R1) and not _adopted_events(queue)
        assert queue.get_task(R1).status == "in_progress"
    assert poll(queue, gh, at + 700).action == "review_completed"
    assert len(accepted(queue, R1)) == len(_adopted_events(queue)) == 1
