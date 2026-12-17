"""#1036: a ChatGPT reply tagged with an already-terminal sibling review's task id
is adopted by the open same-PR/same-sha review in its lineage, once, and only
when it is newer than that sibling's posted result. Replay of PR 1034:
``review-impl-1033-r0`` ended request_changes, ChatGPT then posted an approve
still tagged ``r0``, and the re-review ``r1`` timed out 12h later."""

import time

import pytest

from agent_crew import chatgpt_review as chatgpt
from agent_crew.protocol import TaskRequest
from tests.unit.test_issue_1000_chatgpt_reviewer import (  # noqa: F401 (fixtures)
    FINDING, OTHER_SHA, PR, REPO, SHA, FakeGh, _dispatch, _enqueue, _reply, _thread,
    carrier, gh, notices, queue,
)

R0 = "review-impl-1000-r0"
R1 = "review-impl-1000-r1"
R2 = "review-impl-1000-r2"
OTHER_PR = 1001


def _submit_into(queue):
    """A result handler that really ends the row, so ``result_posted_at`` exists."""
    submitted = []

    def submit(task_id, result, *, before_commit):
        submitted.append((task_id, result))
        queue.submit_result(task_id, result, before_commit=before_commit)
        return {"status": "ok"}
    return submit, submitted


def _close_r0_request_changes(queue, gh, carrier):
    """r0 dispatched, answered request_changes, ended -- the standing terminal review."""
    _enqueue(queue, task_id=R0)
    assert _dispatch(queue, gh).action == "dispatched"
    gh.reply(*_thread(carrier), _reply(task_id=R0))
    submit, _ = _submit_into(queue)
    outcomes = chatgpt.reconcile_chatgpt_reviews(queue, gh=gh, submit_review_result_fn=submit)
    assert [o.action for o in outcomes] == ["review_completed"]
    assert queue.get_task(R0).status == "completed"
    posted_at = queue.get_exec_state(R0)["result_posted_at"]
    assert isinstance(posted_at, float)
    return posted_at


def _open_review(queue, gh, task_id, prev, *, now, pr_number=PR, sha=SHA,
                 description="Review PR #1000 for task impl-1000.", **extra):
    """Enqueue and dispatch a same-sha re-review ``task_id`` following ``prev``."""
    context = {"pr_number": pr_number, "reviewed_sha": sha, "repo": REPO, "prev_task_id": prev,
               "lineage_root_task_id": "impl-1000", "issue_number": 1000,
               "implementer_agent": "claude",
               # how a coordinator admits a same-sha re-review past the duplicate gate
               "allow_duplicate_review": True, **extra}
    queue.enqueue(TaskRequest(task_id=task_id, task_type="review", description=description,
                              branch="agent/chatgpt", project="agent_crew", context=context))
    outcome = _dispatch(queue, gh, now=now)
    assert outcome.action == "dispatched", outcome
    return queue.get_task(task_id).context["chatgpt_request_comment_id"]


def _open_r1(queue, gh, *, now, pr_number=PR, sha=SHA):
    return _open_review(queue, gh, R1, R0, now=now, pr_number=pr_number, sha=sha)


def _reconcile(queue, gh, task_id, *, now):
    submit, submitted = _submit_into(queue)
    outcomes = chatgpt.reconcile_chatgpt_reviews(queue, gh=gh, now=now,
                                                 submit_review_result_fn=submit)
    return [o for o in outcomes if o.task_id == task_id], submitted


def _reconcile_r1(queue, gh, *, now):
    return _reconcile(queue, gh, R1, now=now)


def _pin_result_posted_at(queue, task_id, at):
    """Stand in for the clock: ``submit_result`` stamps ``result_posted_at`` with
    ``time.time()``, while these tests place GitHub comments at chosen offsets."""
    conn = queue._connect()
    try:
        conn.execute("UPDATE tasks SET result_posted_at=? WHERE task_id=?", (at, task_id))
        conn.commit()
    finally:
        conn.close()


def _adopted_events(queue, task_id=R1):
    return [e for e in queue.get_exec_state(task_id)["events"]
            if e["event"] == chatgpt.SIBLING_ADOPTED_EVENT]


# --- the PR 1034 replay --------------------------------------------------------

def test_approve_tagged_with_closed_sibling_completes_the_open_re_review(queue, gh, notices,
                                                                          carrier):
    posted_at = _close_r0_request_changes(queue, gh, carrier)
    # ChatGPT's later approve, still tagged r0, lands BEFORE r1's request is posted.
    gh.reply(*_thread(carrier), _reply(task_id=R0, verdict="VERDICT: approve",
                                        text="re-review: findings addressed"),
             created_at=posted_at + 100)
    approve_id = gh.next_id
    request_id = _open_r1(queue, gh, now=posted_at + 200)
    assert approve_id < request_id

    outcomes, submitted = _reconcile_r1(queue, gh, now=posted_at + 300)
    assert [o.action for o in outcomes] == ["review_completed"]
    assert outcomes[0].detail == "approve"
    (task_id, result), = submitted
    assert task_id == R1 and result.verdict == "approve" and result.pr_number == PR
    assert result.findings == [] and "findings addressed" in result.summary
    row = queue.get_task(R1)
    assert row.status == "completed" and row.verdict == "approve"
    assert row.context["chatgpt_reply_comment_id"] == approve_id
    assert row.context["chatgpt_sibling_reply_adopted"]["sibling_task_id"] == R0
    event, = _adopted_events(queue)
    assert event["comment_id"] == approve_id
    assert event["sibling_task_id"] == R0 and event["verdict"] == "approve"
    assert event["via"] == "sibling_reply" and event.get("disposition_comment_id") is None
    assert event["sibling_result_posted_at"] == posted_at
    # r0 keeps its own result; nothing was replayed onto it.
    assert queue.get_task(R0).verdict == "request_changes"
    assert _adopted_events(queue, R0) == []
    assert notices == []


def test_duplicate_of_disposition_names_the_adopted_sibling_reply(queue, gh, notices, carrier):
    posted_at = _close_r0_request_changes(queue, gh, carrier)
    gh.reply(*_thread(carrier), _reply(task_id=R0, verdict="VERDICT: approve",
                                        text="re-review: findings addressed"),
             created_at=posted_at + 100)
    approve_id = gh.next_id
    _open_r1(queue, gh, now=posted_at + 200)
    # ChatGPT's answer to r1's request, in the live format of c6960702246.
    gh.reply(*_thread(carrier), "\n".join([
        f"{chatgpt.DISPOSITION_PREFIX} task={R1} sha={SHA}",
        "QUEUE_MISS / SAME_SHA_DUPLICATE_REQUEST — no new technical verdict.",
        "",
        f"Canonical disposition for r1: DUPLICATE_OF task={R0}, result "
        f"https://github.com/{REPO}/pull/{PR}#issuecomment-{approve_id}. This is not a new "
        "[CHATGPT][CREW-REVIEW] verdict.",
    ]), created_at=posted_at + 250)
    disposition_id = gh.next_id

    outcomes, submitted = _reconcile_r1(queue, gh, now=posted_at + 300)
    assert [o.action for o in outcomes] == ["review_completed"]
    assert submitted[0][1].verdict == "approve"
    assert queue.get_task(R1).context["chatgpt_reply_comment_id"] == approve_id
    event, = _adopted_events(queue)
    assert event["comment_id"] == approve_id
    assert event["via"] == "duplicate_of_disposition"
    assert event["disposition_comment_id"] == disposition_id


def test_disposition_pointing_at_an_ineligible_sibling_adopts_nothing(queue, gh, notices,
                                                                      carrier):
    posted_at = _close_r0_request_changes(queue, gh, carrier)
    _open_r1(queue, gh, now=posted_at + 200)
    gh.reply(*_thread(carrier), "\n".join([
        f"{chatgpt.DISPOSITION_PREFIX} task={R1} sha={SHA}",
        f"DUPLICATE_OF task={R0}, result https://github.com/{REPO}/pull/{PR}#issuecomment-1",
    ]), created_at=posted_at + 250)
    # r0's only reply is the request_changes that ended it: not newer than its result.
    outcomes, submitted = _reconcile_r1(queue, gh, now=posted_at + 300)
    assert [o.action for o in outcomes] == ["still_waiting"]
    assert submitted == [] and _adopted_events(queue) == []
    assert queue.get_task(R1).status == "in_progress"


# --- fail-closed --------------------------------------------------------------

@pytest.mark.parametrize("case", ["older_than_sibling_result", "different_sha",
                                  "not_a_terminal_sibling", "garbled_verdict"])
def test_sibling_reply_is_not_adopted_when_it_fails_a_check(queue, gh, notices, carrier, case):
    posted_at = _close_r0_request_changes(queue, gh, carrier)
    if case == "older_than_sibling_result":
        gh.reply(*_thread(carrier), _reply(task_id=R0, verdict="VERDICT: approve", text=""),
                 created_at=posted_at - 1)
    elif case == "different_sha":
        gh.reply(*_thread(carrier), _reply(task_id=R0, sha=OTHER_SHA, verdict="VERDICT: approve",
                                            text=""), created_at=posted_at + 100)
    elif case == "not_a_terminal_sibling":
        gh.reply(*_thread(carrier), _reply(task_id="review-other-r0", verdict="VERDICT: approve",
                                            text=""), created_at=posted_at + 100)
    else:
        gh.reply(*_thread(carrier), _reply(task_id=R0, verdict="VERDICT: approve\nVERDICT: approve",
                                            text=""), created_at=posted_at + 100)
    _open_r1(queue, gh, now=posted_at + 200)

    outcomes, submitted = _reconcile_r1(queue, gh, now=posted_at + 300)
    assert [o.action for o in outcomes] == ["still_waiting"]
    assert submitted == [] and _adopted_events(queue) == []
    assert queue.get_task(R1).status == "in_progress"
    assert notices == []  # a sibling's reply never sends this row to a human


def test_sibling_reply_on_a_different_pr_is_not_adopted(queue, gh, notices, monkeypatch):
    # The shared intake thread is where a reply for another PR can be seen at all.
    monkeypatch.setenv(chatgpt._ENV_CARRIER, "intake")
    monkeypatch.setenv(chatgpt._ENV_INTAKE, "owner/intake#7")
    posted_at = _close_r0_request_changes(queue, gh, "intake")  # r0 is pinned to PR 1000
    gh.reply("owner/intake", 7, _reply(task_id=R0, verdict="VERDICT: approve", text=""),
             created_at=posted_at + 100)
    _open_r1(queue, gh, now=posted_at + 200, pr_number=OTHER_PR)  # same lineage, other PR

    outcomes, submitted = _reconcile_r1(queue, gh, now=posted_at + 300)
    assert [o.action for o in outcomes] == ["still_waiting"]
    assert submitted == [] and _adopted_events(queue) == []


def test_sibling_reply_superseded_by_a_later_terminal_review_is_not_adopted(queue, gh, notices,
                                                                          carrier):
    """Fix round 1 (review of PR #1069): r0 rc at t, approve tagged r0 at t+100, r1
    ends request_changes on its own reply at t+300 -- the standing review is now r1.
    An open r2 must not take the t+100 approve over r1's newer findings."""
    posted_at = _close_r0_request_changes(queue, gh, carrier)
    gh.reply(*_thread(carrier), _reply(task_id=R0, verdict="VERDICT: approve",
                                        text="re-review: findings addressed"),
             created_at=posted_at + 100)
    stale_approve_id = gh.next_id
    _open_r1(queue, gh, now=posted_at + 200)
    gh.reply(*_thread(carrier), _reply(task_id=R1, text=FINDING), created_at=posted_at + 300)
    outcomes, _ = _reconcile_r1(queue, gh, now=posted_at + 310)
    assert [o.action for o in outcomes] == ["review_completed"]
    assert queue.get_task(R1).verdict == "request_changes"
    _pin_result_posted_at(queue, R1, posted_at + 300)

    _open_review(queue, gh, R2, R1, now=posted_at + 400)
    outcomes, submitted = _reconcile(queue, gh, R2, now=posted_at + 500)
    assert [o.action for o in outcomes] == ["still_waiting"]
    assert submitted == [] and _adopted_events(queue, R2) == []
    assert queue.get_task(R2).status == "in_progress"
    assert notices == []

    # A reply newer than the standing review is still adopted, even when its
    # header names the older sibling: the bound is the standing result, not
    # the tagged one.
    gh.reply(*_thread(carrier), _reply(task_id=R0, verdict="VERDICT: approve",
                                        text="re-review: r1 findings addressed"),
             created_at=posted_at + 450)
    fresh_approve_id = gh.next_id
    outcomes, submitted = _reconcile(queue, gh, R2,
                                     now=posted_at + 500 + chatgpt.poll_seconds())  # next poll
    assert [o.action for o in outcomes] == ["review_completed"]
    assert submitted[0][1].verdict == "approve"
    assert queue.get_task(R2).context["chatgpt_reply_comment_id"] == fresh_approve_id
    assert fresh_approve_id != stale_approve_id
    event, = _adopted_events(queue, R2)
    assert event["comment_id"] == fresh_approve_id and event["sibling_task_id"] == R0


def test_a_reply_already_adopted_by_a_sibling_is_not_adopted_again(queue, gh, notices, carrier):
    """Fix round 1 (review of PR #1069): r1 adopted the r0-tagged approve; a later
    open r2 must not consume the same comment a second time. ``result_posted_at``
    is left on the real clock here, so only the consumed-comment check can stop it."""
    posted_at = _close_r0_request_changes(queue, gh, carrier)
    gh.reply(*_thread(carrier), _reply(task_id=R0, verdict="VERDICT: approve",
                                        text="re-review: findings addressed"),
             created_at=posted_at + 100)
    approve_id = gh.next_id
    _open_r1(queue, gh, now=posted_at + 200)
    outcomes, _ = _reconcile_r1(queue, gh, now=posted_at + 300)
    assert [o.action for o in outcomes] == ["review_completed"]
    assert queue.get_task(R1).context["chatgpt_reply_comment_id"] == approve_id
    assert queue.get_exec_state(R1)["result_posted_at"] < posted_at + 100  # real clock

    _open_review(queue, gh, R2, R1, now=posted_at + 400)
    outcomes, submitted = _reconcile(queue, gh, R2, now=posted_at + 500)
    assert [o.action for o in outcomes] == ["still_waiting"]
    assert submitted == [] and _adopted_events(queue, R2) == []
    assert queue.get_task(R2).status == "in_progress"
    # r1 keeps the adoption it made; nothing was replayed or moved.
    assert queue.get_task(R1).verdict == "approve"
    assert len(_adopted_events(queue, R1)) == 1
    assert notices == []


def test_sibling_reply_after_the_deadline_still_times_out(queue, gh, notices, carrier):
    posted_at = _close_r0_request_changes(queue, gh, carrier)
    _open_r1(queue, gh, now=posted_at + 200)
    deadline = posted_at + 200 + chatgpt.timeout_seconds()
    gh.reply(*_thread(carrier), _reply(task_id=R0, verdict="VERDICT: approve", text=""),
             created_at=deadline + 1)
    outcomes, submitted = _reconcile_r1(queue, gh, now=deadline + 5)
    assert [o.action for o in outcomes] == ["timed_out"]
    assert submitted == [] and _adopted_events(queue) == []
    assert queue.get_task(R1).status == "timed_out"


def test_own_reply_wins_over_a_sibling_reply(queue, gh, notices, carrier):
    posted_at = _close_r0_request_changes(queue, gh, carrier)
    gh.reply(*_thread(carrier), _reply(task_id=R0, verdict="VERDICT: approve", text=""),
             created_at=posted_at + 100)
    _open_r1(queue, gh, now=posted_at + 200)
    gh.reply(*_thread(carrier), _reply(task_id=R1, text=FINDING), created_at=posted_at + 250)
    own_id = gh.next_id
    outcomes, submitted = _reconcile_r1(queue, gh, now=posted_at + 300)
    assert [o.action for o in outcomes] == ["review_completed"]
    assert submitted[0][1].verdict == "request_changes"
    assert queue.get_task(R1).context["chatgpt_reply_comment_id"] == own_id
    assert _adopted_events(queue) == []


def test_one_reply_does_not_end_two_rows(queue, gh, notices, carrier):
    """r0 still open when its reply lands: r0 takes it, r1 does not adopt it."""
    _enqueue(queue, task_id=R0)
    assert _dispatch(queue, gh).action == "dispatched"
    _open_r1(queue, gh, now=time.time())
    gh.reply(*_thread(carrier), _reply(task_id=R0, verdict="VERDICT: approve", text=""))
    submit, submitted = _submit_into(queue)
    outcomes = chatgpt.reconcile_chatgpt_reviews(queue, gh=gh, submit_review_result_fn=submit)
    by_task = {o.task_id: o.action for o in outcomes}
    assert by_task == {R0: "review_completed", R1: "still_waiting"}
    assert [tid for tid, _ in submitted] == [R0]
    assert _adopted_events(queue) == []


def test_held_adoption_keeps_waiting_and_records_no_event(queue, gh, notices, carrier):
    posted_at = _close_r0_request_changes(queue, gh, carrier)
    gh.reply(*_thread(carrier), _reply(task_id=R0, verdict="VERDICT: approve", text=""),
             created_at=posted_at + 100)
    _open_r1(queue, gh, now=posted_at + 200)
    outcomes = chatgpt.reconcile_chatgpt_reviews(
        queue, gh=gh, now=posted_at + 300,
        submit_review_result_fn=lambda tid, result, *, before_commit: {"held": "no_artifact"})
    r1, = [o for o in outcomes if o.task_id == R1]
    assert r1.action == "still_waiting" and "held" in r1.detail
    assert queue.get_task(R1).status == "in_progress"
    assert "chatgpt_reply_comment_id" not in queue.get_task_context(R1)
    assert _adopted_events(queue) == []


def test_record_exec_event_appends_to_the_task_history(queue):
    queue.enqueue(TaskRequest(task_id="t1", task_type="implement", description="x"))
    queue.record_exec_event("t1", "sibling_reply_adopted", at=123.0, comment_id=7, via="x",
                            disposition_comment_id=None)
    event, = [e for e in queue.get_exec_state("t1")["events"] if e["event"] == "sibling_reply_adopted"]
    assert event["at"] == 123.0 and event["comment_id"] == 7 and event["via"] == "x"
    assert "disposition_comment_id" not in event  # None fields are dropped, as elsewhere


@pytest.mark.parametrize("sibling, with_url", [(False, True), (True, True), (False, False)])
def test_accepted_reply_source_reaches_synchronous_fix(
        queue, gh, notices, monkeypatch, sibling, with_url):
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from agent_crew import server

    monkeypatch.setenv(chatgpt._ENV_CARRIER, "pr")
    monkeypatch.setattr(chatgpt, "GhClient", lambda: gh)
    monkeypatch.setattr(server, "review_publication_decision",
                        lambda *_a, **_kw: SimpleNamespace(publish=True))
    monkeypatch.setattr("agent_crew.github.post_review_comment", lambda **kw: True)
    task_id = R1 if sibling else R0
    if sibling:
        posted = _close_r0_request_changes(queue, gh, "pr")
        _open_r1(queue, gh, now=posted + 1)
    else:
        _enqueue(queue)
        assert _dispatch(queue, gh).action == "dispatched"
    ctx = queue.get_task_context(task_id)
    assert "chatgpt_reply_comment_id" not in ctx
    finding = FINDING + "\n" + "detail  " * 350 + "\n  distinctive tail Ω"
    gh.reply(REPO, PR, _reply(task_id=R0, text=finding), created_at=time.time() + 5)
    reply = gh.threads[REPO, PR][-1]
    url = f"https://github.com/{REPO}/pull/{PR}#issuecomment-{reply['id']}"
    if with_url:
        reply["html_url"] = url
    source = url if with_url else reply["id"]
    cascade = server._pipeline_auto_enqueue_fix
    fixes = []

    def enqueue(q, tid, **kwargs):
        fix_id = cascade(q, tid, head_sha_fn=lambda _: SHA,
                         pr_state_fn=lambda _: "open", **kwargs)
        fixes.append(fix_id)
        return fix_id

    monkeypatch.setattr(server, "_pipeline_auto_enqueue_fix", enqueue)
    app = server.create_app(db_path=queue._db_path, project="agent_crew",
                            watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app):
        app.state.watchdog_tick(time.time())
        app.state.watchdog_tick(time.time())
    assert queue.get_result(task_id).findings == [finding]
    fix_id, = fixes
    fix = queue.get_task(fix_id)
    assert fix.context["review_findings"] == [finding]
    for text in (fix.description, server._format_task_message(fix, 8105)):
        assert f"Source request: {ctx['chatgpt_request_url']}" in text
        assert f"Reviewed head: {SHA}" in text
        assert finding.encode() in text.encode()
        assert f"Review reply: {source}" in text
    assert queue.get_task_context(task_id)["chatgpt_reply_comment_id"] == reply["id"]


def test_rolled_back_sibling_verdict_leaves_no_source(queue, gh, notices, carrier):
    posted = _close_r0_request_changes(queue, gh, carrier)
    _open_r1(queue, gh, now=posted + 1)
    gh.reply(*_thread(carrier), _reply(task_id=R0), created_at=posted + 5)

    def submit(tid, result, *, before_commit):
        def rollback(conn, gate, at):
            before_commit(conn, gate, at)
            raise RuntimeError("forced rollback")

        queue.submit_result(tid, result, before_commit=rollback)

    outcome, = chatgpt.reconcile_chatgpt_reviews(
        queue, gh=gh, now=posted + 10, submit_review_result_fn=submit)
    assert outcome.action == "needs_human"
    ctx = queue.get_task_context(R1)
    assert "RuntimeError" in ctx["chatgpt_end_reason"]
    assert "chatgpt_reply_comment_id" not in ctx
    assert "chatgpt_sibling_reply_adopted" not in ctx
    assert _adopted_events(queue) == []
    assert queue.get_task(f"fix-{R1}-r1") is None


@pytest.mark.parametrize("case", [
    "deleted", "edited", "reply_rid", "pointer_rid", "pointer_edited", "pointer_unknown",
    "pointer_late", "pointer_author", "pointer_id", "pointer_thread", "cycle", "missing",
    "conflict", "changed_edge", "scope", "unknown", "issue", "path", "anchors", "kind",
    "design", "base", "repo", "artifact_scope", "branch_scope",
])
def test_ineligible_sibling_cannot_supply_a_verdict(queue, gh, notices, monkeypatch, case):
    monkeypatch.setenv(chatgpt._ENV_CARRIER, "intake")
    monkeypatch.setenv(chatgpt._ENV_INTAKE, "owner/intake#7")
    at = _close_r0_request_changes(queue, gh, "intake")
    thread = _thread("intake")
    gh.reply(*thread, _reply(R0, verdict="VERDICT: approve"), created_at=at + 100)
    original, _, reply = gh.comments(*thread)
    if case == "base":
        pull = gh.pull
        gh.pull = lambda *args: dict(pull(*args), base={"sha": OTHER_SHA})
    changes = {
        "scope": dict(description="Re-review only the merge-main delta; T52 replaces T46."),
        "unknown": dict(description="Unspecified review"),
        "branch_scope": dict(description="Review branch 'agent/chatgpt' delta only for task impl-1000."),
        "issue": dict(issue_number=2000), "path": dict(artifact_path="doc.md"),
        "anchors": dict(scope_anchors=["x"]), "kind": dict(artifact_kind="design"),
        "design": dict(design_binding={"kind": "pr", "artifact_path": "x"}),
        "artifact_scope": dict(artifact_scope="narrow"), "repo": dict(repo="owner/other"),
    }
    _open_review(queue, gh, R1, R0, now=at + 200, **changes.get(case, {}))
    source, current = (queue.review_request_state(t, SHA)[1] for t in (R0, R1))
    assert source["rid"] != current["rid"]
    if case in changes or case == "base":
        assert source["semantic_scope"] != current["semantic_scope"]
    if case == "deleted":
        gh.threads[thread].remove(original)
    elif case == "edited":
        original["body"] += " changed"
    elif case == "reply_rid":
        reply["body"] = reply["body"].replace(source["rid"], current["rid"])
    elif case.startswith("pointer"):
        gh.reply(*thread, f"{chatgpt.DISPOSITION_PREFIX} task={R1} sha={SHA}\nDUPLICATE_OF task={R0}",
                 created_at=at + 250)
        pointer = gh.comments(*thread)[-1]
        pointer.update({
            "pointer_rid": dict(body=pointer["body"].replace(current["rid"], source["rid"])),
            "pointer_edited": dict(updated_at=original["created_at"]),
            "pointer_unknown": dict(updated_at=None),
            "pointer_late": dict(created_at="2099-01-01T00:00:00Z", updated_at="2099-01-01T00:00:00Z"),
            "pointer_author": dict(user="other"), "pointer_id": dict(id=1),
            "pointer_thread": dict(issue_url="https://api.github.com/repos/owner/other/issues/7"),
        }[case])
    elif case == "cycle":
        queue.patch_context("impl-1000", {"prev_task_id": R1})
    elif case == "missing":
        queue.patch_context(R0, {"parent_task_id": "missing"})
    elif case == "conflict":
        queue.enqueue(TaskRequest(task_id="other", task_type="implement", description="Other",
                                  project="agent_crew", context={"repo": REPO}))
        queue.patch_context(R1, {"lineage_root_task_id": "other"})
    elif case == "changed_edge":
        queue.patch_context(R1, {"prev_task_id": "impl-1000"})
    outcomes, submitted = _reconcile_r1(queue, gh, now=at + 300)
    assert [o.action for o in outcomes] == ["still_waiting"]
    assert not submitted and not _adopted_events(queue)
    gh.reply(*thread, _reply(R1, verdict="VERDICT: approve"), created_at=at + 350)
    outcomes, submitted = _reconcile_r1(queue, gh, now=at + 650)
    assert [o.action for o in outcomes] == ["review_completed"] and len(submitted) == 1


def test_concurrent_consumers_serialize_at_result_commit(queue, gh, notices, carrier):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    at = _close_r0_request_changes(queue, gh, carrier)
    gh.reply(*_thread(carrier), _reply(R0, verdict="VERDICT: approve"), created_at=at + 100)
    comment = gh.next_id
    _open_r1(queue, gh, now=at + 200)
    _open_review(queue, gh, R2, R0, now=at + 210)
    ready = Barrier(2, timeout=10)

    def submit(task_id, result, **kwargs):
        ready.wait()
        return queue.submit_result(task_id, result, **kwargs)

    def consume(name):
        return chatgpt.reconcile_chatgpt_review(queue, queue.get_task(name), gh=gh,
                                                now=at + 300, submit_review_result_fn=submit)

    with ThreadPoolExecutor(2) as pool:
        outcomes = list(pool.map(consume, [R1, R2]))
    assert sorted(o.action for o in outcomes) == ["review_completed", "still_waiting"]
    assert sorted(queue.get_task(t).status for t in (R1, R2)) == ["completed", "in_progress"]
    events = [e for t in (R1, R2) for e in queue.get_exec_state(t)["events"]
              if e["event"] == chatgpt.REVIEW_REPLY_ACCEPTED_EVENT]
    assert [e["reply_comment_id"] for e in events] == [comment]
    assert len(_adopted_events(queue, R1) + _adopted_events(queue, R2)) == 1


@pytest.mark.parametrize("case", ["quarantined", "text_clock", "blob_clock"])
def test_untrusted_sibling_row_after_freeze_adopts_nothing(queue, gh, notices, carrier, case):
    """#1261 c7785583182: a sibling that became unreadable (legacy migration) or whose
    result clock is not a number after r1 froze its request is never adopted from,
    and reconciling it does not raise."""
    import sqlite3
    from tests.unit.test_issue_1261_specific_review_request import _quarantine

    posted_at = _close_r0_request_changes(queue, gh, carrier)
    gh.reply(*_thread(carrier), _reply(task_id=R0, verdict="VERDICT: approve", text="ok"),
             created_at=posted_at + 100)
    _open_r1(queue, gh, now=posted_at + 200)
    if case == "quarantined":
        _quarantine(queue._db_path, R0, "[42]")
    else:
        with sqlite3.connect(queue._db_path) as conn:
            conn.execute("UPDATE tasks SET result_posted_at=? WHERE task_id=?",
                         ("invalid" if case == "text_clock" else b"\x00", R0))
    outcomes, submitted = _reconcile_r1(queue, gh, now=posted_at + 300)
    assert [o.action for o in outcomes] == ["still_waiting"]
    assert submitted == [] and _adopted_events(queue) == []
    assert queue.get_task(R1).status == "in_progress"
