"""#1008 + alfred#405 RCA4: a ChatGPT review request carries the review's own
scope — the fix round under review and a coordinator's scope — not only the
lineage root's acceptance and the PR body's (possibly stale) suite counts."""

from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3
import threading

import pytest
from fastapi.testclient import TestClient

from agent_crew import chatgpt_review as chatgpt
from agent_crew.cea.engine import EngineConfig
from agent_crew.protocol import RESULT_COMMIT_CONTEXT_KEY, TaskRequest, TaskResult
from agent_crew.queue import LateResultRejected, TaskQueue
from agent_crew.server import create_app
from tests.unit.test_issue_1000_chatgpt_reviewer import FakeGh
from tests.unit.test_sev0_cea_s2c_writer_callsites import ADVISORY, WIRED, admitted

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


def _finish(queue, task_id, summary, agent="claude", commit=HEAD, dispatches=1, lease_owner=None):
    claim = queue.dequeue(agent=agent, role="implementer", skip_task_ids={"impl-1008"})
    assert claim.task_id == task_id
    for _ in range(dispatches):
        queue.record_dispatch(task_id, channel="tmux", agent=agent, target="%1",
                              lease_owner=lease_owner)
    queue.submit_result(task_id, TaskResult(task_id=task_id, status="completed",
                                            summary=summary, commit=commit, branch="agent/x",
                                            pr_number=PR))
    if commit:  # as the server's result route stores it (server.py: RESULT_COMMIT_CONTEXT_KEY)
        queue.patch_context(task_id, {RESULT_COMMIT_CONTEXT_KEY: commit})


def _body(queue, task_id):
    task = queue.get_task(task_id)
    return chatgpt._request_body(queue, task, REPO, PR, HEAD, PULL, FILES,
                                 dict(repo=REPO, number=PR), FakeGh().login, 1000.0)["body"]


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
        # each fix reports the commit its successor review is pinned to
        _finish(queue, fix, f"fix {n}: tests/unit/test_fix.py 12 passed", commit=shas[n - 1],
                lease_owner="pane:%1")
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
    assert f"- task: {fix}\n" in correction
    assert "- recorded dispatch: attempt 1, agent claude" in correction
    assert "- result-producing attempt/agent: attempt 1, agent claude" in correction
    assert f"- result: status completed, commit {HEAD}" in correction
    assert "- evidence binding: bound: the completed result reports the current head" in correction
    assert "(verbatim; bound to the current head)" in correction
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
    assert f"- task: {latest}\n" in body
    assert "fix 2: tests/unit/test_fix.py 12 passed" in body
    assert "fix 1:" not in body
    assert "- task: fix-review-impl-1008-r0-r1\n" not in body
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
    """The #1011 re-post reuses the exact dispatch body."""
    review = _chain(queue, 1)
    # r0 is still pending in this fixture; only the successor is ChatGPT's to claim.
    queue.patch_context("review-impl-1008-r0", {"agent_override": "codex"})
    gh = FakeGh()
    gh.now = 1000.0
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
    # Change both the root reached through stored ancestry and the correction
    # evidence. Neither the reminder nor the direct reply may use a new body.
    _add(queue, "other-root", "implement", "Different acceptance")
    queue.patch_context("review-impl-1008-r0", {"prev_task_id": "other-root", "reviewed_sha": OLDER})
    gh.pull = lambda *_: dict(PULL, body="5000 passed")
    chatgpt.reconcile_chatgpt_reviews(queue, gh=gh, now=2000.0,  # type: ignore[arg-type]
                                      submit_review_result_fn=lambda *a, **_kw: pytest.fail("no reply"))
    assert len(gh.posted) == 2
    (_, _, dispatched), (_, _, reposted) = gh.posted
    assert reposted == dispatched == queue.review_request_state(review, HEAD)[1]["body"]
    assert "## This correction" in dispatched
    assert f"Reviewer lease id: chatgpt:{review} (attempt 1)" in dispatched
    assert "result-producing attempt/agent: attempt 1, agent claude" in dispatched
    assert ROOT_SPEC in reposted and f"previous reviewed sha: {OLD}" in reposted
    gh.reply(REPO, PR, chatgpt.reply_header(review, HEAD) + "\nVERDICT: approve", created_at=2100)
    result, = chatgpt.reconcile_chatgpt_reviews(queue, gh=gh, now=2400,
                                                submit_review_result_fn=queue.submit_result)
    assert result.action == "review_completed"
    assert queue.get_task(review).verdict == "approve"


# Review of PR #1208 (P1): the correction's result is evidence for the request's
# head only when it reports that head; the producing attempt is never inferred.

def _one_fix(queue, **finish):
    _add(queue, "impl-1008", "implement", ROOT_SPEC)
    _auto_review(queue, "review-impl-1008-r0", "impl-1008", OLD, "impl-1008")
    fix = "fix-review-impl-1008-r0-r1"
    _add(queue, fix, "implement", "Fix per review-impl-1008-r0",
         prev_task_id="review-impl-1008-r0", fix_round=1, implementer_agent="claude",
         agent_override="claude")
    if finish:
        _finish(queue, fix, "fix 1: 11 passed", **finish)
    _auto_review(queue, "review-fix-r1", fix, HEAD, fix, fix_round=1)
    return _body(queue, "review-fix-r1")


def _correction(body):
    return body.split("## This correction\n", 1)[1].split("\n## Root acceptance", 1)[0]


def test_result_for_another_commit_is_marked_historical(queue):
    correction = _correction(_one_fix(queue, commit=OLD))
    assert f"- result: status completed, commit {OLD}" in correction
    assert (f"- evidence binding: UNBOUND: the result reports {OLD}, not the current head "
            f"{HEAD}; it is historical evidence only") in correction
    assert "historical/UNBOUND, not evidence for the current head)\nfix 1: 11 passed" in correction
    assert "bound to the current head" not in correction


def test_result_without_commit_is_unbound(queue):
    correction = _correction(_one_fix(queue, commit=""))
    assert "commit (none reported)" in correction
    assert f"UNBOUND: the result reports no commit; it is not evidence for {HEAD}" in correction
    assert "historical/UNBOUND" in correction and "fix 1: 11 passed" in correction


def test_no_result_is_unknown(queue):
    correction = _correction(_one_fix(queue))
    assert "- evidence binding: UNKNOWN: no result recorded for this task" in correction
    assert "(no result summary recorded)" in correction


def test_missing_dispatch_identity_is_not_filled_from_context(queue):
    correction = _correction(_one_fix(queue, commit=HEAD, dispatches=0))
    assert "- recorded dispatch: attempt UNKNOWN, agent UNKNOWN" in correction
    assert "- result-producing attempt/agent: UNKNOWN" in correction
    assert "claude" not in correction  # agent_override / implementer_agent are requests


def test_redispatch_reports_the_recorded_attempt_not_the_producer(queue):
    correction = _correction(_one_fix(queue, commit=OLD, dispatches=2))
    assert "- recorded dispatch: attempt 2, agent claude" in correction
    assert "- result-producing attempt/agent: UNKNOWN" in correction
    assert "UNBOUND" in correction


def test_repost_of_an_unbound_correction_keeps_the_label(queue, monkeypatch):
    _one_fix(queue, commit=OLD)
    queue.patch_context("review-impl-1008-r0", {"agent_override": "codex"})
    gh = FakeGh()
    gh.now = 1000.0
    gh.pull = lambda repo, number: dict(PULL)
    gh.pull_files = lambda repo, number: list(FILES)
    monkeypatch.setenv(chatgpt._ENV_CARRIER, "pr")
    monkeypatch.setenv(chatgpt._ENV_REPOST_S, "1000")
    monkeypatch.setenv(chatgpt._ENV_TIMEOUT_S, "5000")
    monkeypatch.setattr("agent_crew.server.coordinator_notice_once", lambda *a, **kw: None)
    outcome = chatgpt.dispatch_chatgpt_review(
        queue, role_to_agent={"implementer": "claude", "reviewer": "chatgpt",
                              "tester": "script"}, gh=gh, now=1000.0)  # type: ignore[arg-type]
    assert outcome.action == "dispatched", outcome
    gh.pull = lambda *_: dict(PULL, body="5000 passed")
    chatgpt.reconcile_chatgpt_reviews(queue, gh=gh, now=2000.0,  # type: ignore[arg-type]
                                      submit_review_result_fn=lambda *a, **_kw: pytest.fail("no reply"))
    (_, _, dispatched), (_, _, reposted) = gh.posted
    assert reposted == dispatched == queue.review_request_state("review-fix-r1", HEAD)[1]["body"]
    assert f"UNBOUND: the result reports {OLD}" in reposted


# #1348: pin the producer to the accepted claim, independently of the requested
# implementer, current dispatch snapshot and reviewer lease.
FIX = "fix-review-impl-1008-r0-r1"


def _claim_fix(queue, *, leased=True):
    _one_fix(queue)
    assert queue.dequeue(agent="claude", role="implementer", claim_source="dispatcher",
                         skip_task_ids={"impl-1008"}).task_id == FIX
    nonce = queue.record_dispatch(FIX, channel="codex_exec", agent="codex", target="pid:17",
                                  lease_owner="codex:pid:17" if leased else None)
    assert nonce and queue.start_execution(FIX, nonce)["go"]
    return nonce


def _completed_fix():
    return TaskResult(task_id=FIX, status="completed", summary="correction", commit=HEAD,
                      branch="agent/x", pr_number=PR)


def test_result_binds_presented_claim_even_after_redispatch(queue):
    nonce = _claim_fix(queue)
    queue.requeue(FIX)
    assert queue.dequeue(agent="claude", role="implementer",
                         skip_task_ids={"impl-1008"}).task_id == FIX
    queue.record_dispatch(FIX, channel="claude_p", agent="claude", target="pid:18",
                          lease_owner="claude:pid:18")
    # CEA off accepts the earlier worker's POST. Never credit the newer lease.
    queue.submit_result(FIX, _completed_fix(), nonce=nonce, presenter="claude", worker_entry=True)
    correction = _correction(_body(queue, "review-fix-r1"))
    assert "recorded dispatch: attempt 2, agent claude" in correction
    assert "result-producing attempt/agent: attempt 1, agent codex" in correction
    assert "evidence binding: bound:" in correction
    assert nonce not in correction and nonce not in queue.outbox_get(FIX)["result_json"]


def _reserve_codex(queue):
    assert queue.dequeue(agent="claude", role="implementer", claim_source="dispatcher",
                         skip_task_ids={"impl-1008"}).task_id == FIX
    return queue.record_dispatch(FIX, channel="codex_exec", agent="codex",
                                 reserve_target=True)


def _dispatch_claude(queue):
    assert queue.dequeue(agent="claude", role="implementer", claim_source="dispatcher",
                         skip_task_ids={"impl-1008"}).task_id == FIX
    return queue.record_dispatch(FIX, channel="claude_p", agent="claude", target="pid:18",
                                 lease_owner="claude:pid:18")


@pytest.mark.parametrize("window", ["reserved", "unspawned_requeue", "spawned"])
def test_nonce_free_result_cannot_identify_redispatched_worker(queue, window):
    _one_fix(queue)
    first = _dispatch_claude(queue)
    assert first and queue.start_execution(FIX, first)["nonce_spent"]
    queue.requeue(FIX)
    reservation = _reserve_codex(queue)
    if window == "unspawned_requeue":
        assert queue.requeue_dispatcher_claim(FIX, reason="patch_context_locked")
    elif window == "spawned":
        queue.bind_dispatch_target(FIX, reservation=reservation, target="pid:19", lease_owner="codex:pid:19")
    queue.submit_result(FIX, _completed_fix(), worker_entry=True)
    correction = _correction(_body(queue, "review-fix-r1"))
    assert "recorded dispatch: attempt 2, agent codex" in correction
    assert "result-producing attempt/agent: UNKNOWN" in correction


@pytest.mark.parametrize("window", ["reserved", "unspawned_requeue", "spawned", "recover"])
def test_first_reservation_requires_handoff(queue, window):
    _one_fix(queue)
    reservation = _reserve_codex(queue)
    if window in ("spawned", "recover"):
        queue.bind_dispatch_target(FIX, reservation=reservation, target="pid:19", lease_owner="codex:pid:19")
    if window in ("unspawned_requeue", "recover"):
        assert queue.requeue_dispatcher_claim(FIX)
    queue.submit_result(FIX, _completed_fix(), worker_entry=True,
                        nonce=reservation.nonce if window == "reserved" else None)
    stored = queue.get_result(FIX)
    expected = {"spawned": ("1", "codex"), "recover": ("recovered", "codex")}
    assert (stored.producer_attempt, stored.producer_agent) == expected.get(window, (None, None))


def _two_started_workers(tmp_db):
    # Allow two dispatches on one receipt, then handle both late starts
    # and results with CEA off. Off-only admission has a one-attempt budget.
    queue = TaskQueue(tmp_db, cea_config=EngineConfig(**ADVISORY, default_max_attempts=2),
                      cea_providers=dict(WIRED))
    _add(queue, FIX, "implement", "fix", **admitted({"agent_override": "claude"}))
    first = _dispatch_claude(queue)
    queue.requeue(FIX)
    reservation = _reserve_codex(queue)
    second = reservation.nonce
    queue.bind_dispatch_target(FIX, reservation=reservation, target="pid:19", lease_owner="codex:pid:19")
    queue = TaskQueue(tmp_db, cea_config=EngineConfig(mode="off"))
    assert first and queue.start_execution(FIX, first)["nonce_spent"]
    assert second and queue.start_execution(FIX, second)["nonce_spent"]
    return queue, first, second


@pytest.mark.parametrize("changed_findings", [True, False])
def test_two_nonces_do_not_mix_results_and_producers(tmp_db, changed_findings):
    queue, first, second = _two_started_workers(tmp_db)
    queue.submit_result(FIX, _completed_fix(), nonce=first, worker_entry=True)
    assert queue.get_result(FIX).producer_attempt == "1"
    original = queue.outbox_get(FIX)
    replacement = _completed_fix()
    if changed_findings:
        replacement.findings = ["second worker"]
    with pytest.raises(LateResultRejected):
        queue.submit_result(FIX, replacement, nonce=second, worker_entry=True)
    stored = queue.get_result(FIX)
    assert stored.findings == []
    assert (stored.producer_attempt, stored.producer_agent) == ("1", "claude")
    assert queue.outbox_get(FIX) == original


def test_duplicate_recovered_result_keeps_original_binding(queue):
    nonce = _claim_fix(queue, leased=False)
    for _ in range(2):
        queue.submit_result(FIX, _completed_fix(), nonce=nonce, worker_entry=True)
    assert queue.get_result(FIX).producer_attempt == "recovered"


def test_nonce_free_revision_is_not_a_duplicate(queue):
    _claim_fix(queue)
    queue.submit_result(FIX, _completed_fix(), worker_entry=True)
    revision = _completed_fix()
    revision.findings = ["changed after completion"]
    with pytest.raises(LateResultRejected):
        queue.submit_result(FIX, revision, worker_entry=True)
    stored = queue.get_result(FIX)
    assert stored.findings == []
    assert (stored.producer_attempt, stored.producer_agent) == ("1", "codex")


@pytest.mark.parametrize("path", ["lease", "recover", "pid"])
def test_http_result_under_claim(queue, tmp_db, path):
    app = create_app(tmp_db, watchdog_disabled=True, anomaly_disabled=True, identity_required=False)
    with TestClient(app) as client:
        nonce = _claim_fix(queue, leased=path != "pid")
        queue.patch_context(FIX, {"coordinator_managed": True})
        if path == "recover":
            response = client.post(f"/tasks/{FIX}/recover?force=true")
            assert response.json()["recovered"], response.text
        payload = vars(_completed_fix())
        if path == "lease":
            payload["executor_binding"] = {"nonce": nonce, "presenter": "claude"}
        response = client.post(f"/tasks/{FIX}/result", json=payload)
        assert response.status_code == 200, response.text
    correction = _correction(_body(queue, "review-fix-r1"))
    attempt = "1" if path == "lease" else "recovered"
    assert f"result-producing attempt/agent: attempt {attempt}, agent codex" in correction
    assert "evidence binding: bound:" in correction


def test_result_replay_preserves_producer(queue):
    _claim_fix(queue)
    queue.submit_result(FIX, _completed_fix())
    queue.submit_result(FIX, _completed_fix(), allow_review_replay=True)
    assert "result-producing attempt/agent: attempt 1, agent codex" in _body(queue, "review-fix-r1")


def test_old_row_stays_unknown_before_and_after_migration(queue, tmp_db):
    _claim_fix(queue)
    queue.submit_result(FIX, _completed_fix())
    queue.patch_context(FIX, {RESULT_COMMIT_CONTEXT_KEY: HEAD,
                              "result_producer_attempt": "1", "result_producer_agent": "claude"})
    # Recreate v12 with dispatch history, a consumed nonce and spoofed context.
    with sqlite3.connect(tmp_db) as conn:
        conn.execute("DROP TABLE result_acceptances")
        conn.execute("ALTER TABLE cascade_outbox DROP COLUMN acceptance_id")
        for column in ("result_producer_attempt", "result_producer_agent", "submitted_commit",
                       "dispatch_attempt_at_claim"):
            conn.execute(f"ALTER TABLE tasks DROP COLUMN {column}")
        conn.execute("ALTER TABLE dispatch_nonces DROP COLUMN dispatch_attempt")
        conn.execute("ALTER TABLE dispatch_nonces DROP COLUMN dispatch_agent")
    for read_only in (True, False, False):
        correction = _correction(_body(TaskQueue(tmp_db, read_only=read_only), "review-fix-r1"))
        assert "recorded dispatch: attempt 1, agent codex" in correction
        assert "evidence binding: bound:" in correction
        assert "result-producing attempt/agent: UNKNOWN (not recorded with the result)" in correction


def test_rejected_result_has_no_producer(queue):
    nonce = _claim_fix(queue)
    assert queue.cancel(FIX)
    with pytest.raises(LateResultRejected):
        queue.submit_result(FIX, _completed_fix(), nonce=nonce, worker_entry=True)
    state = queue.get_exec_state(FIX)
    assert state["result_producer_attempt"] is state["result_producer_agent"] is None


@pytest.mark.parametrize("new_claim", [True, False])
def test_unproven_claim_does_not_inherit_dispatch(queue, new_claim):
    _claim_fix(queue)
    if new_claim:
        queue.requeue(FIX)
        assert queue.dequeue(agent="claude", role="implementer",
                         skip_task_ids={"impl-1008"}).task_id == FIX
    queue.submit_result(FIX, _completed_fix(), nonce=None if new_claim else "invalid")
    assert "result-producing attempt/agent: UNKNOWN" in _body(queue, "review-fix-r1")


def _snapshot(queue):
    return (queue.get_result(FIX), queue.outbox_get(FIX), queue.get_exec_state(FIX))


def test_unbound_a_nonced_b_a_never_changes_the_winner(tmp_db):
    queue, _, second = _two_started_workers(tmp_db)
    queue.submit_result(FIX, _completed_fix(), worker_entry=True)
    before = _snapshot(queue)
    assert before[0].producer_agent is None
    other = _completed_fix()
    other.summary = "another worker"
    other.findings = ["new finding"]
    with pytest.raises(LateResultRejected):
        queue.submit_result(FIX, other, nonce=second, worker_entry=True)
    assert _snapshot(queue) == before
    queue.submit_result(FIX, _completed_fix(), worker_entry=True)
    assert _snapshot(queue) == before


def test_attributed_replay_is_read_only(queue):
    nonce = _claim_fix(queue)
    queue.submit_result(FIX, _completed_fix(), nonce=nonce, worker_entry=True)
    before = _snapshot(queue)
    queue.submit_result(FIX, _completed_fix(), nonce=nonce, worker_entry=True,
                        before_commit=lambda *_: pytest.fail("replay wrote a result"))
    assert _snapshot(queue) == before


def test_concurrent_acceptance_has_one_winner(queue, tmp_db):
    nonce = _claim_fix(queue)
    barrier = threading.Barrier(2)

    def accept(summary):
        result = _completed_fix()
        result.summary = summary
        barrier.wait(timeout=5)
        try:
            queue.submit_result(FIX, result, nonce=nonce, worker_entry=True)
        except LateResultRejected:
            return None
        return summary

    with ThreadPoolExecutor(max_workers=2) as pool:
        winner, = filter(None, pool.map(accept, ["one", "two"]))
    stored, outbox, _ = _snapshot(queue)
    assert stored.summary == winner == json.loads(outbox["result_json"])["summary"]
    with sqlite3.connect(tmp_db) as conn:
        assert conn.execute(
            "SELECT acceptance_id, dispatch_attempt, producer_agent FROM result_acceptances "
            "WHERE task_id=?", (FIX,)).fetchall() == [(outbox["acceptance_id"], 1, "codex")]


def test_pre_record_result_cannot_acquire_a_producer(queue, tmp_db):
    nonce = _claim_fix(queue)
    queue.submit_result(FIX, _completed_fix(), nonce=nonce)
    with sqlite3.connect(tmp_db) as conn:
        conn.execute("DROP TABLE result_acceptances")
        conn.execute("ALTER TABLE cascade_outbox DROP COLUMN acceptance_id")
    assert TaskQueue(tmp_db, read_only=True).get_result(FIX).producer_agent is None
    queue = TaskQueue(tmp_db)
    queue.submit_result(FIX, _completed_fix(), nonce=nonce)
    assert queue.get_result(FIX).producer_agent is None
    with sqlite3.connect(tmp_db) as conn:
        assert conn.execute("SELECT count(*) FROM result_acceptances").fetchone() == (0,)


def test_resubmission_rolls_back_and_preserves_stop_and_lease(queue, tmp_db):
    nonce = _claim_fix(queue)
    failure = TaskResult(FIX, "failed", "held")
    queue.submit_result(FIX, failure, nonce=nonce, issue_resubmission="grant",
                        cascade_owner="original")
    before = _snapshot(queue)
    with pytest.raises(LateResultRejected):
        queue.submit_result(FIX, _completed_fix(), nonce=nonce, resubmission_token="grant")
    assert _snapshot(queue) == before
    assert queue.outbox_mark_applied(FIX, "original")
    queue.set_stop_epoch(True)
    before = _snapshot(queue)

    def abort(*_):
        raise RuntimeError("abort correction")

    with pytest.raises(RuntimeError, match="abort correction"):
        queue.submit_result(FIX, _completed_fix(), nonce=nonce, resubmission_token="grant",
                            before_commit=abort)
    assert _snapshot(queue) == before
    queue.submit_result(FIX, _completed_fix(), nonce=nonce, resubmission_token="grant")
    after = _snapshot(queue)
    assert after[1]["state"] == "pending"
    assert json.loads(after[1]["result_json"])["commit"] == HEAD
    queue.submit_result(FIX, _completed_fix(), nonce=nonce)
    assert _snapshot(queue) == after
    with sqlite3.connect(tmp_db) as conn:
        assert conn.execute("SELECT count(*) FROM result_acceptances WHERE task_id=?",
                            (FIX,)).fetchone() == (2,)
