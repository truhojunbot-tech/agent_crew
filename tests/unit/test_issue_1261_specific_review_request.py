"""#1261: specific ChatGPT [REVIEW REQUEST] comments with Provenance (from tasks.db),
WHAT CHANGED (diff stat + verbatim acceptance), PRIOR FINDINGS (with answer slots),
CHECK LIST (CLASS-SWEEP & RT1..RT6), and ASK (one-pass + PASS condition)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

import pytest

from agent_crew import chatgpt_review as cr
from agent_crew import provenance as crew_provenance
from agent_crew.protocol import RESULT_COMMIT_CONTEXT_KEY, TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from tests.unit.test_issue_1000_chatgpt_reviewer import (
    BASE,
    PR,
    REPO,
    SHA,
    FakeGh,
    _dispatch,
    _reply,
)

SHA0 = "1" * 40
SHA1 = "2" * 40
SHA2 = "3" * 40
TS_CLAIM = 1797402000.0        # 2026-12-16T06:20:00Z
TS_DISPATCH = 1797402005.0     # 2026-12-16T06:20:05Z
TS_RESULT = 1797402600.0       # 2026-12-16T06:30:00Z
TS_UNMATCHED = 1797402682.0    # 2026-12-16T06:31:22Z (the #1300 06:31:22Z shape)
TS_REV_CLAIM = 1797402700.0    # 2026-12-16T06:31:40Z


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture
def queue(tmp_db):
    return TaskQueue(tmp_db)


@pytest.fixture
def notices(monkeypatch):
    seen = []
    monkeypatch.setattr(
        "agent_crew.server.coordinator_notice_once",
        lambda q, tid, kind, detail="", *a, **kw: seen.append((tid, kind, detail)),
    )
    return seen


@pytest.fixture
def pr_env(monkeypatch):
    monkeypatch.setenv(cr._ENV_CARRIER, "pr")
    monkeypatch.setenv(cr._ENV_TIMEOUT_S, "5000")
    monkeypatch.setenv(cr._ENV_REPOST_S, "1000")


def _insert_exec_event(db_path: str, task_id: str, event: str, at: float, **fields) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO task_exec_events (task_id, event, at, fields) VALUES (?, ?, ?, ?)",
            (task_id, event, at, json.dumps(fields)),
        )
        conn.commit()


def _set_task_exec_cols(db_path: str, task_id: str, **cols) -> None:
    assignments = ", ".join(f"{k}=?" for k in cols)
    with sqlite3.connect(db_path) as conn:
        conn.execute(f"UPDATE tasks SET {assignments} WHERE task_id=?", (*cols.values(), task_id))
        conn.commit()


def _section(body: str, heading_prefix: str, next_heading: str) -> str:
    start = body.index(heading_prefix)
    end = body.index(next_heading, start + len(heading_prefix))
    return body[start:end].rstrip("\n")


def _render(queue: TaskQueue, task_id: str, sha: str = SHA, files=None, pull_body: str = ""):
    task = queue.get_task(task_id)
    assert task is not None
    pull = {
        "base": {"sha": BASE},
        "head": {"sha": sha},
        "body": pull_body,
        "state": "open",
        "html_url": f"https://github.com/{REPO}/pull/{PR}",
    }
    return cr._request_body(
        queue,
        task,
        REPO,
        PR,
        sha,
        pull,
        files if files is not None else [{"filename": "src/a.py", "additions": 10, "deletions": 2}],
        {"repo": REPO, "number": PR},
        "truhojunbot-tech",
        TS_REV_CLAIM + 5,
    )


# ---------------------------------------------------------------------------
# Acceptance 1: Real 8114 succ-athena1300 shape with unmatched result event
# ---------------------------------------------------------------------------

def test_succ_athena1300_provenance_and_unmatched_result_event(queue):
    prod_id = "succ-athena1300-impl"
    rev_id = "review-succ-athena1300-r0"
    queue.enqueue(TaskRequest(
        task_id=prod_id,
        task_type="implement",
        description="Root spec for athena#1300",
        branch="agent/athena-1300",
        project="athena",
        context={"repo": REPO, "issue_number": 1300},
    ))
    queue.submit_result(
        prod_id,
        TaskResult(
            task_id=prod_id,
            status="completed",
            summary="Done\nCLASS-SWEEP: 2 callers checked\nRT1: pass — no drift",
            commit=SHA,
            branch="agent/athena-1300",
            pr_number=PR,
        ),
    )
    queue.patch_context(prod_id, {RESULT_COMMIT_CONTEXT_KEY: SHA})
    # Replace exec events with exact 8114 succ-athena1300 shape:
    # 1 claim + 1 dispatch + 1 matched result + 1 extra unmatched result at 06:31:22Z.
    with sqlite3.connect(queue._db_path) as conn:
        conn.execute("DELETE FROM task_exec_events WHERE task_id=?", (prod_id,))
        conn.commit()
    _insert_exec_event(
        queue._db_path, prod_id, "claimed", TS_CLAIM,
        role="implementer", agent="codex", via="dispatcher", build_commit="8114build1",
    )
    _insert_exec_event(
        queue._db_path, prod_id, "dispatched", TS_DISPATCH,
        channel="codex_exec", agent="codex", target="pid:9123", attempt=1,
    )
    _insert_exec_event(
        queue._db_path, prod_id, "result", TS_RESULT,
        status="completed", outcome="completed",
    )
    _insert_exec_event(
        queue._db_path, prod_id, "result", TS_UNMATCHED,
        status="completed", outcome="completed",
    )
    _set_task_exec_cols(
        queue._db_path, prod_id,
        claim_source="dispatcher", claimed_by_agent="codex", claimed_via="dispatcher",
        claim_build_commit="8114build1", dispatch_attempt=1, dispatch_channel="codex_exec",
        dispatched_at=TS_DISPATCH, result_posted_at=TS_UNMATCHED,
    )

    queue.enqueue(TaskRequest(
        task_id=rev_id,
        task_type="review",
        description=f"Review PR #{PR} for task {prod_id}.",
        branch="agent/athena-1300",
        project="athena",
        context={
            "repo": REPO,
            "pr_number": PR,
            "reviewed_sha": SHA,
            "prev_task_id": prod_id,
            "issue_number": 1300,
        },
    ))
    _insert_exec_event(
        queue._db_path, rev_id, "claimed", TS_REV_CLAIM,
        role="reviewer", agent="chatgpt", via="chatgpt_push", build_commit="8114rev2",
    )
    _insert_exec_event(
        queue._db_path, rev_id, "dispatched", TS_REV_CLAIM + 1,
        channel="chatgpt_review", agent="chatgpt", attempt=1,
    )
    _set_task_exec_cols(
        queue._db_path, rev_id,
        claimed_at=TS_REV_CLAIM, claimed_by_agent="chatgpt", claim_build_commit="8114rev2",
        dispatch_attempt=1, dispatch_channel="chatgpt_review",
    )

    body = _render(queue, rev_id, sha=SHA)["body"]
    prov = _section(body, "## Provenance (from crew tasks.db)", "## WHAT CHANGED")

    # Every required Producer receipt field
    assert f"task: {prod_id}" in prov
    assert "task_type: implement" in prov
    assert "status: completed" in prov
    assert "claimed agent: codex" in prov
    assert "claim_source: dispatcher" in prov
    assert "build_commit: 8114build1" in prov
    assert "attempt: 1" in prov
    assert "dispatch channel: codex_exec" in prov
    assert f"dispatched_at: {_iso(TS_DISPATCH)}" in prov
    assert f"result_at: {_iso(TS_RESULT)}" in prov
    assert f"artifact HEAD (result_commit): {SHA}" in prov

    # Unmatched result event is listed, NOT hidden, and Rule #1179 marks attempt UNKNOWN
    assert "unmatched result event" in prov
    assert _iso(TS_UNMATCHED) in prov
    assert "producer attempt binding: UNKNOWN" in prov

    # Every required Review claim field
    assert f"review task: {rev_id}" in prov
    assert "claimed agent: chatgpt" in prov
    assert "build_commit: 8114rev2" in prov
    assert f"claimed_at: {_iso(TS_REV_CLAIM)}" in prov
    assert "attempt: 1" in prov

    # Family line
    assert "producer family codex != reviewer family chatgpt" in prov
    assert len(prov.encode("utf-8")) < 1536


# ---------------------------------------------------------------------------
# Rule #1179: Bound iff exactly one claim+dispatch precedes completed result
# ---------------------------------------------------------------------------

def test_rule_1179_single_clean_attempt_is_bound(queue):
    prod_id = "impl-clean"
    rev_id = "review-clean-r0"
    queue.enqueue(TaskRequest(
        task_id=prod_id, task_type="implement", description="Clean spec",
        branch="agent/clean", project="agent_crew", context={"repo": REPO},
    ))
    queue.submit_result(
        prod_id,
        TaskResult(task_id=prod_id, status="completed", summary="Done", commit=SHA, pr_number=PR),
    )
    queue.patch_context(prod_id, {RESULT_COMMIT_CONTEXT_KEY: SHA})
    with sqlite3.connect(queue._db_path) as conn:
        conn.execute("DELETE FROM task_exec_events WHERE task_id=?", (prod_id,))
        conn.commit()
    _insert_exec_event(queue._db_path, prod_id, "claimed", TS_CLAIM,
                       agent="gemini", via="dispatcher", build_commit="abc1234")
    _insert_exec_event(queue._db_path, prod_id, "dispatched", TS_DISPATCH,
                       channel="gemini_cli", agent="gemini", attempt=1)
    _insert_exec_event(queue._db_path, prod_id, "result", TS_RESULT,
                       status="completed", outcome="completed")

    queue.enqueue(TaskRequest(
        task_id=rev_id, task_type="review", description=f"Review PR #{PR} for task {prod_id}.",
        branch="agent/clean", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA, "prev_task_id": prod_id},
    ))
    _insert_exec_event(queue._db_path, rev_id, "claimed", TS_REV_CLAIM,
                       agent="chatgpt", via="chatgpt_push", build_commit="def5678")
    _insert_exec_event(queue._db_path, rev_id, "dispatched", TS_REV_CLAIM + 1,
                       channel="chatgpt_review", agent="chatgpt", attempt=1)

    body = _render(queue, rev_id, sha=SHA)["body"]
    prov = _section(body, "## Provenance (from crew tasks.db)", "## WHAT CHANGED")
    assert "producer attempt binding: bound" in prov
    assert "unmatched result event" not in prov
    assert "producer family gemini != reviewer family chatgpt" in prov


def test_rule_1179_multi_attempt_retry_prints_unknown_with_events(queue):
    prod_id = "impl-retry"
    rev_id = "review-retry-r0"
    queue.enqueue(TaskRequest(
        task_id=prod_id, task_type="implement", description="Retry spec",
        branch="agent/retry", project="agent_crew",
        context={"repo": REPO, "agent_override": "claude"},
    ))
    queue.submit_result(
        prod_id,
        TaskResult(task_id=prod_id, status="completed", summary="Done", commit=SHA, pr_number=PR),
    )
    queue.patch_context(prod_id, {RESULT_COMMIT_CONTEXT_KEY: SHA})
    with sqlite3.connect(queue._db_path) as conn:
        conn.execute("DELETE FROM task_exec_events WHERE task_id=?", (prod_id,))
        conn.commit()
    _insert_exec_event(queue._db_path, prod_id, "claimed", TS_CLAIM,
                       agent="codex", via="dispatcher", build_commit="b1")
    _insert_exec_event(queue._db_path, prod_id, "dispatched", TS_CLAIM + 1,
                       channel="codex_exec", agent="codex", attempt=1)
    _insert_exec_event(queue._db_path, prod_id, "requeued", TS_CLAIM + 20, reason="timeout")
    _insert_exec_event(queue._db_path, prod_id, "claimed", TS_CLAIM + 30,
                       agent="gemini", via="dispatcher", build_commit="b2")
    _insert_exec_event(queue._db_path, prod_id, "dispatched", TS_CLAIM + 31,
                       channel="gemini_cli", agent="gemini", attempt=2)
    _insert_exec_event(queue._db_path, prod_id, "result", TS_RESULT,
                       status="completed", outcome="completed")

    queue.enqueue(TaskRequest(
        task_id=rev_id, task_type="review", description=f"Review PR #{PR} for task {prod_id}.",
        branch="agent/retry", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA, "prev_task_id": prod_id},
    ))

    body = _render(queue, rev_id, sha=SHA)["body"]
    prov = _section(body, "## Provenance (from crew tasks.db)", "## WHAT CHANGED")
    assert "producer attempt binding: UNKNOWN" in prov
    assert "2 claim(s), 2 dispatch(es)" in prov
    assert "claimed agent: UNKNOWN (2 claims; see events)" in prov
    assert "attempt: UNKNOWN (2 dispatches; see events)" in prov
    assert "event claimed:" in prov
    assert "event dispatched:" in prov
    assert "event requeued:" in prov
    assert "event result:" in prov
    assert "producer family UNKNOWN" in prov


def test_rule_1179_claim_without_dispatch_marks_result_unmatched_and_unknown(queue):
    prod_id = "impl-nodisp"
    rev_id = "review-nodisp-r0"
    queue.enqueue(TaskRequest(
        task_id=prod_id, task_type="implement", description="No dispatch spec",
        branch="agent/nd", project="agent_crew", context={"repo": REPO},
    ))
    queue.submit_result(prod_id, TaskResult(
        task_id=prod_id, status="completed", summary="Done", commit=SHA, pr_number=PR))
    queue.patch_context(prod_id, {RESULT_COMMIT_CONTEXT_KEY: SHA})
    with sqlite3.connect(queue._db_path) as conn:
        conn.execute("DELETE FROM task_exec_events WHERE task_id=?", (prod_id,))
        conn.commit()
    _insert_exec_event(queue._db_path, prod_id, "claimed", TS_CLAIM,
                       agent="claude", via="dispatcher", build_commit="b1")
    _insert_exec_event(queue._db_path, prod_id, "result", TS_RESULT,
                       status="completed", outcome="completed")

    queue.enqueue(TaskRequest(
        task_id=rev_id, task_type="review", description=f"Review PR #{PR} for task {prod_id}.",
        branch="agent/nd", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA, "prev_task_id": prod_id},
    ))

    body = _render(queue, rev_id, sha=SHA)["body"]
    prov = _section(body, "## Provenance (from crew tasks.db)", "## WHAT CHANGED")
    assert "producer attempt binding: UNKNOWN" in prov
    assert "unmatched result event:" in prov
    assert "attempt: (not recorded)" in prov
    assert "dispatch channel: (not recorded)" in prov
    assert "dispatched_at: (not recorded)" in prov


# ---------------------------------------------------------------------------
# Acceptance 2: _seal body_digest, _valid_request, _verified, _find_request
# ---------------------------------------------------------------------------

def test_seal_verified_and_find_request_unchanged_with_specific_sections(queue, notices, pr_env):
    gh = FakeGh()
    gh.pull_files = lambda repo, number: [
        {"filename": "src/agent_crew/chatgpt_review.py", "additions": 85, "deletions": 6},
    ]
    queue.enqueue(TaskRequest(
        task_id="impl-seal", task_type="implement", description="Seal spec",
        branch="agent/seal", project="agent_crew",
        context={"repo": REPO, "acceptance_verbatim": "1. Must verify _seal"},
    ))
    queue.dequeue(agent="claude", role="implementer", claimed_via="dispatcher")
    queue.record_dispatch("impl-seal", channel="claude_p", agent="claude", target="pid:1")
    queue.submit_result(
        "impl-seal",
        TaskResult(task_id="impl-seal", status="completed",
                   summary="CLASS-SWEEP: checked\nRT1: pass", commit=SHA, pr_number=PR),
    )
    queue.patch_context("impl-seal", {RESULT_COMMIT_CONTEXT_KEY: SHA})

    rev_id = "review-seal-r0"
    queue.enqueue(TaskRequest(
        task_id=rev_id, task_type="review", description=f"Review PR #{PR} for task impl-seal.",
        branch="agent/seal", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA, "prev_task_id": "impl-seal"},
    ))

    outcome = _dispatch(queue, gh, now=1000.0)
    assert outcome.action == "dispatched", outcome
    _, request, binding = queue.review_request_state(rev_id, SHA)
    assert cr._valid_request(request)
    comment = gh.comments(REPO, PR)[0]
    observed = cr._observed(comment, request["thread"])
    assert cr._verified(request, observed)
    assert observed["body_digest"] == request["body_digest"] == binding["body_digest"]
    identity = cr.RequestIdentity(
        project="agent_crew", task_id=rev_id, pr_number=PR,
        sha=SHA, base_sha=BASE, producer=gh.login,
    )
    found, unknown = cr._find_request(gh.comments(REPO, PR), identity, 1000.0, request)
    assert found == comment and unknown == ""

    gh.reply(REPO, PR, _reply(task_id=rev_id, verdict="VERDICT: approve", text="All closed"),
             created_at=1200.0)
    outcomes = cr.reconcile_chatgpt_reviews(
        queue, gh=gh, now=1350.0, submit_review_result_fn=queue.submit_result)
    assert [o.action for o in outcomes] == ["review_completed"]
    assert queue.get_task(rev_id).verdict == "approve"


# ---------------------------------------------------------------------------
# Acceptance 5: Two-round lineage fixture (all 5 sections in order)
# ---------------------------------------------------------------------------

def test_two_round_lineage_all_five_sections_in_order(queue, monkeypatch):
    verbatim = "1. Every request carries provenance.\n2. Every prior finding has an answer slot."
    # Round 0 implement
    queue.enqueue(TaskRequest(
        task_id="impl-root", task_type="implement", description="Root task description",
        branch="agent/1261", project="agent_crew",
        context={"repo": REPO, "issue_number": 1261, "acceptance_verbatim": verbatim},
    ))
    queue.dequeue(agent="gemini", role="implementer", claimed_via="dispatcher")
    queue.record_dispatch("impl-root", channel="gemini_cli", agent="gemini", target="pid:10")
    queue.submit_result("impl-root", TaskResult(
        task_id="impl-root", status="completed", summary="Initial impl", commit=SHA0, pr_number=PR))
    queue.patch_context("impl-root", {RESULT_COMMIT_CONTEXT_KEY: SHA0})

    # Round 0 review (request_changes, comment 7761001)
    queue.enqueue(TaskRequest(
        task_id="review-r0", task_type="review", description=f"Review PR #{PR} for task impl-root.",
        branch="agent/1261", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA0, "prev_task_id": "impl-root"},
    ))
    queue.dequeue(agent="chatgpt", role="reviewer", claimed_via="chatgpt_push")
    queue.submit_result("review-r0", TaskResult(
        task_id="review-r0", status="completed", verdict="request_changes",
        summary="ChatGPT review r0", findings=["src/a.py:12 missing bounds check on empty list"],
        pr_number=PR,
    ))
    queue.patch_context("review-r0", {"chatgpt_reply_comment_id": 7761001})

    # Round 1 fix
    queue.enqueue(TaskRequest(
        task_id="fix-r1", task_type="implement", description="Fix r0",
        branch="agent/1261", project="agent_crew",
        context={"repo": REPO, "prev_task_id": "review-r0", "fix_round": 1},
    ))
    queue.dequeue(agent="gemini", role="implementer", claimed_via="dispatcher")
    queue.record_dispatch("fix-r1", channel="gemini_cli", agent="gemini", target="pid:11")
    queue.submit_result("fix-r1", TaskResult(
        task_id="fix-r1", status="completed", summary="Fixed r0", commit=SHA1, pr_number=PR))
    queue.patch_context("fix-r1", {RESULT_COMMIT_CONTEXT_KEY: SHA1})

    # Round 1 review (request_changes, comment 7762002)
    queue.enqueue(TaskRequest(
        task_id="review-r1", task_type="review", description=f"Review PR #{PR} for task fix-r1.",
        branch="agent/1261", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA1, "prev_task_id": "fix-r1",
                 "fix_round": 1},
    ))
    queue.dequeue(agent="chatgpt", role="reviewer", claimed_via="chatgpt_push")
    queue.submit_result("review-r1", TaskResult(
        task_id="review-r1", status="completed", verdict="request_changes",
        summary="ChatGPT review r1", findings=["src/b.py:45 race when lock expires"],
        pr_number=PR,
    ))
    queue.patch_context("review-r1", {"chatgpt_reply_comment_id": 7762002})

    # Round 2 fix (producing HEAD = SHA2, with CLASS-SWEEP and RT1..RT6)
    fix2_summary = "\n".join([
        "Fixed both findings.",
        "CLASS-SWEEP: checked chatgpt_review.py:build_request_comment and _request_body",
        "RT1: pass — single attempt bound",
        "RT2: pass — unmatched event surfaced",
        "RT3: pass — ambiguous producer lists both",
        "RT4: pass — rolled build_commit from claim event",
        "RT5: pass — prior findings read from sqlite only",
        "RT6: pass — provenance < 1.5 KB",
    ])
    queue.enqueue(TaskRequest(
        task_id="fix-r2", task_type="implement", description="Fix r1",
        branch="agent/1261", project="agent_crew",
        context={"repo": REPO, "prev_task_id": "review-r1", "fix_round": 2},
    ))
    queue.dequeue(agent="gemini", role="implementer", claimed_via="dispatcher")
    queue.record_dispatch("fix-r2", channel="gemini_cli", agent="gemini", target="pid:12")
    queue.submit_result("fix-r2", TaskResult(
        task_id="fix-r2", status="completed", summary=fix2_summary, commit=SHA2, pr_number=PR))
    queue.patch_context("fix-r2", {RESULT_COMMIT_CONTEXT_KEY: SHA2})

    # Round 2 review (current)
    queue.enqueue(TaskRequest(
        task_id="review-r2", task_type="review", description=f"Review PR #{PR} for task fix-r2.",
        branch="agent/1261", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA2, "prev_task_id": "fix-r2",
                 "fix_round": 2, "issue_number": 1261},
    ))
    queue.dequeue(agent="chatgpt", role="reviewer", claimed_via="chatgpt_push")
    queue.record_dispatch("review-r2", channel="chatgpt_review", agent="chatgpt", target=f"{REPO}#{PR}")

    # Prove zero GitHub calls happen inside _request_body
    monkeypatch.setattr(cr.GhClient, "_api", lambda *a, **kw: pytest.fail("GitHub call under lock"))

    files = [
        {"filename": "src/a.py", "additions": 12, "deletions": 3, "status": "modified"},
        {"filename": "src/b.py", "additions": 5, "deletions": 1, "status": "modified"},
    ]
    body = _render(queue, "review-r2", sha=SHA2, files=files)["body"]

    # Required section order: 1. Provenance < 2. WHAT CHANGED < 3. PRIOR FINDINGS < 4. CHECK LIST < 5. ASK
    idx_prov = body.index("## Provenance (from crew tasks.db)")
    idx_what = body.index("## WHAT CHANGED")
    idx_prior = body.index("## PRIOR FINDINGS")
    idx_check = body.index("## CHECK LIST")
    idx_ask = body.index("## ASK")
    idx_fmt = body.index("## Required reply format")
    assert idx_prov < idx_what < idx_prior < idx_check < idx_ask < idx_fmt

    # 1. Provenance
    prov = body[idx_prov:idx_what]
    assert "task: fix-r2" in prov
    assert "producer attempt binding: bound" in prov
    assert "producer family gemini != reviewer family chatgpt" in prov

    # 2. WHAT CHANGED: diff stat + verbatim acceptance
    what = body[idx_what:idx_prior]
    assert "### Diff stat (2 files, +17/-4)" in what
    assert "- src/a.py (+12/-3)" in what
    assert "- src/b.py (+5/-1)" in what
    assert "### Acceptance criteria (verbatim)" in what
    assert verbatim in what

    # 3. PRIOR FINDINGS: both prior findings with review task id, comment id, and answer slot
    prior = body[idx_prior:idx_check]
    assert "[review-r0 | comment=7761001] src/a.py:12 missing bounds check on empty list -> answer: [closed / still open / regressed]" in prior
    assert "[review-r1 | comment=7762002] src/b.py:45 race when lock expires -> answer: [closed / still open / regressed]" in prior

    # 4. CHECK LIST: CLASS-SWEEP and RT1..RT6 copied from fix-r2 summary
    checklist = body[idx_check:idx_ask]
    assert "CLASS-SWEEP: checked chatgpt_review.py:build_request_comment and _request_body" in checklist
    for n in range(1, 7):
        assert f"RT{n}: pass" in checklist

    # 5. ASK: one pass, file:line + reproduction, explicit PASS condition
    ask = body[idx_ask:idx_fmt]
    assert "one pass" in ask
    assert "file:line" in ask
    assert "reproduction" in ask
    assert "PASS condition" in ask
    assert "VERDICT: approve" in ask
    assert "every PRIOR FINDINGS item is closed" in ask
    assert "every CHECK LIST item survives an attempt to break it" in ask
    assert "no new finding exists" in ask


def test_absent_checklist_prints_implementer_reported_none(queue):
    queue.enqueue(TaskRequest(
        task_id="impl-nocheck", task_type="implement", description="Spec without checklist",
        branch="agent/nc", project="agent_crew", context={"repo": REPO},
    ))
    queue.dequeue(agent="codex", role="implementer", claimed_via="dispatcher")
    queue.record_dispatch("impl-nocheck", channel="codex_exec", agent="codex", target="pid:1")
    queue.submit_result("impl-nocheck", TaskResult(
        task_id="impl-nocheck", status="completed",
        summary="Implemented feature and ran pytest (12 passed).", commit=SHA, pr_number=PR,
    ))
    queue.patch_context("impl-nocheck", {RESULT_COMMIT_CONTEXT_KEY: SHA})

    queue.enqueue(TaskRequest(
        task_id="review-nocheck", task_type="review",
        description=f"Review PR #{PR} for task impl-nocheck.",
        branch="agent/nc", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA, "prev_task_id": "impl-nocheck"},
    ))

    body = _render(queue, "review-nocheck", sha=SHA)["body"]
    checklist = _section(body, "## CHECK LIST", "## ASK")
    assert "(implementer reported none)" in checklist


# ---------------------------------------------------------------------------
# Acceptance 6: Section line caps (40 prior findings, 30 check list) + dropped count
# ---------------------------------------------------------------------------

def test_section_caps_truncate_and_name_dropped_counts(queue):
    queue.enqueue(TaskRequest(
        task_id="impl-cap", task_type="implement", description="Cap spec",
        branch="agent/cap", project="agent_crew", context={"repo": REPO},
    ))
    queue.submit_result("impl-cap", TaskResult(
        task_id="impl-cap", status="completed", summary="Initial", commit=SHA0, pr_number=PR))
    queue.patch_context("impl-cap", {RESULT_COMMIT_CONTEXT_KEY: SHA0})

    # Prior review with 47 distinct findings (> 40 cap)
    many_findings = [f"src/f{i}.py:{i} finding number {i}" for i in range(1, 48)]
    queue.enqueue(TaskRequest(
        task_id="review-cap-r0", task_type="review", description=f"Review PR #{PR} for task impl-cap.",
        branch="agent/cap", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA0, "prev_task_id": "impl-cap"},
    ))
    queue.submit_result("review-cap-r0", TaskResult(
        task_id="review-cap-r0", status="completed", verdict="request_changes",
        summary="Many findings", findings=["\n".join(many_findings)], pr_number=PR,
    ))
    queue.patch_context("review-cap-r0", {"chatgpt_reply_comment_id": 99001})

    # Producer fix with 36 check list lines (> 30 cap)
    many_checks = [f"RT{(i % 6) + 1}: check item {i}" for i in range(1, 37)]
    queue.enqueue(TaskRequest(
        task_id="fix-cap-r1", task_type="implement", description="Fix cap",
        branch="agent/cap", project="agent_crew",
        context={"repo": REPO, "prev_task_id": "review-cap-r0", "fix_round": 1},
    ))
    queue.dequeue(agent="gemini", role="implementer", claimed_via="dispatcher")
    queue.record_dispatch("fix-cap-r1", channel="gemini_cli", agent="gemini", target="pid:22")
    queue.submit_result("fix-cap-r1", TaskResult(
        task_id="fix-cap-r1", status="completed", summary="\n".join(many_checks),
        commit=SHA, pr_number=PR,
    ))
    queue.patch_context("fix-cap-r1", {RESULT_COMMIT_CONTEXT_KEY: SHA})

    queue.enqueue(TaskRequest(
        task_id="review-cap-r1", task_type="review", description=f"Review PR #{PR} for task fix-cap-r1.",
        branch="agent/cap", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA, "prev_task_id": "fix-cap-r1",
                 "fix_round": 1},
    ))

    body = _render(queue, "review-cap-r1", sha=SHA)["body"]

    prior_lines = _section(body, "## PRIOR FINDINGS", "## CHECK LIST").splitlines()[1:]
    assert len(prior_lines) == 40
    assert "8 prior finding(s) dropped" in prior_lines[-1]  # 47 - 39 = 8 dropped

    check_lines = _section(body, "## CHECK LIST", "## ASK").splitlines()[1:]
    assert len(check_lines) == 30
    assert "7 check list line(s) dropped" in check_lines[-1]  # 36 - 29 = 7 dropped


def test_section_caps_exact_boundary_no_truncation():
    body = cr.build_request_comment(
        rid="0123456789abcdef",
        project="agent_crew",
        task_id="review-exact",
        pr_number=PR,
        pr_url=f"https://github.com/{REPO}/pull/{PR}",
        head_sha=SHA,
        base_sha=BASE,
        issue_link="",
        acceptance="Exact cap spec",
        files=["src/a.py"],
        suite_counts=[],
        prior_findings=[f"- [r0 | comment=1] item {i} -> answer: [closed / still open / regressed]"
                        for i in range(1, 41)],
        check_list=[f"RT1: exact item {i}" for i in range(1, 31)],
    )
    prior_lines = _section(body, "## PRIOR FINDINGS", "## CHECK LIST").splitlines()[1:]
    assert len(prior_lines) == 40
    assert "dropped" not in "\n".join(prior_lines)

    check_lines = _section(body, "## CHECK LIST", "## ASK").splitlines()[1:]
    assert len(check_lines) == 30
    assert "dropped" not in "\n".join(check_lines)


# ---------------------------------------------------------------------------
# Failure cases
# ---------------------------------------------------------------------------

def test_failure_case_ambiguous_producer_lists_both(queue):
    queue.enqueue(TaskRequest(
        task_id="impl-ambig-a", task_type="implement", description="Spec A",
        branch="agent/ambig", project="agent_crew", context={"repo": REPO},
    ))
    queue.dequeue(agent="codex", role="implementer", claimed_via="dispatcher")
    queue.record_dispatch("impl-ambig-a", channel="codex_exec", agent="codex", target="pid:1")
    queue.submit_result("impl-ambig-a", TaskResult(
        task_id="impl-ambig-a", status="completed", summary="CLASS-SWEEP: from A", commit=SHA, pr_number=PR))
    queue.patch_context("impl-ambig-a", {RESULT_COMMIT_CONTEXT_KEY: SHA})

    queue.enqueue(TaskRequest(
        task_id="fix-ambig-b", task_type="implement", description="Spec B",
        branch="agent/ambig", project="agent_crew",
        context={"repo": REPO, "prev_task_id": "impl-ambig-a"},
    ))
    queue.dequeue(agent="gemini", role="implementer", claimed_via="dispatcher")
    queue.record_dispatch("fix-ambig-b", channel="gemini_cli", agent="gemini", target="pid:2")
    queue.submit_result("fix-ambig-b", TaskResult(
        task_id="fix-ambig-b", status="completed", summary="CLASS-SWEEP: from B", commit=SHA, pr_number=PR))
    queue.patch_context("fix-ambig-b", {RESULT_COMMIT_CONTEXT_KEY: SHA})

    queue.enqueue(TaskRequest(
        task_id="review-ambig", task_type="review", description=f"Review PR #{PR} for task fix-ambig-b.",
        branch="agent/ambig", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA, "prev_task_id": "fix-ambig-b"},
    ))

    body = _render(queue, "review-ambig", sha=SHA)["body"]
    prov = _section(body, "## Provenance (from crew tasks.db)", "## WHAT CHANGED")
    assert "UNKNOWN (ambiguous: 2 lineage members report head" in prov
    assert "impl-ambig-a" in prov
    assert "fix-ambig-b" in prov
    assert "producer family UNKNOWN" in prov
    # Must not silently pick one producer's checklist either
    checklist = _section(body, "## CHECK LIST", "## ASK")
    assert "from A" not in checklist and "from B" not in checklist


def test_failure_case_rolled_crew_uses_claim_event_build_commit_not_health(queue, monkeypatch):
    monkeypatch.setattr(
        crew_provenance, "build",
        lambda: {"commit": "rolled-live-health-sha", "code_fingerprint": "fp-new"},
    )
    queue.enqueue(TaskRequest(
        task_id="impl-rolled", task_type="implement", description="Rolled spec",
        branch="agent/rolled", project="agent_crew", context={"repo": REPO},
    ))
    queue.submit_result("impl-rolled", TaskResult(
        task_id="impl-rolled", status="completed", summary="Done", commit=SHA, pr_number=PR))
    queue.patch_context("impl-rolled", {RESULT_COMMIT_CONTEXT_KEY: SHA})
    with sqlite3.connect(queue._db_path) as conn:
        conn.execute("DELETE FROM task_exec_events WHERE task_id=?", ("impl-rolled",))
        conn.commit()
    _insert_exec_event(queue._db_path, "impl-rolled", "claimed", TS_CLAIM,
                       agent="claude", via="dispatcher", build_commit="old-prod-build-111")
    _insert_exec_event(queue._db_path, "impl-rolled", "dispatched", TS_DISPATCH,
                       channel="claude_p", agent="claude", attempt=1)
    _insert_exec_event(queue._db_path, "impl-rolled", "result", TS_RESULT,
                       status="completed", outcome="completed")

    queue.enqueue(TaskRequest(
        task_id="review-rolled", task_type="review", description=f"Review PR #{PR} for task impl-rolled.",
        branch="agent/rolled", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA, "prev_task_id": "impl-rolled"},
    ))
    _insert_exec_event(queue._db_path, "review-rolled", "claimed", TS_REV_CLAIM,
                       agent="chatgpt", via="chatgpt_push", build_commit="old-rev-build-222")
    _insert_exec_event(queue._db_path, "review-rolled", "dispatched", TS_REV_CLAIM + 1,
                       channel="chatgpt_review", agent="chatgpt", attempt=1)

    body = _render(queue, "review-rolled", sha=SHA)["body"]
    prov = _section(body, "## Provenance (from crew tasks.db)", "## WHAT CHANGED")
    assert "old-prod-build-111" in prov
    assert "old-rev-build-222" in prov
    assert "rolled-live-health-sha" not in prov


def test_failure_case_coordinator_review_without_prev_task_id(queue):
    queue.enqueue(TaskRequest(
        task_id="review-coord-noprev", task_type="review",
        description="Coordinator ad-hoc review of PR #1000",
        branch="agent/coord", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA, "allow_duplicate_review": True},
    ))
    _insert_exec_event(queue._db_path, "review-coord-noprev", "claimed", TS_REV_CLAIM,
                       agent="chatgpt", via="chatgpt_push", build_commit="revbuild9")
    _insert_exec_event(queue._db_path, "review-coord-noprev", "dispatched", TS_REV_CLAIM + 1,
                       channel="chatgpt_review", agent="chatgpt", attempt=1)

    body = _render(queue, "review-coord-noprev", sha=SHA)["body"]
    prov = _section(body, "## Provenance (from crew tasks.db)", "## WHAT CHANGED")
    assert "(not recorded: no prev_task_id)" in prov
    assert "review task: review-coord-noprev" in prov
    assert "build_commit: revbuild9" in prov
    assert "producer family (not recorded)" in prov


def test_failure_case_provenance_under_1536_bytes_truncates_events_not_headers(queue):
    prod_id = "impl-noisy"
    rev_id = "review-noisy"
    queue.enqueue(TaskRequest(
        task_id=prod_id, task_type="implement", description="Noisy spec",
        branch="agent/noisy", project="agent_crew", context={"repo": REPO},
    ))
    queue.submit_result(prod_id, TaskResult(
        task_id=prod_id, status="completed", summary="Done", commit=SHA, pr_number=PR))
    queue.patch_context(prod_id, {RESULT_COMMIT_CONTEXT_KEY: SHA})
    with sqlite3.connect(queue._db_path) as conn:
        conn.execute("DELETE FROM task_exec_events WHERE task_id=?", (prod_id,))
        conn.commit()
    for i in range(1, 20):
        _insert_exec_event(queue._db_path, prod_id, "claimed", TS_CLAIM + i * 10,
                           agent="codex", via="dispatcher", build_commit="b123456")
        _insert_exec_event(queue._db_path, prod_id, "dispatched", TS_CLAIM + i * 10 + 1,
                           channel="codex_exec", agent="codex", attempt=i)
        _insert_exec_event(queue._db_path, prod_id, "requeued", TS_CLAIM + i * 10 + 5,
                           reason=f"retry_reason_{i}")
    _insert_exec_event(queue._db_path, prod_id, "result", TS_UNMATCHED,
                       status="completed", outcome="completed")

    queue.enqueue(TaskRequest(
        task_id=rev_id, task_type="review", description=f"Review PR #{PR} for task {prod_id}.",
        branch="agent/noisy", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA, "prev_task_id": prod_id},
    ))
    _insert_exec_event(queue._db_path, rev_id, "claimed", TS_REV_CLAIM,
                       agent="chatgpt", via="chatgpt_push", build_commit="rev7890")
    _insert_exec_event(queue._db_path, rev_id, "dispatched", TS_REV_CLAIM + 1,
                       channel="chatgpt_review", agent="chatgpt", attempt=1)

    body = _render(queue, rev_id, sha=SHA)["body"]
    prov = _section(body, "## Provenance (from crew tasks.db)", "## WHAT CHANGED")

    assert len(prov.encode("utf-8")) < 1536
    # Header fields remain intact
    assert f"task: {prod_id}" in prov
    assert f"artifact HEAD (result_commit): {SHA}" in prov
    assert f"review task: {rev_id}" in prov
    assert "### Family" in prov
    # Unmatched result event preserved + truncation note present
    assert "unmatched result event:" in prov
    assert "event(s) truncated to stay under 1.5 KB" in prov


def test_gh_client_pull_files_parses_diff_stats_and_plain_fallback(monkeypatch):
    client = cr.GhClient()
    payload = "\n".join([
        json.dumps({"filename": "src/a.py", "additions": 15, "deletions": 4, "status": "modified"}),
        json.dumps({"filename": "tests/t.py", "additions": 30, "deletions": 0, "status": "added"}),
    ])
    monkeypatch.setattr(client, "_api", lambda args, stdin=None: payload)
    result = client.pull_files(REPO, PR)
    assert result == [
        {"filename": "src/a.py", "additions": 15, "deletions": 4, "status": "modified"},
        {"filename": "tests/t.py", "additions": 30, "deletions": 0, "status": "added"},
    ]

    monkeypatch.setattr(client, "_api", lambda args, stdin=None: "plain/a.py\nplain/b.py\n")
    assert client.pull_files(REPO, PR) == ["plain/a.py", "plain/b.py"]
