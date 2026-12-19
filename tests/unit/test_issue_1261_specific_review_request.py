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
    _seed_review_claim(queue._db_path, rev_id, build="8114rev2")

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

    # Family line: producer attempt binding is UNKNOWN (unmatched result event),
    # so producer family MUST remain UNKNOWN / unverified (never certified !=).
    assert "producer family UNKNOWN vs reviewer family chatgpt (unverified)" in prov
    assert "producer family codex !=" not in prov
    assert len(prov.encode("utf-8")) < 1536

    # Check list must NOT leak checklist lines from an unbound producer
    checklist = _section(body, "## CHECK LIST", "## ASK")
    assert "(implementer reported none)" in checklist
    assert "CLASS-SWEEP: 2 callers checked" not in checklist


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
    _seed_review_claim(queue._db_path, rev_id, build="def5678")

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
    queue.record_dispatch("review-r2", channel="chatgpt_review", agent="chatgpt", target=f"{REPO}#{PR}",
                          lease_owner="chatgpt:review-r2", lease_seconds=5000)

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
        summary="Many findings", findings=many_findings, pr_number=PR,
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
    assert "review-cap-r0" in body.split("## ASK")[1]
    assert "99001" in body.split("## ASK")[1]
    assert "fix-cap-r1.summary" in body
    assert "Incomplete coverage" in body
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


# ---------------------------------------------------------------------------
# Review r0 Finding 1: authoritative result_commit, strict #1179 lifecycle
# binding, verified review claim, UNKNOWN stays unknown, same-snapshot correction
# ---------------------------------------------------------------------------

def _seed_review_claim(db_path: str, rev_id: str, agent: str = "chatgpt", build: str = "revb1") -> None:
    _insert_exec_event(db_path, rev_id, "claimed", TS_REV_CLAIM,
                       role="reviewer", agent=agent, via="chatgpt_push", build_commit=build)
    binding = dict(lease_owner=f"chatgpt:{rev_id}", lease_expires_at=TS_REV_CLAIM + 5000)
    _insert_exec_event(db_path, rev_id, "dispatched", TS_REV_CLAIM + 1,
                       channel="chatgpt_review", agent=agent, attempt=1, target=f"{REPO}#{PR}", **binding)
    _set_task_exec_cols(
        db_path, rev_id, status="in_progress", claimed_by_role="reviewer", claimed_via="chatgpt_push",
        claimed_at=TS_REV_CLAIM, claimed_by_agent=agent, claim_build_commit=build,
        dispatched_at=TS_REV_CLAIM + 1, dispatch_target=f"{REPO}#{PR}",
        dispatch_attempt=1, dispatch_agent=agent, dispatch_channel="chatgpt_review", **binding,
    )


def test_f1_head_sha_without_result_commit_stays_unknown_and_hides_checklist(queue):
    prod_id = "impl-head-only"
    rev_id = "rev-head-only"
    queue.enqueue(TaskRequest(
        task_id=prod_id, task_type="implement", description="Spec",
        branch="agent/f1", project="agent_crew",
        context={"repo": REPO, "head_sha": SHA},
    ))
    queue.submit_result(prod_id, TaskResult(
        task_id=prod_id, status="completed",
        summary="Done\nCLASS-SWEEP: should not leak\nRT1: pass", pr_number=PR,
    ))
    with sqlite3.connect(queue._db_path) as conn:
        conn.execute("DELETE FROM task_exec_events WHERE task_id=?", (prod_id,))
        conn.commit()
    _insert_exec_event(queue._db_path, prod_id, "claimed", TS_CLAIM,
                       agent="gemini", via="dispatcher", build_commit="b1")
    _insert_exec_event(queue._db_path, prod_id, "dispatched", TS_DISPATCH,
                       agent="gemini", channel="gemini_cli", attempt=1)
    _insert_exec_event(queue._db_path, prod_id, "result", TS_RESULT,
                       status="completed", outcome="completed")

    queue.enqueue(TaskRequest(
        task_id=rev_id, task_type="review", description=f"Review PR #{PR} for task {prod_id}.",
        branch="agent/f1", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA, "prev_task_id": prod_id},
    ))
    _seed_review_claim(queue._db_path, rev_id)

    body = _render(queue, rev_id, sha=SHA)["body"]
    prov = _section(body, "## Provenance (from crew tasks.db)", "## WHAT CHANGED")
    assert "producer attempt binding: UNKNOWN" in prov
    assert "artifact HEAD (result_commit): (not recorded)" in prov
    assert "producer family UNKNOWN vs reviewer family chatgpt (unverified)" in prov
    assert "producer family gemini !=" not in prov
    checklist = _section(body, "## CHECK LIST", "## ASK")
    assert "(implementer reported none)" in checklist
    assert "should not leak" not in checklist


@pytest.mark.parametrize("case", [
    "mismatched_claim_dispatch_agent",
    "mismatched_row_dispatch_agent",
    "missing_claim_agent",
    "attempt_not_one",
    "mismatched_row_attempt",
    "mismatched_result_attempt",
    "noncompleted_result_event",
    "noncompleted_outcome_event",
    "dispatcher_failed_event",
    "failed_producer_row",
])
def test_f1_lifecycle_and_noncompleted_producer_stays_unknown(queue, case):
    prod_id = f"impl-{case}"
    rev_id = f"rev-{case}"
    queue.enqueue(TaskRequest(
        task_id=prod_id, task_type="implement", description="Spec",
        branch="agent/f1", project="agent_crew", context={"repo": REPO},
    ))
    row_status = "failed" if case == "failed_producer_row" else "completed"
    queue.submit_result(prod_id, TaskResult(
        task_id=prod_id, status=row_status,
        summary="Done\nCLASS-SWEEP: must not leak\nRT1: pass", commit=SHA, pr_number=PR,
    ))
    queue.patch_context(prod_id, {RESULT_COMMIT_CONTEXT_KEY: SHA})
    with sqlite3.connect(queue._db_path) as conn:
        conn.execute("DELETE FROM task_exec_events WHERE task_id=?", (prod_id,))
        conn.commit()

    c_agent = None if case == "missing_claim_agent" else ("codex" if case == "mismatched_claim_dispatch_agent" else "gemini")
    d_agent = "gemini"
    d_att = 2 if case == "attempt_not_one" else 1
    _insert_exec_event(queue._db_path, prod_id, "claimed", TS_CLAIM,
                       agent=c_agent, via="dispatcher", build_commit="b1")
    _insert_exec_event(queue._db_path, prod_id, "dispatched", TS_DISPATCH,
                       agent=d_agent, channel="gemini_cli", attempt=d_att)

    if case == "dispatcher_failed_event":
        _insert_exec_event(queue._db_path, prod_id, "dispatcher_failed", TS_RESULT,
                           status="failed", outcome="failed:timeout")
    elif case == "noncompleted_result_event":
        _insert_exec_event(queue._db_path, prod_id, "result", TS_RESULT,
                           status="failed", outcome="completed")
    elif case == "noncompleted_outcome_event":
        _insert_exec_event(queue._db_path, prod_id, "result", TS_RESULT,
                           status="completed", outcome="failed")
    elif case == "mismatched_result_attempt":
        _insert_exec_event(queue._db_path, prod_id, "result", TS_RESULT,
                           status="completed", outcome="completed", attempt=2)
    elif case == "failed_producer_row":
        _insert_exec_event(queue._db_path, prod_id, "result", TS_RESULT,
                           status="failed", outcome="failed")
    else:
        _insert_exec_event(queue._db_path, prod_id, "result", TS_RESULT,
                           status="completed", outcome="completed")

    if case == "mismatched_row_dispatch_agent":
        _set_task_exec_cols(queue._db_path, prod_id, dispatch_agent="codex", dispatch_attempt=1)
    elif case == "mismatched_row_attempt":
        _set_task_exec_cols(queue._db_path, prod_id, dispatch_agent="gemini", dispatch_attempt=2)

    queue.enqueue(TaskRequest(
        task_id=rev_id, task_type="review", description=f"Review PR #{PR} for task {prod_id}.",
        branch="agent/f1", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA, "prev_task_id": prod_id},
    ))
    _seed_review_claim(queue._db_path, rev_id)

    body = _render(queue, rev_id, sha=SHA)["body"]
    prov = _section(body, "## Provenance (from crew tasks.db)", "## WHAT CHANGED")
    assert "producer attempt binding: UNKNOWN" in prov
    assert "producer family UNKNOWN vs reviewer family chatgpt (unverified)" in prov
    assert "!= reviewer family" not in prov
    checklist = _section(body, "## CHECK LIST", "## ASK")
    assert "(implementer reported none)" in checklist
    assert "must not leak" not in checklist


def test_f1_missing_reviewer_claim_never_uses_provider_default(queue):
    prod_id = "impl-good-prod"
    rev_id = "rev-unclaimed"
    queue.enqueue(TaskRequest(
        task_id=prod_id, task_type="implement", description="Spec",
        branch="agent/f1", project="agent_crew", context={"repo": REPO},
    ))
    queue.dequeue(agent="gemini", role="implementer", claimed_via="dispatcher")
    queue.record_dispatch(prod_id, channel="gemini_cli", agent="gemini", target="pid:1")
    queue.submit_result(prod_id, TaskResult(
        task_id=prod_id, status="completed", summary="CLASS-SWEEP: ok\nRT1: pass",
        commit=SHA, pr_number=PR,
    ))
    queue.patch_context(prod_id, {RESULT_COMMIT_CONTEXT_KEY: SHA})

    # Review task has NO claim event at all
    queue.enqueue(TaskRequest(
        task_id=rev_id, task_type="review", description=f"Review PR #{PR} for task {prod_id}.",
        branch="agent/f1", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA, "prev_task_id": prod_id},
    ))

    body = _render(queue, rev_id, sha=SHA)["body"]
    prov = _section(body, "## Provenance (from crew tasks.db)", "## WHAT CHANGED")
    assert "producer attempt binding: bound" in prov
    assert "claimed agent: (not recorded)" in prov
    assert "reviewer family UNKNOWN (no actual review claim) (unverified)" in prov
    assert "!= reviewer family chatgpt" not in prov

    # Positive control: once actually claimed by chatgpt, family comparison certifies
    _seed_review_claim(queue._db_path, rev_id, agent="chatgpt", build="rev-real")
    body_claimed = _render(queue, rev_id, sha=SHA)["body"]
    prov_claimed = _section(body_claimed, "## Provenance (from crew tasks.db)", "## WHAT CHANGED")
    assert "producer family gemini != reviewer family chatgpt" in prov_claimed
    checklist_claimed = _section(body_claimed, "## CHECK LIST", "## ASK")
    assert "CLASS-SWEEP: ok" in checklist_claimed


def test_f1_correction_uses_same_snapshot_and_canonical_result_distinction(queue, monkeypatch):
    queue.enqueue(TaskRequest(
        task_id="impl-snap-root", task_type="implement", description="Root spec",
        branch="agent/snap", project="agent_crew", context={"repo": REPO},
    ))
    queue.enqueue(TaskRequest(
        task_id="rev-snap-r0", task_type="review", description=f"Review PR #{PR} for task impl-snap-root.",
        branch="agent/snap", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA0, "prev_task_id": "impl-snap-root"},
    ))
    queue.enqueue(TaskRequest(
        task_id="fix-snap-r1", task_type="implement", description="Fix r0",
        branch="agent/snap", project="agent_crew",
        context={"repo": REPO, "prev_task_id": "rev-snap-r0", "fix_round": 1, "head_sha": SHA},
    ))
    queue.dequeue(agent="gemini", role="implementer", claimed_via="dispatcher")
    queue.record_dispatch("fix-snap-r1", channel="gemini_cli", agent="gemini", target="pid:1")
    queue.submit_result("fix-snap-r1", TaskResult(
        task_id="fix-snap-r1", status="completed", summary="Fixed", pr_number=PR,
    ))
    # Note: head_sha is set, result_commit is NOT set!
    queue.enqueue(TaskRequest(
        task_id="rev-snap-r1", task_type="review", description=f"Review PR #{PR} for task fix-snap-r1.",
        branch="agent/snap", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA, "prev_task_id": "fix-snap-r1", "fix_round": 1},
    ))
    _seed_review_claim(queue._db_path, "rev-snap-r1")

    # Prove _request_body does NOT open separate connections via get_result/get_dispatch_attempt
    monkeypatch.setattr(queue, "get_result", lambda *a, **kw: pytest.fail("must read from same conn snapshot"))
    monkeypatch.setattr(queue, "get_dispatch_attempt", lambda *a, **kw: pytest.fail("must read from same conn snapshot"))

    body = _render(queue, "rev-snap-r1", sha=SHA)["body"]
    corr = _section(body, "## This correction", "## Root acceptance")
    assert "commit (none reported)" in corr
    assert "UNBOUND: the result reports no commit" in corr

    # Now set result_commit=SHA but mark end event as dispatcher_failed (queue.py:6822-6825)
    queue.patch_context("fix-snap-r1", {RESULT_COMMIT_CONTEXT_KEY: SHA})
    with sqlite3.connect(queue._db_path) as conn:
        conn.execute("UPDATE task_exec_events SET event='dispatcher_failed' WHERE task_id='fix-snap-r1' AND event='result'")
        conn.commit()
    body_df = _render(queue, "rev-snap-r1", sha=SHA)["body"]
    corr_df = _section(body_df, "## This correction", "## Root acceptance")
    assert "UNBOUND: the task ended with dispatcher_failed" in corr_df
    prov_df = _section(body_df, "## Provenance (from crew tasks.db)", "## WHAT CHANGED")
    assert "producer attempt binding: UNKNOWN" in prov_df


# ---------------------------------------------------------------------------
# Review r0 Finding 2: complete project-scoped canonical lineage walk
# ---------------------------------------------------------------------------

def test_f2_lineage_expands_ancestors_canonical_links_and_excludes_descendants(queue):
    # root -> prev_rev -> fix -> live, PLUS:
    # - sib_fix (prev_task_id=prev_rev, same HEAD) + sib_rev (prev_task_id=sib_fix, comment via accepted event)
    # - retry_root (retry_of=root, same HEAD) + retry_rev (prev_task_id=retry_root, comment via sibling_adopted)
    # - desc_fix (prev_task_id=live, lineage_root_task_id=root, same HEAD) + desc_rev (descendant of live)
    queue.enqueue(TaskRequest(
        task_id="lin-root", task_type="implement", description="Lineage root spec",
        branch="agent/lin", project="agent_crew", context={"repo": REPO},
    ))
    queue.enqueue(TaskRequest(
        task_id="lin-prev-rev", task_type="review", description=f"Review PR #{PR} for task lin-root.",
        branch="agent/lin", project="agent_crew",
        context={"repo": REPO, "prev_task_id": "lin-root", "pr_number": PR, "reviewed_sha": SHA0},
    ))
    queue.submit_result("lin-prev-rev", TaskResult(
        task_id="lin-prev-rev", status="completed", verdict="request_changes",
        summary="prev", findings=["F0: from prev review"], pr_number=PR,
    ))
    queue.patch_context("lin-prev-rev", {"chatgpt_reply_comment_id": 11101})

    queue.enqueue(TaskRequest(
        task_id="lin-fix", task_type="implement", description="Fix 1",
        branch="agent/lin", project="agent_crew",
        context={"repo": REPO, "prev_task_id": "lin-prev-rev"},
    ))
    queue.submit_result("lin-fix", TaskResult(
        task_id="lin-fix", status="completed", summary="fixed 1", commit=SHA, pr_number=PR,
    ))
    queue.patch_context("lin-fix", {RESULT_COMMIT_CONTEXT_KEY: SHA})

    # Sibling of fix (child of discovered ancestor lin-prev-rev!)
    queue.enqueue(TaskRequest(
        task_id="lin-sib-fix", task_type="implement", description="Sibling fix",
        branch="agent/lin", project="agent_crew",
        context={"repo": REPO, "prev_task_id": "lin-prev-rev"},
    ))
    queue.submit_result("lin-sib-fix", TaskResult(
        task_id="lin-sib-fix", status="completed", summary="sib fixed", commit=SHA, pr_number=PR,
    ))
    queue.patch_context("lin-sib-fix", {RESULT_COMMIT_CONTEXT_KEY: SHA})

    queue.enqueue(TaskRequest(
        task_id="lin-sib-rev", task_type="review", description="Sibling review",
        branch="agent/lin", project="agent_crew",
        context={"repo": REPO, "prev_task_id": "lin-sib-fix", "pr_number": PR,
                 "reviewed_sha": SHA1, "allow_duplicate_review": True},
    ))
    queue.submit_result("lin-sib-rev", TaskResult(
        task_id="lin-sib-rev", status="completed", verdict="request_changes",
        summary="sib rev", findings=["F1: from sibling review"], pr_number=PR,
    ))
    _insert_exec_event(queue._db_path, "lin-sib-rev", cr.REVIEW_REPLY_ACCEPTED_EVENT,
                       TS_RESULT, reply_comment_id=22202)

    # Canonical link retry_of=lin-root + its review (persisted via patch_context,
    # since external enqueue() strips untrusted retry_of keys).
    queue.enqueue(TaskRequest(
        task_id="lin-retry-root", task_type="implement", description="Retry of root",
        branch="agent/lin", project="agent_crew",
        context={"repo": REPO},
    ))
    queue.submit_result("lin-retry-root", TaskResult(
        task_id="lin-retry-root", status="completed", summary="retry", commit=SHA, pr_number=PR,
    ))
    queue.patch_context("lin-retry-root", {
        RESULT_COMMIT_CONTEXT_KEY: SHA,
        "retry_of": "lin-root",
    })

    queue.enqueue(TaskRequest(
        task_id="lin-retry-rev", task_type="review", description="Retry review",
        branch="agent/lin", project="agent_crew",
        context={"repo": REPO, "prev_task_id": "lin-retry-root", "pr_number": PR,
                 "reviewed_sha": SHA1, "allow_duplicate_review": True},
    ))
    queue.submit_result("lin-retry-rev", TaskResult(
        task_id="lin-retry-rev", status="completed", verdict="request_changes",
        summary="retry rev", findings=["F2: from retry review"], pr_number=PR,
    ))
    _insert_exec_event(queue._db_path, "lin-retry-rev", cr.SIBLING_ADOPTED_EVENT,
                       TS_RESULT, comment_id=33303)

    # Live review
    queue.enqueue(TaskRequest(
        task_id="lin-live", task_type="review", description=f"Review PR #{PR} for task lin-fix.",
        branch="agent/lin", project="agent_crew",
        context={"repo": REPO, "prev_task_id": "lin-fix", "pr_number": PR, "reviewed_sha": SHA},
    ))
    _seed_review_claim(queue._db_path, "lin-live")

    # Descendants of live (also carrying lineage_root_task_id=lin-root) — MUST be excluded
    queue.enqueue(TaskRequest(
        task_id="lin-desc-fix", task_type="implement", description="Later fix",
        branch="agent/lin", project="agent_crew",
        context={"repo": REPO, "prev_task_id": "lin-live", "lineage_root_task_id": "lin-root"},
    ))
    queue.submit_result("lin-desc-fix", TaskResult(
        task_id="lin-desc-fix", status="completed", summary="desc fix", commit=SHA, pr_number=PR,
    ))
    queue.patch_context("lin-desc-fix", {RESULT_COMMIT_CONTEXT_KEY: SHA})

    queue.enqueue(TaskRequest(
        task_id="lin-desc-rev", task_type="review", description="Later review",
        branch="agent/lin", project="agent_crew",
        context={"repo": REPO, "prev_task_id": "lin-desc-fix", "lineage_root_task_id": "lin-root",
                 "pr_number": PR, "reviewed_sha": SHA2, "allow_duplicate_review": True},
    ))
    queue.submit_result("lin-desc-rev", TaskResult(
        task_id="lin-desc-rev", status="completed", verdict="request_changes",
        summary="desc rev", findings=["F_DESC: must not appear"], pr_number=PR,
    ))
    queue.patch_context("lin-desc-rev", {"chatgpt_reply_comment_id": 44404})

    body = _render(queue, "lin-live", sha=SHA)["body"]
    prov = _section(body, "## Provenance (from crew tasks.db)", "## WHAT CHANGED")
    assert "UNKNOWN (ambiguous: 3 lineage members report head" in prov
    assert "lin-fix" in prov
    assert "lin-sib-fix" in prov
    assert "lin-retry-root" in prov
    assert "lin-desc-fix" not in prov
    assert len(prov.encode("utf-8")) < 1536

    prior = _section(body, "## PRIOR FINDINGS", "## CHECK LIST")
    assert "[lin-prev-rev | comment=11101] F0: from prev review" in prior
    assert "[lin-sib-rev | comment=22202] F1: from sibling review" in prior
    assert "[lin-retry-rev | comment=33303] F2: from retry review" in prior
    assert "F_DESC" not in prior
    assert "44404" not in prior


def test_f2_lineage_controls_cross_project_cancelled_cycle_missing_and_linear(queue):
    # 1. Linear positive control + cross-project isolation + cancelled retry without commit
    queue.enqueue(TaskRequest(
        task_id="ctrl-root", task_type="implement", description="Control root",
        branch="agent/ctrl", project="proj_a", context={"repo": REPO},
    ))
    queue.dequeue(agent="gemini", role="implementer", claimed_via="dispatcher")
    queue.record_dispatch("ctrl-root", channel="gemini_cli", agent="gemini", target="pid:1")
    queue.submit_result("ctrl-root", TaskResult(
        task_id="ctrl-root", status="completed", summary="CLASS-SWEEP: linear ok", commit=SHA, pr_number=PR,
    ))
    queue.patch_context("ctrl-root", {RESULT_COMMIT_CONTEXT_KEY: SHA})

    # Cross-project task referencing ctrl-root with same SHA + review finding
    queue.enqueue(TaskRequest(
        task_id="other-proj-impl", task_type="implement", description="Other project",
        branch="agent/ctrl", project="proj_b",
        context={"repo": REPO},
    ))
    queue.submit_result("other-proj-impl", TaskResult(
        task_id="other-proj-impl", status="completed", summary="other", commit=SHA, pr_number=PR,
    ))
    queue.patch_context("other-proj-impl", {
        RESULT_COMMIT_CONTEXT_KEY: SHA,
        "retry_of": "ctrl-root",
    })
    queue.enqueue(TaskRequest(
        task_id="other-proj-rev", task_type="review", description="Other proj rev",
        branch="agent/ctrl", project="proj_b",
        context={"repo": REPO, "prev_task_id": "other-proj-impl", "pr_number": PR, "reviewed_sha": SHA0},
    ))
    queue.submit_result("other-proj-rev", TaskResult(
        task_id="other-proj-rev", status="completed", verdict="request_changes",
        summary="other", findings=["F_OTHER_PROJ"], pr_number=PR,
    ))

    # Cancelled retry WITHOUT result_commit in proj_a
    queue.enqueue(TaskRequest(
        task_id="ctrl-cancelled-retry", task_type="implement", description="Cancelled retry",
        branch="agent/ctrl", project="proj_a",
        context={"repo": REPO},
    ))
    queue.patch_context("ctrl-cancelled-retry", {"retry_of": "ctrl-root"})
    _set_task_exec_cols(queue._db_path, "ctrl-cancelled-retry", status="cancelled")

    queue.enqueue(TaskRequest(
        task_id="ctrl-live", task_type="review", description=f"Review PR #{PR} for task ctrl-root.",
        branch="agent/ctrl", project="proj_a",
        context={"repo": REPO, "prev_task_id": "ctrl-root", "pr_number": PR, "reviewed_sha": SHA},
    ))
    _seed_review_claim(queue._db_path, "ctrl-live")

    body = _render(queue, "ctrl-live", sha=SHA)["body"]
    prov = _section(body, "## Provenance (from crew tasks.db)", "## WHAT CHANGED")
    assert "producer attempt binding: bound" in prov
    assert "producer family gemini != reviewer family chatgpt" in prov
    assert "other-proj-impl" not in prov
    assert "F_OTHER_PROJ" not in body

    # 2. Cancelled retry WITH matching result_commit triggers ambiguity (conservative)
    queue.patch_context("ctrl-cancelled-retry", {RESULT_COMMIT_CONTEXT_KEY: SHA})
    body_ambig = _render(queue, "ctrl-live", sha=SHA)["body"]
    prov_ambig = _section(body_ambig, "## Provenance (from crew tasks.db)", "## WHAT CHANGED")
    assert "UNKNOWN (ambiguous: 2 lineage members report head" in prov_ambig
    assert "ctrl-cancelled-retry" in prov_ambig

    # 3. Cycle control (root -> live back-edge) terminates without duplicating root or losing ancestors
    queue.patch_context("ctrl-root", {"prev_task_id": "ctrl-live"})
    with sqlite3.connect(queue._db_path) as conn:
        conn.row_factory = sqlite3.Row
        live = queue.get_task("ctrl-live")
        parsed = cr.gate._project_rows(conn, "proj_a")
        rows = cr._lineage_member_rows(conn, live, parsed, None)
        ids = [r["task_id"] for r in rows]
        assert ids.count("ctrl-root") == 1
        assert "ctrl-cancelled-retry" in ids
        assert "ctrl-live" not in ids

    queue.patch_context("ctrl-cancelled-retry", {RESULT_COMMIT_CONTEXT_KEY: SHA0})
    cycle_body = _render(queue, "ctrl-live")["body"]
    assert "producer attempt binding: UNKNOWN" in cycle_body
    assert "gemini != reviewer family" not in cycle_body

    # 4. Missing link control: two unrelated tasks referencing the same missing id stay disconnected
    queue.enqueue(TaskRequest(
        task_id="ghost-unrelated-impl", task_type="implement", description="Unrelated",
        branch="agent/g", project="proj_c",
        context={"repo": REPO, "prev_task_id": "missing-ghost-id"},
    ))
    queue.submit_result("ghost-unrelated-impl", TaskResult(
        task_id="ghost-unrelated-impl", status="completed", summary="u", commit=SHA, pr_number=PR,
    ))
    queue.patch_context("ghost-unrelated-impl", {RESULT_COMMIT_CONTEXT_KEY: SHA})
    queue.enqueue(TaskRequest(
        task_id="ghost-live", task_type="review", description=f"Review PR #{PR} for task missing-ghost-id.",
        branch="agent/g", project="proj_c",
        context={"repo": REPO, "prev_task_id": "missing-ghost-id", "pr_number": PR, "reviewed_sha": SHA},
    ))
    _seed_review_claim(queue._db_path, "ghost-live")
    body_ghost = _render(queue, "ghost-live", sha=SHA)["body"]
    assert "ghost-unrelated-impl" not in body_ghost
    assert "producer attempt binding: UNKNOWN" in body_ghost


# ---------------------------------------------------------------------------
# Review r0 Finding 3: multi-candidate 1.5KB budget, no silent acceptance or
# findings drops, 1 answer slot per multiline finding, effective acceptance seal
# ---------------------------------------------------------------------------

def test_f3_multi_candidate_provenance_budget_and_unmatched_events(queue):
    # 4 short producers reporting SHA (previously overflowed 1.5KB at 1,638+ bytes)
    queue.enqueue(TaskRequest(
        task_id="mc-root", task_type="implement", description="Root",
        branch="agent/mc", project="proj_mc4", context={"repo": REPO},
    ))
    for i in range(4):
        tid = f"mc-p{i}"
        queue.enqueue(TaskRequest(
            task_id=tid, task_type="implement", description=tid,
            branch="agent/mc", project="proj_mc4",
            context={"repo": REPO, "prev_task_id": "mc-root"},
        ))
        queue.submit_result(tid, TaskResult(
            task_id=tid, status="completed", summary="ok", commit=SHA, pr_number=PR,
        ))
        queue.patch_context(tid, {RESULT_COMMIT_CONTEXT_KEY: SHA})
        if i == 0:
            _insert_exec_event(queue._db_path, tid, "result", TS_UNMATCHED,
                               status="completed", outcome="completed")

    queue.enqueue(TaskRequest(
        task_id="mc-rev4", task_type="review", description=f"Review PR #{PR} for task mc-p0.",
        branch="agent/mc", project="proj_mc4",
        context={"repo": REPO, "prev_task_id": "mc-p0", "pr_number": PR, "reviewed_sha": SHA},
    ))
    _seed_review_claim(queue._db_path, "mc-rev4")

    body4 = _render(queue, "mc-rev4", sha=SHA)["body"]
    prov4 = _section(body4, "## Provenance (from crew tasks.db)", "## WHAT CHANGED")
    assert len(prov4.encode("utf-8")) < 1536
    for i in range(4):
        assert f"mc-p{i}" in prov4
    assert "unmatched" in prov4

    # 25 producers with longer IDs: exceeds ultra-compact ID list -> explicit recoverable omission count
    queue.enqueue(TaskRequest(
        task_id="mc25-root", task_type="implement", description="Root",
        branch="agent/mc25", project="proj_mc25", context={"repo": REPO},
    ))
    for i in range(25):
        tid = f"mc25-very-long-producer-candidate-task-identifier-{i:02d}"
        queue.enqueue(TaskRequest(
            task_id=tid, task_type="implement", description=tid,
            branch="agent/mc25", project="proj_mc25",
            context={"repo": REPO, "prev_task_id": "mc25-root"},
        ))
        queue.submit_result(tid, TaskResult(
            task_id=tid, status="completed", summary="ok", commit=SHA, pr_number=PR,
        ))
        queue.patch_context(tid, {RESULT_COMMIT_CONTEXT_KEY: SHA})
    queue.enqueue(TaskRequest(
        task_id="mc25-rev", task_type="review",
        description=f"Review PR #{PR} for task mc25-very-long-producer-candidate-task-identifier-00.",
        branch="agent/mc25", project="proj_mc25",
        context={"repo": REPO, "prev_task_id": "mc25-very-long-producer-candidate-task-identifier-00",
                 "pr_number": PR, "reviewed_sha": SHA},
    ))
    _seed_review_claim(queue._db_path, "mc25-rev")

    body25 = _render(queue, "mc25-rev", sha=SHA)["body"]
    prov25 = _section(body25, "## Provenance (from crew tasks.db)", "## WHAT CHANGED")
    assert len(prov25.encode("utf-8")) < 1536
    assert "25 lineage members report head" in prov25
    assert "more candidate(s) omitted to stay under 1.5 KB" in prov25
    assert "unmatched result event(s), to stay under 1.5 KB" in prov25


def test_f3_long_acceptance_does_not_silently_drop_tail(queue):
    long_verbatim = ("A" * 6000) + "\nMUST_FAIL_VERBATIM"
    long_root = ("R" * 6000) + "\nMUST_FAIL_ROOT"
    queue.enqueue(TaskRequest(
        task_id="impl-long-acc", task_type="implement", description=long_root,
        branch="agent/la", project="agent_crew", context={"repo": REPO},
    ))
    queue.submit_result("impl-long-acc", TaskResult(
        task_id="impl-long-acc", status="completed", summary="ok", commit=SHA, pr_number=PR,
    ))
    queue.patch_context("impl-long-acc", {RESULT_COMMIT_CONTEXT_KEY: SHA})

    queue.enqueue(TaskRequest(
        task_id="rev-long-acc", task_type="review", description=f"Review PR #{PR} for task impl-long-acc.",
        branch="agent/la", project="agent_crew",
        context={"repo": REPO, "prev_task_id": "impl-long-acc", "pr_number": PR,
                 "reviewed_sha": SHA, "acceptance_verbatim": long_verbatim},
    ))
    _seed_review_claim(queue._db_path, "rev-long-acc")

    req = _render(queue, "rev-long-acc", sha=SHA)
    assert "MUST_FAIL_VERBATIM" in req["body"]
    assert "MUST_FAIL_ROOT" in req["body"]
    assert cr._valid_request(req)

    # Beyond safety cap: explicit truncation notice + digest still tracks tail change
    huge_a = ("H" * (cr._ACCEPTANCE_MAX_CHARS + 50)) + "TAIL_A"
    huge_b = ("H" * (cr._ACCEPTANCE_MAX_CHARS + 50)) + "TAIL_B"
    queue.patch_context("rev-long-acc", {"acceptance_verbatim": huge_a})
    req_a = _render(queue, "rev-long-acc", sha=SHA)
    queue.patch_context("rev-long-acc", {"acceptance_verbatim": huge_b})
    req_b = _render(queue, "rev-long-acc", sha=SHA)
    assert "truncated; full_sha256=" in req_a["body"]
    assert req_a["semantic_scope"]["acceptance_digest"] != req_b["semantic_scope"]["acceptance_digest"]


def test_f3_multiline_findings_keep_one_answer_slot_and_no_silent_drops(queue):
    queue.enqueue(TaskRequest(
        task_id="impl-ml", task_type="implement", description="Spec",
        branch="agent/ml", project="agent_crew", context={"repo": REPO},
    ))
    queue.enqueue(TaskRequest(
        task_id="rev-ml-r0", task_type="review", description=f"Review PR #{PR} for task impl-ml.",
        branch="agent/ml", project="agent_crew",
        context={"repo": REPO, "prev_task_id": "impl-ml", "pr_number": PR, "reviewed_sha": SHA0},
    ))
    f1 = "P1: src/a.py:10 missing check\nRepro:\n```python\ncall_foo([])\n```\n" + ("x" * 260) + " MUST_KEEP_1"
    f2 = "P2: src/b.py:20 race condition\nExpected: atomic lock\nMUST_KEEP_2"
    queue.submit_result("rev-ml-r0", TaskResult(
        task_id="rev-ml-r0", status="completed", verdict="request_changes",
        summary="r0", findings=[f1, f2], pr_number=PR,
    ))
    queue.patch_context("rev-ml-r0", {"chatgpt_reply_comment_id": 55501})

    queue.enqueue(TaskRequest(
        task_id="fix-ml-r1", task_type="implement", description="Fix",
        branch="agent/ml", project="agent_crew",
        context={"repo": REPO, "prev_task_id": "rev-ml-r0"},
    ))
    queue.enqueue(TaskRequest(
        task_id="rev-ml-r1", task_type="review", description=f"Review PR #{PR} for task fix-ml-r1.",
        branch="agent/ml", project="agent_crew",
        context={"repo": REPO, "prev_task_id": "fix-ml-r1", "pr_number": PR, "reviewed_sha": SHA},
    ))
    _seed_review_claim(queue._db_path, "rev-ml-r1")

    body = _render(queue, "rev-ml-r1", sha=SHA)["body"]
    prior = _section(body, "## PRIOR FINDINGS", "## CHECK LIST")
    prior_lines = prior.splitlines()[1:]
    assert len(prior_lines) == 2
    assert prior.count("-> answer: [closed / still open / regressed]") == 2
    assert "call_foo([])" in prior_lines[0]
    assert "MUST_KEEP_1" in prior_lines[0]
    assert "MUST_KEEP_2" in prior_lines[1]


@pytest.mark.parametrize("invalid_link", [False, True])
def test_f3_changed_explicit_acceptance_changes_seal_and_blocks_sibling_adoption(
    queue, notices, pr_env, invalid_link,
):
    gh = FakeGh()
    gh.pull_files = lambda repo, number: [{"filename": "src/a.py", "additions": 2, "deletions": 1}]
    queue.enqueue(TaskRequest(
        task_id="impl-seal-acc", task_type="implement", description="Same root spec",
        branch="agent/sa", project="agent_crew", context={"repo": REPO},
    ))
    queue.dequeue(agent="gemini", role="implementer", claimed_via="dispatcher")
    queue.record_dispatch("impl-seal-acc", channel="gemini_cli", agent="gemini", target="pid:1")
    queue.submit_result("impl-seal-acc", TaskResult(
        task_id="impl-seal-acc", status="completed", summary="ok", commit=SHA, pr_number=PR,
    ))
    queue.patch_context("impl-seal-acc", {RESULT_COMMIT_CONTEXT_KEY: SHA})

    # R0 dispatched with Criterion v1, ends timed_out (terminal, no verdict)
    queue.enqueue(TaskRequest(
        task_id="rev-sa-r0", task_type="review", description=f"Review PR #{PR} for task impl-seal-acc.",
        branch="agent/sa", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA,
                 "prev_task_id": "impl-seal-acc", "acceptance_verbatim": "Criterion v1"},
    ))
    import time as _time
    t0 = _time.time() - 500.0
    assert _dispatch(queue, gh, now=t0).action == "dispatched"
    _, req0, bind0 = queue.review_request_state("rev-sa-r0", SHA)
    assert cr._valid_request(req0)
    queue.submit_result("rev-sa-r0", TaskResult(
        task_id="rev-sa-r0", status="timed_out", summary="timed out", pr_number=PR,
    ))
    at = queue.get_exec_state("rev-sa-r0")["result_posted_at"]

    # Late ChatGPT approve reply arrives AFTER R0's result_posted_at, addressed to R0
    gh.reply(REPO, PR, _reply(task_id="rev-sa-r0", verdict="VERDICT: approve",
                              text="Approved v1"), created_at=at + 100.0)

    # R1 on SAME HEAD and SAME root, but CHANGED explicit acceptance_verbatim!
    queue.enqueue(TaskRequest(
        task_id="rev-sa-r1", task_type="review", description=f"Review PR #{PR} for task impl-seal-acc.",
        branch="agent/sa", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA,
                 "prev_task_id": "rev-sa-r0", "acceptance_verbatim": "Criterion v2 (stricter)"},
    ))
    if invalid_link:
        queue.patch_context("rev-sa-r1", {"parent_task_id": 42, "acceptance_verbatim": "Criterion v1"})
    assert _dispatch(queue, gh, now=at + 200.0).action == "dispatched"
    _, req1, bind1 = queue.review_request_state("rev-sa-r1", SHA)
    assert cr._valid_request(req1)
    if invalid_link:
        assert req1["lineage"] is None
        assert not req1["semantic_scope"]["root_known"]
        assert "Same root spec" not in req1["body"]
        assert "producer attempt binding: UNKNOWN" in req1["body"]
    else:
        assert req0["semantic_scope"]["acceptance_digest"] != req1["semantic_scope"]["acceptance_digest"]
    assert req0["semantic_scope"] != req1["semantic_scope"]
    assert req0["rid"] != req1["rid"]

    # #1010 adoption verification still works on R1's own posted comment
    r1_comment = [c for c in gh.comments(REPO, PR) if f"task=rev-sa-r1 " in c["body"]][0]
    assert cr._verified(req1, cr._observed(r1_comment, req1["thread"]))

    # Neither a scope change nor unresolved lineage permits adoption.
    outcomes = cr.reconcile_chatgpt_reviews(
        queue, gh=gh, now=at + 300.0, submit_review_result_fn=queue.submit_result,
    )
    assert [o.action for o in outcomes] == ["still_waiting"]
    assert queue.get_task("rev-sa-r1").verdict is None

    # Positive control: R2 with SAME acceptance_verbatim ("Criterion v1") CAN adopt R0's reply
    queue.submit_result("rev-sa-r1", TaskResult(
        task_id="rev-sa-r1", status="timed_out", summary="timed out", pr_number=PR,
    ))
    queue.enqueue(TaskRequest(
        task_id="rev-sa-r2", task_type="review", description=f"Review PR #{PR} for task impl-seal-acc.",
        branch="agent/sa", project="agent_crew",
        context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA,
                 "prev_task_id": "rev-sa-r0", "acceptance_verbatim": "Criterion v1"},
    ))
    assert _dispatch(queue, gh, now=at + 400.0).action == "dispatched"
    _, req2, _ = queue.review_request_state("rev-sa-r2", SHA)
    assert req2["semantic_scope"]["acceptance_digest"] == req0["semantic_scope"]["acceptance_digest"]
    outcomes2 = cr.reconcile_chatgpt_reviews(
        queue, gh=gh, now=at + 500.0, submit_review_result_fn=queue.submit_result,
    )
    assert [o.action for o in outcomes2] == ["review_completed"]
    assert queue.get_task("rev-sa-r2").verdict == "approve"


def _current_pair(queue, description="Spec", summary="RT1: current evidence"):
    queue.enqueue(TaskRequest(task_id="source", task_type="implement", description=description,
                              branch="agent/current", project="agent_crew", context={"repo": REPO}))
    assert queue.dequeue(agent="gemini", role="implementer", claimed_via="dispatcher").task_id == "source"
    queue.record_dispatch("source", channel="gemini_cli", agent="gemini", target="pid:1")
    queue.submit_result("source", TaskResult(task_id="source", status="completed", summary=summary,
                                            commit=SHA, pr_number=PR))
    queue.patch_context("source", {RESULT_COMMIT_CONTEXT_KEY: SHA})
    queue.enqueue(TaskRequest(task_id="current", task_type="review", branch="agent/current",
                              project="agent_crew", description=f"Review PR #{PR} for task source.",
                              context=dict(repo=REPO, prev_task_id="source", reviewed_sha=SHA, pr_number=PR)))


@pytest.mark.parametrize("case", ["pending", "completed", "timed_out", "result", "new_claim",
                                  "attempt", "expired", "no_owner", "wrong_agent", "wrong_target",
                                  "no_dispatch", "requeued", "cancelled", "dispatcher_failed", "force_failed",
                                  "claim_attempt"])
def test_current_claim_rejects_stale_evidence(queue, case):
    _current_pair(queue)
    _seed_review_claim(queue._db_path, "current")
    assert "gemini != reviewer family chatgpt" in _render(queue, "current")["body"]
    if case == "no_dispatch":
        with sqlite3.connect(queue._db_path) as conn:
            conn.execute("DELETE FROM task_exec_events WHERE task_id='current' AND event='dispatched'")
    elif case == "claim_attempt":
        with sqlite3.connect(queue._db_path) as conn:
            conn.execute("UPDATE task_exec_events SET fields=json_set(fields, '$.attempt', 2) "
                         "WHERE task_id='current' AND event='claimed'")
    elif case in ("result", "requeued", "cancelled", "dispatcher_failed", "force_failed"):
        _insert_exec_event(queue._db_path, "current", case, TS_REV_CLAIM + 2, status="completed")
    elif case == "new_claim":
        _insert_exec_event(queue._db_path, "current", "claimed", TS_REV_CLAIM + 2, agent="codex")
        _set_task_exec_cols(queue._db_path, "current", claimed_by_agent="codex", claimed_at=TS_REV_CLAIM + 2)
    else:
        change = dict(attempt=dict(dispatch_attempt=2), expired=dict(lease_expires_at=TS_REV_CLAIM + 2),
                      no_owner=dict(lease_owner=None), wrong_agent=dict(dispatch_agent="claude"),
                      wrong_target=dict(dispatch_target="elsewhere#1"))
        _set_task_exec_cols(queue._db_path, "current", **change.get(case, dict(status=case)))
    body = _render(queue, "current")["body"]
    assert "reviewer family UNKNOWN" in body
    assert "!= reviewer family" not in body


@pytest.mark.parametrize("retry", [False, True])
def test_current_real_dispatch_and_recovery(queue, pr_env, retry):
    _current_pair(queue)
    gh = FakeGh()
    if retry:
        gh.login = None
        assert _dispatch(queue, gh, now=1000).action == "github_unavailable"
        gh.login = "truhojunbot-tech"
        queue.patch_context("current", {"push_not_before": 0})
    assert _dispatch(queue, gh, now=1100).action == "dispatched"
    body = gh.posted[0][2]
    assert "gemini != reviewer family chatgpt" in body
    assert f"attempt: {1 + retry}" in _section(body, "### Review claim", "### Family")
    queue.requeue("current", reason="recover")
    assert _dispatch(queue, gh, now=1200).action == "request_adopted"
    assert len(gh.posted) == 1
    assert queue.review_request_state("current", SHA)[1]["body"] == body


@pytest.mark.parametrize("bad", [42, "missing", "other", "foreign", "current"])
def test_mixed_lineage_never_certifies_valid_seed(queue, bad, pr_env):
    _current_pair(queue)
    for name in ("other", "foreign"):
        queue.enqueue(TaskRequest(task_id=name, task_type="implement", description="Unrelated",
                                  branch="agent/other", project="elsewhere" if name == "foreign" else "agent_crew",
                                  context={"repo": REPO}))
    queue.patch_context("current", {"parent_task_id": bad})
    gh = FakeGh()
    assert _dispatch(queue, gh, now=1000).action == "dispatched"
    _, request, binding = queue.review_request_state("current", SHA)
    assert binding and cr._valid_request(request) and request["lineage"] is None
    body = request["body"]
    assert "- task: source |" in body and "producer attempt binding: UNKNOWN" in body
    assert "producer family UNKNOWN" in body and "RT1: current evidence" not in body
    assert not request["semantic_scope"]["root_known"]


@pytest.mark.parametrize("bad_link", [{"parent_task_id": "missing"}, {"parent_task_id": "third"},
                                       {"external_operation_id": "unrecorded"}])
def test_incompatible_sibling_is_diagnostic_only(queue, bad_link):
    _current_pair(queue)
    queue.enqueue(TaskRequest(task_id="other", task_type="implement", description="Unrelated",
                              branch="agent/other", project="agent_crew", context={"repo": REPO}))
    queue.enqueue(TaskRequest(task_id="bridge", task_type="review", description="Unrelated",
                              branch="agent/other", project="agent_crew", context={"repo": REPO}))
    queue.submit_result("bridge", TaskResult(task_id="bridge", status="completed", summary="review",
                                             verdict="request_changes", findings=["unrelated finding"]))
    queue.patch_context("bridge", {"prev_task_id": "source", "parent_task_id": "other"})
    queue.patch_context("current", {"prev_task_id": "other"})
    _seed_review_claim(queue._db_path, "current")
    body = _render(queue, "current")["body"]
    assert "unrelated finding" not in body
    assert "producer attempt binding: UNKNOWN" in body and "RT1: current evidence" not in body
    queue.patch_context("source", {"retry_of": "other"})
    body = _render(queue, "current")["body"]
    assert "unrelated finding" in body and "RT1: current evidence" in body
    queue.enqueue(TaskRequest(task_id="third", task_type="implement", description="Another root",
                              branch="agent/third", project="agent_crew", context={"repo": REPO}))
    queue.patch_context("source", bad_link)
    body = _render(queue, "current")["body"]
    assert "- task: source |" in body and "producer attempt binding: UNKNOWN" in body
    assert "unrelated finding" not in body and "RT1: current evidence" not in body


@pytest.mark.parametrize("combined", [True, False])
def test_combined_envelope_before_freeze_and_lost_response(queue, pr_env, combined):
    class LimitedGh(FakeGh):
        def post_comment(self, repo, number, body):
            assert len(body) <= 65536
            super().post_comment(repo, number, body)
            return None

    if combined:
        queue.enqueue(TaskRequest(task_id="root", task_type="implement", description="根" * 32000,
                                  branch="agent/current", project="agent_crew", context={"repo": REPO}))
        queue.submit_result("root", TaskResult(task_id="root", status="completed", summary="initial"))
        _current_pair(queue, "Fix", "\n".join(f"RT1: check {n}" for n in range(36)) + "\n" + "Z" * 10000)
        queue.patch_context("source", {"prev_task_id": "root"})
    else:
        _current_pair(queue)
    queue.enqueue(TaskRequest(task_id="prior", task_type="review", description="prior",
                              branch="agent/current", project="agent_crew",
                              context=dict(repo=REPO, prev_task_id="source", reviewed_sha=SHA0, pr_number=PR)))
    queue.submit_result("prior", TaskResult(task_id="prior", status="completed", summary="review",
                                            verdict="request_changes",
                                            findings=["🧪\n" * 70000] + ["item"] * (40 if combined else 0)))
    queue.patch_context("prior", {"chatgpt_reply_comment_id": 123456})
    gh = LimitedGh()
    if combined:
        queue.patch_context("current", {"acceptance_verbatim": "A" * 32000})
        _set_task_exec_cols(queue._db_path, "current", description="C" * 32000)
        gh.pull_files = lambda *_: ["long/file" * 10000]
    assert _dispatch(queue, gh, now=1000).action == "dispatched"
    _, request, binding = queue.review_request_state("current", SHA)
    body = request["body"]
    assert cr._valid_request(request) and binding and gh.posted[0][2] == body
    if combined:
        assert "root.description" in body and "current.context.acceptance_verbatim" in body
        assert "## This correction" in body and "all 41" in body
    for ref in ("current.description", "source.summary", "prior", "123456", "Incomplete coverage", "before PASS"):
        assert ref in body
    assert body.split("\n")[-4] == cr.reply_header("current", SHA, request["rid"])


def _dispatch_and_read_back(queue, gh=None):
    gh = gh or FakeGh()
    assert _dispatch(queue, gh, now=1100).action == "dispatched"
    _, request, binding = queue.review_request_state("current", SHA)
    assert binding and cr._valid_request(request)
    assert request["body"] == gh.posted[0][2]
    assert cr._verified(request, cr._observed(gh.comments(REPO, PR)[0], request["thread"]))
    queue.requeue("current", reason="recover")
    assert _dispatch(queue, gh, now=1200).action == "request_adopted"
    assert len(gh.posted) == 1
    assert queue.review_request_state("current", SHA)[1] == request
    return request


def test_retry_only_canonical_spec(queue, pr_env):
    _current_pair(queue, description="Retry only")
    queue.enqueue(TaskRequest(task_id="original", task_type="implement", description="Require X",
                              branch="agent/current", project="agent_crew", context={"repo": REPO}))
    queue.patch_context("original", {"acceptance_verbatim": "Required root clause"})
    queue.patch_context("source", {"retry_of": "original"})
    queue.patch_context("current", {"acceptance_verbatim": "Also verify Y"})
    request = _dispatch_and_read_back(queue)
    body = request["body"]
    assert "## Root acceptance (lineage root original)\nRequire X" in body
    assert "Required root clause" in body
    assert "Retry only" not in body and "Also verify Y" in body
    assert "## This correction\n- task: source" in body
    assert request["semantic_scope"]["root_known"]
    assert "gemini != reviewer family chatgpt" in body


@pytest.mark.parametrize("link", ["predecessor", "sibling", "foreign"])
def test_prior_history_coverage(queue, pr_env, link):
    _current_pair(queue)
    queue.enqueue(TaskRequest(task_id="prior", task_type="review", description="Prior review",
                              branch="agent/current", project="agent_crew",
                              context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA0}))
    queue.submit_result("prior", TaskResult(task_id="prior", status="completed", summary="RC",
                                            verdict="request_changes", findings=["Unverified finding"]))
    queue.patch_context("prior", {"chatgpt_reply_comment_id": 76543})
    if link == "predecessor":
        queue.patch_context("source", {"prev_task_id": "prior"})
        queue.patch_context("prior", {"parent_task_id": "missing"})
    elif link == "sibling":
        queue.patch_context("prior", {"prev_task_id": "source", "parent_task_id": "missing"})
    request = _dispatch_and_read_back(queue)
    body = request["body"]
    history = _section(body, "## PRIOR FINDINGS", "## CHECK LIST")
    assert "Unverified finding" not in body
    if link == "foreign":
        assert "76543" not in body and "(none)" in history
        assert request["semantic_scope"]["root_known"]
    else:
        assert "prior | comment=76543" in history and "(none)" not in history
        assert "incomplete coverage / UNKNOWN" in body and "reconcile" in body and "before PASS" in body
        assert not request["semantic_scope"]["root_known"]
        if link == "predecessor":
            assert "Spec" not in body and "missing" in history


@pytest.mark.parametrize("ts", [1e20, 253402300800.0, TS_RESULT])
@pytest.mark.parametrize("identity", ["producer", "reviewer", "dispatch"])
def test_dispatch_provenance_time(queue, pr_env, notices, monkeypatch, ts, identity):
    _current_pair(queue)
    original = cr._request_body

    def with_persisted_time(*args, **kwargs):
        with sqlite3.connect(queue._db_path) as conn:
            if identity == "producer":
                conn.execute("UPDATE task_exec_events SET at=? WHERE task_id='source' AND event='result'", (ts,))
                conn.execute("UPDATE task_exec_events SET at=1100 WHERE task_id='source' AND event!='result'")
            elif identity == "dispatch":
                conn.execute("UPDATE task_exec_events SET at=? WHERE task_id='current' AND event='dispatched'", (ts,))
                conn.execute("UPDATE tasks SET dispatched_at=? WHERE task_id='current'", (ts,))
            else:
                conn.execute("UPDATE task_exec_events SET at=? WHERE task_id='current' AND event='claimed'", (ts,))
                conn.execute("UPDATE tasks SET claimed_at=? WHERE task_id='current'", (ts,))
        return original(*args, **kwargs)

    monkeypatch.setattr(cr, "_request_body", with_persisted_time)
    body = _dispatch_and_read_back(queue)["body"]
    label = {"producer": "result_at", "reviewer": "claimed_at", "dispatch": "dispatched_at"}[identity]
    if ts == TS_RESULT:
        assert "gemini != reviewer family chatgpt" in body
        if identity != "dispatch":
            assert f"{label}: {_iso(ts)}" in body
    else:
        assert f"{label}: (invalid)" in body and "!= reviewer family" not in body
        assert f"{identity if identity == 'producer' else 'reviewer'} family UNKNOWN" in body


# ---------------------------------------------------------------------------
# #1261 supersede of #1263 (ChatGPT c7785583182): historical rows are identified
# but not trusted. A quarantined or unreadable root / predecessor / contributor
# row, or a historical clock of the wrong type, degrades to the existing
# incomplete-coverage path instead of aborting the request.
# ---------------------------------------------------------------------------

def _quarantine(db_path: str, task_id: str, findings: str = "[42]") -> None:
    """Store a legacy findings value, then run the real legacy migrations on it."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("UPDATE tasks SET findings=? WHERE task_id=?", (findings, task_id))
        conn.execute("DELETE FROM task_metadata_migrations WHERE name IN "
                     "('legacy_dict_findings_v1', 'legacy_task_rows_v1')")
        TaskQueue._migrate_legacy_findings(conn)
        TaskQueue._migrate_legacy_task_rows(conn)
        conn.commit()
        assert conn.execute("SELECT quarantine_field FROM tasks WHERE task_id=?",
                            (task_id,)).fetchone()[0] == "findings"


def _no_sibling_adoption(queue, gh):
    """A reply tagged with the quarantined row is never adopted for ``current``."""
    gh.reply(REPO, PR, _reply(task_id="prior", sha=SHA))
    outcome, = [o for o in cr.reconcile_chatgpt_reviews(queue, gh=gh, now=1300)
                if o.task_id == "current"]
    assert outcome.action == "still_waiting"
    assert queue.get_task("current").status == "in_progress"
    assert not [e for e in queue.get_exec_state("current")["events"]
                if e["event"] == cr.SIBLING_ADOPTED_EVENT]


def test_quarantined_root_is_identified_not_trusted(queue, pr_env, notices):
    _current_pair(queue, description="Retry only")
    queue.enqueue(TaskRequest(task_id="original", task_type="implement", description="Require X",
                              branch="agent/current", project="agent_crew", context={"repo": REPO}))
    queue.patch_context("original", {"acceptance_verbatim": "Required root clause"})
    queue.patch_context("source", {"retry_of": "original"})
    _quarantine(queue._db_path, "original")
    gh = FakeGh()
    request = _dispatch_and_read_back(queue, gh)
    body = request["body"]
    assert not request["semantic_scope"]["root_known"]
    history = _section(body, "## PRIOR FINDINGS", "## CHECK LIST")
    assert "incomplete coverage / UNKNOWN (diagnostic only): original" in history
    assert "quarantined findings" in history
    assert "Require X" not in body and "Required root clause" not in body
    assert "Retry only" not in body
    assert "## Root acceptance (lineage root unknown)" in body
    assert "reconcile" in body and "before PASS" in body
    assert "- task: source |" in body
    _no_sibling_adoption(queue, gh)
    assert not [n for n in notices if "intent_failed" in n[1]]


def test_same_root_prior_rc_with_quarantined_findings(queue, pr_env, notices):
    _current_pair(queue)
    queue.enqueue(TaskRequest(task_id="prior", task_type="review", description="Prior review",
                              branch="agent/current", project="agent_crew",
                              context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA0,
                                       "prev_task_id": "source"}))
    queue.submit_result("prior", TaskResult(task_id="prior", status="completed", summary="RC",
                                            verdict="request_changes", findings=["Quarantined text"]))
    queue.patch_context("prior", {"chatgpt_reply_comment_id": 76543})
    _quarantine(queue._db_path, "prior", '["Quarantined text", 42]')
    gh = FakeGh()
    assert _dispatch(queue, gh, now=1100).action == "dispatched"
    _, request, binding = queue.review_request_state("current", SHA)
    assert binding and cr._valid_request(request) and request["body"] == gh.posted[0][2]
    queue.requeue("current", reason="recover")
    assert _dispatch(queue, gh, now=1200).action == "request_adopted"
    assert len(gh.posted) == 1 and queue.review_request_state("current", SHA)[1] == request
    body = request["body"]
    history = _section(body, "## PRIOR FINDINGS", "## CHECK LIST")
    assert "incomplete coverage / UNKNOWN (diagnostic only): prior | comment=76543" in history
    assert "Quarantined text" not in body and "42" not in history.split("prior | comment")[0]
    assert not request["semantic_scope"]["root_known"]
    assert "## Root acceptance (lineage root source)\nSpec" in body
    _no_sibling_adoption(queue, gh)


@pytest.mark.parametrize("bad", ["invalid", b"\x00"])
@pytest.mark.parametrize("column", ["result_posted_at", "created_at"])
def test_mixed_type_history_clocks_order_and_seal(queue, pr_env, bad, column):
    _current_pair(queue)
    for name, sha, finding, at in (("early", SHA0, "Early finding", 1000.0),
                                   ("odd", SHA1, "Odd finding", 2000.0),
                                   ("late", SHA2, "Late finding", 3000.0)):
        queue.enqueue(TaskRequest(task_id=name, task_type="review", description="Prior",
                                  branch="agent/current", project="agent_crew",
                                  context={"repo": REPO, "pr_number": PR, "reviewed_sha": sha,
                                           "prev_task_id": "source"}))
        queue.submit_result(name, TaskResult(task_id=name, status="completed", summary="RC",
                                             verdict="request_changes", findings=[finding]))
        _set_task_exec_cols(queue._db_path, name, result_posted_at=at, created_at=at)
    with sqlite3.connect(queue._db_path) as conn:
        conn.execute(f"UPDATE tasks SET {column}=? WHERE task_id='odd'", (bad,))
        if column == "created_at":
            conn.execute("UPDATE tasks SET result_posted_at=? WHERE task_id='odd'", (bad,))
        assert conn.execute(f"SELECT typeof({column}) FROM tasks WHERE task_id='odd'"
                            ).fetchone()[0] == ("text" if bad == "invalid" else "blob")
    request = _dispatch_and_read_back(queue)
    history = _section(request["body"], "## PRIOR FINDINGS", "## CHECK LIST")
    for finding in ("Early finding", "Odd finding", "Late finding"):
        assert finding in history
    order = ["Early finding", "Odd finding", "Late finding"]
    if column == "created_at":  # no valid clock at all: after every dated row
        order = ["Early finding", "Late finding", "Odd finding"]
    assert [history.index(f) for f in order] == sorted(history.index(f) for f in order)
    lines = history.splitlines()
    assert "order UNKNOWN" in next(line for line in lines if "Odd finding" in line)
    assert not [line for line in lines if "order UNKNOWN" in line and "Odd finding" not in line]


def test_prior_approval_with_invalid_created_at(queue, pr_env):
    _current_pair(queue)
    queue.enqueue(TaskRequest(task_id="approval", task_type="review", description="Prior",
                              branch="agent/current", project="agent_crew",
                              context={"repo": REPO, "pr_number": PR, "reviewed_sha": SHA0,
                                       "prev_task_id": "source"}))
    queue.submit_result("approval", TaskResult(task_id="approval", status="completed",
                                               summary="ok", verdict="approve", findings=[]))
    _set_task_exec_cols(queue._db_path, "approval", created_at="invalid", result_posted_at="invalid")
    request = _dispatch_and_read_back(queue)
    assert "## Root acceptance (lineage root source)\nSpec" in request["body"]


def test_sort_keys_are_typed_and_deterministic():
    rows = [{"task_id": t, "created_at": c} for t, c in
            (("c", "invalid"), ("b", 5.0), ("a", None), ("d", b"x"), ("e", 1), ("f", float("nan")))]
    assert [r["task_id"] for r in sorted(rows, key=cr._row_order_key)] == ["a", "e", "b", "c", "d", "f"]


def test_quarantined_predecessor_is_not_replaced_by_an_older_row(queue, pr_env):
    """An unreadable nearest correction ends the walk: no older implement is
    promoted to 'This correction' and no older review supplies the diff base."""
    queue.enqueue(TaskRequest(task_id="root", task_type="implement", description="Root spec",
                              branch="agent/current", project="agent_crew", context={"repo": REPO}))
    queue.submit_result("root", TaskResult(task_id="root", status="completed", summary="initial"))
    queue.enqueue(TaskRequest(task_id="r0", task_type="review", description="r0",
                              branch="agent/current", project="agent_crew",
                              context=dict(repo=REPO, prev_task_id="root", reviewed_sha=SHA0, pr_number=PR)))
    queue.submit_result("r0", TaskResult(task_id="r0", status="completed", summary="RC",
                                         verdict="request_changes", findings=["Old finding"]))
    _current_pair(queue, "Fix round")
    queue.patch_context("source", {"prev_task_id": "r0"})
    _quarantine(queue._db_path, "source", "[42]")
    request = _dispatch_and_read_back(queue)
    body = request["body"]
    history = _section(body, "## PRIOR FINDINGS", "## CHECK LIST")
    assert "incomplete coverage / UNKNOWN (diagnostic only): source | quarantined findings" in history
    assert "## This correction" not in body and "Fix round" not in body
    assert "## Root acceptance (lineage root root)\nRoot spec" in body
    assert "Old finding" in history
    assert "RT1: current evidence" not in body
    assert not request["semantic_scope"]["root_known"]


# ---------------------------------------------------------------------------
# #1261 coordinator finding 7801653333 (RCA items 2-3):
# (a) read pulls/N/reviews + detect off-format replies -> record once on row,
#     emit 1 alert, row stays in_progress, no duplicate task, COMMENTED != PASS.
# (b) configurable alert deadline shorter than 12h timeout -> 1 alert per
#     request, no duplicate task, existing timeout path intact.
# ---------------------------------------------------------------------------

def _task_count(queue: TaskQueue) -> int:
    with sqlite3.connect(queue._db_path) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0])


@pytest.mark.parametrize("state", ["COMMENTED", "APPROVED", "CHANGES_REQUESTED"])
@pytest.mark.parametrize("review_id", [50, 500])  # real GitHub review ids can be < comment ids
def test_pull_review_after_request_alerts_once_stays_in_progress_never_pass(
    queue, pr_env, notices, state, review_id,
):
    _current_pair(queue)
    gh = FakeGh()
    assert _dispatch(queue, gh, now=1000.0).action == "dispatched"
    before_tasks = _task_count(queue)
    submitted = []

    review = gh.add_pull_review(
        REPO, PR,
        body="Looks good to me — PASS (no protocol header)",
        state=state,
        submitted_at=1060.0,
        review_id=review_id,
    )
    outcomes = cr.reconcile_chatgpt_reviews(
        queue, gh=gh, now=1100.0,
        submit_review_result_fn=lambda *a, **kw: submitted.append((a, kw)) or {"status": "ok"},
    )
    assert [o.action for o in outcomes] == ["still_waiting"]
    assert submitted == []
    task = queue.get_task("current")
    assert task.status == "in_progress"
    assert task.verdict is None
    assert _task_count(queue) == before_tasks  # no duplicate review task

    recorded = task.context.get("chatgpt_offformat_reply")
    assert recorded is not None
    assert recorded["id"] == review["id"]
    assert recorded["url"] == review["html_url"]
    assert recorded["kind"] == "pull_review"
    assert recorded["state"] == state

    alert_notices = [n for n in notices if n[1] == "chatgpt_review_offformat_reply"]
    assert len(alert_notices) == 1
    assert alert_notices[0][0] == "current"
    assert str(review["id"]) in alert_notices[0][2]
    assert review["html_url"] in alert_notices[0][2]


def test_offformat_issue_comment_after_request_alerts_once_stays_in_progress(
    queue, pr_env, notices,
):
    _current_pair(queue)
    gh = FakeGh()
    assert _dispatch(queue, gh, now=1000.0).action == "dispatched"
    before_tasks = _task_count(queue)
    submitted = []

    url = f"https://github.com/{REPO}/pull/{PR}#issuecomment-999111"
    comment = gh.reply(
        REPO, PR,
        "LGTM, verified diff manually.\nVERDICT: approve",
        created_at=1080.0,
        html_url=url,
    )
    outcomes = cr.reconcile_chatgpt_reviews(
        queue, gh=gh, now=1100.0,
        submit_review_result_fn=lambda *a, **kw: submitted.append((a, kw)) or {"status": "ok"},
    )
    assert [o.action for o in outcomes] == ["still_waiting"]
    assert submitted == []
    task = queue.get_task("current")
    assert task.status == "in_progress"
    assert task.verdict is None
    assert _task_count(queue) == before_tasks  # no duplicate review task

    recorded = task.context.get("chatgpt_offformat_reply")
    assert recorded is not None
    assert recorded["id"] == comment["id"]
    assert recorded["url"] == url
    assert recorded["kind"] == "issue_comment"

    alert_notices = [n for n in notices if n[1] == "chatgpt_review_offformat_reply"]
    assert len(alert_notices) == 1
    assert alert_notices[0][0] == "current"
    assert url in alert_notices[0][2]


@pytest.mark.parametrize("via", ["pull_review", "issue_comment"])
def test_same_offformat_reply_across_three_polls_emits_single_alert(
    queue, pr_env, notices, via,
):
    _current_pair(queue)
    gh = FakeGh()
    assert _dispatch(queue, gh, now=1000.0).action == "dispatched"
    before_tasks = _task_count(queue)

    if via == "pull_review":
        entry = gh.add_pull_review(
            REPO, PR, body="COMMENTED review without header",
            state="COMMENTED", submitted_at=1050.0,
        )
    else:
        entry = gh.reply(
            REPO, PR, "Prose review comment without header",
            created_at=1050.0,
            html_url=f"https://github.com/{REPO}/pull/{PR}#issuecomment-888222",
        )

    poll_reads = []
    orig_comments = gh.comments
    gh.comments = lambda repo, number: poll_reads.append((repo, number)) or orig_comments(repo, number)

    for poll_now in (1100.0, 1500.0, 1900.0):
        outcomes = cr.reconcile_chatgpt_reviews(
            queue, gh=gh, now=poll_now,
            submit_review_result_fn=lambda *a, **kw: pytest.fail("off-format reply must not submit"),
        )
        assert [o.action for o in outcomes] == ["still_waiting"]

    assert len(poll_reads) == 3  # 3 actual polls, none skipped by poll_seconds()
    task = queue.get_task("current")
    assert task.status == "in_progress"
    assert task.verdict is None
    assert _task_count(queue) == before_tasks
    assert task.context["chatgpt_offformat_reply"]["id"] == entry["id"]
    alert_notices = [n for n in notices if n[1] == "chatgpt_review_offformat_reply"]
    assert len(alert_notices) == 1


@pytest.mark.parametrize("verdict,text", [
    ("approve", "All prior findings closed and verified."),
    ("request_changes", "src/agent_crew/chatgpt_review.py:10 concrete finding text"),
])
def test_valid_header_reply_uses_normal_verdict_path_with_no_alert(
    queue, pr_env, notices, verdict, text,
):
    _current_pair(queue)
    gh = FakeGh()
    assert _dispatch(queue, gh, now=1000.0).action == "dispatched"

    gh.reply(
        REPO, PR,
        _reply(task_id="current", verdict=f"VERDICT: {verdict}", text=text),
        created_at=1100.0,
    )
    outcomes = cr.reconcile_chatgpt_reviews(
        queue, gh=gh, now=1150.0, submit_review_result_fn=queue.submit_result,
    )
    assert [o.action for o in outcomes] == ["review_completed"]
    task = queue.get_task("current")
    assert task.status == "completed"
    assert task.verdict == verdict
    assert "chatgpt_offformat_reply" not in task.context
    assert "chatgpt_alert_sent_at" not in task.context
    assert notices == []


def test_valid_header_reply_after_commented_review_still_completes_normally(
    queue, pr_env, notices,
):
    _current_pair(queue)
    gh = FakeGh()
    assert _dispatch(queue, gh, now=1000.0).action == "dispatched"

    gh.add_pull_review(
        REPO, PR, body="Initial notes without header",
        state="COMMENTED", submitted_at=1050.0,
    )
    assert [o.action for o in cr.reconcile_chatgpt_reviews(
        queue, gh=gh, now=1100.0, submit_review_result_fn=queue.submit_result,
    )] == ["still_waiting"]
    assert len([n for n in notices if n[1] == "chatgpt_review_offformat_reply"]) == 1

    gh.reply(
        REPO, PR,
        _reply(task_id="current", verdict="VERDICT: approve", text="All closed"),
        created_at=1450.0,
    )
    outcomes = cr.reconcile_chatgpt_reviews(
        queue, gh=gh, now=1500.0, submit_review_result_fn=queue.submit_result,
    )
    assert [o.action for o in outcomes] == ["review_completed"]
    assert queue.get_task("current").verdict == "approve"
    assert len([n for n in notices if n[1] == "chatgpt_review_offformat_reply"]) == 1


def test_no_reply_past_alert_deadline_emits_one_alert_no_duplicate_task_and_preserves_timeout(
    queue, notices, monkeypatch,
):
    monkeypatch.setenv(cr._ENV_CARRIER, "pr")
    monkeypatch.setenv(cr._ENV_ALERT_S, "600")
    monkeypatch.setenv(cr._ENV_REPOST_S, "3000")
    monkeypatch.setenv(cr._ENV_TIMEOUT_S, "5000")

    _current_pair(queue)
    gh = FakeGh()
    assert _dispatch(queue, gh, now=1000.0).action == "dispatched"
    before_tasks = _task_count(queue)

    # Before alert deadline (elapsed=500s < 600s): no alert.
    assert [o.action for o in cr.reconcile_chatgpt_reviews(
        queue, gh=gh, now=1500.0,
        submit_review_result_fn=lambda *a, **kw: pytest.fail("unexpected verdict"),
    )] == ["still_waiting"]
    assert notices == []

    # Past alert deadline (elapsed=900s >= 600s, < 5000s timeout): exactly 1 alert, still in_progress.
    assert [o.action for o in cr.reconcile_chatgpt_reviews(
        queue, gh=gh, now=1900.0,
        submit_review_result_fn=lambda *a, **kw: pytest.fail("unexpected verdict"),
    )] == ["still_waiting"]
    task = queue.get_task("current")
    assert task.status == "in_progress"
    assert task.verdict is None
    assert task.context["chatgpt_alert_sent_at"] == 1900.0
    assert _task_count(queue) == before_tasks  # no duplicate task
    alert_notices = [n for n in notices if n[1] == "chatgpt_review_no_verdict_alert"]
    assert len(alert_notices) == 1
    assert alert_notices[0][0] == "current"

    # Subsequent polls before timeout: still only 1 alert and no duplicate task.
    for poll_now in (2300.0, 2700.0):
        assert [o.action for o in cr.reconcile_chatgpt_reviews(
            queue, gh=gh, now=poll_now,
            submit_review_result_fn=lambda *a, **kw: pytest.fail("unexpected verdict"),
        )] == ["still_waiting"]
    assert len([n for n in notices if n[1] == "chatgpt_review_no_verdict_alert"]) == 1
    assert _task_count(queue) == before_tasks

    # Existing timeout path remains intact once past timeout (1000 + 5000).
    assert [o.action for o in cr.reconcile_chatgpt_reviews(
        queue, gh=gh, now=6001.0,
        submit_review_result_fn=lambda *a, **kw: pytest.fail("unexpected verdict"),
    )] == ["timed_out"]
    assert queue.get_task("current").status == "timed_out"
    assert [n[1] for n in notices if n[1] == "chatgpt_review_timed_out"] == ["chatgpt_review_timed_out"]
    assert _task_count(queue) == before_tasks


def test_alert_seconds_default_shorter_than_timeout_and_configurable(monkeypatch):
    monkeypatch.delenv(cr._ENV_ALERT_S, raising=False)
    monkeypatch.delenv(cr._ENV_TIMEOUT_S, raising=False)
    assert cr.alert_seconds() == cr.DEFAULT_ALERT_SECONDS
    assert cr.alert_seconds() < cr.timeout_seconds()
    monkeypatch.setenv(cr._ENV_ALERT_S, "1800")
    assert cr.alert_seconds() == 1800.0


def test_prerequest_and_pending_pull_reviews_do_not_alert(queue, pr_env, notices):
    _current_pair(queue)
    gh = FakeGh()
    gh.add_pull_review(REPO, PR, body="Old round review", state="COMMENTED", submitted_at=900.0)
    assert _dispatch(queue, gh, now=1000.0).action == "dispatched"
    gh.add_pull_review(REPO, PR, body="Unsubmitted draft", state="PENDING", submitted_at=None)

    assert [o.action for o in cr.reconcile_chatgpt_reviews(
        queue, gh=gh, now=1100.0,
        submit_review_result_fn=lambda *a, **kw: pytest.fail("unexpected verdict"),
    )] == ["still_waiting"]
    assert notices == []
    assert "chatgpt_offformat_reply" not in queue.get_task("current").context


def test_gh_client_pull_reviews_calls_pulls_reviews_endpoint(monkeypatch):
    client = cr.GhClient()
    captured = {}

    def fake_api(args, stdin=None):
        captured["args"] = args
        return (
            '{"id": 6389517786, "state": "COMMENTED", "body": "Notes", '
            '"html_url": "https://github.com/owner/repo/pull/12#pullrequestreview-6389517786", '
            '"submitted_at": "2026-12-17T10:38:46Z", "commit_id": "' + SHA + '", '
            '"user": "truhojunbot-tech"}\n'
        )

    monkeypatch.setattr(client, "_api", fake_api)
    rows = client.pull_reviews("owner/repo", 12)
    assert captured["args"][:2] == ["--paginate", "repos/owner/repo/pulls/12/reviews"]
    assert len(rows) == 1
    assert rows[0]["id"] == 6389517786
    assert rows[0]["state"] == "COMMENTED"
    assert rows[0]["submitted_at"] == "2026-12-17T10:38:46Z"

    monkeypatch.setattr(client, "_api", lambda *a, **kw: None)
    assert client.pull_reviews("owner/repo", 12) is None


def test_lineage_member_rows_three_member_lineage_content_and_order(queue):
    """_lineage_member_rows returns identical rows and _row_order_key order for a 3-member lineage."""
    # Task IDs intentionally sort opposite to created_at so _row_order_key ordering is verified.
    queue.enqueue(TaskRequest(
        task_id="lin-z-root", task_type="implement", description="Root impl",
        branch="agent/lin3", project="proj_lin3",
        context={"repo": REPO, "issue_number": 1261},
    ))
    queue.enqueue(TaskRequest(
        task_id="lin-m-review", task_type="review", description="Review r0",
        branch="agent/lin3", project="proj_lin3",
        context={"repo": REPO, "prev_task_id": "lin-z-root", "pr_number": PR, "reviewed_sha": SHA0},
    ))
    queue.enqueue(TaskRequest(
        task_id="lin-a-fix", task_type="implement", description="Fix r1",
        branch="agent/lin3", project="proj_lin3",
        context={"repo": REPO, "prev_task_id": "lin-m-review", "fix_round": 1},
    ))
    queue.enqueue(TaskRequest(
        task_id="lin-live", task_type="review", description="Live review r1",
        branch="agent/lin3", project="proj_lin3",
        context={"repo": REPO, "prev_task_id": "lin-a-fix", "pr_number": PR, "reviewed_sha": SHA},
    ))
    queue.enqueue(TaskRequest(
        task_id="lin-descendant", task_type="implement", description="Future fix r2",
        branch="agent/lin3", project="proj_lin3",
        context={"repo": REPO, "prev_task_id": "lin-live"},
    ))
    queue.enqueue(TaskRequest(
        task_id="lin-unrelated", task_type="implement", description="Unrelated task",
        branch="agent/other", project="proj_lin3",
        context={"repo": REPO},
    ))
    queue.enqueue(TaskRequest(
        task_id="lin-other-proj", task_type="implement", description="Other project task",
        branch="agent/lin3", project="proj_other",
        context={"repo": REPO, "prev_task_id": "lin-z-root"},
    ))
    _set_task_exec_cols(queue._db_path, "lin-z-root", created_at=100.0)
    _set_task_exec_cols(queue._db_path, "lin-m-review", created_at=200.0)
    _set_task_exec_cols(queue._db_path, "lin-a-fix", created_at=300.0)
    _set_task_exec_cols(queue._db_path, "lin-live", created_at=400.0)
    _set_task_exec_cols(queue._db_path, "lin-descendant", created_at=500.0)

    with sqlite3.connect(queue._db_path) as conn:
        conn.row_factory = sqlite3.Row
        live = queue.get_task("lin-live")
        parsed = cr.gate._project_rows(conn, "proj_lin3")
        evidence = cr._lineage_evidence(conn, live, parsed)
        assert evidence is not None and evidence["root"] == "lin-z-root"

        expected_rows = sorted(
            conn.execute(
                "SELECT * FROM tasks WHERE project=? AND task_id IN (?, ?, ?)",
                ("proj_lin3", "lin-z-root", "lin-m-review", "lin-a-fix"),
            ).fetchall(),
            key=cr._row_order_key,
        )
        expected_dicts = [dict(r) for r in expected_rows]
        assert [r["task_id"] for r in expected_rows] == ["lin-z-root", "lin-m-review", "lin-a-fix"]

        for ev in (evidence, None):
            rows = cr._lineage_member_rows(conn, live, parsed, ev)
            assert [r["task_id"] for r in rows] == ["lin-z-root", "lin-m-review", "lin-a-fix"]
            assert [dict(r) for r in rows] == expected_dicts
