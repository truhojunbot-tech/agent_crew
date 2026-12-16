"""#1268: Advisory Gemini review/test passes, fail-closed pool gate, and agreement log.

Covers all numeric done criteria and both review attack targets:
- Invariant 1: a Gemini advisory pass never gates or delays a merge, fix round,
  review_open_cap, review round cap, or lineage gate on any code path.
- Invariant 2: fail-closed pool gate on ``pools.gemini.remaining_fraction`` and
  ``generated_at`` (15 min freshness) with required skip log format.
- Invariant 3: one JSONL row per PR head in ``review_agreement.jsonl`` carrying
  both ChatGPT and Gemini verdicts, finding counts, task ids, and timestamps.
- Rollback flag ``AGENT_CREW_GEMINI_ADDED_PASSES=0`` disables both passes with
  no restart.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from agent_crew import conformance_gate, github, pipeline, pool_signal, script_tester, server
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue, _CEA_SYSTEM_SUCCESSOR_PROVENANCE
from agent_crew.review_agreement import (
    agreement_log_path,
    read_review_agreements,
    record_review_agreement,
)
from agent_crew.role_mapping import (
    GEMINI_ATHENA_ONLY,
    RoleResolutionError,
    is_gemini_advisory_task,
    role_policy_refusal,
)


HEAD_A = "a" * 40
HEAD_B = "b" * 40
ROLES = {"implementer": "codex", "reviewer": "chatgpt", "tester": "script"}


def _write_signal(path, *, remaining=0.34, age_seconds=60.0,
                  generated_at=None, raw_text=None, include_gemini=True,
                  include_pools=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    if raw_text is not None:
        path.write_text(raw_text, encoding="utf-8")
        return path
    ts = generated_at
    if ts is None:
        ts = (datetime.now(timezone.utc) - timedelta(seconds=age_seconds)).isoformat()
    payload = {
        "schema": 1,
        "generated_at": ts,
        "balance": {
            "action": "none",
            "reason": "",
            "numbers": {"admissions_rule": "open", "admissions_rule_reason": "test"},
        },
    }
    if include_pools:
        payload["pools"] = {}
        if include_gemini:
            gemini_entry = {"state": "AVAILABLE"}
            if remaining is not _OMIT:
                gemini_entry["remaining_fraction"] = remaining
            payload["pools"]["gemini"] = gemini_entry
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


_OMIT = object()


def _make_app(tmp_path, project="alpha", *, with_gemini_wt=True, roles=None):
    base = tmp_path / project
    base.mkdir(parents=True, exist_ok=True)
    wt = tmp_path / f"wt-{project}"
    wt.mkdir(exist_ok=True)
    worktrees = {"codex": str(wt), "claude": str(wt)}
    if with_gemini_wt:
        worktrees["gemini"] = str(wt)
    state = base / "state.json"
    state.write_text(json.dumps({
        "project": project,
        "role_agents": roles or ROLES,
        "worktrees": worktrees,
    }), encoding="utf-8")
    db = str(base / "tasks.db")
    app = server.create_app(
        db_path=db,
        state_path=str(state),
        pane_map={},
        project=project,
        watchdog_disabled=True,
        anomaly_disabled=True,
    )
    return app, db, base


def _set_signal(monkeypatch, tmp_path, **kwargs):
    sig = _write_signal(tmp_path / "sig" / "pace_signal.json", **kwargs)
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig))
    return sig


def _enqueue_impl(queue, task_id="impl-1268", *, pr=1268, sha=HEAD_A,
                  project="alpha", repo="owner/repo", reviewer="chatgpt"):
    queue.enqueue(TaskRequest(
        task_id=task_id,
        task_type="implement",
        description="implement feature",
        branch="agent/1268-test",
        project=project,
        pr_number=pr,
        context={
            "risk_tier": 1,
            "repo": repo,
            "issue": 1268,
            "pr_number": pr,
            "reviewed_sha": sha,
            "reviewer_agent": reviewer,
            "implementer_agent": "codex",
        },
    ))
    return TaskResult(
        task_id=task_id,
        status="completed",
        summary="done",
        branch="agent/1268-test",
        commit=sha,
        pr_number=pr,
    )


# ── 1. Fail-closed pool gate & rollback flag (Invariant 2, Done 1(b)) ───────

@pytest.mark.parametrize("remaining,expected_allowed,expected_reason", [
    (0.14, False, "pool_low"),
    (0.0, False, "pool_low"),
    (-0.1, False, "pool_low"),
    (0.15, True, None),
    (0.34, True, None),
    (1.0, True, None),
])
def test_pool_gate_remaining_fraction_thresholds(tmp_path, remaining,
                                                 expected_allowed, expected_reason):
    sig = _write_signal(tmp_path / "pace_signal.json", remaining=remaining, age_seconds=30)
    decision = pool_signal.read_gemini_pool_gate(path=str(sig))
    assert decision["allowed"] is expected_allowed
    assert decision["reason"] == expected_reason


@pytest.mark.parametrize("bad_value", [
    _OMIT, None, "0.34", True, False, [], {},
])
def test_pool_gate_missing_or_non_numeric_fails_closed(tmp_path, bad_value):
    sig = _write_signal(tmp_path / "pace_signal.json", remaining=bad_value, age_seconds=30)
    decision = pool_signal.read_gemini_pool_gate(path=str(sig))
    assert decision["allowed"] is False
    assert decision["reason"] == "signal_missing"


def test_pool_gate_missing_file_corrupt_json_and_missing_sections(tmp_path):
    missing = tmp_path / "does_not_exist.json"
    d1 = pool_signal.read_gemini_pool_gate(path=str(missing))
    assert d1["allowed"] is False and d1["reason"] == "signal_missing"

    corrupt = _write_signal(tmp_path / "corrupt.json", raw_text='{"generated_at": "2026-12')
    d2 = pool_signal.read_gemini_pool_gate(path=str(corrupt))
    assert d2["allowed"] is False and d2["reason"] == "signal_missing"

    no_pools = _write_signal(tmp_path / "no_pools.json", include_pools=False)
    d3 = pool_signal.read_gemini_pool_gate(path=str(no_pools))
    assert d3["allowed"] is False and d3["reason"] == "signal_missing"

    no_gemini = _write_signal(tmp_path / "no_gemini.json", include_gemini=False)
    d4 = pool_signal.read_gemini_pool_gate(path=str(no_gemini))
    assert d4["allowed"] is False and d4["reason"] == "signal_missing"

    non_dict = _write_signal(tmp_path / "list.json", raw_text="[1, 2, 3]")
    d5 = pool_signal.read_gemini_pool_gate(path=str(non_dict))
    assert d5["allowed"] is False and d5["reason"] == "signal_missing"

    nan_file = _write_signal(
        tmp_path / "nan.json",
        raw_text=json.dumps({
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "pools": {"gemini": {"remaining_fraction": float("nan")}},
        }),
    )
    d6 = pool_signal.read_gemini_pool_gate(path=str(nan_file))
    assert d6["allowed"] is False and d6["reason"] == "signal_missing"


def test_pool_gate_staleness_and_future_skew(tmp_path):
    fresh = _write_signal(tmp_path / "fresh.json", remaining=0.34, age_seconds=14 * 60)
    assert pool_signal.read_gemini_pool_gate(path=str(fresh))["allowed"] is True

    stale = _write_signal(tmp_path / "stale.json", remaining=0.34, age_seconds=16 * 60)
    d_stale = pool_signal.read_gemini_pool_gate(path=str(stale))
    assert d_stale["allowed"] is False
    assert d_stale["reason"] == "signal_stale"
    assert d_stale["age_s"] >= 900.0

    future = _write_signal(tmp_path / "future.json", remaining=0.34, age_seconds=-10 * 60)
    d_future = pool_signal.read_gemini_pool_gate(path=str(future))
    assert d_future["allowed"] is False
    assert d_future["reason"] == "signal_stale"

    naive = _write_signal(tmp_path / "naive.json", remaining=0.34,
                          generated_at="2026-12-16T12:00:00")
    d_naive = pool_signal.read_gemini_pool_gate(path=str(naive))
    assert d_naive["allowed"] is False
    assert d_naive["reason"] == "signal_missing"


@pytest.mark.parametrize("case,kwargs,expected_reason", [
    ("low", {"remaining": 0.14, "age_seconds": 30}, "pool_low"),
    ("missing_key", {"remaining": _OMIT, "age_seconds": 30}, "signal_missing"),
    ("stale", {"remaining": 0.34, "age_seconds": 20 * 60}, "signal_stale"),
])
def test_enqueue_skips_and_logs_on_pool_gate_refusal(tmp_path, monkeypatch, caplog,
                                                     case, kwargs, expected_reason):
    _set_signal(monkeypatch, tmp_path, **kwargs)
    base = tmp_path / "alpha"
    base.mkdir()
    (base / "state.json").write_text(json.dumps({"project": "alpha"}))
    queue = TaskQueue(str(base / "tasks.db"))
    impl_result = _enqueue_impl(queue, f"impl-{case}", pr=501, sha=HEAD_A, project="alpha")

    with caplog.at_level(logging.INFO):
        review_id = pipeline.auto_enqueue_review(
            queue, f"impl-{case}", pr_number=501, result=impl_result,
            server_project="alpha", pr_state_fn=lambda _pr: "open",
            reviewer_provider="chatgpt",
        )
    assert review_id == f"review-impl-{case}-r0"
    advisory_id = f"gemini-advisory-review-impl-{case}-r0"
    assert queue.get_task(advisory_id) is None
    assert any(
        f"gemini_added_pass_skipped reason={expected_reason}" in rec.getMessage()
        for rec in caplog.records
    )
    # Agreement log records the skip for Quota visibility
    rows = read_review_agreements(agreement_log_path(str(base / "tasks.db")))
    assert len(rows) == 1
    assert rows[0]["pr_number"] == 501
    assert rows[0]["head_sha"] == HEAD_A
    assert rows[0]["gemini_verdict"] == "skipped"
    assert rows[0]["gemini_skip_reason"] == expected_reason


def test_enqueue_queues_both_added_passes_at_034_and_rollback_flag_disables(
    tmp_path, monkeypatch
):
    _set_signal(monkeypatch, tmp_path, remaining=0.34, age_seconds=30)
    base = tmp_path / "alpha"
    base.mkdir()
    (base / "state.json").write_text(json.dumps({"project": "alpha"}))
    queue = TaskQueue(str(base / "tasks.db"))

    # Rollback flag OFF -> both passes skipped without restart
    monkeypatch.setenv(pool_signal.GEMINI_ADDED_PASSES_ENV, "0")
    r_off = _enqueue_impl(queue, "impl-off", pr=502, sha=HEAD_A, project="alpha")
    pipeline.auto_enqueue_review(
        queue, "impl-off", pr_number=502, result=r_off, server_project="alpha",
        pr_state_fn=lambda _pr: "open", reviewer_provider="chatgpt",
    )
    assert queue.get_task("gemini-advisory-review-impl-off-r0") is None

    # Re-enable without restart
    monkeypatch.setenv(pool_signal.GEMINI_ADDED_PASSES_ENV, "1")
    r_on = _enqueue_impl(queue, "impl-on", pr=503, sha=HEAD_A, project="alpha")
    rev_id = pipeline.auto_enqueue_review(
        queue, "impl-on", pr_number=503, result=r_on, server_project="alpha",
        pr_state_fn=lambda _pr: "open", reviewer_provider="chatgpt",
    )
    assert rev_id == "review-impl-on-r0"
    adv_rev = queue.get_task("gemini-advisory-review-impl-on-r0")
    assert adv_rev is not None
    assert is_gemini_advisory_task(adv_rev)
    assert adv_rev.context["agent_override"] == "gemini"
    assert "prev_task_id" not in adv_rev.context
    assert "lineage_root_task_id" not in adv_rev.context
    assert adv_rev.priority == 5  # lowest urgency in 1..5 (normal tasks default to 3)

    # Script test passes -> added Gemini 4 test pass queued
    queue.enqueue(TaskRequest(
        task_id="test-review-impl-on-r0",
        task_type="test",
        description="script test",
        branch="agent/1268-test",
        project="alpha",
        pr_number=503,
        context={"prev_task_id": rev_id, "pr_number": 503, "reviewed_sha": HEAD_A,
                 "repo": "owner/repo", "risk_tier": 1},
    ))
    test_res = TaskResult(
        task_id="test-review-impl-on-r0",
        status="completed",
        summary="PASS",
        pr_number=503,
        error_info={"script_test": {"outcome": "PASSED", "head_sha": HEAD_A}},
    )
    adv_test_id = pipeline.auto_enqueue_gemini_advisory_test(
        queue, "test-review-impl-on-r0", result=test_res, server_project="alpha",
    )
    assert adv_test_id == "gemini-advisory-test-test-review-impl-on-r0"
    adv_test = queue.get_task(adv_test_id)
    assert adv_test is not None
    assert is_gemini_advisory_task(adv_test)
    assert adv_test.context["agent_override"] == "gemini"
    assert "prev_task_id" not in adv_test.context

    # Rollback flag disables advisory test too
    monkeypatch.setenv(pool_signal.GEMINI_ADDED_PASSES_ENV, "0")
    queue.enqueue(TaskRequest(
        task_id="test-review-impl-off-r0",
        task_type="test",
        description="script test",
        branch="agent/1268-test",
        project="alpha",
        pr_number=502,
        context={"pr_number": 502, "reviewed_sha": HEAD_B, "risk_tier": 1},
    ))
    assert pipeline.auto_enqueue_gemini_advisory_test(
        queue, "test-review-impl-off-r0",
        result=TaskResult(task_id="test-review-impl-off-r0", status="completed",
                          summary="PASS", pr_number=502),
        server_project="alpha",
    ) is None


# ── 2. Invariant 1: Gemini request_changes / error NEVER blocks merge ────────

@pytest.mark.parametrize("gemini_outcome,gemini_after_chatgpt", [
    ("request_changes", False),
    ("request_changes", True),
    ("failed", False),
    ("failed", True),
])
def test_gemini_request_changes_or_error_with_chatgpt_approve_still_merges(
    tmp_path, monkeypatch, github_writes, gemini_outcome, gemini_after_chatgpt
):
    """Done criterion 1(a) & 1(c): both orderings still merge and write one agreement row."""
    _set_signal(monkeypatch, tmp_path, remaining=0.34, age_seconds=30)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    monkeypatch.setenv(script_tester.RECEIPT_ROLLBACK_ENV, "1")
    monkeypatch.setenv("AGENT_CREW_CONFORMANCE_GATE_CMD", "")
    # Stub read-only GitHub helpers for merge path
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: "open")
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: HEAD_A)
    monkeypatch.setattr(github, "pr_has_comment_containing", lambda *a, **k: False)
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    monkeypatch.setattr(github, "independent_review_succeeded", lambda *a, **k: True)
    monkeypatch.setattr(github, "head_checks_state", lambda *a, **k: ("green", "all passed"))
    monkeypatch.setattr(github, "pr_hold_reason", lambda *a, **k: "")
    monkeypatch.setattr(server, "_conformance_gate_allows_merge", lambda *a, **k: True, raising=False)
    monkeypatch.setattr(conformance_gate, "_conformance_gate_allows_merge", lambda *a, **k: True)
    monkeypatch.setattr(server, "verify_implement_artifact", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(pipeline, "verify_implement_artifact", lambda *a, **k: (True, "ok"))

    app, db, _base = _make_app(tmp_path, project="alpha")
    queue = TaskQueue(db)
    headers = {"X-Agent-Crew-Project": "alpha"}

    with TestClient(app) as client:
        # 1. Implement task completed by codex
        _enqueue_impl(queue, "impl-m1", pr=701, sha=HEAD_A, project="alpha",
                      repo="owner/repo", reviewer="chatgpt")
        claimed_impl = queue.dequeue(agent="codex", role="implementer")
        assert claimed_impl is not None
        queue.record_dispatch("impl-m1", channel="api", agent="codex", target="test")
        queue.record_attribution("impl-m1", project="alpha", agent="codex",
                                 role="implementer", task_type="implement")
        resp = client.post(
            "/tasks/impl-m1/result",
            headers=headers,
            json={
                "task_id": "impl-m1", "status": "completed", "summary": "done",
                "branch": "agent/1268-test", "commit": HEAD_A, "pr_number": 701,
            },
        )
        assert resp.status_code == 200

        chatgpt_rev_id = "review-impl-m1-r0"
        gemini_rev_id = "gemini-advisory-review-impl-m1-r0"
        assert queue.get_task(chatgpt_rev_id) is not None
        assert queue.get_task(gemini_rev_id) is not None

        def submit_gemini():
            claimed = queue.dequeue(agent="gemini", override_task_type="review")
            assert claimed is not None and claimed.task_id == gemini_rev_id
            queue.record_dispatch(gemini_rev_id, channel="api", agent="gemini", target="test")
            queue.record_attribution(gemini_rev_id, project="alpha", agent="gemini",
                                     role="reviewer", task_type="review")
            if gemini_outcome == "request_changes":
                body = {
                    "task_id": gemini_rev_id, "status": "completed",
                    "verdict": "request_changes",
                    "findings": ["[advisory] check edge case in foo.py:12"],
                    "summary": "Gemini advisory review found one non-blocking edge case to inspect.",
                    "pr_number": 701,
                }
            else:
                body = {
                    "task_id": gemini_rev_id, "status": "failed",
                    "summary": "agy subprocess crashed", "pr_number": 701,
                }
            r = client.post(f"/tasks/{gemini_rev_id}/result", headers=headers, json=body)
            assert r.status_code == 200
            # Invariant 1: NO fix task and NO retry task created from Gemini advisory pass
            assert not any(t.task_id.startswith(f"fix-{gemini_rev_id}") for t in queue.list_tasks())
            assert not any(t.task_id.startswith(f"retry-{gemini_rev_id}") for t in queue.list_tasks())

        def submit_chatgpt():
            claimed = queue.dequeue(agent="chatgpt", role="reviewer",
                                    role_to_agent=ROLES)
            assert claimed is not None and claimed.task_id == chatgpt_rev_id
            queue.record_dispatch(chatgpt_rev_id, channel="api", agent="chatgpt", target="test")
            queue.record_attribution(chatgpt_rev_id, project="alpha", agent="chatgpt",
                                     role="reviewer", task_type="review")
            r = client.post(
                f"/tasks/{chatgpt_rev_id}/result",
                headers=headers,
                json={
                    "task_id": chatgpt_rev_id, "status": "completed",
                    "verdict": "approve", "findings": [],
                    "summary": "ChatGPT independent review verified all requirements and approved PR #701.",
                    "pr_number": 701,
                },
            )
            assert r.status_code == 200

        if gemini_after_chatgpt:
            submit_chatgpt()
            submit_gemini()
        else:
            submit_gemini()
            submit_chatgpt()

        # Script tester task must have been enqueued by ChatGPT approve
        script_test_id = f"test-{chatgpt_rev_id}"
        assert queue.get_task(script_test_id) is not None
        claimed_test = queue.dequeue(agent="script", role="tester")
        assert claimed_test is not None and claimed_test.task_id == script_test_id
        queue.record_dispatch(script_test_id, channel="api", agent="script", target="test")

        # Submit script tester PASS -> MUST MERGE despite Gemini request_changes / error!
        r_test = client.post(
            f"/tasks/{script_test_id}/result",
            headers=headers,
            json={
                "task_id": script_test_id, "status": "completed",
                "summary": "all tests passed", "pr_number": 701,
                "error_info": {"script_test": {"outcome": "PASSED", "head_sha": HEAD_A}},
            },
        )
        assert r_test.status_code == 200

        # Merge MUST have fired and crew/independent-review must be for ChatGPT!
        merge_calls = [w for w in github_writes if w["fn"] == "merge_pr"]
        assert len(merge_calls) == 1
        assert merge_calls[0]["args"][0] == 701
        status_calls = [w for w in github_writes if w["fn"] == "publish_independent_review_status"]
        assert len(status_calls) == 1
        assert status_calls[0]["args"][2] == chatgpt_rev_id
        assert status_calls[0]["args"][3] == "chatgpt"

        # If Gemini posted a review comment, it MUST be marked advisory=True ([GEMINI-ADVISORY])
        if gemini_outcome == "request_changes":
            gemini_comments = [
                w for w in github_writes
                if w["fn"] == "post_review_comment" and w["kwargs"].get("task_id") == gemini_rev_id
            ]
            assert len(gemini_comments) == 1
            assert gemini_comments[0]["kwargs"].get("advisory") is True
            assert gemini_comments[0]["kwargs"].get("reviewer") == "gemini"

        # Added Gemini 4 test pass was enqueued AFTER script tester passed
        adv_test_id = f"gemini-advisory-test-{script_test_id}"
        assert queue.get_task(adv_test_id) is not None

        # When the added Gemini test pass reports FAIL, record only — NO fix round, NO retry!
        claimed_adv_test = queue.dequeue(agent="gemini", override_task_type="test")
        assert claimed_adv_test is not None and claimed_adv_test.task_id == adv_test_id
        queue.record_dispatch(adv_test_id, channel="api", agent="gemini", target="test")
        r_adv_test = client.post(
            f"/tasks/{adv_test_id}/result",
            headers=headers,
            json={
                "task_id": adv_test_id, "status": "failed",
                "summary": "advisory test found flaky assertion",
                "findings": ["flaky test in bar.py:99"],
                "pr_number": 701,
            },
        )
        assert r_adv_test.status_code == 200
        assert not any(t.task_id.startswith(f"fix-{adv_test_id}") for t in queue.list_tasks())
        assert not any(t.task_id.startswith(f"retry-{adv_test_id}") for t in queue.list_tasks())

    # Agreement log: strictly ONE row for (PR #701, HEAD_A) carrying both verdicts!
    rows = read_review_agreements(agreement_log_path(db))
    assert len(rows) == 1
    row = rows[0]
    assert row["pr_number"] == 701
    assert row["head_sha"] == HEAD_A
    assert row["chatgpt_task_id"] == chatgpt_rev_id
    assert row["chatgpt_verdict"] == "approve"
    assert row["chatgpt_finding_count"] == 0
    assert row["chatgpt_recorded_at"] is not None
    assert row["gemini_task_id"] == gemini_rev_id
    assert row["gemini_recorded_at"] is not None
    if gemini_outcome == "request_changes":
        assert row["gemini_verdict"] == "request_changes"
        assert row["gemini_finding_count"] == 1
        assert row["agreed"] is False
    else:
        assert row["gemini_verdict"] == "error"
        assert row["agreed"] is None


def test_gemini_advisory_timeout_via_fail_if_active_records_error_without_blocking(
    tmp_path, monkeypatch
):
    _set_signal(monkeypatch, tmp_path, remaining=0.34, age_seconds=30)
    app, db, _base = _make_app(tmp_path, project="alpha")
    queue = TaskQueue(db)
    with TestClient(app):
        r = _enqueue_impl(queue, "impl-to", pr=702, sha=HEAD_A, project="alpha")
        pipeline.auto_enqueue_review(
            queue, "impl-to", pr_number=702, result=r, server_project="alpha",
            pr_state_fn=lambda _pr: "open", reviewer_provider="chatgpt",
        )
        adv_id = "gemini-advisory-review-impl-to-r0"
        claimed = queue.dequeue(agent="gemini", override_task_type="review")
        assert claimed is not None and claimed.task_id == adv_id
        ended = app.state.fail_if_active(adv_id, "dispatch_timeout", status="timed_out")
        assert ended is True
        assert queue.get_task_status(adv_id) == "timed_out"

    rows = read_review_agreements(agreement_log_path(db))
    assert len(rows) == 1
    assert rows[0]["gemini_task_id"] == adv_id
    assert rows[0]["gemini_verdict"] == "error"
    assert "dispatch_timeout" in (rows[0]["gemini_error"] or "")


def test_post_review_comment_marks_advisory_header():
    advisory_body = github.format_review_comment_body(
        verdict="request_changes",
        summary="minor suggestion",
        findings=["foo.py:10"],
        task_id="gemini-advisory-review-impl-1-r0",
        reviewer="gemini",
        reviewed_head_sha=HEAD_A,
        advisory=True,
    )
    assert advisory_body is not None
    assert advisory_body.startswith("[GEMINI-ADVISORY]")
    assert "non-blocking" in advisory_body.lower()

    normal_body = github.format_review_comment_body(
        verdict="approve",
        summary="lgtm",
        findings=[],
        task_id="review-impl-1-r0",
        reviewer="chatgpt",
        reviewed_head_sha=HEAD_A,
        advisory=False,
    )
    assert normal_body is not None
    assert normal_body.startswith("[agent_crew review]")
    assert "[GEMINI-ADVISORY]" not in normal_body


# ── 3. Invariant 1: review_open_cap, review_round_cap, lineage gate (Done 1(d)) ──

def test_advisory_gemini_rows_never_enter_review_open_cap(tmp_path, monkeypatch):
    """Done criterion 1(d): Gemini advisory rows never count toward review_open_cap,
    even when a crew has no gemini worktree configured."""
    _set_signal(monkeypatch, tmp_path, remaining=0.34, age_seconds=30)
    monkeypatch.setenv(pool_signal.REVIEW_OPEN_CAP_ENV, "1")
    app, db, _base = _make_app(tmp_path, project="alpha", with_gemini_wt=False)
    queue = TaskQueue(db)
    with TestClient(app):
        r1 = _enqueue_impl(queue, "impl-cap1", pr=801, sha=HEAD_A, project="alpha")
        pipeline.auto_enqueue_review(
            queue, "impl-cap1", pr_number=801, result=r1, server_project="alpha",
            pr_state_fn=lambda _pr: "open", reviewer_provider="chatgpt",
        )
        # 1 required ChatGPT review + 1 pending Gemini advisory review
        assert queue.get_task("review-impl-cap1-r0") is not None
        assert queue.get_task("gemini-advisory-review-impl-cap1-r0") is not None

        # Cap is 1: ChatGPT has 1 open review -> MUST NOT park ChatGPT OR Gemini!
        out = app.state.apply_review_open_cap()
        assert out == {"cap": 1, "parked": [], "resumed": []}
        assert queue.get_task_status("review-impl-cap1-r0") == "pending"
        assert queue.get_task_status("gemini-advisory-review-impl-cap1-r0") == "pending"

        # Enqueue a 2nd PR: ChatGPT now has 2 open reviews (> cap 1) -> ONLY ChatGPT #2 parked,
        # never the Gemini advisory reviews!
        r2 = _enqueue_impl(queue, "impl-cap2", pr=802, sha=HEAD_B, project="alpha")
        pipeline.auto_enqueue_review(
            queue, "impl-cap2", pr_number=802, result=r2, server_project="alpha",
            pr_state_fn=lambda _pr: "open", reviewer_provider="chatgpt",
        )
        out2 = app.state.apply_review_open_cap()
        assert out2["parked"] == ["review-impl-cap2-r0"]
        assert queue.get_task_status("gemini-advisory-review-impl-cap1-r0") == "pending"
        assert queue.get_task_status("gemini-advisory-review-impl-cap2-r0") == "pending"


def test_advisory_gemini_rows_never_enter_lineage_gate_or_round_caps(tmp_path, monkeypatch):
    """Done criterion 1(d): Gemini advisory failures/request_changes never count toward
    lineage human gate or provider review round caps."""
    _set_signal(monkeypatch, tmp_path, remaining=0.34, age_seconds=30)
    monkeypatch.setenv("AGENT_CREW_REVIEW_MAX_ROUNDS_GEMINI", "1")
    monkeypatch.setenv("AGENT_CREW_REVIEW_MAX_ROUNDS_CHATGPT", "1")
    base = tmp_path / "alpha"
    base.mkdir()
    (base / "state.json").write_text(json.dumps({"project": "alpha"}))
    queue = TaskQueue(str(base / "tasks.db"))

    # Enqueue & complete an advisory Gemini review with request_changes AND an advisory test with failed
    r1 = _enqueue_impl(queue, "impl-lin1", pr=810, sha=HEAD_A, project="alpha")
    adv_rev_id = pipeline.auto_enqueue_gemini_advisory_review(
        queue, queue.get_task("impl-lin1"),
        primary_review_id="review-impl-lin1-r0", primary_provider="chatgpt",
        pr_number=810, reviewed_sha=HEAD_A, repo="owner/repo", server_project="alpha",
    )
    assert adv_rev_id == "gemini-advisory-review-impl-lin1-r0"
    queue.dequeue(agent="gemini", override_task_type="review")
    queue.submit_result(adv_rev_id, TaskResult(
        task_id=adv_rev_id, status="completed", verdict="request_changes",
        findings=["advisory nit"], summary="nit", pr_number=810,
    ))

    # Required ChatGPT review on the same impl task is NOT blocked by round cap or duplicate check
    rev_id = pipeline.auto_enqueue_review(
        queue, "impl-lin1", pr_number=810, result=r1, server_project="alpha",
        pr_state_fn=lambda _pr: "open", reviewer_provider="chatgpt",
    )
    assert rev_id == "review-impl-lin1-r0"

    # Also add a failed Gemini advisory test for the same PR/issue
    queue.enqueue(TaskRequest(
        task_id="gemini-advisory-test-fake",
        task_type="test",
        description="advisory test",
        branch="agent/1268-test",
        project="alpha",
        pr_number=810,
        context={
            "gemini_advisory": True, "advisory_only": True, "agent_override": "gemini",
            "pr_number": 810, "reviewed_sha": HEAD_A, "repo": "owner/repo",
            "issue": 1268, "risk_tier": 1,
        },
    ), ingress="cascade.test", _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
    queue.dequeue(agent="gemini", override_task_type="test")
    queue.submit_result("gemini-advisory-test-fake", TaskResult(
        task_id="gemini-advisory-test-fake", status="failed", summary="advisory fail",
        findings=["advisory failure"], pr_number=810,
    ))

    # Complete impl-lin1 so it is not an active sibling, then enqueue a fresh implement
    # task on the SAME repo+issue: lineage_human_gate MUST NOT see the Gemini advisory
    # request_changes / failed rows as a prior failed lineage!
    queue.dequeue(agent="codex", role="implementer")
    queue.submit_result("impl-lin1", r1)
    queue.enqueue(TaskRequest(
        task_id="impl-lin2",
        task_type="implement",
        description="independent follow-up",
        branch="agent/1268-followup",
        project="alpha",
        context={"risk_tier": 1, "repo": "owner/repo", "issue": 1268},
    ))
    assert queue.get_task("impl-lin2") is not None


def test_advisory_gemini_test_cannot_satisfy_test_pass_for_head(tmp_path):
    base = tmp_path / "alpha"
    base.mkdir()
    (base / "state.json").write_text(json.dumps({"project": "alpha"}))
    queue = TaskQueue(str(base / "tasks.db"))

    queue.enqueue(TaskRequest(
        task_id="review-tp-1",
        task_type="review",
        description="review",
        branch="agent/tp",
        project="alpha",
        pr_number=820,
        context={"pr_number": 820, "reviewed_sha": HEAD_A, "risk_tier": 1},
    ))
    # Even if a malicious/crafted advisory test row carried script_test=PASSED + prev_task_id,
    # list_test_tasks_for_pr and test_pass_for_head MUST ignore it.
    queue.enqueue(TaskRequest(
        task_id="gemini-advisory-test-tp-1",
        task_type="test",
        description="advisory test",
        branch="agent/tp",
        project="alpha",
        pr_number=820,
        context={
            "gemini_advisory": True, "agent_override": "gemini",
            "prev_task_id": "review-tp-1", "pr_number": 820,
            "reviewed_sha": HEAD_A, "risk_tier": 1,
        },
    ), ingress="cascade.test", _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
    queue.dequeue(agent="gemini", override_task_type="test")
    queue.submit_result("gemini-advisory-test-tp-1", TaskResult(
        task_id="gemini-advisory-test-tp-1", status="completed", summary="PASS",
        pr_number=820,
        error_info={"script_test": {"outcome": "PASSED", "head_sha": HEAD_A}},
    ))

    assert queue.list_test_tasks_for_pr(820, "review-tp-1", HEAD_A) == []
    assert conformance_gate.test_pass_for_head(
        queue, "review-tp-1", 820, HEAD_A, head_only=True
    ) is False


# ── 4. Security / policy boundaries & priority ordering ─────────────────────

@pytest.mark.gemini_policy
def test_external_caller_cannot_spoof_gemini_advisory_to_bypass_policy(tmp_path):
    """Only in-process cascade hooks may stamp gemini_advisory; external callers stay refused."""
    base = tmp_path / "alpha"
    base.mkdir()
    (base / "state.json").write_text(json.dumps({"project": "alpha"}))
    queue = TaskQueue(str(base / "tasks.db"))

    with pytest.raises(RoleResolutionError) as exc:
        queue.enqueue(TaskRequest(
            task_id="spoof-rev",
            task_type="review",
            description="spoof",
            branch="agent/spoof",
            project="alpha",
            pr_number=830,
            context={
                "gemini_advisory": True,
                "agent_override": "gemini",
                "pr_number": 830,
                "reviewed_sha": HEAD_A,
                "risk_tier": 1,
            },
        ), ingress="http.tasks")
    assert exc.value.reason == GEMINI_ATHENA_ONLY
    assert queue.get_task("spoof-rev") is None

    # Non-advisory tester role policy stays script-only; advisory=True allows gemini test pass
    assert role_policy_refusal("tester", "gemini", "alpha") is not None
    assert role_policy_refusal("tester", "gemini", "alpha", advisory=True) is None


@pytest.mark.gemini_policy
def test_implementers_always_come_first_for_gemini_dequeue(tmp_path, monkeypatch):
    """Invariant 2: implementers always come first ahead of advisory review/test passes."""
    _set_signal(monkeypatch, tmp_path, remaining=0.34, age_seconds=30)
    base = tmp_path / "agent_crew"
    base.mkdir()
    (base / "state.json").write_text(json.dumps({"project": "agent_crew"}))
    queue = TaskQueue(str(base / "tasks.db"))

    # Enqueue advisory review FIRST (earlier created_at)
    queue.enqueue(TaskRequest(
        task_id="gemini-advisory-review-earlier",
        task_type="review",
        description="advisory",
        branch="agent/a",
        priority=pipeline.GEMINI_ADVISORY_PRIORITY,
        project="agent_crew",
        pr_number=840,
        context={
            "gemini_advisory": True, "agent_override": "gemini",
            "pr_number": 840, "reviewed_sha": HEAD_A, "risk_tier": 1,
        },
    ), ingress="cascade.review", _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)

    # Enqueue Gemini implement task LATER (normal priority 3 vs advisory priority 5)
    queue.enqueue(TaskRequest(
        task_id="impl-gemini-later",
        task_type="implement",
        description="real work",
        branch="agent/b",
        priority=3,
        project="agent_crew",
        context={
            "agent_override": "gemini", "implementer_agent": "gemini",
            "risk_tier": 1, "issue": 1268,
        },
    ))

    first = queue.dequeue(agent="gemini")
    assert first is not None and first.task_id == "impl-gemini-later"
    second = queue.dequeue(agent="gemini")
    assert second is not None and second.task_id == "gemini-advisory-review-earlier"


# ── 5. Agreement log upsert & head separation (Invariant 3, Done 1(c)) ──────

def test_agreement_log_one_row_per_pr_head_and_skip_protection(tmp_path):
    log_path = agreement_log_path(str(tmp_path / "tasks.db"))

    # Head A: Gemini skipped first, then ChatGPT approves -> single row with both
    record_review_agreement(
        log_path, project="agent_crew", pr_number=900, head_sha=HEAD_A,
        side="gemini", verdict="skipped", task_id="gemini-advisory-review-a-r0",
        skip_reason="pool_low", repo="owner/repo",
    )
    record_review_agreement(
        log_path, project="agent_crew", pr_number=900, head_sha=HEAD_A,
        side="chatgpt", verdict="approve", task_id="review-a-r0",
        finding_count=0, reviewer="chatgpt", repo="owner/repo",
    )

    # Head B (new commit on same PR): ChatGPT approves, Gemini approves -> agreed=True
    record_review_agreement(
        log_path, project="agent_crew", pr_number=900, head_sha=HEAD_B,
        side="chatgpt", verdict="approve", task_id="review-a-r1",
        finding_count=0, reviewer="chatgpt", repo="owner/repo",
    )
    record_review_agreement(
        log_path, project="agent_crew", pr_number=900, head_sha=HEAD_B,
        side="gemini", verdict="approve", task_id="gemini-advisory-review-a-r1",
        finding_count=0, reviewer="gemini", repo="owner/repo",
    )
    # Replay skip must NOT overwrite Head B's real Gemini approve verdict
    record_review_agreement(
        log_path, project="agent_crew", pr_number=900, head_sha=HEAD_B,
        side="gemini", verdict="skipped", task_id="gemini-advisory-review-a-r1",
        skip_reason="pool_low", repo="owner/repo",
    )

    rows = read_review_agreements(log_path)
    assert len(rows) == 2
    by_sha = {r["head_sha"]: r for r in rows}
    assert by_sha[HEAD_A]["gemini_verdict"] == "skipped"
    assert by_sha[HEAD_A]["gemini_skip_reason"] == "pool_low"
    assert by_sha[HEAD_A]["chatgpt_verdict"] == "approve"
    assert by_sha[HEAD_A]["agreed"] is None

    assert by_sha[HEAD_B]["gemini_verdict"] == "approve"
    assert by_sha[HEAD_B]["chatgpt_verdict"] == "approve"
    assert by_sha[HEAD_B]["agreed"] is True


def test_stale_head_gemini_advisory_review_never_requeues(tmp_path, monkeypatch, github_writes):
    """Invariant 1: if the PR head moved, a Gemini advisory review suppresses its
    comment and NEVER requeues a stale review task."""
    _set_signal(monkeypatch, tmp_path, remaining=0.34, age_seconds=30)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: HEAD_B)
    app, db, _base = _make_app(tmp_path, project="alpha")
    queue = TaskQueue(db)
    headers = {"X-Agent-Crew-Project": "alpha"}

    with TestClient(app) as client:
        r = _enqueue_impl(queue, "impl-stale", pr=910, sha=HEAD_A, project="alpha")
        pipeline.auto_enqueue_review(
            queue, "impl-stale", pr_number=910, result=r, server_project="alpha",
            pr_state_fn=lambda _pr: "open", reviewer_provider="chatgpt",
        )
        adv_id = "gemini-advisory-review-impl-stale-r0"
        claimed = queue.dequeue(agent="gemini", override_task_type="review")
        assert claimed is not None and claimed.task_id == adv_id
        queue.record_dispatch(adv_id, channel="api", agent="gemini", target="test")
        resp = client.post(
            f"/tasks/{adv_id}/result",
            headers=headers,
            json={
                "task_id": adv_id, "status": "completed", "verdict": "request_changes",
                "findings": ["stale head advisory finding at foo.py:5"],
                "summary": "Gemini advisory review inspected an older head SHA and noted a finding.",
                "pr_number": 910,
            },
        )
        assert resp.status_code == 200
        # No PR comment posted for stale head, and NO requeued review task created!
        assert not [w for w in github_writes if w["fn"] == "post_review_comment"]
        assert queue.get_task(pipeline.stale_review_task_id(910, HEAD_B)) is None


def test_advisory_gemini_review_never_suppressed_by_or_suppresses_standing_request_changes(
    tmp_path, monkeypatch
):
    """Invariant 1: standing_request_changes_review ignores Gemini advisory rows so
    a Gemini request_changes can never suppress the required ChatGPT review."""
    _set_signal(monkeypatch, tmp_path, remaining=0.34, age_seconds=30)
    base = tmp_path / "alpha"
    base.mkdir()
    (base / "state.json").write_text(json.dumps({"project": "alpha"}))
    queue = TaskQueue(str(base / "tasks.db"))

    r = _enqueue_impl(queue, "impl-stand", pr=920, sha=HEAD_A, project="alpha")
    pipeline.auto_enqueue_review(
        queue, "impl-stand", pr_number=920, result=r, server_project="alpha",
        pr_state_fn=lambda _pr: "open", reviewer_provider="chatgpt",
    )
    adv_id = "gemini-advisory-review-impl-stand-r0"
    queue.dequeue(agent="gemini", override_task_type="review")
    queue.submit_result(adv_id, TaskResult(
        task_id=adv_id, status="completed", verdict="request_changes",
        findings=["advisory finding on line 10 of foo.py"],
        summary="Gemini advisory review found an issue that must remain non-blocking.",
        pr_number=920,
    ))
    assert queue.standing_request_changes_review(
        pr_number=920, reviewed_sha=HEAD_A, exclude_task_id="review-impl-stand-r0"
    ) is None
    assert queue.latest_completed_review_for_pr(920) is None

