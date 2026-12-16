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

import asyncio
import fcntl
import json
import logging
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from agent_crew import conformance_gate, github, mcp_server, pipeline, pool_signal, script_tester, server
from agent_crew.cea.engine import EngineConfig
from agent_crew.cea.providers import CapabilityLookup, PolicySnapshotRef, SignatureStatus
from agent_crew.cea.receipt import (
    BudgetClass,
    DecisionRev,
    HumanGate,
    HumanGateState,
    ProviderBudget,
    RegistryRef,
)
from agent_crew.cea.runtime_state import RuntimeState, RuntimeStateSnapshot
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import (
    AdmissionRefused,
    TaskQueue,
    _CEA_SYSTEM_SUCCESSOR_PROVENANCE,
    intent_for_task,
)
from agent_crew.review_agreement import (
    AgreementLockBusy,
    agreement_log_path,
    flush_review_agreement_outbox,
    read_review_agreements,
    record_review_agreement,
    wait_for_agreement_flushes,
)
from agent_crew.role_mapping import (
    GEMINI_ATHENA_ONLY,
    RoleResolutionError,
    is_gemini_advisory_task,
    role_policy_refusal,
)


HEAD_A = "a" * 40
HEAD_B = "b" * 40
BASE_SHA = "c" * 40
TREE_HASH = "d" * 40
GEMINI_4_MODEL = "Gemini 4 Neon (High)"
ROLES = {"implementer": "codex", "reviewer": "chatgpt", "tester": "script"}


def _sealed_script_pass(head_sha: str = HEAD_A, *, outcome: str = "PASSED",
                        new_failures: int = 0, corrupt_digest: bool = False,
                        omit_receipt: bool = False) -> dict:
    record = {
        "outcome": outcome,
        "head_sha": head_sha,
        "base_sha": BASE_SHA,
        "tree_hash": TREE_HASH,
        "suite_command": "pytest -q",
        "env_fingerprint": "e" * 64,
        "counts": {"passed": 10, "failed": 0},
        "new_failures": ["f1"] * new_failures,
    }
    if not omit_receipt:
        payload = {
            "head_sha": head_sha,
            "base_sha": BASE_SHA,
            "tree_hash": TREE_HASH,
            "suite_command": "pytest -q",
            "env_fingerprint": "e" * 64,
            "outcome": outcome,
            "counts": {"passed": 10, "failed": 0, "new_failures": new_failures},
            "version": 1,
        }
        digest = "0" * 64 if corrupt_digest else script_tester._receipt_digest(payload)
        record["receipt"] = {**payload, "digest": digest}
    return {"script_test": record}


def _init_git_repo(path):
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=path, check=True, capture_output=True)
    (path / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=path, check=True, capture_output=True)
    return path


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


def _make_app(tmp_path, project="alpha", *, with_gemini_wt=True, roles=None,
              gemini_added_passes=True, gemini_4_test_model=GEMINI_4_MODEL,
              git_gemini_wt=False, extra_state=None):
    base = tmp_path / project
    base.mkdir(parents=True, exist_ok=True)
    wt = tmp_path / f"wt-{project}"
    wt.mkdir(exist_ok=True)
    worktrees = {"codex": str(wt), "claude": str(wt)}
    if with_gemini_wt:
        if git_gemini_wt:
            gem_wt = _init_git_repo(tmp_path / f"wt-{project}-gemini")
            worktrees["gemini"] = str(gem_wt)
        else:
            worktrees["gemini"] = str(wt)
    state_obj = {
        "project": project,
        "role_agents": roles or ROLES,
        "worktrees": worktrees,
    }
    if gemini_added_passes is not _OMIT:
        state_obj[pool_signal.GEMINI_ADDED_PASSES_STATE_KEY] = gemini_added_passes
    if gemini_4_test_model is not _OMIT:
        state_obj[pool_signal.GEMINI_4_TEST_MODEL_STATE_KEY] = gemini_4_test_model
    if extra_state:
        state_obj.update(extra_state)
    state = base / "state.json"
    state.write_text(json.dumps(state_obj), encoding="utf-8")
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
                  project="alpha", repo="owner/repo", reviewer="chatgpt",
                  implementer="codex", record_attr=True):
    ctx = {
        "risk_tier": 1,
        "repo": repo,
        "issue": 1268,
        "pr_number": pr,
        "reviewed_sha": sha,
        "reviewer_agent": reviewer,
        "implementer_agent": implementer,
    }
    if implementer == "gemini":
        ctx["agent_override"] = "gemini"
    queue.enqueue(TaskRequest(
        task_id=task_id,
        task_type="implement",
        description="implement feature",
        branch="agent/1268-test",
        project=project,
        pr_number=pr,
        context=ctx,
    ))
    if record_attr:
        queue.record_attribution(task_id, project=project, agent=implementer,
                                 role="implementer", task_type="implement")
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
    (base / "state.json").write_text(json.dumps({
        "project": "alpha",
        pool_signal.GEMINI_ADDED_PASSES_STATE_KEY: True,
    }))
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
    # Agreement log records the skip off-path for Quota visibility
    flush_review_agreement_outbox(queue)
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

    # Script test passes with sealed receipt + eligible Gemini 4 model -> added Gemini 4 test pass queued
    monkeypatch.setenv(pool_signal.GEMINI_4_TEST_MODEL_ENV, GEMINI_4_MODEL)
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
        error_info=_sealed_script_pass(HEAD_A),
    )
    adv_test_id = pipeline.auto_enqueue_gemini_advisory_test(
        queue, "test-review-impl-on-r0", result=test_res, server_project="alpha",
    )
    assert adv_test_id == "gemini-advisory-test-test-review-impl-on-r0"
    adv_test = queue.get_task(adv_test_id)
    assert adv_test is not None
    assert is_gemini_advisory_task(adv_test)
    assert adv_test.context["agent_override"] == "gemini"
    assert adv_test.context["advisory_gemini_model"] == GEMINI_4_MODEL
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
                          summary="PASS", pr_number=502,
                          error_info=_sealed_script_pass(HEAD_B)),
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

        # Submit script tester PASS with sealed receipt -> MUST MERGE despite Gemini request_changes / error!
        r_test = client.post(
            f"/tasks/{script_test_id}/result",
            headers=headers,
            json={
                "task_id": script_test_id, "status": "completed",
                "summary": "all tests passed", "pr_number": 701,
                "error_info": _sealed_script_pass(HEAD_A),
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
    wait_for_agreement_flushes(timeout=2.0)
    flush_review_agreement_outbox(db)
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
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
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

    wait_for_agreement_flushes(timeout=2.0)
    flush_review_agreement_outbox(db)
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
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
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
    (base / "state.json").write_text(json.dumps({
        "project": "alpha",
        pool_signal.GEMINI_ADDED_PASSES_STATE_KEY: True,
    }))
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
    (base / "state.json").write_text(json.dumps({
        "project": "agent_crew",
        pool_signal.GEMINI_ADDED_PASSES_STATE_KEY: True,
    }))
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
    (base / "state.json").write_text(json.dumps({
        "project": "alpha",
        pool_signal.GEMINI_ADDED_PASSES_STATE_KEY: True,
    }))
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


# ── 6. Review-finding regressions (F1 through F6) ───────────────────────────

def test_f1_required_http_mcp_and_watchdog_do_not_wait_on_stalled_agreement_lock(
    tmp_path, monkeypatch, github_writes
):
    """Finding 1: required HTTP/MCP cascades and watchdog NEVER wait on agreement lock;
    events stay durable in SQLite and recover idempotently once the lock releases."""
    _set_signal(monkeypatch, tmp_path, remaining=0.34, age_seconds=30)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setattr(github, "pr_head_sha", lambda pr, *a, **k: HEAD_B if int(pr) == 952 else HEAD_A)
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: "open")
    monkeypatch.setattr(pipeline, "_repo_default_branch", lambda *a, **k: "main")
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    monkeypatch.setattr(github, "pr_has_comment_containing", lambda *a, **k: False)

    app, db, base = _make_app(tmp_path, project="alpha")
    queue = TaskQueue(db)
    headers = {"X-Agent-Crew-Project": "alpha"}
    log_path = agreement_log_path(db)
    lock_path = base / ".review_agreement.jsonl.lock"

    # Hold exclusive flock for the entire duration of HTTP, MCP, and watchdog calls.
    lock_fh = open(lock_path, "a+", encoding="utf-8")
    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
    try:
        # Direct bounded writer fails fast with AgreementLockBusy instead of hanging forever.
        t0 = time.monotonic()
        with pytest.raises(AgreementLockBusy):
            record_review_agreement(
                log_path, project="alpha", pr_number=950, head_sha=HEAD_A,
                side="chatgpt", verdict="approve", task_id="rev-direct",
                lock_timeout_s=0.05,
            )
        assert time.monotonic() - t0 < 0.5

        with TestClient(app) as client:
            # 1) HTTP required ChatGPT approve -> test successor created IMMEDIATELY despite held lock
            r_impl = _enqueue_impl(queue, "impl-f1-http", pr=951, sha=HEAD_A, project="alpha")
            rev_id = pipeline.auto_enqueue_review(
                queue, "impl-f1-http", pr_number=951, result=r_impl,
                server_project="alpha", pr_state_fn=lambda _pr: "open",
                reviewer_provider="chatgpt",
            )
            adv_id = "gemini-advisory-review-impl-f1-http-r0"
            assert queue.get_task(adv_id) is not None

            claimed = queue.dequeue(agent="chatgpt", role="reviewer", role_to_agent=ROLES)
            assert claimed is not None and claimed.task_id == rev_id
            queue.record_dispatch(rev_id, channel="api", agent="chatgpt", target="test")
            queue.record_attribution(rev_id, project="alpha", agent="chatgpt",
                                     role="reviewer", task_type="review")

            t_http = time.monotonic()
            resp = client.post(
                f"/tasks/{rev_id}/result",
                headers=headers,
                json={
                    "task_id": rev_id, "status": "completed", "verdict": "approve",
                    "findings": [],
                    "summary": "ChatGPT independent review verified all requirements and approved PR #951.",
                    "pr_number": 951,
                },
            )
            elapsed_http = time.monotonic() - t_http
            assert resp.status_code == 200
            # Lock is still held by this thread — completing proves zero blocking on agreement I/O.
            assert elapsed_http < 5.0, f"HTTP primary review unexpectedly slow: {elapsed_http:.3f}s"
            assert queue.get_task(f"test-{rev_id}") is not None

            # 2) Watchdog timeout on advisory review -> completes immediately despite held lock
            claimed_adv = queue.dequeue(agent="gemini", override_task_type="review")
            assert claimed_adv is not None and claimed_adv.task_id == adv_id
            t_wd = time.monotonic()
            assert app.state.fail_if_active(adv_id, "watchdog_timeout", status="timed_out") is True
            elapsed_wd = time.monotonic() - t_wd
            assert elapsed_wd < 2.0, f"Watchdog unexpectedly slow: {elapsed_wd:.3f}s"

        # 3) MCP required ChatGPT request_changes -> fix successor created IMMEDIATELY despite held lock
        r_impl2 = _enqueue_impl(queue, "impl-f1-mcp", pr=952, sha=HEAD_B, project="alpha")
        queue.dequeue(agent="codex", role="implementer")
        queue.submit_result("impl-f1-mcp", r_impl2)
        rev_mcp_id = pipeline.auto_enqueue_review(
            queue, "impl-f1-mcp", pr_number=952, result=r_impl2,
            server_project="alpha", pr_state_fn=lambda _pr: "open",
            reviewer_provider="chatgpt",
        )
        claimed_mcp = queue.dequeue(agent="chatgpt", role="reviewer", role_to_agent=ROLES)
        assert claimed_mcp is not None and claimed_mcp.task_id == rev_mcp_id
        queue.record_dispatch(rev_mcp_id, channel="mcp", agent="chatgpt", target="test")
        queue.record_attribution(rev_mcp_id, project="alpha", agent="chatgpt",
                                 role="reviewer", task_type="review")
        mcp_srv = mcp_server.build_mcp_server(db)
        submit_fn = mcp_srv._tool_manager._tools["submit_result"].fn
        t_mcp = time.monotonic()
        mcp_out = submit_fn(
            task_id=rev_mcp_id, status="completed",
            summary="ChatGPT independent review found a required fix in foo.py:12 on PR #952.",
            verdict="request_changes",
            findings=["code_quality: fix foo.py:12"],
            pr_number=952,
        )
        elapsed_mcp = time.monotonic() - t_mcp
        assert mcp_out["acknowledged"] is True
        assert elapsed_mcp < 5.0, f"MCP primary review unexpectedly slow: {elapsed_mcp:.3f}s"
        assert queue.get_task(f"fix-{rev_mcp_id}-r1") is not None

        # While lock is still held, events remain durable in SQLite outbox.
        assert len(queue.pending_review_agreement_events()) >= 3
    finally:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        lock_fh.close()

    # After lock release, flush recovers all events cleanly and idempotently.
    wait_for_agreement_flushes(timeout=2.0)
    flush_review_agreement_outbox(db)
    flush_review_agreement_outbox(db)  # second flush is an idempotent no-op
    assert queue.pending_review_agreement_events() == []
    rows = read_review_agreements(log_path)
    by_pr = {r["pr_number"]: r for r in rows}
    assert set(by_pr) == {951, 952}
    assert by_pr[951]["chatgpt_verdict"] == "approve"
    assert by_pr[951]["gemini_verdict"] == "error"
    assert by_pr[952]["chatgpt_verdict"] == "request_changes"


def test_f1_required_successor_with_feature_disabled_and_stalled_writer(
    tmp_path, monkeypatch, github_writes
):
    """Finding 1: with feature disabled and agreement lock held, required work succeeds
    immediately and writes zero advisory telemetry."""
    _set_signal(monkeypatch, tmp_path, remaining=0.34, age_seconds=30)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: HEAD_A)
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: "open")
    monkeypatch.setattr(pipeline, "_repo_default_branch", lambda *a, **k: "main")
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    monkeypatch.setattr(github, "pr_has_comment_containing", lambda *a, **k: False)

    app, db, base = _make_app(tmp_path, project="alpha", gemini_added_passes=False)
    queue = TaskQueue(db)
    headers = {"X-Agent-Crew-Project": "alpha"}
    lock_fh = open(base / ".review_agreement.jsonl.lock", "a+", encoding="utf-8")
    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
    try:
        with TestClient(app) as client:
            r_impl = _enqueue_impl(queue, "impl-f1-dis", pr=953, sha=HEAD_A, project="alpha")
            rev_id = pipeline.auto_enqueue_review(
                queue, "impl-f1-dis", pr_number=953, result=r_impl,
                server_project="alpha", pr_state_fn=lambda _pr: "open",
                reviewer_provider="chatgpt",
            )
            assert queue.get_task("gemini-advisory-review-impl-f1-dis-r0") is None
            claimed = queue.dequeue(agent="chatgpt", role="reviewer", role_to_agent=ROLES)
            assert claimed is not None and claimed.task_id == rev_id
            queue.record_dispatch(rev_id, channel="api", agent="chatgpt", target="test")
            queue.record_attribution(rev_id, project="alpha", agent="chatgpt",
                                     role="reviewer", task_type="review")
            t0 = time.monotonic()
            resp = client.post(
                f"/tasks/{rev_id}/result",
                headers=headers,
                json={
                    "task_id": rev_id, "status": "completed", "verdict": "approve",
                    "findings": [],
                    "summary": "ChatGPT independent review verified all requirements and approved PR #953.",
                    "pr_number": 953,
                },
            )
            assert resp.status_code == 200
            assert time.monotonic() - t0 < 5.0
            assert queue.get_task(f"test-{rev_id}") is not None
            assert queue.pending_review_agreement_events() == []
    finally:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        lock_fh.close()


def _cea_wired_providers():
    decision = DecisionRev(decision_id="T0-1268", body_hash="b" * 32)

    class _Snap:
        def current(self, intent=None):
            return PolicySnapshotRef(
                generation=7, hash="h" * 16, produced_at=None,
                decisions=(decision,), in_scope=(decision,),
                signature=SignatureStatus.VALID, available=True, tier="T0",
            )

    class _Reg:
        def lookup(self, intent):
            return CapabilityLookup(
                registry=RegistryRef(generation="2026-12-16.1", hash="r" * 16),
                matches=(), anchor_matches=(), available=True, stale=False,
            )

    class _Rt:
        def current(self):
            return RuntimeStateSnapshot(state=RuntimeState.ACTIVE, epoch=3, read_failed=False)

    class _Bud:
        def budget(self, provider):
            return ProviderBudget(provider=provider, state=BudgetClass.OK, observed_at=None)

    class _Gate:
        def state(self, intent, snapshot):
            return HumanGate(HumanGateState.NOT_REQUIRED)

    return {"snapshots": _Snap(), "capabilities": _Reg(), "runtime": _Rt(),
            "budgets": _Bud(), "gates": _Gate()}


def test_f2_cea_enforce_admits_both_advisory_passes_and_retains_replay_protection(
    tmp_path, monkeypatch
):
    """Finding 2: under CEA enforce mode, both advisory passes get distinct trusted
    identities alongside primary receipts while primary & advisory replay stay blocked."""
    _set_signal(monkeypatch, tmp_path, remaining=0.34, age_seconds=30)
    base = tmp_path / "alpha"
    base.mkdir()
    (base / "state.json").write_text(json.dumps({
        "project": "alpha",
        pool_signal.GEMINI_ADDED_PASSES_STATE_KEY: True,
        pool_signal.GEMINI_4_TEST_MODEL_STATE_KEY: GEMINI_4_MODEL,
    }))
    queue = TaskQueue(
        str(base / "tasks.db"),
        cea_config=EngineConfig(mode="test"),
        cea_providers=_cea_wired_providers(),
    )

    # 1) Implement task + primary review + advisory Gemini review under CEA ENFORCE
    impl = TaskRequest(
        task_id="impl-cea-1", task_type="implement", description="impl",
        branch="agent/cea-1268", project="alpha", pr_number=960,
        context={
            "risk_tier": 1, "repo": "owner/repo", "issue": 1268,
            "pr_number": 960, "reviewed_sha": HEAD_A,
            "authority_decision_ids": ["T0-1268"],
        },
    )
    queue.enqueue(impl)
    queue.record_attribution("impl-cea-1", project="alpha", agent="codex",
                             role="implementer", task_type="implement")

    prim_rev = TaskRequest(
        task_id="review-impl-cea-1-r0", task_type="review", description="primary review",
        branch="agent/cea-1268", project="alpha", pr_number=960,
        context={
            "pr_number": 960, "reviewed_sha": HEAD_A, "repo": "owner/repo",
            "risk_tier": 1, "authority_decision_ids": ["T0-1268"],
            "implementer_agent": "codex",
        },
    )
    queue.enqueue(prim_rev, ingress="cascade.review",
                  _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)

    # Primary replay MUST still be refused as DUPLICATE_INTENT!
    with pytest.raises(AdmissionRefused):
        queue.enqueue(TaskRequest(
            task_id="review-impl-cea-1-replay", task_type="review", description="replay",
            branch="agent/cea-1268", project="alpha", pr_number=960,
            context={
                "pr_number": 960, "reviewed_sha": HEAD_A, "repo": "owner/repo",
                "risk_tier": 1, "authority_decision_ids": ["T0-1268"],
                "allow_duplicate_review": True,
            },
        ), ingress="cascade.review", _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)

    # Untrusted caller attempting to spoof advisory metadata / scope anchor MUST NOT bypass replay!
    with pytest.raises(AdmissionRefused):
        queue.enqueue(TaskRequest(
            task_id="review-impl-cea-1-spoof", task_type="review", description="spoof",
            branch="agent/cea-1268", project="alpha", pr_number=960,
            context={
                "pr_number": 960, "reviewed_sha": HEAD_A, "repo": "owner/repo",
                "risk_tier": 1, "authority_decision_ids": ["T0-1268"],
                "gemini_advisory": True,
                "scope_anchors": ["advisory:gemini.review"],
                "allow_duplicate_review": True,
            },
        ), ingress="http.tasks")

    # Advisory Gemini review for the SAME (repo, branch, pr, sha) MUST be admitted!
    adv_rev_id = pipeline.auto_enqueue_gemini_advisory_review(
        queue, impl, primary_review_id="review-impl-cea-1-r0",
        primary_provider="chatgpt", pr_number=960, reviewed_sha=HEAD_A,
        repo="owner/repo", server_project="alpha",
    )
    assert adv_rev_id == "gemini-advisory-review-impl-cea-1-r0"
    adv_rev_row = queue.get_task(adv_rev_id)
    assert adv_rev_row is not None
    assert (intent_for_task(prim_rev, queue_identity="alpha").identity
            != intent_for_task(adv_rev_row, queue_identity="alpha").identity)
    assert "advisory:gemini.review" in intent_for_task(adv_rev_row, queue_identity="alpha").identity.target.scope_anchors

    # Advisory replay under a DIFFERENT task_id MUST be refused by CEA AND recorded as skip!
    adv_rev_replay = pipeline.auto_enqueue_gemini_advisory_review(
        queue, impl, primary_review_id="review-impl-cea-1-r0",
        primary_provider="chatgpt", pr_number=960, reviewed_sha=HEAD_A,
        repo="owner/repo", fix_round=1, server_project="alpha",
    )
    assert adv_rev_replay is None
    flush_review_agreement_outbox(queue)
    rows = read_review_agreements(agreement_log_path(str(base / "tasks.db")))
    assert len(rows) == 1
    assert rows[0]["gemini_verdict"] == "skipped"
    assert "AdmissionRefused" in (rows[0]["gemini_skip_reason"] or "")

    # 2) Consumed primary script test -> advisory Gemini 4 test MUST be admitted under CEA ENFORCE!
    prim_test = TaskRequest(
        task_id="test-review-impl-cea-1-r0", task_type="test", description="script test",
        branch="agent/cea-1268", project="alpha", pr_number=960,
        context={
            "prev_task_id": "review-impl-cea-1-r0",
            "pr_number": 960, "reviewed_sha": HEAD_A, "repo": "owner/repo",
            "risk_tier": 1, "authority_decision_ids": ["T0-1268"],
        },
    )
    queue.enqueue(prim_test, ingress="cascade.test",
                  _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
    claimed_t = queue.dequeue(agent="script", role="tester")
    assert claimed_t is not None and claimed_t.task_id == "test-review-impl-cea-1-r0"
    test_nonce = queue.record_dispatch(
        "test-review-impl-cea-1-r0", channel="api", agent="script", target="script_tester",
    )
    assert queue.start_execution(
        "test-review-impl-cea-1-r0", test_nonce, presenter="script",
    )["go"] is True
    test_res = TaskResult(
        task_id="test-review-impl-cea-1-r0", status="completed",
        summary="PASS", pr_number=960,
        error_info=_sealed_script_pass(HEAD_A),
    )
    queue.submit_result(
        "test-review-impl-cea-1-r0", test_res, nonce=test_nonce, presenter="script",
    )

    # Primary test replay MUST fail ALREADY_COMPLETED!
    with pytest.raises(AdmissionRefused):
        queue.enqueue(TaskRequest(
            task_id="test-review-impl-cea-1-replay", task_type="test", description="replay",
            branch="agent/cea-1268", project="alpha", pr_number=960,
            context={
                "pr_number": 960, "reviewed_sha": HEAD_A, "repo": "owner/repo",
                "risk_tier": 1, "authority_decision_ids": ["T0-1268"],
                "allow_duplicate_review": True,
            },
        ), ingress="cascade.test", _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)

    # Advisory Gemini 4 test on the SAME consumed head MUST be admitted!
    adv_test_id = pipeline.auto_enqueue_gemini_advisory_test(
        queue, "test-review-impl-cea-1-r0", result=test_res, server_project="alpha",
    )
    assert adv_test_id == "gemini-advisory-test-test-review-impl-cea-1-r0"
    adv_test_row = queue.get_task(adv_test_id)
    assert adv_test_row is not None
    assert "advisory:gemini.test" in intent_for_task(adv_test_row, queue_identity="alpha").identity.target.scope_anchors


def test_f3_late_gemini_fix_dispatches_immediately_during_hung_advisory_pass_with_dispatcher(
    tmp_path, monkeypatch
):
    """Finding 3: with dispatcher enabled and only 1 default Gemini slot, a hung advisory
    pass occupies isolated `gemini-advisory` / `<wt>-advisory`, so a late Gemini-bound
    fix dispatches immediately on primary Slot 1 without waiting."""
    _set_signal(monkeypatch, tmp_path, remaining=0.34, age_seconds=30)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "0.05")
    monkeypatch.delenv("AGENT_CREW_AGENT_SLOTS", raising=False)
    monkeypatch.delenv("AGENT_CREW_AGENT_SLOTS_FILE", raising=False)

    app, db, _base = _make_app(tmp_path, project="agent_crew", git_gemini_wt=True)
    queue = TaskQueue(db)
    advisory_started = threading.Event()
    fix_started = threading.Event()
    release_advisory = threading.Event()
    observed: dict[str, tuple[str, str | None]] = {}

    async def fake_dispatch(task, role, dispatch_agent=None, dispatch_worktree=None):
        observed[task.task_id] = (role, dispatch_worktree)
        if task.task_id == "gemini-advisory-review-hung-r0":
            advisory_started.set()
            await asyncio.to_thread(release_advisory.wait, 5.0)
        elif task.task_id == "fix-gemini-late":
            queue.submit_result(
                task.task_id,
                TaskResult(task_id=task.task_id, status="completed", summary="fixed"),
            )
            fix_started.set()

    app.state.dispatch_task = fake_dispatch

    # Enqueue an advisory Gemini review FIRST
    queue.enqueue(TaskRequest(
        task_id="gemini-advisory-review-hung-r0",
        task_type="review", description="hung advisory",
        branch="agent/hung", priority=5, project="agent_crew", pr_number=970,
        context={
            "gemini_advisory": True, "advisory_only": True,
            "agent_override": "gemini", "implementer_agent": "codex",
            "pr_number": 970, "reviewed_sha": HEAD_A, "risk_tier": 1,
        },
    ), ingress="cascade.review", _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)

    try:
        with TestClient(app):
            assert advisory_started.wait(3.0), "advisory pass did not launch on isolated slot"
            _, adv_wt = observed["gemini-advisory-review-hung-r0"]
            assert adv_wt is not None and adv_wt.endswith("-advisory")
            assert "gemini-advisory" in app.state.dispatcher_active_workers
            assert "gemini" not in app.state.dispatcher_active_workers

            # While the advisory pass is STILL HUNG, enqueue a late Gemini-bound fix!
            queue.enqueue(TaskRequest(
                task_id="fix-gemini-late",
                task_type="implement", description="urgent gemini fix",
                branch="agent/fix", priority=3, project="agent_crew",
                context={
                    "agent_override": "gemini", "implementer_agent": "gemini",
                    "risk_tier": 1, "issue": 1268,
                },
            ))
            assert fix_started.wait(3.0), "late Gemini fix was blocked by hung advisory pass!"
            _, fix_wt = observed["fix-gemini-late"]
            # Primary Slot 1 used the base worktree (NOT -advisory)
            assert fix_wt is None or not fix_wt.endswith("-advisory")
            assert queue.get_task_status("fix-gemini-late") == "completed"
    finally:
        release_advisory.set()


def test_f3_advisory_skipped_when_worktree_isolation_unavailable(tmp_path, monkeypatch):
    """Finding 3: if isolated linked worktree cannot be created (non-git checkout),
    advisory pass is skipped with isolation_unavailable instead of stealing Slot 1."""
    _set_signal(monkeypatch, tmp_path, remaining=0.34, age_seconds=30)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "0.05")

    # git_gemini_wt=False -> plain directory, NOT a git repo -> _ensure_slot_worktree fails
    app, db, _base = _make_app(tmp_path, project="alpha", git_gemini_wt=False)
    queue = TaskQueue(db)
    dispatched: list[str] = []

    async def fake_dispatch(task, role, dispatch_agent=None, dispatch_worktree=None):
        dispatched.append(task.task_id)

    app.state.dispatch_task = fake_dispatch
    queue.enqueue(TaskRequest(
        task_id="gemini-advisory-review-noiso-r0",
        task_type="review", description="advisory",
        branch="agent/noiso", priority=5, project="alpha", pr_number=971,
        context={
            "gemini_advisory": True, "advisory_only": True,
            "agent_override": "gemini", "implementer_agent": "codex",
            "pr_number": 971, "reviewed_sha": HEAD_A, "risk_tier": 1,
        },
    ), ingress="cascade.review", _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)

    with TestClient(app):
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if queue.get_task_status("gemini-advisory-review-noiso-r0") == "cancelled":
                break
            time.sleep(0.05)

    assert queue.get_task_status("gemini-advisory-review-noiso-r0") == "cancelled"
    assert dispatched == []
    wait_for_agreement_flushes(timeout=2.0)
    flush_review_agreement_outbox(db)
    rows = read_review_agreements(agreement_log_path(db))
    assert len(rows) == 1
    assert rows[0]["gemini_verdict"] == "skipped"
    assert rows[0]["gemini_skip_reason"] == "isolation_unavailable"


@pytest.mark.gemini_policy
def test_f3_athena_bare_pull_prioritizes_bound_implement_over_older_advisory(
    tmp_path, monkeypatch
):
    """Finding 3: on Athena, an older priority-5 advisory NEVER beats an equal-priority
    bound implementation on a bare pull."""
    base = tmp_path / "athena"
    base.mkdir()
    (base / "state.json").write_text(json.dumps({
        "project": "athena",
        pool_signal.GEMINI_ADDED_PASSES_STATE_KEY: True,
    }))
    queue = TaskQueue(str(base / "tasks.db"))
    queue.enqueue(TaskRequest(
        task_id="gemini-advisory-review-athena-old",
        task_type="review", description="older prio-5 advisory",
        branch="agent/a", priority=5, project="athena", pr_number=972,
        context={
            "gemini_advisory": True, "agent_override": "gemini",
            "implementer_agent": "codex",
            "pr_number": 972, "reviewed_sha": HEAD_A, "risk_tier": 1,
        },
    ), ingress="cascade.review", _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
    time.sleep(0.02)
    queue.enqueue(TaskRequest(
        task_id="impl-athena-prio5-newer",
        task_type="implement", description="newer prio-5 implement",
        branch="agent/b", priority=5, project="athena",
        context={
            "agent_override": "gemini", "implementer_agent": "gemini",
            "risk_tier": 1, "issue": 1268,
        },
    ))
    first = queue.dequeue(agent="gemini")
    assert first is not None and first.task_id == "impl-athena-prio5-newer"
    second = queue.dequeue(agent="gemini")
    assert second is not None and second.task_id == "gemini-advisory-review-athena-old"


@pytest.mark.parametrize("stderr_text,expected_status", [
    ("HTTP 503 Service Unavailable - transient rate limit", "failed"),
    ("request timed out waiting for upstream", "timed_out"),
    ("Selected model is at capacity", "failed"),
])
def test_f3_advisory_provider_errors_terminate_without_requeue(
    tmp_path, monkeypatch, stderr_text, expected_status
):
    """Finding 3: provider transient/timeout/capacity errors on an advisory pass terminate
    immediately without requeues or retries."""
    _set_signal(monkeypatch, tmp_path, remaining=0.34, age_seconds=30)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    app, db, _base = _make_app(tmp_path, project="alpha", git_gemini_wt=True)
    queue = TaskQueue(db)
    gem_wt = json.loads((_base / "state.json").read_text())["worktrees"]["gemini"]

    class _FakeProc:
        def __init__(self):
            self.pid = 424242
            self.returncode = 1
            self.stdin = None
            self.stdout = self
            self.stderr = self
            self._emitted = False

        async def readline(self):
            if not self._emitted:
                self._emitted = True
                return (stderr_text + "\n").encode()
            return b""

        async def wait(self):
            return 1

    async def _fake_exec(*cmd, **kwargs):
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    monkeypatch.setattr(server, "_prepare_worktree_for_task", lambda *a, **k: (HEAD_A, "known", None, None))
    monkeypatch.setattr(server, "_ensure_role_protocol", lambda *a, **k: True)

    tid = f"gemini-advisory-review-err-{expected_status}"
    queue.enqueue(TaskRequest(
        task_id=tid, task_type="review", description="advisory",
        branch="agent/err", priority=5, project="alpha", pr_number=973,
        context={
            "gemini_advisory": True, "advisory_only": True,
            "agent_override": "gemini", "implementer_agent": "codex",
            "pr_number": 973, "reviewed_sha": HEAD_A, "risk_tier": 1,
        },
    ), ingress="cascade.review", _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
    claimed = queue.dequeue(agent="gemini", override_task_type="review")
    assert claimed is not None and claimed.task_id == tid

    with TestClient(app):
        asyncio.run(app.state.dispatch_task(claimed, "reviewer", dispatch_worktree=gem_wt))

    status = queue.get_task_status(tid)
    assert status in ("failed", "timed_out"), f"expected terminal status, got {status!r}"
    ctx = queue.get_task_context(tid) or {}
    assert not ctx.get("transient_retry_attempt")
    assert not ctx.get("provider_capacity_count")


def test_f4_default_off_and_strict_flag_parsing(tmp_path, monkeypatch):
    """Finding 4: default OFF until canary approval; unset, empty, invalid, and corrupt
    live config all fail closed."""
    monkeypatch.delenv(pool_signal.GEMINI_ADDED_PASSES_ENV, raising=False)
    monkeypatch.delenv("AGENT_CREW_STATE", raising=False)
    assert pool_signal.gemini_added_passes_enabled() is False

    for bad in ("", "0", "false", "no", "off", "bogus", "maybe", "2"):
        monkeypatch.setenv(pool_signal.GEMINI_ADDED_PASSES_ENV, bad)
        assert pool_signal.gemini_added_passes_enabled() is False

    for good in ("1", "true", "yes", "on", "TRUE"):
        monkeypatch.setenv(pool_signal.GEMINI_ADDED_PASSES_ENV, good)
        assert pool_signal.gemini_added_passes_enabled() is True

    # Corrupt state.json fails closed even if env=1
    bad_state = tmp_path / "state.json"
    bad_state.write_text("{broken json", encoding="utf-8")
    assert pool_signal.gemini_added_passes_enabled(state_path=str(bad_state)) is False

    # Live state.json=false overrides process env=1 (no restart rollback)
    bad_state.write_text(json.dumps({"project": "alpha", "gemini_added_passes": False}))
    assert pool_signal.gemini_added_passes_enabled(state_path=str(bad_state)) is False


def test_f4_live_rollout_and_rollback_with_suppression_in_one_running_server(
    tmp_path, monkeypatch
):
    """Finding 4: exercise default-OFF -> live rollout -> live rollback with suppression
    of outstanding unstarted passes in ONE running server without restart."""
    _set_signal(monkeypatch, tmp_path, remaining=0.34, age_seconds=30)
    monkeypatch.delenv(pool_signal.GEMINI_ADDED_PASSES_ENV, raising=False)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "0.05")
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: "open")
    monkeypatch.setattr(server, "verify_implement_artifact", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(pipeline, "verify_implement_artifact", lambda *a, **k: (True, "ok"))

    # Start ONE server with NO gemini_added_passes key in state.json (default OFF!)
    app, db, base = _make_app(
        tmp_path, project="alpha", git_gemini_wt=True, gemini_added_passes=_OMIT,
    )
    state_file = base / "state.json"
    queue = TaskQueue(db)
    headers = {"X-Agent-Crew-Project": "alpha"}
    dispatched: list[str] = []

    async def fake_dispatch(task, role, dispatch_agent=None, dispatch_worktree=None):
        dispatched.append(task.task_id)

    app.state.dispatch_task = fake_dispatch

    with TestClient(app) as client:
        # Phase A: default OFF -> completing impl queues primary review ONLY, no advisory
        _enqueue_impl(queue, "impl-live-a", pr=980, sha=HEAD_A, project="alpha")
        queue.dequeue(agent="codex", role="implementer")
        queue.record_dispatch("impl-live-a", channel="api", agent="codex", target="test")
        resp_a = client.post("/tasks/impl-live-a/result", headers=headers, json={
            "task_id": "impl-live-a", "status": "completed", "summary": "done",
            "branch": "agent/1268-test", "commit": HEAD_A, "pr_number": 980,
        })
        assert resp_a.status_code == 200
        assert queue.get_task("review-impl-live-a-r0") is not None
        assert queue.get_task("gemini-advisory-review-impl-live-a-r0") is None

        # Phase B: live rollout in state.json (NO server restart!)
        st = json.loads(state_file.read_text(encoding="utf-8"))
        st[pool_signal.GEMINI_ADDED_PASSES_STATE_KEY] = True
        state_file.write_text(json.dumps(st), encoding="utf-8")

        _enqueue_impl(queue, "impl-live-b", pr=981, sha=HEAD_A, project="alpha")
        queue.dequeue(agent="codex", role="implementer")
        queue.record_dispatch("impl-live-b", channel="api", agent="codex", target="test")
        resp_b = client.post("/tasks/impl-live-b/result", headers=headers, json={
            "task_id": "impl-live-b", "status": "completed", "summary": "done",
            "branch": "agent/1268-test", "commit": HEAD_A, "pr_number": 981,
        })
        assert resp_b.status_code == 200
        assert queue.get_task("gemini-advisory-review-impl-live-b-r0") is not None

        # Phase C: queue an outstanding unstarted advisory pass (deferred slightly so it stays
        # pending until rollback flips), set env=1 to prove state.json rollback still wins!
        monkeypatch.setenv(pool_signal.GEMINI_ADDED_PASSES_ENV, "1")
        queue.enqueue(TaskRequest(
            task_id="gemini-advisory-review-unstarted-r0",
            task_type="review", description="unstarted advisory",
            branch="agent/unstarted", priority=5, project="alpha", pr_number=982,
            context={
                "gemini_advisory": True, "advisory_only": True,
                "agent_override": "gemini", "implementer_agent": "codex",
                "pr_number": 982, "reviewed_sha": HEAD_A, "risk_tier": 1,
                "push_refusal_reason": "prep_transient",
                "push_not_before": time.time() + 600.0,
            },
        ), ingress="cascade.review", _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
        assert queue.get_task_status("gemini-advisory-review-unstarted-r0") == "pending"

        # Flip live state.json to False (NO server restart!)
        st[pool_signal.GEMINI_ADDED_PASSES_STATE_KEY] = False
        state_file.write_text(json.dumps(st), encoding="utf-8")

        # Dispatcher MUST suppress the outstanding unstarted advisory pass!
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if queue.get_task_status("gemini-advisory-review-unstarted-r0") == "cancelled":
                break
            time.sleep(0.05)
        assert queue.get_task_status("gemini-advisory-review-unstarted-r0") == "cancelled"
        assert "gemini-advisory-review-unstarted-r0" not in dispatched

        # And a new completion queues NO advisory pass!
        _enqueue_impl(queue, "impl-live-c", pr=983, sha=HEAD_B, project="alpha")
        queue.dequeue(agent="codex", role="implementer")
        queue.record_dispatch("impl-live-c", channel="api", agent="codex", target="test")
        resp_c = client.post("/tasks/impl-live-c/result", headers=headers, json={
            "task_id": "impl-live-c", "status": "completed", "summary": "done",
            "branch": "agent/1268-test", "commit": HEAD_B, "pr_number": 983,
        })
        assert resp_c.status_code == 200
        assert queue.get_task("gemini-advisory-review-impl-live-c-r0") is None

    wait_for_agreement_flushes(timeout=2.0)
    flush_review_agreement_outbox(db)
    rows = read_review_agreements(agreement_log_path(db))
    by_pr = {r["pr_number"]: r for r in rows}
    assert by_pr[982]["gemini_verdict"] == "skipped"
    assert by_pr[982]["gemini_skip_reason"] == "feature_disabled"


def test_f5_gemini_impl_and_unverified_impl_skip_advisory_and_block_self_review(
    tmp_path, monkeypatch
):
    """Finding 5: Gemini-implemented PRs and unverified implementers never generate a
    Gemini self-review, record a skip, and stay blocked by claim/dispatch independence."""
    _set_signal(monkeypatch, tmp_path, remaining=0.34, age_seconds=30)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    app, db, _base = _make_app(tmp_path, project="agent_crew")
    queue = TaskQueue(db)

    # 1) Gemini-implemented PR with ChatGPT primary -> skipped with self_review
    r_gem = _enqueue_impl(
        queue, "impl-gem-self", pr=990, sha=HEAD_A, project="agent_crew",
        implementer="gemini", record_attr=True,
    )
    rev_gem = pipeline.auto_enqueue_review(
        queue, "impl-gem-self", pr_number=990, result=r_gem,
        server_project="agent_crew", pr_state_fn=lambda _pr: "open",
        reviewer_provider="chatgpt",
    )
    assert rev_gem == "review-impl-gem-self-r0"
    assert queue.get_task("gemini-advisory-review-impl-gem-self-r0") is None

    # 2) Unverified implementer (no attribution & no dispatch) -> skipped with unverified_implementer
    r_unv = _enqueue_impl(
        queue, "impl-unverified", pr=991, sha=HEAD_A, project="agent_crew",
        implementer="codex", record_attr=False,
    )
    pipeline.auto_enqueue_review(
        queue, "impl-unverified", pr_number=991, result=r_unv,
        server_project="agent_crew", pr_state_fn=lambda _pr: "open",
        reviewer_provider="chatgpt",
    )
    assert queue.get_task("gemini-advisory-review-impl-unverified-r0") is None

    flush_review_agreement_outbox(queue)
    rows = read_review_agreements(agreement_log_path(db))
    by_pr = {r["pr_number"]: r for r in rows}
    assert by_pr[990]["gemini_verdict"] == "skipped"
    assert by_pr[990]["gemini_skip_reason"] == "self_review"
    assert by_pr[991]["gemini_verdict"] == "skipped"
    assert by_pr[991]["gemini_skip_reason"] == "unverified_implementer"

    # 3) Even if a Gemini self-review row is manually injected, dequeue skips it!
    queue.enqueue(TaskRequest(
        task_id="gemini-advisory-review-injected-self",
        task_type="review", description="injected self-review",
        branch="agent/self", priority=5, project="agent_crew", pr_number=990,
        context={
            "gemini_advisory": True, "advisory_only": True,
            "agent_override": "gemini", "implementer_agent": "gemini",
            "advisory_source_task_id": "impl-gem-self",
            "pr_number": 990, "reviewed_sha": HEAD_A, "risk_tier": 1,
        },
    ), ingress="cascade.review", _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
    assert queue.dequeue(agent="gemini", override_task_type="review") is None


def test_f5_non_chatgpt_and_unverified_reviewers_never_counted_as_chatgpt(
    tmp_path, monkeypatch, github_writes
):
    """Finding 5: Claude, Codex, claude_cloud, and unverified reviewers are NEVER written
    into the ChatGPT column of review_agreement.jsonl (on both HTTP and MCP)."""
    _set_signal(monkeypatch, tmp_path, remaining=0.34, age_seconds=30)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: HEAD_A)
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: "open")
    monkeypatch.setattr(pipeline, "_repo_default_branch", lambda *a, **k: "main")
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    monkeypatch.setattr(github, "pr_has_comment_containing", lambda *a, **k: False)

    app, db, _base = _make_app(tmp_path, project="alpha", roles={
        "implementer": "codex", "reviewer": "claude", "tester": "script",
    })
    queue = TaskQueue(db)
    headers = {"X-Agent-Crew-Project": "alpha"}

    with TestClient(app) as client:
        for idx, reviewer_agent in enumerate(("claude", "codex", "claude_cloud", None)):
            pr_no = 995 + idx
            tid = f"rev-nonchatgpt-{idx}"
            queue.enqueue(TaskRequest(
                task_id=tid, task_type="review", description="review",
                branch="agent/nc", project="alpha", pr_number=pr_no,
                context={
                    "pr_number": pr_no, "reviewed_sha": HEAD_A,
                    "repo": "owner/repo", "risk_tier": 1,
                    "implementer_agent": "gemini",
                },
            ))
            # Claim & record dispatch/attribution as the non-ChatGPT (or unverified) agent
            queue.dequeue(role="reviewer")
            if reviewer_agent is not None:
                queue.record_dispatch(tid, channel="api", agent=reviewer_agent, target="test")
                queue.record_attribution(tid, project="alpha", agent=reviewer_agent,
                                         role="reviewer", task_type="review")
            else:
                # Dispatched with empty agent -> unverified
                queue.record_dispatch(tid, channel="api", agent="", target="test")
            resp = client.post(f"/tasks/{tid}/result", headers=headers, json={
                "task_id": tid, "status": "completed", "verdict": "approve",
                "findings": [],
                "summary": f"Independent review verified all requirements and approved PR #{pr_no} by {reviewer_agent}.",
                "pr_number": pr_no,
            })
            assert resp.status_code == 200

    # MCP path with Claude reviewer must ALSO never write into the ChatGPT column
    queue.enqueue(TaskRequest(
        task_id="rev-mcp-claude", task_type="review", description="review",
        branch="agent/nc-mcp", project="alpha", pr_number=999,
        context={"pr_number": 999, "reviewed_sha": HEAD_A, "repo": "owner/repo", "risk_tier": 1},
    ))
    queue.dequeue(role="reviewer")
    queue.record_dispatch("rev-mcp-claude", channel="mcp", agent="claude", target="test")
    queue.record_attribution("rev-mcp-claude", project="alpha", agent="claude",
                             role="reviewer", task_type="review")
    mcp_srv = mcp_server.build_mcp_server(db)
    mcp_srv._tool_manager._tools["submit_result"].fn(
        task_id="rev-mcp-claude", status="completed",
        summary="Independent review verified all requirements and approved PR #999 by Claude.",
        verdict="approve", findings=[], pr_number=999,
    )

    wait_for_agreement_flushes(timeout=2.0)
    flush_review_agreement_outbox(db)
    rows = read_review_agreements(agreement_log_path(db))
    assert not any(r.get("chatgpt_verdict") is not None for r in rows)


@pytest.mark.parametrize("case,error_info,expected_reason", [
    ("no_evidence", None, "script_evidence_missing"),
    ("missing_receipt", _sealed_script_pass(HEAD_A, omit_receipt=True), "script_receipt_missing"),
    ("corrupt_digest", _sealed_script_pass(HEAD_A, corrupt_digest=True), "script_receipt_corrupt"),
    ("wrong_head", _sealed_script_pass(HEAD_B), "script_head_mismatch"),
    ("not_passed", _sealed_script_pass(HEAD_A, outcome="FAILED"), "script_not_passed"),
])
def test_f6_advisory_test_requires_verified_script_pass_receipt_on_pinned_head(
    tmp_path, monkeypatch, caplog, case, error_info, expected_reason
):
    """Finding 6: completed test without verified script PASS receipt on the pinned head
    is skipped and logged."""
    _set_signal(monkeypatch, tmp_path, remaining=0.34, age_seconds=30)
    base = tmp_path / "alpha"
    base.mkdir()
    (base / "state.json").write_text(json.dumps({
        "project": "alpha",
        pool_signal.GEMINI_ADDED_PASSES_STATE_KEY: True,
        pool_signal.GEMINI_4_TEST_MODEL_STATE_KEY: GEMINI_4_MODEL,
    }))
    queue = TaskQueue(str(base / "tasks.db"))
    tid = f"test-f6-{case}"
    queue.enqueue(TaskRequest(
        task_id=tid, task_type="test", description="test",
        branch="agent/f6", project="alpha", pr_number=1001,
        context={"pr_number": 1001, "reviewed_sha": HEAD_A, "repo": "owner/repo", "risk_tier": 1},
    ))
    with caplog.at_level(logging.INFO):
        adv_id = pipeline.auto_enqueue_gemini_advisory_test(
            queue, tid,
            result=TaskResult(task_id=tid, status="completed", summary="PASS",
                              pr_number=1001, error_info=error_info),
            server_project="alpha",
        )
    assert adv_id is None
    assert any(
        f"gemini_added_pass_skipped reason={expected_reason}" in rec.getMessage()
        for rec in caplog.records
    )


def test_f6_advisory_test_requires_eligible_gemini_4_model_and_dispatches_it(
    tmp_path, monkeypatch, caplog
):
    """Finding 6: without an eligible Gemini 4 model, the added test pass skips (never
    falls back to Gemini 3.8 Flash). With an eligible Gemini 4 model, dispatch passes
    that exact Gemini 4 model to `agy --model`."""
    _set_signal(monkeypatch, tmp_path, remaining=0.34, age_seconds=30)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.delenv("AGENT_CREW_GEMINI_MODEL", raising=False)
    monkeypatch.delenv(pool_signal.GEMINI_4_TEST_MODEL_ENV, raising=False)
    assert server._resolve_gemini_model() == "Gemini 3.8 Flash (Medium)"

    # 1) No Gemini 4 model configured -> skipped
    app_no_g4, db_no_g4, _ = _make_app(
        tmp_path / "no_g4", project="alpha", gemini_4_test_model=_OMIT,
    )
    q_no_g4 = TaskQueue(db_no_g4)
    q_no_g4.enqueue(TaskRequest(
        task_id="test-no-g4", task_type="test", description="script test",
        branch="agent/g4", project="alpha", pr_number=1010,
        context={"pr_number": 1010, "reviewed_sha": HEAD_A, "repo": "owner/repo", "risk_tier": 1},
    ))
    with caplog.at_level(logging.INFO):
        assert pipeline.auto_enqueue_gemini_advisory_test(
            q_no_g4, "test-no-g4",
            result=TaskResult(task_id="test-no-g4", status="completed", summary="PASS",
                              pr_number=1010, error_info=_sealed_script_pass(HEAD_A)),
            server_project="alpha",
        ) is None
    assert any("gemini_added_pass_skipped reason=gemini_4_model_unavailable" in r.getMessage()
               for r in caplog.records)

    # 2) Ineligible Gemini 3.8 model configured -> skipped
    monkeypatch.setenv(pool_signal.GEMINI_4_TEST_MODEL_ENV, "Gemini 3.8 Flash (Medium)")
    assert pool_signal.resolve_gemini_4_test_model() is None

    # 3) Eligible Gemini 4 model configured while default stays Gemini 3.8 -> enqueued AND
    #    dispatched with `--model Gemini 4 Neon (High)`!
    monkeypatch.setenv(pool_signal.GEMINI_4_TEST_MODEL_ENV, GEMINI_4_MODEL)
    app, db, base = _make_app(
        tmp_path / "with_g4", project="alpha", git_gemini_wt=True,
        gemini_4_test_model=GEMINI_4_MODEL,
    )
    queue = TaskQueue(db)
    gem_wt = json.loads((base / "state.json").read_text())["worktrees"]["gemini"]
    queue.enqueue(TaskRequest(
        task_id="test-with-g4", task_type="test", description="script test",
        branch="agent/g4", project="alpha", pr_number=1011,
        context={"pr_number": 1011, "reviewed_sha": HEAD_A, "repo": "owner/repo", "risk_tier": 1},
    ))
    adv_tid = pipeline.auto_enqueue_gemini_advisory_test(
        queue, "test-with-g4",
        result=TaskResult(task_id="test-with-g4", status="completed", summary="PASS",
                          pr_number=1011, error_info=_sealed_script_pass(HEAD_A)),
        server_project="alpha",
    )
    assert adv_tid == "gemini-advisory-test-test-with-g4"
    claimed = queue.dequeue(agent="gemini", override_task_type="test")
    assert claimed is not None and claimed.task_id == adv_tid

    launched_cmds: list[tuple] = []

    class _OkProc:
        pid = 515151
        returncode = 0
        stdin = None
        stdout = None
        stderr = None

        async def wait(self):
            return 0

    class _EmptyStream:
        async def readline(self):
            return b""

    async def _fake_exec(*cmd, **kwargs):
        launched_cmds.append(cmd)
        p = _OkProc()
        p.stdout = _EmptyStream()
        p.stderr = _EmptyStream()
        return p

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    monkeypatch.setattr(server, "_prepare_worktree_for_task", lambda *a, **k: (HEAD_A, "known", None, None))
    monkeypatch.setattr(server, "_ensure_role_protocol", lambda *a, **k: True)

    with TestClient(app):
        asyncio.run(app.state.dispatch_task(claimed, "tester", dispatch_worktree=gem_wt))

    assert len(launched_cmds) == 1
    cmd = list(launched_cmds[0])
    assert cmd[0] == "agy"
    model_idx = cmd.index("--model")
    assert cmd[model_idx + 1] == GEMINI_4_MODEL
    attr = queue.get_attribution(adv_tid)
    assert attr is not None and attr["model"] == GEMINI_4_MODEL

