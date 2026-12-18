"""#1253 final design reconciliation (c7757394181) regressions & controls.

Covers all four reconciliation items in one suite:
  1. Narrow automatic pre-spawn release (A, B, D, E, G + head/waiting_pool/post-spawn removal).
  2. Named one-use post-spawn exception (C, H, c7754495290 #1250 shape, 12-18 config_error shape,
     served HTTP gate, cap preservation, restart & concurrency atomicity, STOP).
  3. C2 narrow guarded projection with bounded memory on 2,000 large rows (F).
  4. C3 Gemini live capacity check before share exemptions at all three sites + launch boundary
     + sweep/resume without Claude fallback (I1–I7 + restricted-replacement UNKNOWN + elapsed reset).
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import tracemalloc

import pytest
from fastapi.testclient import TestClient

from agent_crew import lineage_human_gate as gate
from agent_crew import pool_signal, server
from agent_crew.pipeline import auto_enqueue_fix
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import PausedError, TaskQueue
from agent_crew.server import create_app
from tests.unit.test_issue_1081cr_lineage_admission import (
    GRANT,
    RCA,
    REPO,
    exhausted,
    extra,
    finish,
    q,  # noqa: F401
    review,
    refuse,
    task,
)
from tests.unit.test_issue_1254_gemini_share_target import (
    HYDROGEN,
    NEON,
    NEON_ID,
    HYDROGEN_ID,
    _FakeExitZeroProc,
    _make_app,
    _post_task,
    _two_bucket_signal,
    _write_signal,
)

HEAD_A = "a" * 40
HEAD_B = "b" * 40
SCRIPT_50K = {"head": {"node_outcomes": {"node": "x" * 50_000}, "sha": HEAD_A}}


def _alfred_grant(
    finding: str = "c7207904048",
    *,
    replaces_task_id: str | None = None,
    evidence_ref: str = "review",
    issue: str = f"{REPO}#1081",
    authorizer: str = "alfred",
) -> dict:
    fid = gate._finding_id(finding) or finding
    grant = {
        **GRANT,
        "issue": issue,
        "finding": finding,
        "authorizer": authorizer,
        "failure_rca": {**RCA, "finding": fid, "evidence_ref": evidence_ref},
    }
    if replaces_task_id is not None:
        grant["replaces_task_id"] = replaces_task_id
    return grant


def _extra_with_grant(name: str, grant: dict, *, parent: str = "review", **ctx) -> TaskRequest:
    return task(name, prev_task_id=parent, technical_extra_round=grant, **ctx)


def _simulate_post_spawn_failure(
    queue: TaskQueue,
    task_id: str,
    *,
    kind: str = "provider_limit",
    reason: str | None = None,
    worktree_base_sha: str | None = HEAD_A,
    agent: str = "codex",
) -> None:
    """Reproduce a live claimed -> dispatched -> dispatcher_failed attempt."""
    reason = reason or kind
    claimed = queue.dequeue(agent=agent, role="implementer", claimed_via="dispatcher")
    assert claimed is not None and claimed.task_id == task_id
    patch = {"worktree_base_sha": worktree_base_sha} if worktree_base_sha else None
    queue.record_dispatch(
        task_id, channel="subprocess", agent=agent, target="pid:12345",
        context_patch=patch,
    )
    queue.submit_result(
        task_id,
        TaskResult(
            task_id=task_id,
            status="failed",
            summary=reason,
            error_info={"kind": kind, "reason": reason, "final": True},
        ),
        expected_status="in_progress",
        dispatcher_failed=True,
    )


def _signal_with_bucket_state(
    *,
    neon_state: str = "AVAILABLE",
    neon_fraction: float = 0.90,
    neon_reset_delta_s: int = 7200,
    account_state: str = "AVAILABLE",
    account_reset_delta_s: int = 7200,
    generated_age: int = 0,
    fetched_age: int = 0,
) -> dict:
    now = datetime.now(timezone.utc)
    generated = (now - timedelta(seconds=generated_age)).isoformat()
    fetched = (now - timedelta(seconds=fetched_age)).isoformat()
    neon_reset = (now + timedelta(seconds=neon_reset_delta_s)).isoformat()
    acct_reset = (now + timedelta(seconds=account_reset_delta_s)).isoformat()
    hydro_reset = (now + timedelta(hours=4)).isoformat()

    neon_bucket = {
        "family": "gemini",
        "state": neon_state,
        "remaining_fraction": neon_fraction,
        "reset_at": neon_reset,
        "fetched_at": fetched,
        "reason": "agy_api_quota",
        "model_ids": [NEON_ID],
        "display_name": NEON,
        "display_names": [NEON],
    }
    hydro_bucket = {
        "family": "gemini",
        "state": "AVAILABLE",
        "remaining_fraction": 0.90,
        "reset_at": hydro_reset,
        "fetched_at": fetched,
        "reason": "agy_api_quota",
        "model_ids": [HYDROGEN_ID],
        "display_name": HYDROGEN,
        "display_names": [HYDROGEN],
    }
    if account_state == "AVAILABLE":
        effective = {
            "state": "AVAILABLE",
            "remaining_fraction": 0.90,
            "reset_at": hydro_reset,
            "reason": "agy_api_quota",
            "source": "gemini_monitor/quota_cache.json:agy_api_quota",
        }
    else:
        effective = {
            "state": account_state,
            "remaining_fraction": None,
            "reset_at": None if account_state == "UNKNOWN" else acct_reset,
            "reason": "agy_api_quota_exhausted",
            "source": "quota/limit_state.json",
        }
    return {
        "generated_at": generated,
        "balance": {
            "action": "none",
            "reason": "",
            "numbers": {
                "admissions_rule": "open",
                "admissions_rule_reason": "claude open",
            },
        },
        "pools": {
            "gemini": effective,
            "agy_buckets": {
                "state": "OK",
                "fetched_at": fetched,
                "buckets": [neon_bucket, hydro_bucket],
            },
        },
    }


# ── Item 1: Narrow automatic pre-spawn release ───────────────────────────────


def test_predispatch_provider_limit_unchanged_head_releases_slot(q, monkeypatch):
    """A + verdict finding 1: terminal pre-dispatch provider_limit with no
    dispatch_attempt and verified unchanged head releases the slot when cited,
    keeps cap accounting clean, and requires replaces_task_id."""
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    q.enqueue(extra("xr1"))
    assert q.get_task("xr1").context["admission_head_sha"] == HEAD_A
    assert q.force_fail_pending(
        "xr1", "provider_limit", {"kind": "provider_limit", "reason": "provider_limit"}
    ) == "implement"

    # Without replaces_task_id -> refused.
    with pytest.raises(gate.LineageHumanGateError, match="replaces_task_id_required"):
        q.enqueue(extra("xr1-uncited"))

    # With replaces_task_id -> admitted and replaces the void slot.
    assert q.enqueue(extra("xr1-rep", replaces_task_id="xr1")) == "xr1-rep"
    finish(q, "xr1-rep")

    # Even after the PR head moves for review2, xr1 stays durably void-replaced
    # so the 2nd plain extra round is still admitted (cap count == 1 before xr2).
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_B)
    review(q, "xr1-rep", name="review2")
    refuse(q, "review2")
    assert q.enqueue(extra("xr2", parent="review2", finding="c7207904049")) == "xr2"


def test_predispatch_force_failed_no_artifact_unchanged_head_releases_slot(q, monkeypatch):
    """Pending force_failed/no_artifact releases ONLY with verified unchanged head."""
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    q.enqueue(extra("xr1"))
    assert q.force_fail_pending(
        "xr1", "no_artifact", {"kind": "no_artifact", "reason": "no_artifact"}
    ) == "implement"
    assert q.enqueue(extra("xr1-rep", replaces_task_id="xr1")) == "xr1-rep"


def test_predispatch_moved_head_retains_slot(q, monkeypatch):
    """D: pre-dispatch failure where PR head moved since admission retains slot."""
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    q.enqueue(extra("xr1"))
    q.force_fail_pending("xr1", "no_artifact", {"kind": "no_artifact", "reason": "no_artifact"})

    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_B)
    with pytest.raises(gate.LineageHumanGateError, match="review_already_used"):
        q.enqueue(extra("xr1-rep", replaces_task_id="xr1"))


@pytest.mark.parametrize("admit_head,live_head", [
    ("", HEAD_A),
    (HEAD_A, ""),
    ("", ""),
])
def test_predispatch_unknown_head_retains_slot(q, monkeypatch, admit_head, live_head):
    """Verdict finding 1: unknown admission head or unknown live head retains slot."""
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: admit_head)
    exhausted(q)
    q.enqueue(extra("xr1"))
    q.force_fail_pending("xr1", "no_artifact", {"kind": "no_artifact", "reason": "no_artifact"})

    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: live_head)
    with pytest.raises(gate.LineageHumanGateError, match="review_already_used"):
        q.enqueue(extra("xr1-rep", replaces_task_id="xr1"))


def test_predispatch_posted_result_retains_slot(q, monkeypatch):
    """E: pre-dispatch failure with a posted worker result retains slot."""
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    q.enqueue(extra("xr1"))
    q.submit_result("xr1", TaskResult(task_id="xr1", status="failed", summary="failed"))

    with pytest.raises(gate.LineageHumanGateError, match="review_already_used"):
        q.enqueue(extra("xr1-rep", replaces_task_id="xr1"))


def test_predispatch_waiting_pool_live_hold_retains_slot_and_resumes_in_place(q, monkeypatch):
    """A live waiting_pool hold is not terminal: it retains the slot, blocks
    siblings, and resumes in place with the same task_id."""
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    q.enqueue(extra("xr1"))
    assert q.park_pool_hold(
        "xr1", reason="exhausted", rule="exhausted",
        code=pool_signal.PROVIDER_CAPACITY_EXHAUSTED, pool=pool_signal.GEMINI_POOL,
    )
    assert q.get_task_status("xr1") == "waiting_pool"

    with pytest.raises(gate.LineageHumanGateError, match="review_already_used"):
        q.enqueue(extra("xr1-rep", replaces_task_id="xr1"))

    assert q.resume_pool_hold("xr1", rule="available", reason="recovered")
    assert q.get_task_status("xr1") == "pending"


def test_predispatch_single_use_even_after_replacement_voids(q, monkeypatch):
    """G + verdict finding 2: a second cited replacement for the same void row
    is refused even after the first replacement itself becomes void_predispatch."""
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    q.enqueue(extra("xr1"))
    q.force_fail_pending(
        "xr1", "provider_limit", {"kind": "provider_limit", "reason": "provider_limit"}
    )
    assert q.enqueue(extra("xr1-rep1", replaces_task_id="xr1")) == "xr1-rep1"

    # First replacement also fails pre-dispatch.
    q.force_fail_pending(
        "xr1-rep1", "provider_limit", {"kind": "provider_limit", "reason": "provider_limit"}
    )

    # Re-citing xr1 must STILL be refused durably.
    with pytest.raises(gate.LineageHumanGateError, match="replaces_task_id_already_used"):
        q.enqueue(extra("xr1-rep2", replaces_task_id="xr1"))

    # Chaining another auto-void onto the replacement itself is also refused.
    with pytest.raises(gate.LineageHumanGateError, match="review_already_used"):
        q.enqueue(extra("xr1-rep3", replaces_task_id="xr1-rep1"))


def test_post_spawn_quota_exit_stays_spent_without_named_grant(q, monkeypatch):
    """B + reconciliation item 1: any dispatched attempt stays spent regardless
    of provider_limit, no commit, and unchanged head."""
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    q.enqueue(extra("xr1"))
    _simulate_post_spawn_failure(q, "xr1", kind="provider_limit")

    # Even citing context.replaces_task_id without grant.replaces_task_id is refused.
    with pytest.raises(gate.LineageHumanGateError, match="review_already_used"):
        q.enqueue(extra("xr1-rep", replaces_task_id="xr1"))


def test_http_admission_rejects_client_spoofed_admission_head_sha(q):
    with TestClient(create_app(str(q.db_path), project="agent_crew")) as client:
        req = task("spoof", admission_head_sha=HEAD_A)
        resp = client.post(
            "/tasks", json=req.__dict__,
            headers={"X-Agent-Crew-Project": "agent_crew"},
        )
        assert resp.status_code == 422
        assert resp.json()["detail"] == "reserved_context_key:admission_head_sha"


def test_post_spawn_machinery_removed():
    """Reconciliation items 1 & 3: proof-only post-spawn helpers are gone."""
    assert not hasattr(gate, "has_overlapping_writer")
    assert not hasattr(gate, "void_quota_clean")


# ── Item 2: Named one-use post-spawn exception ───────────────────────────────


def test_named_post_spawn_quota_replacement_served_gate_and_1250_shape(q, monkeypatch):
    """C, H, c7754495290: historical claimed/dispatched/dispatcher_failed quota
    child (#1250 shape) without cleanup proof is refused without a matching
    Alfred grant, admitted ONCE through the served HTTP /tasks gate with
    grant.replaces_task_id == context.replaces_task_id, preserves cap counts,
    and refuses reuse even after the replacement voids."""
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q, reviewed_sha=HEAD_A)
    # Simulate a historical row without admission_head_sha (only worktree_base_sha).
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: "")
    q.enqueue(extra("fix-1250-xr1-gm"))
    assert "admission_head_sha" not in q.get_task("fix-1250-xr1-gm").context
    _simulate_post_spawn_failure(
        q, "fix-1250-xr1-gm", kind="provider_limit", worktree_base_sha=HEAD_A,
    )

    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    with TestClient(create_app(str(q.db_path), project="agent_crew")) as client:
        def post(req: TaskRequest):
            return client.post(
                "/tasks", json=req.__dict__,
                headers={"X-Agent-Crew-Project": "agent_crew"},
            )

        # 1. Absent grant.replaces_task_id (even with context.replaces_task_id) -> 409 review_already_used
        r_no_grant = post(extra("fix-1250-xr2-nogrant", replaces_task_id="fix-1250-xr1-gm"))
        assert r_no_grant.status_code == 409
        assert r_no_grant.json()["detail"]["reason"] == "review_already_used"

        # 2. Coordinator authorizer -> 409 invalid_technical_extra_round:authorizer
        r_coord = post(_extra_with_grant(
            "fix-1250-xr2-coord",
            _alfred_grant(replaces_task_id="fix-1250-xr1-gm", authorizer="coordinator"),
            replaces_task_id="fix-1250-xr1-gm",
        ))
        assert r_coord.status_code == 409
        assert r_coord.json()["detail"]["reason"] == "invalid_technical_extra_round:authorizer"

        # 3. Mismatched grant vs context target -> 409 replaces_task_id_mismatch
        r_mismatch = post(_extra_with_grant(
            "fix-1250-xr2-mismatch",
            _alfred_grant(replaces_task_id="fix-1250-xr1-gm"),
            replaces_task_id="other-task",
        ))
        assert r_mismatch.status_code == 409
        assert r_mismatch.json()["detail"]["reason"] == "replaces_task_id_mismatch"

        # 4. Wrong target in both -> 409 invalid_replaces_task_id
        r_wrong = post(_extra_with_grant(
            "fix-1250-xr2-wrong",
            _alfred_grant(replaces_task_id="nonexistent-child"),
            replaces_task_id="nonexistent-child",
        ))
        assert r_wrong.status_code == 409
        assert r_wrong.json()["detail"]["reason"] == "invalid_replaces_task_id"

        # 5. Exact matching Alfred grant -> 201 admitted ONCE!
        r_ok = post(_extra_with_grant(
            "fix-1250-xr2-cl",
            _alfred_grant(replaces_task_id="fix-1250-xr1-gm"),
            replaces_task_id="fix-1250-xr1-gm",
        ))
        assert r_ok.status_code == 201, r_ok.text

        # 6. Second replacement citing same target while first is active -> 409
        r_dup = post(_extra_with_grant(
            "fix-1250-xr2-dup",
            _alfred_grant(replaces_task_id="fix-1250-xr1-gm"),
            replaces_task_id="fix-1250-xr1-gm",
        ))
        assert r_dup.status_code == 409
        assert r_dup.json()["detail"]["reason"] == "replaces_task_id_already_used"

        # 7. Cap accounting preserved: fix-1250-xr1-gm (slot 1) + fix-1250-xr2-cl (slot 2)
        # means BOTH plain slots are spent; a 3rd plain extra round is refused.
        monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_B)
        review(q, "fix-1250-xr2-cl", name="review2")
        refuse(q, "review2")
        r_cap = post(extra("fix-1250-xr3-plain", parent="review2", finding="c7207904049"))
        assert r_cap.status_code == 409
        assert r_cap.json()["detail"]["reason"] == "extra_rounds_exhausted"


def test_named_post_spawn_config_error_motivating_shape(q, monkeypatch):
    """Live 12-18 Athena motivating cases (c7838261061):
    fix-root-athena1356-gemini-c7827992321-x1 / fix-athena1367-gemini-c7827629898-x1
    were dispatched then failed config_error. They stay spent per item 1:
    refused review_already_used without grant, admitted exactly once with a
    matching replaces_task_id grant (including RCA evidence_ref citing the
    failed child), refused on reuse and on a wrong target."""
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    q.enqueue(extra("fix-athena1367-x1"))
    _simulate_post_spawn_failure(q, "fix-athena1367-x1", kind="config_error")

    # Without grant.replaces_task_id -> refused review_already_used.
    with pytest.raises(gate.LineageHumanGateError, match="review_already_used"):
        q.enqueue(extra("fix-athena1367-x2-nogrant", replaces_task_id="fix-athena1367-x1"))

    # Wrong target -> refused.
    with pytest.raises(gate.LineageHumanGateError, match="invalid_replaces_task_id"):
        q.enqueue(_extra_with_grant(
            "fix-athena1367-x2-wrong",
            _alfred_grant(replaces_task_id="wrong-child", evidence_ref="review"),
            replaces_task_id="wrong-child",
        ))

    # Matching Alfred grant (with RCA citing the failed child itself!) -> admitted once.
    assert q.enqueue(_extra_with_grant(
        "fix-athena1367-x2",
        _alfred_grant(replaces_task_id="fix-athena1367-x1", evidence_ref="fix-athena1367-x1"),
        replaces_task_id="fix-athena1367-x1",
    )) == "fix-athena1367-x2"

    # Even if the replacement itself fails pre-dispatch, reusing the original target is refused.
    q.force_fail_pending(
        "fix-athena1367-x2", "provider_limit",
        {"kind": "provider_limit", "reason": "provider_limit"},
    )
    with pytest.raises(gate.LineageHumanGateError, match="replaces_task_id_already_used"):
        q.enqueue(_extra_with_grant(
            "fix-athena1367-x3-reuse",
            _alfred_grant(replaces_task_id="fix-athena1367-x1", evidence_ref="fix-athena1367-x1"),
            replaces_task_id="fix-athena1367-x1",
        ))


@pytest.mark.parametrize("case,expected", [
    ("moved_head", "invalid_replacement_target:pr_head_moved"),
    ("unknown_head", "invalid_replacement_target:unknown_pr_head"),
    ("commit_in_context", "invalid_replacement_target:commit_recorded"),
    ("commit_in_summary", "invalid_replacement_target:summary_commit"),
    ("worker_result_posted", "invalid_replacement_target:result_or_commit_event"),
    ("agent_failed_kind", "invalid_replacement_target:non_replaceable_failure_kind"),
    ("finding_mismatch", "replacement_finding_mismatch"),
])
def test_named_post_spawn_controls_refuse_invalid_targets(q, monkeypatch, case, expected):
    """H controls: refuse moved/unknown head, commit, worker result, wrong kind, wrong finding."""
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    q.enqueue(extra("xr1"))
    if case == "worker_result_posted":
        claimed = q.dequeue(agent="codex", role="implementer", claimed_via="dispatcher")
        assert claimed is not None
        q.record_dispatch("xr1", channel="subprocess", agent="codex", target="pid:99",
                          context_patch={"worktree_base_sha": HEAD_A})
        q.submit_result(
            "xr1",
            TaskResult(
                task_id="xr1", status="failed", summary="provider_limit",
                error_info={"kind": "provider_limit", "reason": "provider_limit"},
            ),
            dispatcher_failed=False,
        )
    elif case == "agent_failed_kind":
        _simulate_post_spawn_failure(q, "xr1", kind="agent_failed", reason="exit_1")
    else:
        _simulate_post_spawn_failure(q, "xr1", kind="provider_limit")
        if case == "commit_in_context":
            q.patch_context("xr1", {"result_commit": HEAD_B})
        elif case == "commit_in_summary":
            with q._connect() as conn:
                conn.execute("UPDATE tasks SET summary=? WHERE task_id='xr1'",
                             (f"pushed {HEAD_B[:12]}",))
        elif case == "moved_head":
            monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_B)
        elif case == "unknown_head":
            monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: "")

    grant = _alfred_grant(
        finding="c7207909999" if case == "finding_mismatch" else "c7207904048",
        replaces_task_id="xr1",
    )
    with pytest.raises(gate.LineageHumanGateError, match=expected):
        q.enqueue(_extra_with_grant("xr2", grant, replaces_task_id="xr1"))


def test_named_post_spawn_durable_across_restart_and_concurrency(tmp_db, monkeypatch):
    """Verdict finding 2 + c7754495290: durable across restart and concurrent attempts."""
    monkeypatch.setenv("AGENT_CREW_REVIEW_FIX_MAX_ROUNDS", "1")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)

    q1 = TaskQueue(tmp_db)
    exhausted(q1)
    q1.enqueue(extra("xr1"))
    _simulate_post_spawn_failure(q1, "xr1", kind="provider_limit")

    def attempt(idx: int) -> str:
        local_q = TaskQueue(tmp_db)
        try:
            return local_q.enqueue(_extra_with_grant(
                f"xr2-race-{idx}",
                _alfred_grant(replaces_task_id="xr1"),
                replaces_task_id="xr1",
            ))
        except gate.LineageHumanGateError as exc:
            return f"ERR:{exc.reason}"

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(attempt, range(4)))

    admitted = [r for r in results if not r.startswith("ERR:")]
    refused = [r for r in results if r.startswith("ERR:")]
    assert len(admitted) == 1
    assert len(refused) == 3

    # Fresh TaskQueue instance simulating process restart still refuses reuse.
    q2 = TaskQueue(tmp_db)
    with pytest.raises(gate.LineageHumanGateError, match="replaces_task_id_already_used"):
        q2.enqueue(_extra_with_grant(
            "xr2-after-restart",
            _alfred_grant(replaces_task_id="xr1"),
            replaces_task_id="xr1",
        ))


def test_named_post_spawn_respects_stop_gate(q, monkeypatch):
    """STOP blocks replacement without consuming the one-use replacement."""
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    q.enqueue(extra("xr1"))
    _simulate_post_spawn_failure(q, "xr1", kind="provider_limit")

    q.set_stop_epoch(True)
    with pytest.raises(PausedError):
        q.enqueue(_extra_with_grant(
            "xr2-stopped",
            _alfred_grant(replaces_task_id="xr1"),
            replaces_task_id="xr1",
        ))
    assert q.get_task("xr2-stopped") is None

    # After STOP clears, the unused replacement is admitted once.
    assert sum(
        e["event"] == "lineage_extra_round_admitted"
        for e in q.get_exec_state("root")["events"]
    ) == 1
    monkeypatch.setattr(q, "_transition_refusal", lambda *a, **k: None)
    q.transition_runtime_state("ACTIVE", who="owner", decision_id="D-test-resume")
    assert q.enqueue(_extra_with_grant(
        "xr2-after-stop",
        _alfred_grant(replaces_task_id="xr1"),
        replaces_task_id="xr1",
    )) == "xr2-after-stop"


# ── Item 3: C2 bounded memory & narrow guarded projections (F) ───────────────


def test_c2_replacement_admission_memory_bounded_with_2000_large_rows(q, monkeypatch):
    """F: 2,000 unrelated rows carrying 50 KB node_outcomes + a malformed JSON
    row stay bounded in memory while preserving normal/unknown/overlap decisions."""
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    q.enqueue(extra("xr1"))
    _simulate_post_spawn_failure(q, "xr1", kind="provider_limit")

    blob = json.dumps({"script_test": SCRIPT_50K})
    with q._connect() as conn:
        conn.executemany(
            "INSERT INTO tasks (task_id, task_type, description, context, status, created_at, "
            "project, receipt_id) VALUES (?, 'test', 'd', ?, 'completed', 1, 'agent_crew', ?)",
            ((f"bulk-{i}", blob, f"rcpt-{i}") for i in range(2000)),
        )
        # Malformed JSON row verifies json_valid(context) guard never crashes SQLite.
        conn.execute(
            "INSERT INTO tasks (task_id, task_type, description, context, status, created_at, "
            "project, receipt_id) VALUES ('corrupt-row', 'test', 'd', '{bad', 'completed', 1, "
            "'agent_crew', 'rcpt-bad')"
        )

    # 1. Measure our projected eligibility helper & gate directly (old has_overlapping_writer
    # peaked at 96.10 MiB on this exact 2,000 x 50 KB corpus).
    with q._connect() as conn:
        parsed = gate.refresh_project_rows(conn, "agent_crew", None)
        tracemalloc.start()
        try:
            ok_named, why_named = gate._classify_named_post_spawn_target(
                conn, "xr1", review_id="review", review_ctx={}, current_pr_head=HEAD_A,
            )
            assert (ok_named, why_named) == (True, "named_post_spawn_eligible")
            gate.admit_lineage_extra_round(
                conn, project="agent_crew", pr_number=1090, issue_number=1081,
                task_context=_extra_with_grant(
                    "xr2-dry", _alfred_grant(replaces_task_id="xr1"),
                    replaces_task_id="xr1",
                ).context,
                task_id="xr2-dry", parsed=parsed, record=False, current_pr_head=HEAD_A,
            )
            _, gate_peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    assert gate_peak < 2 * 1024 * 1024, f"gate peak too high: {gate_peak / (1024*1024):.2f} MiB"

    # 2. End-to-end enqueue controls (unknown head, normal replacement, active sibling overlap)
    # stay bounded relative to raw non-projected reads (matching #1251).
    tracemalloc.start()
    try:
        monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: "")
        with pytest.raises(gate.LineageHumanGateError, match="unknown_pr_head"):
            q.enqueue(_extra_with_grant(
                "xr2-unk",
                _alfred_grant(replaces_task_id="xr1"),
                replaces_task_id="xr1",
            ))

        monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
        assert q.enqueue(_extra_with_grant(
            "xr2-ok",
            _alfred_grant(replaces_task_id="xr1"),
            replaces_task_id="xr1",
        )) == "xr2-ok"

        assert q.enqueue(task("sib-2222", pr_number=2222, issue=2222)) == "sib-2222"
        with pytest.raises(gate.LineageSiblingActiveError, match="sibling_active:sib-2222"):
            q.enqueue(task("overlap-2222", pr_number=2222, issue=2222))

        _, projected_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    monkeypatch.setattr(gate, "_ADMISSION_CONTEXT", "context")
    tracemalloc.start()
    try:
        with pytest.raises(gate.LineageSiblingActiveError, match="sibling_active:sib-2222"):
            q.enqueue(task("overlap-raw", pr_number=2222, issue=2222))
        _, raw_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert projected_peak < raw_peak * 0.45, (
        f"projected={projected_peak/(1024*1024):.2f} MiB vs raw={raw_peak/(1024*1024):.2f} MiB"
    )


# ── Item 4: C3 Gemini live capacity check (I1–I7 + controls) ─────────────────


def test_c3_i1_athena_exhausted_state_parks_auto_fix_before_spawn(tmp_path, monkeypatch):
    """I1: Athena, Gemini bucket EXHAUSTED with future reset -> automatic fix
    child parks as waiting_pool with PROVIDER_CAPACITY_EXHAUSTED + reset/observed
    evidence; no dispatched event; fix_round unchanged."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    monkeypatch.setenv("AGENT_CREW_REVIEW_FIX_MAX_ROUNDS", "2")
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    _write_signal(sig_path, 0.25, 0.25)

    app, db = _make_app(tmp_path, monkeypatch, "athena")
    queue = TaskQueue(db)
    queue.enqueue(TaskRequest(
        task_id="root-i1", task_type="implement", description="root",
        branch="agent/i1", project="athena",
        context={"repo": REPO, "issue": 1253, "pr_number": 1255, "risk_tier": 1,
                 "agent_override": "gemini", "implementer_agent": "gemini"},
    ))
    queue.submit_result("root-i1", TaskResult(task_id="root-i1", status="completed",
                                              summary="done", pr_number=1255))
    queue.enqueue(TaskRequest(
        task_id="rev-i1", task_type="review", description="rev",
        branch="agent/i1", project="athena",
        context={"prev_task_id": "root-i1", "repo": REPO, "issue": 1253,
                 "pr_number": 1255, "risk_tier": 1, "implementer_agent": "gemini"},
    ))
    queue.submit_result("rev-i1", TaskResult(
        task_id="rev-i1", status="completed", summary="rc",
        pr_number=1255, verdict="request_changes",
        findings=["HIGH a.py:1 - fix it"],
    ))

    # Now Gemini bucket becomes EXHAUSTED before the automatic fix child is enqueued.
    sig_data = _signal_with_bucket_state(neon_state="EXHAUSTED", neon_fraction=0.0)
    sig_path.write_text(json.dumps(sig_data))

    fix_id = auto_enqueue_fix(
        queue, "rev-i1", repo=REPO, pr_state_fn=lambda _: "open",
        comment_fn=lambda *a: None, coordinator_notify_fn=lambda _: True,
    )
    assert fix_id is not None
    assert queue.get_task_status(fix_id) == "waiting_pool"
    fix_task = queue.get_task(fix_id)
    assert fix_task.context["fix_round"] == 1
    state = queue.get_exec_state(fix_id)
    assert state["dispatched_at"] is None
    parked_ev = [e for e in state["events"] if e["event"] == "pool_hold_parked"][-1]
    assert parked_ev["code"] == pool_signal.PROVIDER_CAPACITY_EXHAUSTED
    assert parked_ev["family"] == pool_signal.GEMINI_POOL
    assert parked_ev["reset_at"] == sig_data["pools"]["agy_buckets"]["buckets"][0]["reset_at"]
    assert parked_ev["observed_at"] == sig_data["pools"]["agy_buckets"]["buckets"][0]["fetched_at"]


def test_c3_i2_athena_fraction_below_floor_parks_before_spawn(tmp_path, monkeypatch):
    """I2: Athena, pinned bucket remaining_fraction <= GEMINI_EXHAUSTED_FLOOR
    (0.015) -> parked PROVIDER_CAPACITY_EXHAUSTED before attempt/dispatch."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    sig_path.write_text(json.dumps(
        _signal_with_bucket_state(neon_state="AVAILABLE", neon_fraction=0.015)
    ))

    app, db = _make_app(tmp_path, monkeypatch, "athena")
    with TestClient(app) as client:
        queue = TaskQueue(db)
        resp = _post_task(client, "athena", "athena-floor", {"agent_override": "gemini", "fix_round": 1})
        assert resp.status_code == 201, resp.text
        assert queue.get_task_status("athena-floor") == "waiting_pool"
        state = queue.get_exec_state("athena-floor")
        assert state["dispatched_at"] is None
        parked = [e for e in state["events"] if e["event"] == "pool_hold_parked"][-1]
        assert parked["code"] == pool_signal.PROVIDER_CAPACITY_EXHAUSTED
        assert parked["family"] == pool_signal.GEMINI_POOL
        assert parked["reset_at"]
        assert parked["observed_at"]
        assert queue.get_task("athena-floor").context["fix_round"] == 1


def test_c3_i3_athena_available_below_reserve_dispatches_without_share_hold(tmp_path, monkeypatch):
    """I3: Athena, bucket available at 0.10 (> floor, < 0.60 reserve) ->
    dispatches cleanly; reserve-share exemption still applies (no GEMINI_HOLD)."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    _write_signal(sig_path, 0.10, 0.10)

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    app, db = _make_app(tmp_path, monkeypatch, "athena")
    with TestClient(app) as client:
        queue = TaskQueue(db)
        resp = _post_task(client, "athena", "athena-avail", {"agent_override": "gemini"})
        assert resp.status_code == 201, resp.text
        assert queue.get_task_status("athena-avail") == "pending"
        assert app.state.apply_pool_signal()["parked"] == []
        claimed = queue.dequeue(agent="gemini", role="implementer")
        assert claimed is not None and claimed.task_id == "athena-avail"
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))
    assert len(spawned) == 1


def test_c3_i4_exhausted_hold_resumes_same_id_only_on_fresh_available_never_claude_or_elapsed_unknown(
    tmp_path, monkeypatch,
):
    """I4 + c7756391391 + c7754495290:
    - Parked Athena Gemini task NEVER resumes via Claude fallback when Claude is open.
    - After reset_at elapses with a stale/elapsed signal (UNKNOWN), it STILL stays parked.
    - Once a fresh AVAILABLE read arrives, the SAME task_id resumes in place and dispatches."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    # Claude is OPEN, Gemini is EXHAUSTED.
    sig_path.write_text(json.dumps(
        _signal_with_bucket_state(neon_state="EXHAUSTED", neon_fraction=0.0, neon_reset_delta_s=600)
    ))

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    app, db = _make_app(tmp_path, monkeypatch, "athena")
    with TestClient(app) as client:
        queue = TaskQueue(db)
        resp = _post_task(client, "athena", "athena-i4", {"agent_override": "gemini", "fix_round": 1})
        assert resp.status_code == 201, resp.text
        assert queue.get_task_status("athena-i4") == "waiting_pool"

        # 1. Sweep while Claude is open and Gemini exhausted -> must NOT resume via Claude!
        assert app.state.apply_pool_signal()["resumed"] == []
        assert queue.get_task_status("athena-i4") == "waiting_pool"

        # 2. Elapsed reset_at (past) without fresh AVAILABLE -> UNKNOWN -> must STILL NOT resume!
        sig_path.write_text(json.dumps(
            _signal_with_bucket_state(neon_state="EXHAUSTED", neon_fraction=0.0, neon_reset_delta_s=-10)
        ))
        assert pool_signal.provider_capacity(pool_signal.GEMINI_POOL, gemini_model=NEON)["state"] == "unknown"
        assert app.state.apply_pool_signal()["resumed"] == []
        assert queue.get_task_status("athena-i4") == "waiting_pool"

        # 3. Missing signal (UNKNOWN) -> must STILL NOT resume!
        sig_path.unlink()
        assert app.state.apply_pool_signal()["resumed"] == []
        assert queue.get_task_status("athena-i4") == "waiting_pool"

        # 4. Fresh AVAILABLE read -> SAME task_id resumes and dispatches!
        _write_signal(sig_path, 0.25, 0.25)
        assert app.state.apply_pool_signal()["resumed"] == ["athena-i4"]
        assert queue.get_task_status("athena-i4") == "pending"
        claimed = queue.dequeue(agent="gemini", role="implementer")
        assert claimed is not None and claimed.task_id == "athena-i4"
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))

        # Same task id, no second child, round count unchanged.
        assert [t.task_id for t in queue.list_tasks()] == ["athena-i4"]
        assert queue.get_task("athena-i4").context["fix_round"] == 1
    assert len(spawned) == 1


def test_c3_i5_athena_unknown_signal_dispatches_with_capacity_unknown_event(tmp_path, monkeypatch):
    """I5: Athena ordinary task with missing/stale signal dispatches fail-open
    and appends a typed capacity_unknown event."""
    sig_path = tmp_path / "missing.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    app, db = _make_app(tmp_path, monkeypatch, "athena")
    with TestClient(app) as client:
        queue = TaskQueue(db)
        resp = _post_task(client, "athena", "athena-unk", {"agent_override": "gemini"})
        assert resp.status_code == 201, resp.text
        assert queue.get_task_status("athena-unk") == "pending"
        claimed = queue.dequeue(agent="gemini", role="implementer")
        assert claimed is not None and claimed.task_id == "athena-unk"
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))
        events = queue.get_exec_state("athena-unk")["events"]
        unk_events = [e for e in events if e["event"] == pool_signal.CAPACITY_UNKNOWN_EVENT]
        assert unk_events and unk_events[0]["family"] == pool_signal.GEMINI_POOL
    assert len(spawned) == 1


def test_c3_restricted_replacement_cannot_proceed_on_unknown_even_on_athena(tmp_path, monkeypatch):
    """c7756391391 + c7754495290: UNKNOWN cannot prove positive capacity for a
    restricted replacement even on Athena; parks until fresh AVAILABLE."""
    sig_path = tmp_path / "missing.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)

    app, db = _make_app(tmp_path, monkeypatch, "athena")
    with TestClient(app) as client:
        queue = TaskQueue(db)
        resp = _post_task(
            client, "athena", "athena-rep-unk",
            {"agent_override": "gemini", "replaces_task_id": "prev-spent-child"},
        )
        assert resp.status_code == 201, resp.text
        assert queue.get_task_status("athena-rep-unk") == "waiting_pool"
        parked = [
            e for e in queue.get_exec_state("athena-rep-unk")["events"]
            if e["event"] == "pool_hold_parked"
        ][-1]
        assert parked["code"] == pool_signal.UNKNOWN_REASON
        assert parked["pool"] == pool_signal.GEMINI_POOL

        # Still parked on UNKNOWN.
        assert app.state.apply_pool_signal()["resumed"] == []
        assert queue.get_task_status("athena-rep-unk") == "waiting_pool"

        # Fresh AVAILABLE proves positive capacity and resumes the same id.
        _write_signal(sig_path, 0.25, 0.25)
        assert app.state.apply_pool_signal()["resumed"] == ["athena-rep-unk"]
        assert queue.get_task_status("athena-rep-unk") == "pending"


def test_c3_i6_athena_explicit_retry_failover_target_parks_at_dispatch_and_launch_boundary(
    tmp_path, monkeypatch,
):
    """I6: explicit retry/failover target of an exhausted Gemini family on
    Athena parks at the dispatch site AND at the launch boundary before spawn."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    sig_path.write_text(json.dumps(
        _signal_with_bucket_state(account_state="EXHAUSTED", account_reset_delta_s=1800)
    ))

    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))
        return _FakeExitZeroProc()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    app, db = _make_app(tmp_path, monkeypatch, "athena")
    with TestClient(app) as client:
        queue = TaskQueue(db)
        # Stored binding is codex, so admission & codex claim do not park.
        resp = _post_task(client, "athena", "athena-failover", {"agent_override": "codex"})
        assert resp.status_code == 201, resp.text
        claimed = queue.dequeue(agent="codex", role="implementer")
        assert claimed is not None

        # Explicit failover to exhausted gemini -> parked at dispatch site before spawn!
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="gemini"))
        assert queue.get_task_status("athena-failover") == "waiting_pool"
        assert spawned == []
        parked = [
            e for e in queue.get_exec_state("athena-failover")["events"]
            if e["event"] == "pool_hold_parked"
        ][-1]
        assert parked["code"] == pool_signal.PROVIDER_CAPACITY_EXHAUSTED

        # Sweep does not falsely resume via Claude while Gemini stays exhausted.
        assert app.state.apply_pool_signal()["resumed"] == []

        # Fresh AVAILABLE resumes, and if signal degrades mid-prep before launch,
        # launch boundary ALSO parks on Athena before spawn!
        _write_signal(sig_path, 0.30, 0.30)
        assert app.state.apply_pool_signal()["resumed"] == ["athena-failover"]
        reclaimed = queue.dequeue(agent="codex", role="implementer")
        assert reclaimed is not None

        def degrade_mid_prep(*_a, **_k):
            sig_path.write_text(json.dumps(
                _signal_with_bucket_state(neon_state="AVAILABLE", neon_fraction=0.01)
            ))
            return True

        monkeypatch.setattr(server, "_ensure_role_protocol", degrade_mid_prep)
        asyncio.run(app.state.dispatch_task(reclaimed, "implementer", dispatch_agent="gemini"))
        assert queue.get_task_status("athena-failover") == "waiting_pool"
        assert spawned == []


def test_c3_i7_non_exempt_exhausted_precedes_share_hold_and_unknown_retains_hold(
    tmp_path, monkeypatch,
):
    """I7: non-exempt project:
    - exhausted -> PROVIDER_CAPACITY_EXHAUSTED (capacity precedes share hold);
    - recovers to 0.30 (above floor, below 0.60 reserve) -> stays parked;
    - recovers to 0.80 -> resumes;
    - UNKNOWN -> existing POOL_SIGNAL_UNKNOWN hold unchanged."""
    sig_path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(sig_path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON)
    sig_path.write_text(json.dumps(
        _signal_with_bucket_state(neon_state="AVAILABLE", neon_fraction=0.015)
    ))

    app, db = _make_app(tmp_path, monkeypatch, "alpha_engine")
    with TestClient(app) as client:
        queue = TaskQueue(db)
        resp = _post_task(client, "alpha_engine", "nonexempt-exh", {"agent_override": "gemini"})
        assert resp.status_code == 201, resp.text
        assert queue.get_task_status("nonexempt-exh") == "waiting_pool"
        parked = [
            e for e in queue.get_exec_state("nonexempt-exh")["events"]
            if e["event"] == "pool_hold_parked"
        ][-1]
        assert parked["code"] == pool_signal.PROVIDER_CAPACITY_EXHAUSTED

        # Above floor (0.30) but below reserve (0.60) -> non-exempt stays parked!
        _write_signal(sig_path, 0.30, 0.30)
        assert app.state.apply_pool_signal()["resumed"] == []
        assert queue.get_task_status("nonexempt-exh") == "waiting_pool"

        # Above reserve (0.80) -> resumes!
        _write_signal(sig_path, 0.80, 0.80)
        assert app.state.apply_pool_signal()["resumed"] == ["nonexempt-exh"]
        assert queue.get_task_status("nonexempt-exh") == "pending"

        # Missing signal (UNKNOWN) -> retains existing POOL_SIGNAL_UNKNOWN park.
        sig_path.unlink()
        resp_unk = _post_task(client, "alpha_engine", "nonexempt-unk", {"agent_override": "gemini"})
        assert resp_unk.status_code == 201, resp_unk.text
        assert queue.get_task_status("nonexempt-unk") == "waiting_pool"
        parked_unk = [
            e for e in queue.get_exec_state("nonexempt-unk")["events"]
            if e["event"] == "pool_hold_parked"
        ][-1]
        assert parked_unk["rule"] == pool_signal.UNKNOWN
        assert pool_signal.UNKNOWN_REASON in parked_unk["reason"]
