"""Named replacement accepts attempt-bound pre-dispatch prep failures only (#1299 part B)."""
import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient

from agent_crew import server
from agent_crew.protocol import TaskResult
from agent_crew.queue import TaskQueue
from tests.unit.test_issue_1081cr_lineage_admission import (
    GRANT,
    RCA,
    denied,
    exhausted,
    extra,
    signed_queue,
    task,
)
from tests.unit.test_issue_1081cr_lineage_admission import (
    q as q,  # noqa: PLC0414 - expose the shared pytest fixture
)
from tests.unit.test_issue_1296_successor_identity import (
    BINDING,
    HEAD_A,
    HEAD_B,
    _simulate_post_spawn_failure,
    named,
)


@pytest.fixture(autouse=True)
def pending_extra_round(q, monkeypatch):
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: False)
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    q.enqueue(extra("xr1"))


def _named_with_evidence(task_id="rep", evidence_ref="review", **context):
    rca = {**RCA, "evidence_ref": evidence_ref}
    grant = dict(GRANT, authorizer="alfred", replaces_task_id="xr1", failure_rca=rca)
    return task(task_id, prev_task_id="review", technical_extra_round=grant,
                capability_id="lineage_design_round", replaces_task_id="xr1", **context)


def _signed(q, tmp_path, *, task_id="rep"):
    binding = (*BINDING[:7], task_id)
    sig_dir = tmp_path / f"sig-{task_id}"
    sig_dir.mkdir(exist_ok=True)
    signed = signed_queue(q, sig_dir, binding=binding, principals=["alfred"])
    return TaskQueue(q.db_path, cea_providers=signed._cea_providers)


def _fail_prep_before_dispatch(
    q: TaskQueue,
    reason: str = "wip_restore_conflict",
    *,
    status: str = "failed",
    dispatcher_failed: bool = True,
    kind: str = "agent_failed",
    claimed_via: str = "dispatcher",
    extra_error: dict | None = None,
    summary: str | None = None,
) -> None:
    claimed = q.dequeue(agent="codex", role="implementer", claimed_via=claimed_via)
    assert claimed is not None and claimed.task_id == "xr1"
    error = {"reason": reason, "kind": kind, "final": status == "failed", **(extra_error or {})}
    q.submit_result(
        "xr1",
        TaskResult(task_id="xr1", status=status, summary=summary or reason, error_info=error),
        expected_status="in_progress",
        dispatcher_failed=dispatcher_failed,
    )


def _fail_idle_timeout(
    q: TaskQueue,
    *,
    dispatched: bool = True,
    dispatcher_failed: bool = True,
    status: str = "timed_out",
    legacy_notice: bool = False,
    reason: str = "dispatcher_idle_timeout",
    kind: str = "timeout",
) -> None:
    claimed = q.dequeue(agent="codex", role="implementer", claimed_via="dispatcher")
    assert claimed is not None and claimed.task_id == "xr1"
    if dispatched:
        q.record_dispatch(
            "xr1", channel="subprocess", agent="codex", target="pid:22222",
            context_patch={"worktree_base_sha": HEAD_A},
        )
    error = {
        "reason": reason,
        "kind": kind,
        "final": status == "failed",
        "session_killed_pids": [22222],
        "last_output_age_s": 600.2,
        "timeout_limit_s": 600,
        "wip_stash": "ad354153" + "0" * 32,
    }
    q.submit_result(
        "xr1",
        TaskResult(
            task_id="xr1",
            status=status,
            summary=f"{reason} (last output 600.2s ago)",
            error_info=error,
        ),
        expected_status="in_progress",
        dispatcher_failed=dispatcher_failed,
    )
    if legacy_notice:
        assert q.claim_coordinator_notice("xr1", reason, detail=f"{reason} (last output 600.2s ago)")


@pytest.mark.parametrize("pre_pr_event_shape", [False, True])
def test_wip_restore_conflict_before_dispatch_admits_named_replacement(
        q, tmp_path, pre_pr_event_shape):
    """athena363-design-v19-cx shape: wip_restore_conflict at prep, same attempt, no dispatch/commit."""
    _fail_prep_before_dispatch(
        q,
        "wip_restore_conflict",
        extra_error={"wip_stash": "47bfa6a9" + "0" * 32, "wip_restore_error": "Index was not unstashed."},
    )
    if pre_pr_event_shape:
        # Existing live rows (like athena363-design-v19-cx) wrote outcome='failed:wip_restore_conflict'
        # without a separate 'reason' key in dispatcher_failed fields.
        with q._connect() as conn:
            conn.execute(
                "UPDATE task_exec_events SET fields=json_remove(fields, '$.reason') "
                "WHERE task_id='xr1' AND event='dispatcher_failed'"
            )
    assert q.claim_coordinator_notice("xr1", "lineage_end", detail="reason_code=wip_restore_conflict")
    queue = _signed(q, tmp_path)
    assert queue.enqueue(_named_with_evidence(evidence_ref="xr1")) == "rep"
    admissions = [e for e in q.get_exec_state("root")["events"]
                  if e["event"] == "lineage_extra_round_admitted"]
    assert admissions[-1]["replacement_kind"] == "named_post_spawn"
    assert admissions[-1]["replaces_task_id"] == "xr1"


@pytest.mark.parametrize("reason,status", [
    ("wip_restore_conflict", "failed"),
    ("no_worktree", "failed"),
    ("worktree_prep_refused", "needs_human"),
    ("worktree_unhealthy", "needs_human"),
    ("prep_fetch_failed", "needs_human"),
])
def test_all_predispatch_prep_reasons_admit_named_replacement(q, tmp_path, reason, status):
    _fail_prep_before_dispatch(q, reason, status=status, dispatcher_failed=True)
    queue = _signed(q, tmp_path)
    assert queue.enqueue(_named_with_evidence(evidence_ref="xr1")) == "rep"


def test_predispatch_prep_failure_after_prior_prep_requeue_admits_named_replacement(q, tmp_path):
    """A pre-dispatch transient prep retry followed by a same-attempt prep failure stays eligible."""
    claimed = q.dequeue(agent="codex", role="implementer", claimed_via="dispatcher")
    assert claimed is not None and claimed.task_id == "xr1"
    assert q.defer_prep_retry("xr1", delay_s=0.0, prep_error="git fetch timed out")
    _fail_prep_before_dispatch(q, "wip_restore_conflict", status="failed")
    queue = _signed(q, tmp_path)
    assert queue.enqueue(_named_with_evidence(evidence_ref="xr1")) == "rep"


@pytest.mark.parametrize("reason,bad_status", [
    ("wip_restore_conflict", "needs_human"),
    ("no_worktree", "needs_human"),
    ("worktree_prep_refused", "failed"),
    ("worktree_unhealthy", "failed"),
    ("prep_fetch_failed", "failed"),
])
def test_prep_failure_wrong_status_for_phase_is_refused(q, tmp_path, reason, bad_status):
    _fail_prep_before_dispatch(q, reason, status=bad_status, dispatcher_failed=True)
    queue = _signed(q, tmp_path)
    denied(queue, named(), "invalid_replacement_target:non_replaceable_failure_kind")


@pytest.mark.parametrize("reason", [
    "worktree_prep_refused",
    "worktree_unhealthy",
    "prep_fetch_failed",
])
def test_legacy_prep_needs_human_with_result_and_lineage_end_notice_is_refused(q, tmp_path, reason):
    """Unclear legacy rows with a generic 'result' event + lineage_end notice stay fail-closed."""
    _fail_prep_before_dispatch(q, reason, status="needs_human", dispatcher_failed=False)
    assert q.claim_coordinator_notice("xr1", "lineage_end", detail=f"reason_code={reason}")
    queue = _signed(q, tmp_path)
    denied(queue, named(), "invalid_replacement_target:worker_result_or_commit")


def test_pending_force_failed_with_prep_reason_is_refused(q, tmp_path):
    """force_fail_pending (no dispatcher claim or prep event) must be refused."""
    assert q.force_fail_pending(
        "xr1",
        "wip_restore_conflict",
        {"reason": "wip_restore_conflict", "kind": "agent_failed", "final": True},
    ) == "implement"
    queue = _signed(q, tmp_path)
    denied(queue, named(), "invalid_replacement_target:non_replaceable_failure_kind")


def test_in_progress_force_failed_without_dispatcher_prep_event_is_refused(q, tmp_path):
    """Watchdog force_fail on a claimed row without dispatcher_failed must be refused."""
    claimed = q.dequeue(agent="codex", role="implementer", claimed_via="dispatcher")
    assert claimed is not None and claimed.task_id == "xr1"
    assert q.force_fail(
        "xr1",
        "wip_restore_conflict",
        {"reason": "wip_restore_conflict", "kind": "agent_failed", "final": True},
    ) == "implement"
    queue = _signed(q, tmp_path)
    denied(queue, named(), "invalid_replacement_target:non_replaceable_failure_kind")


def test_force_failed_coexisting_with_dispatcher_failed_is_refused(q, tmp_path):
    _fail_prep_before_dispatch(q, "wip_restore_conflict")
    q.record_exec_event("xr1", "force_failed", from_status="in_progress", reason="wip_restore_conflict")
    queue = _signed(q, tmp_path)
    denied(queue, named(), "invalid_replacement_target:non_replaceable_failure_kind")


@pytest.mark.parametrize("case,expected", [
    ("notice_before_dispatch_on_legacy_result", "invalid_replacement_target:worker_result_or_commit"),
    ("future_notice_on_legacy_result", "invalid_replacement_target:worker_result_or_commit"),
    ("notice_before_dispatch_prior_attempt", "invalid_replacement_target:non_replaceable_failure_kind"),
    ("future_notice_on_prep_failure", "invalid_replacement_target:non_replaceable_failure_kind"),
    ("pre_terminal_lineage_end_notice", "invalid_replacement_target:non_replaceable_failure_kind"),
])
def test_stale_or_future_notices_are_refused(q, tmp_path, case, expected):
    now = time.time()
    if case == "notice_before_dispatch_on_legacy_result":
        q.record_exec_event("xr1", "coordinator_notice", at=now - 60, kind="lineage_end")
        _fail_prep_before_dispatch(q, "prep_fetch_failed", status="needs_human", dispatcher_failed=False)
    elif case == "future_notice_on_legacy_result":
        _fail_prep_before_dispatch(q, "prep_fetch_failed", status="needs_human", dispatcher_failed=False)
        q.record_exec_event("xr1", "coordinator_notice", at=now + 3600, kind="lineage_end")
    elif case == "notice_before_dispatch_prior_attempt":
        q.record_exec_event("xr1", "coordinator_notice", at=now - 60, kind="lineage_end")
        claimed = q.dequeue(agent="codex", role="implementer", claimed_via="dispatcher")
        assert claimed is not None and claimed.task_id == "xr1"
        q.record_dispatch(
            "xr1", channel="subprocess", agent="codex", target="pid:12345",
            context_patch={"worktree_base_sha": HEAD_A},
        )
        q.requeue("xr1")
        _fail_prep_before_dispatch(q, "wip_restore_conflict")
    elif case == "future_notice_on_prep_failure":
        _fail_prep_before_dispatch(q, "wip_restore_conflict")
        q.record_exec_event("xr1", "coordinator_notice", at=now + 3600, kind="lineage_end")
    elif case == "pre_terminal_lineage_end_notice":
        _fail_prep_before_dispatch(q, "wip_restore_conflict")
        q.record_exec_event("xr1", "coordinator_notice", at=now - 60, kind="lineage_end")
    queue = _signed(q, tmp_path)
    denied(queue, named(), expected)


@pytest.mark.parametrize("tamper", [
    "missing_claimed_event",
    "non_dispatcher_claim_mcp",
    "non_dispatcher_claim_http_poll",
    "reversed_timestamps",
    "reversed_event_order",
    "future_dispatcher_failed",
    "claimed_before_created",
    "requeued_before_dispatcher_failed",
    "requeued_after_dispatcher_failed",
    "duplicate_dispatcher_failed",
    "claimed_at_mismatch",
    "outcome_reason_mismatch_failed",
    "missing_reason_on_needs_human",
    "wrong_reason_on_needs_human",
    "wrong_kind",
    "wrong_final_flag",
    "worker_orphaned_present",
])
def test_attempt_binding_and_event_provenance_tampering_refused(q, tmp_path, tamper):
    if tamper == "non_dispatcher_claim_mcp":
        _fail_prep_before_dispatch(q, "wip_restore_conflict", claimed_via="mcp")
    elif tamper == "non_dispatcher_claim_http_poll":
        _fail_prep_before_dispatch(q, "wip_restore_conflict", claimed_via="http_poll")
    elif tamper in ("missing_reason_on_needs_human", "wrong_reason_on_needs_human"):
        _fail_prep_before_dispatch(q, "prep_fetch_failed", status="needs_human")
    elif tamper == "wrong_kind":
        _fail_prep_before_dispatch(q, "wip_restore_conflict", kind="timeout")
    elif tamper == "wrong_final_flag":
        _fail_prep_before_dispatch(q, "wip_restore_conflict", extra_error={"final": False})
    else:
        _fail_prep_before_dispatch(q, "wip_restore_conflict")

    with q._connect() as conn:
        if tamper == "missing_claimed_event":
            conn.execute("DELETE FROM task_exec_events WHERE task_id='xr1' AND event='claimed'")
        elif tamper == "reversed_timestamps":
            t_claim = conn.execute(
                "SELECT claimed_at FROM tasks WHERE task_id='xr1'"
            ).fetchone()[0]
            earlier = t_claim - 10.0
            conn.execute("UPDATE tasks SET result_posted_at=? WHERE task_id='xr1'", (earlier,))
            conn.execute(
                "UPDATE task_exec_events SET at=? WHERE task_id='xr1' AND event='dispatcher_failed'",
                (earlier,),
            )
        elif tamper == "reversed_event_order":
            t_fail = conn.execute(
                "SELECT result_posted_at FROM tasks WHERE task_id='xr1'"
            ).fetchone()[0]
            claim_row = conn.execute(
                "SELECT at, fields FROM task_exec_events WHERE task_id='xr1' AND event='claimed'"
            ).fetchone()
            conn.execute("DELETE FROM task_exec_events WHERE task_id='xr1' AND event='claimed'")
            conn.execute(
                "INSERT INTO task_exec_events (task_id, event, at, fields) VALUES ('xr1', 'claimed', ?, ?)",
                (claim_row[0], claim_row[1]),
            )
            assert t_fail >= claim_row[0]
        elif tamper == "future_dispatcher_failed":
            future = time.time() + 3600.0
            conn.execute("UPDATE tasks SET result_posted_at=? WHERE task_id='xr1'", (future,))
            conn.execute(
                "UPDATE task_exec_events SET at=? WHERE task_id='xr1' AND event='dispatcher_failed'",
                (future,),
            )
        elif tamper == "claimed_before_created":
            t_claim = conn.execute(
                "SELECT claimed_at FROM tasks WHERE task_id='xr1'"
            ).fetchone()[0]
            conn.execute("UPDATE tasks SET created_at=? WHERE task_id='xr1'", (t_claim + 10.0,))
        elif tamper == "requeued_before_dispatcher_failed":
            fail_row = conn.execute(
                "SELECT at, fields FROM task_exec_events WHERE task_id='xr1' AND event='dispatcher_failed'"
            ).fetchone()
            conn.execute(
                "DELETE FROM task_exec_events WHERE task_id='xr1' AND event='dispatcher_failed'"
            )
            conn.execute(
                "INSERT INTO task_exec_events (task_id, event, at, fields) VALUES ('xr1', 'requeued', ?, '{}')",
                (fail_row[0],),
            )
            conn.execute(
                "INSERT INTO task_exec_events (task_id, event, at, fields) "
                "VALUES ('xr1', 'dispatcher_failed', ?, ?)",
                (fail_row[0], fail_row[1]),
            )
        elif tamper == "requeued_after_dispatcher_failed":
            t_fail = conn.execute(
                "SELECT result_posted_at FROM tasks WHERE task_id='xr1'"
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO task_exec_events (task_id, event, at, fields) VALUES ('xr1', 'requeued', ?, '{}')",
                (t_fail,),
            )
        elif tamper == "duplicate_dispatcher_failed":
            fail_row = conn.execute(
                "SELECT at, fields FROM task_exec_events WHERE task_id='xr1' AND event='dispatcher_failed'"
            ).fetchone()
            conn.execute(
                "INSERT INTO task_exec_events (task_id, event, at, fields) "
                "VALUES ('xr1', 'dispatcher_failed', ?, ?)",
                (fail_row[0], fail_row[1]),
            )
        elif tamper == "claimed_at_mismatch":
            t_claim = conn.execute(
                "SELECT claimed_at FROM tasks WHERE task_id='xr1'"
            ).fetchone()[0]
            conn.execute("UPDATE tasks SET claimed_at=? WHERE task_id='xr1'", (t_claim - 1.0,))
        elif tamper == "outcome_reason_mismatch_failed":
            conn.execute(
                "UPDATE task_exec_events SET fields=json_set(fields, '$.outcome', 'failed:exit_1') "
                "WHERE task_id='xr1' AND event='dispatcher_failed'"
            )
        elif tamper == "missing_reason_on_needs_human":
            conn.execute(
                "UPDATE task_exec_events SET fields=json_remove(fields, '$.reason') "
                "WHERE task_id='xr1' AND event='dispatcher_failed'"
            )
        elif tamper == "wrong_reason_on_needs_human":
            conn.execute(
                "UPDATE task_exec_events SET fields=json_set(fields, '$.reason', 'prepared_base_not_recorded') "
                "WHERE task_id='xr1' AND event='dispatcher_failed'"
            )
        elif tamper == "worker_orphaned_present":
            conn.execute(
                "INSERT INTO task_exec_events (task_id, event, at, fields) "
                "VALUES ('xr1', 'worker_orphaned', ?, '{\"reason\":\"process_group_unavailable\"}')",
                (time.time(),),
            )

    queue = _signed(q, tmp_path)
    denied(queue, named(), "invalid_replacement_target:non_replaceable_failure_kind")


def test_prep_failure_after_dispatch_is_still_refused(q, tmp_path):
    """Same prep reason after a dispatched event stays refused (not pre-dispatch)."""
    _simulate_post_spawn_failure(q, "xr1", kind="agent_failed", reason="wip_restore_conflict")
    queue = _signed(q, tmp_path)
    denied(queue, named(), "invalid_replacement_target:non_replaceable_failure_kind")


def test_prep_failure_with_dispatch_columns_is_refused(q, tmp_path):
    _fail_prep_before_dispatch(q, "wip_restore_conflict")
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET dispatch_channel='subprocess' WHERE task_id='xr1'")
    queue = _signed(q, tmp_path)
    denied(queue, named(), "invalid_replacement_target:non_replaceable_failure_kind")


@pytest.mark.parametrize("evidence,expected", [
    ("commit_ctx", "invalid_replacement_target:commit_recorded"),
    ("commit_error", "invalid_replacement_target:commit_recorded"),
    ("commit_summary", "invalid_replacement_target:commit_recorded"),
    ("result_event", "invalid_replacement_target:worker_result_or_commit"),
    ("needs_human_no_dispatcher_failed", "invalid_replacement_target:worker_result_or_commit"),
    ("late_result", "invalid_replacement_target:worker_result_or_commit"),
    ("commit_event", "invalid_replacement_target:worker_result_or_commit"),
    ("moved_head", "invalid_replacement_target:unknown_or_moved_pr_head"),
    ("missing_head", "invalid_replacement_target:unknown_pr_head"),
])
def test_prep_failure_with_commit_result_or_bad_head_is_refused(
        q, tmp_path, monkeypatch, evidence, expected):
    if evidence == "result_event":
        _fail_prep_before_dispatch(q, "wip_restore_conflict", dispatcher_failed=False)
    elif evidence == "needs_human_no_dispatcher_failed":
        _fail_prep_before_dispatch(
            q, "prep_fetch_failed", status="needs_human", dispatcher_failed=False,
        )
    elif evidence == "commit_summary":
        _fail_prep_before_dispatch(q, "wip_restore_conflict", summary="wip_restore_conflict deadbeef")
    elif evidence == "commit_error":
        _fail_prep_before_dispatch(q, "wip_restore_conflict", extra_error={"commit": "c" * 40})
    else:
        _fail_prep_before_dispatch(q, "wip_restore_conflict")
    if evidence == "commit_ctx":
        q.patch_context("xr1", {"commit": "c" * 40})
    elif evidence == "late_result":
        q.record_exec_event("xr1", "late_result")
    elif evidence == "commit_event":
        q.record_exec_event("xr1", "commit")
    elif evidence == "moved_head":
        monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_B)
    elif evidence == "missing_head":
        monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: "")
    queue = _signed(q, tmp_path)
    denied(queue, named(), expected)


@pytest.mark.parametrize("case,expected", [
    ("idle_timeout_dispatcher_failed", "invalid_replacement_target:not_failed"),
    ("idle_timeout_legacy_notice", "invalid_replacement_target:not_failed"),
    ("idle_timeout_orphaned", "invalid_replacement_target:not_failed"),
    ("idle_timeout_failed_status", "invalid_replacement_target:non_replaceable_failure_kind"),
    ("hard_timeout", "invalid_replacement_target:not_failed"),
    ("no_result_submitted", "invalid_replacement_target:not_failed"),
    ("idle_timeout_without_dispatch", "invalid_replacement_target:not_failed"),
])
def test_all_timeout_rows_including_dispatcher_idle_timeout_are_refused(
        q, tmp_path, case, expected):
    """Decision: post-dispatch timeouts (incl. dispatcher_idle_timeout) stay non-replaceable."""
    if case == "idle_timeout_dispatcher_failed":
        _fail_idle_timeout(q, dispatched=True, dispatcher_failed=True, status="timed_out")
    elif case == "idle_timeout_legacy_notice":
        _fail_idle_timeout(
            q, dispatched=True, dispatcher_failed=False, status="timed_out", legacy_notice=True,
        )
    elif case == "idle_timeout_orphaned":
        _fail_idle_timeout(q, dispatched=True, dispatcher_failed=True, status="timed_out")
        q.record_exec_event("xr1", "worker_orphaned", reason="process_group_unavailable")
    elif case == "idle_timeout_failed_status":
        _fail_idle_timeout(q, dispatched=True, dispatcher_failed=True, status="failed")
    elif case == "hard_timeout":
        _fail_idle_timeout(
            q, dispatched=True, dispatcher_failed=True, status="timed_out", reason="dispatcher_timeout",
        )
    elif case == "no_result_submitted":
        _fail_idle_timeout(
            q, dispatched=True, dispatcher_failed=True, status="timed_out", reason="no_result_submitted",
        )
    elif case == "idle_timeout_without_dispatch":
        _fail_idle_timeout(q, dispatched=False, dispatcher_failed=True, status="timed_out")

    queue = _signed(q, tmp_path)
    denied(queue, named(), expected)


def test_agent_failed_after_dispatch_stays_refused(q, tmp_path):
    _simulate_post_spawn_failure(q, "xr1", kind="agent_failed", reason="exit_1")
    queue = _signed(q, tmp_path)
    denied(queue, named(), "invalid_replacement_target:non_replaceable_failure_kind")


@pytest.mark.parametrize("kind", ["provider_limit", "quota_exceeded", "config_error"])
def test_provider_and_config_kinds_still_require_dispatch(q, tmp_path, kind):
    """Pre-dispatch relaxation applies to prep failure reasons only."""
    _fail_prep_before_dispatch(q, reason=kind, kind=kind)
    queue = _signed(q, tmp_path)
    denied(queue, named(), "invalid_replacement_target:missing_dispatch")


def test_provider_limit_and_legacy_429_paths_unchanged(q, tmp_path):
    _simulate_post_spawn_failure(q, "xr1", kind="provider_limit")
    queue = _signed(q, tmp_path)
    assert queue.enqueue(named()) == "rep"


def test_second_replacement_of_prep_failure_is_refused_across_restart(q, tmp_path):
    _fail_prep_before_dispatch(q, "wip_restore_conflict")
    queue = _signed(q, tmp_path, task_id="rep")
    assert queue.enqueue(_named_with_evidence(task_id="rep")) == "rep"

    # Simulate process restart with a fresh TaskQueue against the same SQLite DB.
    reopened = TaskQueue(q.db_path)
    queue2 = _signed(reopened, tmp_path, task_id="rep2")
    denied(queue2, _named_with_evidence(task_id="rep2"), "replaces_task_id_already_used")


@pytest.mark.parametrize("prep_exc,expected_status,expected_reason", [
    (server.WipRestoreConflict("47bfa6a9" + "0" * 32, "Index was not unstashed."), "failed", "wip_restore_conflict"),
    (server.WorktreePrepRefused("cannot prepare"), "needs_human", "worktree_prep_refused"),
    (server.WorktreeFetchFailed("fetch timed out"), "needs_human", "prep_fetch_failed"),
    (server.WorktreeUnhealthy("unborn HEAD"), "needs_human", "worktree_unhealthy"),
    (None, "failed", "no_worktree"),
])
def test_live_server_prep_failure_admits_named_replacement(
        q, tmp_path, monkeypatch, unused_tcp_port, prep_exc, expected_status, expected_reason):
    """End-to-end: dispatcher claim -> _dispatch_task prep failure -> _fail_if_active -> replacement."""
    wt = tmp_path / "codex"
    wt.mkdir()
    worktrees = {} if expected_reason == "no_worktree" else {"codex": str(wt)}
    state = tmp_path / "state.json"
    state.write_text(json.dumps({
        "role_agents": {"implementer": "codex", "reviewer": "claude", "tester": "script"},
        "worktrees": worktrees,
    }))
    monkeypatch.delenv("AGENT_CREW_CONTRACT_EMIT_CMD", raising=False)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "0")
    if isinstance(prep_exc, server.WipRestoreConflict):
        monkeypatch.setattr(server, "_prepare_worktree_for_task", lambda *a, **kw: HEAD_A)
        monkeypatch.setattr(server, "_restore_task_wip", lambda *a, **kw: (_ for _ in ()).throw(prep_exc))
    elif prep_exc is not None:
        monkeypatch.setattr(server, "_prepare_worktree_for_task", lambda *a, **kw: (_ for _ in ()).throw(prep_exc))

    app = server.create_app(
        db_path=q.db_path, state_path=str(state), project="agent_crew", port=unused_tcp_port,
        watchdog_disabled=True, anomaly_disabled=True, coordinator_notify_fn=lambda msg: True,
    )
    with TestClient(app):
        claimed = q.dequeue(agent="codex", role="implementer", claimed_via="dispatcher")
        assert claimed is not None and claimed.task_id == "xr1"
        asyncio.run(app.state.dispatch_task(claimed, "implementer"))

    row = q.get_task("xr1")
    assert row.status == expected_status
    assert row.error_info["reason"] == expected_reason
    exec_events = q.get_exec_state("xr1")["events"]
    event_names = [e["event"] for e in exec_events]
    assert "claimed" in event_names
    assert "dispatcher_failed" in event_names
    assert "dispatched" not in event_names
    assert "result" not in event_names
    df_event = next(e for e in exec_events if e["event"] == "dispatcher_failed")
    assert df_event["reason"] == expected_reason

    queue = _signed(q, tmp_path)
    assert queue.enqueue(_named_with_evidence(evidence_ref="xr1")) == "rep"
