"""Named replacement accepts pre-dispatch prep failures and dispatcher_idle_timeout (#1299 part B)."""
import asyncio
import json
from types import SimpleNamespace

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
    extra_error: dict | None = None,
    summary: str | None = None,
) -> None:
    claimed = q.dequeue(agent="codex", role="implementer", claimed_via="dispatcher")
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


def test_wip_restore_conflict_before_dispatch_admits_named_replacement(q, tmp_path):
    """athena363-design-v19-cx shape: wip_restore_conflict before dispatch, no commit."""
    _fail_prep_before_dispatch(
        q,
        "wip_restore_conflict",
        extra_error={"wip_stash": "47bfa6a9" + "0" * 32, "wip_restore_error": "Index was not unstashed."},
    )
    queue = _signed(q, tmp_path)
    assert queue.enqueue(_named_with_evidence(evidence_ref="xr1")) == "rep"
    admissions = [e for e in q.get_exec_state("root")["events"]
                  if e["event"] == "lineage_extra_round_admitted"]
    assert admissions[-1]["replacement_kind"] == "named_post_spawn"
    assert admissions[-1]["replaces_task_id"] == "xr1"


@pytest.mark.parametrize("reason,status,legacy_needs_human", [
    ("wip_restore_conflict", "failed", False),
    ("worktree_prep_refused", "failed", False),
    ("worktree_prep_refused", "needs_human", False),
    ("worktree_prep_refused", "needs_human", True),
    ("worktree_unhealthy", "failed", False),
    ("worktree_unhealthy", "needs_human", False),
    ("worktree_unhealthy", "needs_human", True),
    ("prep_fetch_failed", "failed", False),
    ("prep_fetch_failed", "needs_human", False),
    ("prep_fetch_failed", "needs_human", True),
    ("no_worktree", "failed", False),
])
def test_all_predispatch_prep_reasons_admit_named_replacement(
        q, tmp_path, reason, status, legacy_needs_human):
    _fail_prep_before_dispatch(
        q, reason, status=status, dispatcher_failed=not legacy_needs_human,
    )
    if legacy_needs_human:
        assert q.claim_coordinator_notice("xr1", "lineage_end", detail=f"reason_code={reason}")
    queue = _signed(q, tmp_path)
    assert queue.enqueue(_named_with_evidence(evidence_ref="xr1")) == "rep"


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
    ("commit_summary", "invalid_replacement_target:commit_recorded"),
    ("result_event", "invalid_replacement_target:worker_result_or_commit"),
    ("needs_human_no_notice", "invalid_replacement_target:worker_result_or_commit"),
    ("late_result", "invalid_replacement_target:worker_result_or_commit"),
    ("commit_event", "invalid_replacement_target:worker_result_or_commit"),
    ("moved_head", "invalid_replacement_target:unknown_or_moved_pr_head"),
])
def test_prep_failure_with_commit_result_or_moved_head_is_refused(
        q, tmp_path, monkeypatch, evidence, expected):
    if evidence == "result_event":
        _fail_prep_before_dispatch(q, "wip_restore_conflict", dispatcher_failed=False)
    elif evidence == "needs_human_no_notice":
        _fail_prep_before_dispatch(
            q, "prep_fetch_failed", status="needs_human", dispatcher_failed=False,
        )
    elif evidence == "commit_summary":
        _fail_prep_before_dispatch(q, "wip_restore_conflict", summary="wip_restore_conflict deadbeef")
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


def test_second_replacement_of_prep_failure_is_refused(q, tmp_path):
    _fail_prep_before_dispatch(q, "wip_restore_conflict")
    queue = _signed(q, tmp_path, task_id="rep")
    assert queue.enqueue(_named_with_evidence(task_id="rep")) == "rep"

    queue2 = _signed(q, tmp_path, task_id="rep2")
    denied(queue2, _named_with_evidence(task_id="rep2"), "replaces_task_id_already_used")


@pytest.mark.parametrize("legacy_shape", [False, True])
def test_dispatcher_idle_timeout_admits_named_replacement(q, tmp_path, legacy_shape):
    """8105 fix-review-impl-1431 shape: dispatched, idle timeout, no result/commit."""
    _fail_idle_timeout(
        q,
        dispatched=True,
        dispatcher_failed=not legacy_shape,
        legacy_notice=legacy_shape,
    )
    queue = _signed(q, tmp_path)
    assert queue.enqueue(_named_with_evidence(evidence_ref="xr1")) == "rep"
    admissions = [e for e in q.get_exec_state("root")["events"]
                  if e["event"] == "lineage_extra_round_admitted"]
    assert admissions[-1]["replacement_kind"] == "named_post_spawn"
    assert admissions[-1]["replaces_task_id"] == "xr1"


@pytest.mark.parametrize("case,expected", [
    ("worker_forged_result", "invalid_replacement_target:worker_result_or_commit"),
    ("late_result", "invalid_replacement_target:worker_result_or_commit"),
    ("extra_result_event", "invalid_replacement_target:worker_result_or_commit"),
    ("commit_ctx", "invalid_replacement_target:commit_recorded"),
    ("moved_head", "invalid_replacement_target:unknown_or_moved_pr_head"),
    ("missing_dispatch", "invalid_replacement_target:missing_dispatch"),
    ("wrong_kind", "invalid_replacement_target:not_failed"),
    ("hard_timeout", "invalid_replacement_target:not_failed"),
    ("no_result_submitted", "invalid_replacement_target:not_failed"),
])
def test_dispatcher_idle_timeout_refusal_cases(q, tmp_path, monkeypatch, case, expected):
    if case == "worker_forged_result":
        # Worker POSTing timed_out has no dispatcher_failed and no coordinator_notice.
        _fail_idle_timeout(q, dispatched=True, dispatcher_failed=False, legacy_notice=False)
    elif case == "missing_dispatch":
        _fail_idle_timeout(q, dispatched=False, dispatcher_failed=True)
    elif case == "wrong_kind":
        _fail_idle_timeout(q, dispatched=True, dispatcher_failed=True, kind="agent_failed")
    elif case == "hard_timeout":
        _fail_idle_timeout(q, dispatched=True, dispatcher_failed=True, reason="dispatcher_timeout")
    elif case == "no_result_submitted":
        _fail_idle_timeout(q, dispatched=True, dispatcher_failed=True, reason="no_result_submitted")
    else:
        _fail_idle_timeout(q, dispatched=True, dispatcher_failed=True)

    if case == "late_result":
        q.record_exec_event("xr1", "late_result")
    elif case == "extra_result_event":
        q.record_exec_event("xr1", "result", status="completed")
    elif case == "commit_ctx":
        q.patch_context("xr1", {"commit": "d" * 40})
    elif case == "moved_head":
        monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_B)

    queue = _signed(q, tmp_path)
    denied(queue, named(), expected)


def test_second_replacement_of_idle_timeout_is_refused(q, tmp_path):
    _fail_idle_timeout(q, dispatched=True, dispatcher_failed=True)
    queue = _signed(q, tmp_path, task_id="rep")
    assert queue.enqueue(_named_with_evidence(task_id="rep")) == "rep"

    queue2 = _signed(q, tmp_path, task_id="rep2")
    denied(queue2, _named_with_evidence(task_id="rep2"), "replaces_task_id_already_used")


def test_live_server_idle_timeout_records_dispatcher_failed_and_admits_replacement(
        q, tmp_path, monkeypatch, unused_tcp_port):
    """End-to-end: _fail_if_active for idle timeout records dispatcher_failed (not worker result)."""
    wt = tmp_path / "codex"
    wt.mkdir()
    state = tmp_path / "state.json"
    state.write_text(json.dumps({
        "role_agents": {"implementer": "codex", "reviewer": "claude", "tester": "script"},
        "worktrees": {"codex": str(wt)},
    }))
    monkeypatch.delenv("AGENT_CREW_CONTRACT_EMIT_CMD", raising=False)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_IDLE_TIMEOUT", "0.02")
    monkeypatch.setattr(server, "_prepare_worktree_for_task", lambda *a, **kw: HEAD_A)
    monkeypatch.setattr(server, "_stash_dirty_worktree", lambda *a: "")
    monkeypatch.setattr(server, "_format_task_message", lambda *a, **kw: "bounded queue fix")
    monkeypatch.setattr(server, "kill_session", lambda *a, **kw: [33333])

    async def hang_proc(*args, **kwargs):
        blocker = asyncio.get_running_loop().create_future()

        async def _wait():
            return await blocker

        return SimpleNamespace(
            pid=33333,
            returncode=None,
            stdin=None,
            wait=_wait,
            kill=lambda: blocker.done() or blocker.set_result(-9),
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", hang_proc)
    monkeypatch.setattr(server.os, "killpg", lambda *a, **kw: None)

    app = server.create_app(
        db_path=q.db_path, state_path=str(state), project="agent_crew", port=unused_tcp_port,
        watchdog_disabled=True, anomaly_disabled=True, coordinator_notify_fn=lambda msg: True,
    )
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(q.dequeue(role="implementer"), "implementer"))

    row = q.get_task("xr1")
    assert row.status == "timed_out"
    assert row.error_info["reason"] == "dispatcher_idle_timeout"
    assert row.error_info["kind"] == "timeout"
    events = [e["event"] for e in q.get_exec_state("xr1")["events"]]
    assert "dispatcher_failed" in events
    assert "result" not in events

    queue = _signed(q, tmp_path)
    assert queue.enqueue(_named_with_evidence(evidence_ref="xr1")) == "rep"


@pytest.mark.parametrize("prep_exc,expected_status,expected_reason", [
    (server.WipRestoreConflict("47bfa6a9" + "0" * 32, "Index was not unstashed."), "failed", "wip_restore_conflict"),
    (server.WorktreeFetchFailed("fetch timed out"), "needs_human", "prep_fetch_failed"),
    (server.WorktreeUnhealthy("unborn HEAD"), "needs_human", "worktree_unhealthy"),
])
def test_live_server_prep_failure_admits_named_replacement(
        q, tmp_path, monkeypatch, unused_tcp_port, prep_exc, expected_status, expected_reason):
    """End-to-end: _dispatch_task prep failure -> _fail_if_active -> named replacement admitted."""
    wt = tmp_path / "codex"
    wt.mkdir()
    state = tmp_path / "state.json"
    state.write_text(json.dumps({
        "role_agents": {"implementer": "codex", "reviewer": "claude", "tester": "script"},
        "worktrees": {"codex": str(wt)},
    }))
    monkeypatch.delenv("AGENT_CREW_CONTRACT_EMIT_CMD", raising=False)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "0")
    if isinstance(prep_exc, server.WipRestoreConflict):
        monkeypatch.setattr(server, "_prepare_worktree_for_task", lambda *a, **kw: HEAD_A)
        monkeypatch.setattr(server, "_restore_task_wip", lambda *a, **kw: (_ for _ in ()).throw(prep_exc))
    else:
        monkeypatch.setattr(server, "_prepare_worktree_for_task", lambda *a, **kw: (_ for _ in ()).throw(prep_exc))

    app = server.create_app(
        db_path=q.db_path, state_path=str(state), project="agent_crew", port=unused_tcp_port,
        watchdog_disabled=True, anomaly_disabled=True, coordinator_notify_fn=lambda msg: True,
    )
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(q.dequeue(role="implementer"), "implementer"))

    row = q.get_task("xr1")
    assert row.status == expected_status
    assert row.error_info["reason"] == expected_reason
    events = [e["event"] for e in q.get_exec_state("xr1")["events"]]
    assert "dispatcher_failed" in events
    assert "dispatched" not in events
    assert "result" not in events

    queue = _signed(q, tmp_path)
    assert queue.enqueue(_named_with_evidence(evidence_ref="xr1")) == "rep"
