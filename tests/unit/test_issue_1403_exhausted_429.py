"""An exhausted HTTP 429 can qualify for named replacement (#1403)."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient

from agent_crew import server
from agent_crew.protocol import TaskResult
from agent_crew.queue import TaskQueue
from tests.unit.test_issue_1081cr_lineage_admission import (
    denied,
    exhausted,
    extra,
    signed_queue,
)
from tests.unit.test_issue_1081cr_lineage_admission import (
    q as q,  # noqa: PLC0414 - expose the shared pytest fixture
)
from tests.unit.test_issue_1296_successor_identity import BINDING, HEAD_A, named


@pytest.fixture(autouse=True)
def pending_extra_round(q, monkeypatch):
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: False)
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    q.enqueue(extra("xr1"))


def _record_evidence(q, evidence):
    if evidence == "commit":
        q.patch_context("xr1", {"commit": "b" * 40})
    elif evidence:
        q.record_exec_event("xr1", evidence)


def _check_replacement(q, tmp_path, refusal):
    queue = signed_queue(q, tmp_path, binding=BINDING, principals=["alfred"])
    if refusal:
        denied(queue, named(), refusal)
    else:
        assert queue.enqueue(named()) == "rep"
        admissions = [e for e in q.get_exec_state("root")["events"]
                      if e["event"] == "lineage_extra_round_admitted"]
        assert admissions[-1]["replacement_kind"] == "named_post_spawn"
        assert admissions[-1]["replaces_task_id"] == "xr1"


EXHAUSTED_CASES = [
    ("http_429", None, None),
    ("http_429", "commit", "commit_recorded"),
    ("http_429", "result_posted", "worker_result_or_commit"),
    ("unavailable", None, "non_replaceable_failure_kind"),
]


@pytest.mark.parametrize("code, evidence, refusal", EXHAUSTED_CASES)
def test_legacy_exhausted_transient_named_replacement(q, tmp_path, code, evidence, refusal):
    assert q.dequeue(role="implementer").task_id == "xr1"
    q.record_dispatch("xr1", channel="subprocess", agent="claude", target="pid:12345",
                      context_patch={"worktree_base_sha": HEAD_A})
    _record_evidence(q, evidence)
    error = {"kind": "transient", "reason": "transient_max_retries", "provider_code": code}
    q.submit_result(
        "xr1", TaskResult(task_id="xr1", status="failed", summary=error["reason"], error_info=error),
        expected_status="in_progress", dispatcher_failed=True,
    )
    _check_replacement(q, tmp_path, refusal)


def _provider_app(q, tmp_path, monkeypatch, unused_tcp_port, code):
    wt = tmp_path / "claude"
    wt.mkdir()
    state = tmp_path / "state.json"
    state.write_text(json.dumps({
        "role_agents": {"implementer": "claude", "reviewer": "codex", "tester": "script"},
        "worktrees": {"claude": str(wt)},
    }))
    monkeypatch.delenv("AGENT_CREW_CONTRACT_EMIT_CMD", raising=False)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setenv("AGENT_CREW_TRANSIENT_RETRY_MAX", "1")
    monkeypatch.setattr(server, "_prepare_worktree_for_task", lambda *a, **kw: HEAD_A)
    monkeypatch.setattr(server, "_stash_dirty_worktree", lambda *a: "")
    monkeypatch.setattr(server, "_format_task_message", lambda *a, **kw: "bounded queue fix")

    async def provider_exit(*args, stdout, **kwargs):
        event = {"type": "result", "is_error": True, "retry_after": 10}
        if code == "http_429":
            event["api_error_status"] = 429
        else:
            event["code"] = code
        stdout.write((json.dumps(event) + "\n").encode())
        return SimpleNamespace(pid=12345, returncode=1, wait=AsyncMock(return_value=1))

    monkeypatch.setattr(asyncio, "create_subprocess_exec", provider_exit)
    return server.create_app(
        db_path=q.db_path, state_path=str(state), project="agent_crew", port=unused_tcp_port,
        watchdog_disabled=True, anomaly_disabled=True, coordinator_notify_fn=lambda msg: True,
    )


def test_failed_429_requeue_is_not_exhaustion(q, tmp_path, monkeypatch, unused_tcp_port):
    app = _provider_app(q, tmp_path, monkeypatch, unused_tcp_port, "http_429")
    requeue = Mock(side_effect=RuntimeError("requeue failed"))
    monkeypatch.setattr(TaskQueue, "requeue", requeue)
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(q.dequeue(role="implementer"), "implementer"))
    requeue.assert_called_once_with("xr1")
    failed = q.get_task("xr1")
    assert failed.status == "failed"
    assert failed.error_info["kind"] == "transient"
    assert failed.error_info["provider_code"] == "http_429"
    assert failed.error_info["reason"] == "transient_requeue_failed"
    _check_replacement(q, tmp_path, "non_replaceable_failure_kind")


@pytest.mark.parametrize("code, evidence, refusal", EXHAUSTED_CASES)
def test_exhausted_transient_named_replacement(
        q, tmp_path, monkeypatch, unused_tcp_port, code, evidence, refusal):
    app = _provider_app(q, tmp_path, monkeypatch, unused_tcp_port, code)
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(q.dequeue(role="implementer"), "implementer"))
        first = q.get_task("xr1")
        assert first.status == "pending"
        assert first.error_info["kind"] == "transient"
        assert first.context["transient_retry_attempt"] == 1
        _record_evidence(q, evidence)
        asyncio.run(app.state.dispatch_task(q.dequeue(role="implementer"), "implementer"))

    failed = q.get_task("xr1")
    assert failed.status == "failed"
    assert failed.error_info["reason"] == "transient_max_retries"
    assert failed.error_info["provider_code"] == code
    assert failed.error_info["retry_after"] == 10
    _check_replacement(q, tmp_path, refusal)
    assert failed.error_info["kind"] == ("provider_limit" if code == "http_429" else "transient")
