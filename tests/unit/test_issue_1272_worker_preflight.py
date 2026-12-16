"""Exercise #1272 at the real claim, slot and Quota boundaries."""

import asyncio
import threading

import pytest
from fastapi.testclient import TestClient

from agent_crew import claude_cloud, pool_signal, server
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from tests.unit.test_issue_1033_effective_pool import _eff_body
from tests.unit.test_issue_1033_pool_hold import _app, _signal, _state, _wait
from tests.unit.test_issue_1047_pool_grant import _grant, _grants
from tests.unit.test_issue_1272_codex_reasoning_effort import _count_dispatch_nonces, _pin

ROLES = {"implementer": "codex", "reviewer": "claude", "tester": "script"}
BAD_RCA = "invalid_model_escalation:rca_required"


def _corrupt_rca(queue, task_id, category, nested):
    patch = _pin("gpt-x@high")
    patch["failure_rca"]["category"] = category
    if nested:
        patch["technical_extra_round"] = {"failure_rca": patch.pop("failure_rca")}
    queue.patch_context(task_id, patch)


def _assert_refused(queue, task_id, reason):
    result = queue.get_result(task_id)
    assert result.error_info["reason"] == reason
    assert result.error_info["provider_launched"] is False
    assert queue.get_attribution(task_id) is None
    assert queue.get_attribution("cloud-shadow:" + task_id) is None
    assert _count_dispatch_nonces(queue.db_path) == 0
    assert not any(e["event"] in ("dispatched", "pool_grant_used")
                   for e in queue.get_exec_state(task_id)["events"])


@pytest.mark.parametrize("case,reason", [
    ("ultra", "invalid_model_escalation:effort"),
    ("gemini", "invalid_model_escalation:effort_unsupported:gemini"),
    ("pin_drift", "invalid_model_escalation:changed"),
    ("rca_drift", BAD_RCA),
    ("valid_rca_drift", "invalid_model_escalation:rca_changed"),
    ("stored_only", "invalid_model_escalation:effort"),
    ("open_corrupt", "invalid_model_escalation:effort"),
    ("high", None),
    ("bare", None),
])
def test_worker_before_grant_and_extra_checkout(tmp_path, monkeypatch, case, reason):
    monkeypatch.setenv("AGENT_CREW_AGENT_SLOTS", '{"codex": 2}')
    rule = "open" if case == "open_corrupt" else "hold"
    _signal(tmp_path, monkeypatch, raw=_eff_body({"claude": "open", "codex": rule}))
    _grants(tmp_path, monkeypatch, *[
        _grant(pool="codex", grant_id=name, task_id=name) for name in ("busy", "candidate")])
    app, queue, _ = _app(tmp_path, monkeypatch, ROLES)
    busy = threading.Event()
    launched = threading.Event()
    checkouts = []
    monkeypatch.setattr(server, "_ensure_slot_worktree",
                        lambda base, path: checkouts.append(path) or True)

    async def dispatch(task, role, **kwargs):
        if task.task_id == "busy":
            busy.set()
            await asyncio.Event().wait()
        else:
            launched.set()

    app.state.dispatch_task = dispatch
    original = pool_signal.match_pool_grant
    drifted = []

    def match(*args, **kwargs):
        grant = original(*args, **kwargs)
        if (grant and kwargs["task_id"] == "candidate" and case.endswith("_drift")
                and queue.get_task_status("candidate") == "in_progress"):
            drifted.append(case)
            if case == "pin_drift":
                queue.patch_context("candidate", _pin("gpt-y@high"))
            elif case == "valid_rca_drift":
                changed = _pin("gpt-x@high")
                changed["failure_rca"]["evidence_ref"] = "c222"
                queue.patch_context("candidate", changed)
            else:
                _corrupt_rca(queue, "candidate", [], True)
        return grant

    monkeypatch.setattr(pool_signal, "match_pool_grant", match)
    queue.enqueue(TaskRequest("busy", "implement", "busy", project="agent_crew"))
    with TestClient(app):
        assert busy.wait(5)
        # Insert the corruption at claim time, before the loop receives the row.
        original_dequeue = TaskQueue.dequeue

        def dequeue(self, *args, **kwargs):
            task = original_dequeue(self, *args, **kwargs)
            if task and task.task_id == "candidate" and case in (
                    "ultra", "gemini", "stored_only", "open_corrupt"):
                pin = {"gemini": "m@high"} if case == "gemini" else {"codex": "gpt-x@ultra"}
                self.patch_context(task.task_id, {"model_escalation": pin})
                if case != "stored_only":
                    task.context["model_escalation"] = pin
            return task

        monkeypatch.setattr(TaskQueue, "dequeue", dequeue)
        queue.enqueue(TaskRequest("candidate", "implement", "work", project="agent_crew",
                                  context=_pin("gpt-x" if case == "bare" else "gpt-x@high")))
        assert _wait(lambda: launched.is_set() or queue.get_result("candidate") is not None)
        if case.endswith("_drift"):
            assert drifted == [case]
        if reason:
            assert queue.count_pool_grant_uses("candidate") == 0
            assert checkouts == []
            assert not launched.is_set()
            _assert_refused(queue, "candidate", reason)
            assert _wait(lambda: app.state.dispatcher_active_workers == {"codex"})
            assert len(app.state.dispatcher_active_worktrees) == 1
        else:
            assert launched.is_set()
            assert len(checkouts) == 1
            assert queue.count_pool_grant_uses("candidate") == 1


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("category", [[], {}])
def test_review_bad_rca_frees_only_slot(tmp_path, monkeypatch, category, nested):
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CLOUD_SHADOW", "1")
    monkeypatch.setenv("AGENT_CREW_AGENT_SLOTS", '{"codex": 1}')
    app, queue, dispatched = _app(tmp_path, monkeypatch, dict(
        ROLES, implementer="claude", reviewer="codex"))
    shadows = []
    monkeypatch.setattr(claude_cloud, "launch_shadow_review",
                        lambda q, task, **kw: shadows.append(task.task_id))
    monkeypatch.setattr(claude_cloud, "reconcile_shadow_reviews", lambda *a, **kw: None)
    for number, name in enumerate(("broken", "next"), 1):
        queue.enqueue(TaskRequest(name, "review", "review", project="agent_crew",
                                  context={"pr_number": number, "reviewed_sha": "a" * 40,
                                           "repo": "owner/repo", **_pin("gpt-x@high")}))
    _corrupt_rca(queue, "broken", category, nested)
    with TestClient(app):
        assert _wait(lambda: dispatched == ["next"])
        assert shadows == ["next"]
        _assert_refused(queue, "broken", BAD_RCA)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("category", [[], {}])
def test_pull_bad_rca_typed_recovery(tmp_path, monkeypatch, category, nested):
    from agent_crew.mcp_server import build_mcp_server

    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    app = server.create_app(queue.db_path, state_path=_state(tmp_path, ROLES),
                            project="agent_crew", pane_map={}, watchdog_disabled=True,
                            anomaly_disabled=True)
    for name in ("http", "mcp"):
        queue.enqueue(TaskRequest(name, "implement", "work", project="agent_crew",
                                  context=_pin("gpt-x@high")))
        _corrupt_rca(queue, name, category, nested)
    with TestClient(app) as client:
        resp = client.get("/tasks/next", params={"agent": "codex", "role": "implementer"},
                          headers={"X-Agent-Crew-Project": "agent_crew"})
        assert resp.status_code == 409, resp.text
        detail = resp.json()["detail"]
        assert detail["error"] == BAD_RCA and detail["recovered"]
    mcp = build_mcp_server(queue.db_path)
    out = mcp._tool_manager._tools["get_next_task"].fn(agent="codex", role="implementer")
    assert out["dispatch_refused"] == BAD_RCA and out["recovered"]
    for name in ("http", "mcp"):
        _assert_refused(queue, name, BAD_RCA)


def test_schedule_exception_releases_leases_before_grant_use(tmp_path, monkeypatch):
    _signal(tmp_path, monkeypatch, raw=_eff_body({"claude": "open", "codex": "hold"}))
    _grants(tmp_path, monkeypatch, *[
        _grant(pool="codex", grant_id=name, task_id=name) for name in ("first", "second")])
    app, queue, dispatched = _app(tmp_path, monkeypatch, ROLES)
    for name in ("first", "second"):
        queue.enqueue(TaskRequest(name, "implement", "work", project="agent_crew",
                                  context=_pin("gpt-x@high")))
    create = asyncio.create_task
    attempts = []

    def fail_once(coro, *args, **kwargs):
        if coro.__qualname__.endswith("_schedule_claim.<locals>._run") and not attempts:
            attempts.append(set(app.state.dispatcher_active_workers))
            raise RuntimeError("cannot schedule worker")
        return create(coro, *args, **kwargs)

    monkeypatch.setattr(asyncio, "create_task", fail_once)
    with TestClient(app):
        assert _wait(lambda: dispatched == ["second"])
        assert attempts == [{"codex"}]
        assert queue.get_task_status("first") == "failed"
        assert queue.count_pool_grant_uses("first") == 0
        assert queue.count_pool_grant_uses("second") == 1
        assert not app.state.dispatcher_active_worktrees
        assert not app.state.dispatcher_active_workers
