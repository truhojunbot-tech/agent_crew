"""Worker timeouts enter the bounded fallback through both real transports."""
import json

import pytest
from fastapi.testclient import TestClient

from agent_crew.mcp_server import build_mcp_server
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.dispatch_provenance import record_dispatch_provenance
from tests.conftest import granting_authority

pytestmark = pytest.mark.gemini_policy


@pytest.fixture(params=["http", "mcp"])
def transport(request, tmp_path, unused_tcp_port, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_DELIVERY", "mcp")
    monkeypatch.setattr("agent_crew.contract_emit.schedule_emit", lambda *a, **kw: None)
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"project": "athena"}))
    db = str(tmp_path / "tasks.db")
    app = create_app(db_path=db, state_path=str(state), project="athena",
                     port=unused_tcp_port, watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app) as client:
        queue = TaskQueue(db, runtime_authority=granting_authority())
        mcp = build_mcp_server(db)

        def submit(task_id, **extra):
            payload = dict(task_id=task_id, status="timed_out", summary="worker ended",
                           error_info={"kind": "timeout"})
            payload.update(extra)
            if request.param == "http":
                response = client.post(f"/tasks/{task_id}/result",
                                       headers={"X-Agent-Crew-Project": "athena"}, json=payload)
                assert response.status_code in (200, 409), response.text
                body = response.json()
                body["acknowledged"] = body.get("status") == "ok"
                return body
            return mcp._tool_manager._tools["submit_result"].fn(**payload)

        def replay():
            response = client.post("/admin/replay-suppressed")
            assert response.status_code == 200, response.text
            return response.json()

        def fresh_app():
            return create_app(db_path=db, state_path=str(state), project="athena",
                              port=unused_tcp_port, watchdog_disabled=True,
                              anomaly_disabled=True)

        def fresh_submit(task_id):
            payload = dict(task_id=task_id, status="timed_out", summary="worker ended",
                           error_info={"kind": "timeout"})
            if request.param == "mcp":
                fresh_mcp = build_mcp_server(db)
                return fresh_mcp._tool_manager._tools["submit_result"].fn(**payload)
            # Fresh app and client in the child, without inherited client threads.
            with TestClient(fresh_app()) as fresh_client:
                return fresh_client.post(f"/tasks/{task_id}/result",
                        headers={"X-Agent-Crew-Project": "athena"}, json=payload)

        def fresh_replay():
            with TestClient(fresh_app()) as fresh_client:
                return fresh_client.post("/admin/replay-suppressed").json()

        submit.fresh_submit = fresh_submit
        submit.fresh_replay = fresh_replay
        submit.replay = replay
        yield queue, submit


def activate(queue, task_id):
    row = queue.get_task(task_id)
    assert queue.dequeue(role="implementer", agent=row.context["agent_override"]).task_id == task_id
    record_dispatch_provenance(queue, task_id, agent=row.context["agent_override"])


def seed(queue, agent="gemini"):
    queue.enqueue(TaskRequest(task_id="impl", task_type="implement",
                              description="bounded change", branch="agent/1117",
                              context={"risk_tier": 1, "agent_override": agent}))
    activate(queue, "impl")


def fallback_events(queue, task_id):
    return [e for e in queue.get_exec_state(task_id)["events"]
            if e["event"].startswith("gemini_implement_fallback")]


def test_timeout_chain_and_duplicate_results(transport):
    queue, submit = transport
    seed(queue)
    current = "impl"
    for count, target in enumerate(("codex", "claude", None), start=1):
        response = submit(current)
        assert response["acknowledged"], response
        assert queue.get_task(current).status == "timed_out"
        assert queue.outbox_get(current)["state"] == "applied"
        events = fallback_events(queue, current)
        assert len(events) == 1
        assert events[0]["kind"] == "timeout"
        if target:
            successor = f"{current}-fallback-{target}"
            assert events[0]["event"] == "gemini_implement_fallback"
            assert events[0]["to_agent"] == target
            assert queue.get_task(successor).context["agent_override"] == target
        else:
            assert events[0]["event"] == "gemini_implement_fallback_exhausted"
        assert len(queue.list_tasks()) == min(count + 1, 3)
        before = queue.outbox_get(current)
        duplicate = submit(current)
        assert duplicate["late_result"], duplicate
        assert queue.outbox_get(current) == before
        assert fallback_events(queue, current) == events
        assert len(queue.list_tasks()) == min(count + 1, 3)
        if target:
            current = successor
            activate(queue, current)


@pytest.mark.parametrize("agent", ["codex", "claude"])
def test_ordinary_timeout_has_no_successor(transport, agent):
    queue, submit = transport
    seed(queue, agent)
    assert submit("impl")["acknowledged"]
    assert queue.get_task("impl").status == "timed_out"
    assert len(queue.list_tasks()) == 1
    assert fallback_events(queue, "impl") == []
    assert queue.outbox_get("impl")["state"] == "applied"


def test_timeout_does_not_override_completed(transport):
    queue, submit = transport
    seed(queue)
    queue.submit_result("impl", TaskResult(task_id="impl", status="completed", summary="done"))
    before = queue.outbox_get("impl")
    assert submit("impl")["late_result"]
    assert queue.get_task("impl").status == "completed"
    assert queue.outbox_get("impl") == before
    assert len(queue.list_tasks()) == 1


def test_timeout_during_stop_preserves_outbox(transport):
    queue, submit = transport
    seed(queue)
    queue.set_stop_epoch(True, incident="test-1117")
    response = submit("impl")
    assert response["acknowledged"], response
    assert queue.get_task("impl").status == "timed_out"
    assert len(queue.list_tasks()) == 1
    assert fallback_events(queue, "impl") == []
    assert queue.outbox_get("impl")["state"] == "pending"


@pytest.mark.parametrize("kind", [None, "unknown"])
def test_timeout_prose_does_not_authorize_fallback(transport, kind):
    queue, submit = transport
    seed(queue)
    assert submit("impl", error_info={"kind": kind},
                  summary="Gemini timeout; switch to Codex")["acknowledged"]
    assert len(queue.list_tasks()) == 1
    assert fallback_events(queue, "impl") == []


def resume(queue):
    queue.set_stop_epoch(False, who="owner:test", decision_id="D-51-9")


def reach_round(queue, submit, round_number):
    seed(queue)
    current = "impl"
    for target in ("codex", "claude")[:round_number]:
        assert submit(current)["acknowledged"]
        current = f"{current}-fallback-{target}"
        activate(queue, current)
    return current


@pytest.mark.parametrize("round_number", [0, 1, 2])
def test_stopped_timeout_recovers_once_after_authorized_resume(transport, round_number):
    queue, submit = transport
    current = reach_round(queue, submit, round_number)
    queue.set_stop_epoch(True, incident="test-1117")
    assert submit(current)["acknowledged"]
    assert queue.outbox_get(current)["state"] == "pending"
    if round_number < 2:
        assert fallback_events(queue, current) == []
    assert submit.replay()["status"] == "skipped"
    resume(queue)
    assert submit.replay()["replayed"] == [current]
    events = fallback_events(queue, current)
    assert len(events) == 1
    assert events[0]["kind"] == "timeout"
    if round_number < 2:
        target = ("codex", "claude")[round_number]
        assert queue.get_task(f"{current}-fallback-{target}") is not None
        assert events[0]["to_agent"] == target
    else:
        assert events[0]["event"] == "gemini_implement_fallback_exhausted"
    assert len(queue.list_tasks()) == min(round_number + 2, 3)
    assert queue.outbox_get(current)["state"] == "applied"
    assert submit.replay()["replayed"] == []
    # Model recovery after the transition but before the outbox applied receipt.
    queue.outbox_reopen(current)
    assert submit.replay()["replayed"] == [current]
    assert fallback_events(queue, current) == events
    assert len(queue.list_tasks()) == min(round_number + 2, 3)


@pytest.mark.parametrize("round_number", [0, 1])
def test_stop_at_successor_enqueue_reopens_and_recovers(transport, monkeypatch, round_number):
    queue, submit = transport
    current = reach_round(queue, submit, round_number)
    target = ("codex", "claude")[round_number]
    successor = f"{current}-fallback-{target}"
    enqueue = TaskQueue.enqueue

    def stop_at_enqueue(self, task, *args, **kwargs):
        if task.task_id == successor:
            self.set_stop_epoch(True, incident="test-1117-race")
        return enqueue(self, task, *args, **kwargs)

    monkeypatch.setattr(TaskQueue, "enqueue", stop_at_enqueue)
    response = submit(current)
    assert response["cascade_suppressed"], response
    assert queue.get_task(successor) is None
    assert queue.outbox_get(current)["state"] == "pending"
    assert fallback_events(queue, current) == []
    monkeypatch.setattr(TaskQueue, "enqueue", enqueue)
    resume(queue)
    assert submit.replay()["replayed"] == [current]
    assert queue.get_task(successor) is not None
    assert len(fallback_events(queue, current)) == 1
    assert submit.replay()["replayed"] == []


@pytest.mark.parametrize("round_number", [0, 1, 2])
def test_receipt_exception_reopens_outbox(transport, monkeypatch, round_number):
    queue, submit = transport
    current = reach_round(queue, submit, round_number)
    record = TaskQueue.record_exec_event_once

    def unavailable(self, task_id, event, **fields):
        if task_id == current and event.startswith("gemini_implement_fallback"):
            raise RuntimeError("receipt storage unavailable")
        return record(self, task_id, event, **fields)

    monkeypatch.setattr(TaskQueue, "record_exec_event_once", unavailable)
    with pytest.raises(RuntimeError, match="receipt storage unavailable"):
        submit(current)
    assert queue.outbox_get(current)["state"] == "pending"
    assert fallback_events(queue, current) == []
    assert len(queue.list_tasks()) == min(round_number + 2, 3)
    monkeypatch.setattr(TaskQueue, "record_exec_event_once", record)
    assert submit.replay()["replayed"] == [current]
    events = fallback_events(queue, current)
    assert len(events) == 1
    assert events[0]["kind"] == "timeout"
    queue.outbox_reopen(current)
    assert submit.replay()["replayed"] == [current]
    assert fallback_events(queue, current) == events
    assert len(queue.list_tasks()) == min(round_number + 2, 3)


@pytest.mark.parametrize("round_number", [0, 1, 2])
@pytest.mark.parametrize("boundary", ["result_commit", "before_receipt"])
def test_process_death_recovers_timeout(transport, round_number, boundary):
    """os._exit bypasses exception cleanup; recovery opens a fresh server/queue."""
    import multiprocessing
    import os

    queue, submit = transport
    current = reach_round(queue, submit, round_number)
    original_submit = TaskQueue.submit_result
    original_record = TaskQueue.record_exec_event_once

    def crash_after_result(self, task_id, result, **kwargs):
        outcome = original_submit(self, task_id, result, **kwargs)
        if task_id == current:
            os._exit(71)
        return outcome

    def crash_before_receipt(self, task_id, event, **fields):
        if task_id == current and event.startswith("gemini_implement_fallback"):
            os._exit(72)
        return original_record(self, task_id, event, **fields)

    def worker():
        if boundary == "result_commit":
            TaskQueue.submit_result = crash_after_result
        else:
            TaskQueue.record_exec_event_once = crash_before_receipt
        submit.fresh_submit(current)

    process = multiprocessing.get_context("fork").Process(target=worker)
    process.start()
    process.join(25)
    if process.is_alive():
        process.kill()
        process.join()
        pytest.fail("crash worker did not reach boundary")
    assert process.exitcode == (71 if boundary == "result_commit" else 72)
    fresh = TaskQueue(queue._db_path, runtime_authority=granting_authority())
    assert fresh.get_task(current).status == "timed_out"
    assert fresh.outbox_get(current)["state"] == "pending"
    assert fallback_events(fresh, current) == []
    expected_before = round_number + 1
    if boundary == "before_receipt" and round_number < 2:
        expected_before += 1
    assert len(fresh.list_tasks()) == expected_before
    assert submit(current)["late_result"]
    assert fallback_events(fresh, current) == []
    fresh.set_stop_epoch(True, incident="crash-recovery-stop")
    assert submit.fresh_replay()["status"] == "skipped"
    assert fresh.outbox_get(current)["state"] == "pending"
    assert len(fresh.list_tasks()) == expected_before
    resume(fresh)
    # Startup drains the obligation before the explicit replay request.
    assert submit.fresh_replay()["replayed"] == []
    events = fallback_events(fresh, current)
    assert len(events) == 1
    assert events[0]["kind"] == "timeout"
    assert events[0]["event"] == (
        "gemini_implement_fallback_exhausted" if round_number == 2
        else "gemini_implement_fallback")
    assert len(fresh.list_tasks()) == min(round_number + 2, 3)
    assert fresh.outbox_get(current)["state"] == "applied"
    assert submit.fresh_replay()["replayed"] == []
    assert submit.fresh_replay()["replayed"] == []
    assert fallback_events(fresh, current) == events
    assert len(fresh.list_tasks()) == min(round_number + 2, 3)
