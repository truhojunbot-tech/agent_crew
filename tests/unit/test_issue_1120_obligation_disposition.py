"""Acceptance policy and crash recovery through the HTTP and MCP result paths."""
import json
import multiprocessing
import os

import pytest

from agent_crew.queue import TaskQueue
from tests.unit.test_issue_1117_timed_out_submit import (
    transport, seed, fallback_events, reach_round, resume,
)

pytestmark = pytest.mark.gemini_policy


def run_child(fn, expected=0):
    process = multiprocessing.get_context("fork").Process(target=fn)
    process.start()
    process.join(25)
    if process.is_alive():
        process.kill()
        process.join()
        pytest.fail("transport child did not finish")
    assert process.exitcode == expected


@pytest.mark.parametrize("policy", ["disabled", "rollback"])
@pytest.mark.parametrize("round_number", [0, 1, 2])
def test_crash_policy_change_retains_owed_timeout(transport, monkeypatch, policy, round_number):
    queue, submit = transport
    current = reach_round(queue, submit, round_number)
    original = TaskQueue.submit_result

    def worker():
        def crash(self, task_id, result, **kwargs):
            original(self, task_id, result, **kwargs)
            os._exit(71)
        TaskQueue.submit_result = crash
        submit.fresh_submit(current)

    run_child(worker, 71)
    with monkeypatch.context() as patch:
        if policy == "disabled":
            patch.setenv("AGENT_CREW_FALLBACK_DISABLED", "true")
        else:
            patch.setenv("AGENT_CREW_GEMINI_IMPLEMENTER_PROJECTS", "")
        run_child(submit.fresh_replay)
        assert queue.outbox_get(current)["state"] == "pending"
        assert fallback_events(queue, current) == []
        assert len(queue.list_tasks()) == round_number + 1
    run_child(submit.fresh_replay)
    assert queue.outbox_get(current)["state"] == "applied"
    events = fallback_events(queue, current)
    assert len(events) == 1
    run_child(submit.fresh_replay)
    assert fallback_events(queue, current) == events
    assert len(queue.list_tasks()) == min(round_number + 2, 3)


@pytest.mark.parametrize("stopped", [False, True])
def test_disabled_at_acceptance_owes_nothing(transport, monkeypatch, stopped):
    queue, submit = transport
    seed(queue)
    if stopped:
        queue.set_stop_epoch(True, incident="disabled-at-acceptance")
    with monkeypatch.context() as patch:
        patch.setenv("AGENT_CREW_FALLBACK_DISABLED", "true")
        run_child(lambda: submit.fresh_submit("impl"))
    row = queue.outbox_get("impl")
    assert row["state"] == ("pending" if stopped else "applied")
    disposition = json.loads(row["disposition_json"])
    assert disposition["kind"] == ("stop_suppressed" if stopped else "ordinary")
    assert disposition["policy"]["fallback_disabled"] is True
    if stopped:
        resume(queue)
    run_child(submit.fresh_replay)
    assert queue.outbox_get("impl")["state"] == "applied"
    assert len(queue.list_tasks()) == 1
    assert fallback_events(queue, "impl") == []


@pytest.mark.parametrize("round_number", [0, 1, 2])
@pytest.mark.parametrize("transition", ["unreadable", "resume"])
def test_stop_decision_between_commit_and_cascade(transport, round_number, transition):
    queue, submit = transport
    current = reach_round(queue, submit, round_number)
    if transition == "resume":
        queue.set_stop_epoch(True, incident="captured-stop")
    original = TaskQueue.submit_result

    def worker():
        def change_after_commit(self, task_id, result, **kwargs):
            outcome = original(self, task_id, result, **kwargs)
            if transition == "resume":
                resume(queue)
            else:
                def unreadable(self):
                    return True, False
                TaskQueue._pausejson_signal = unreadable
                state = self.get_runtime_state()
                assert state["state"] == "ACTIVE"
                assert state["effective_state"] == "STOPPED"
            return outcome
        TaskQueue.submit_result = change_after_commit
        submit.fresh_submit(current)
        # Stop the actual submit process, including all post-result cleanup.
        os._exit(73)

    run_child(worker, 73)
    assert queue.outbox_get(current)["state"] == "pending"
    assert fallback_events(queue, current) == []
    assert len(queue.list_tasks()) == round_number + 1
    queue.set_stop_epoch(True, incident="explicit-recovery-stop")
    run_child(submit.fresh_replay)
    assert queue.outbox_get(current)["state"] == "pending"
    resume(queue)
    run_child(submit.fresh_replay)
    assert queue.outbox_get(current)["state"] == "applied"
    events = fallback_events(queue, current)
    assert len(events) == 1
    run_child(submit.fresh_replay)
    assert fallback_events(queue, current) == events
    assert len(queue.list_tasks()) == min(round_number + 2, 3)


@pytest.mark.parametrize("round_number", [0, 2])
def test_missing_receipt_repairs_only_committed_successor(transport, round_number):
    queue, submit = transport
    current = reach_round(queue, submit, round_number)

    def without_receipt(replay=False):
        original = TaskQueue.record_exec_event_once
        def omit(self, task_id, event, **fields):
            if event.startswith("gemini_implement_fallback"):
                return
            return original(self, task_id, event, **fields)
        TaskQueue.record_exec_event_once = omit
        if replay:
            submit.fresh_replay()
        else:
            response = submit.fresh_submit(current)
            body = response.json() if hasattr(response, "json") else response
            if round_number == 2:
                assert body["timeout_obligation_pending"]
            else:
                assert not body.get("timeout_obligation_pending")
        os._exit(74)

    run_child(without_receipt, 74)
    # A committed successor now supplies the missing receipt. Exhaustion has
    # no successor to prove it happened and must still await its own receipt.
    expected = "pending" if round_number == 2 else "applied"
    assert queue.outbox_get(current)["state"] == expected
    run_child(lambda: without_receipt(replay=True), 74)
    assert queue.outbox_get(current)["state"] == expected
    assert len(fallback_events(queue, current)) == (0 if round_number == 2 else 1)
    run_child(submit.fresh_replay)
    assert queue.outbox_get(current)["state"] == "applied"
    assert len(fallback_events(queue, current)) == 1
    assert len(queue.list_tasks()) == min(round_number + 2, 3)
