"""#1415: an audited unbind removes stale roots from a work intent."""

import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app


OP_ID = "alpha5599:8053961661"
OTHER = "alpha5599:other"


@pytest.fixture
def crew(tmp_path):
    db = str(tmp_path / "tasks.db")
    app = create_app(db, project="alfred", pane_map={},
                     watchdog_disabled=True, anomaly_disabled=True,
                     identity_required=False)
    with TestClient(app) as client:
        yield client, TaskQueue(db)


def _intent(op_id=OP_ID):
    return {"external_operation_id": op_id, "project": "alfred",
            "repo": "owner/alfred", "issue": 44,
            "coordinator_identity": "alfred-owner",
            "coordinator_session": "session-1", "priority": 1,
            "risk_tier": 2, "execution_slo_s": 60}


_STATUSES = {}


def _task(queue, task_id, *, status="pending", prev=None, task_type="implement"):
    context = {"risk_tier": 2, "repo": "owner/alfred", "issue": 44}
    if prev is not None:
        context["prev_task_id"] = prev
    queue.enqueue(TaskRequest(
        task_id=task_id, task_type=task_type, description="work",
        branch="agent/44", project="alfred", context=context))
    # Bind refuses an inactive task, so the status is applied after binding.
    _STATUSES[task_id] = status


def _bound(client, queue, *task_ids, op_id=OP_ID):
    assert client.post("/work-intents/admit", json=_intent(op_id)).status_code == 201
    for task_id in task_ids:
        response = client.post(f"/work-intents/{op_id}/bind", json={"task_id": task_id})
        assert response.status_code == 200, response.text
    with sqlite3.connect(queue.db_path) as conn:
        for task_id in task_ids:
            conn.execute("UPDATE tasks SET status=? WHERE task_id=?",
                         (_STATUSES.pop(task_id, "pending"), task_id))


def _unbind(client, task_ids, op_id=OP_ID, **extra):
    return client.post(f"/work-intents/{op_id}/unbind",
                       json={"task_ids": task_ids, "reason": "PR 6342 closed unmerged",
                             "authority": "alfred", **extra})


def _events(queue, op_id=OP_ID):
    with sqlite3.connect(queue.db_path) as conn:
        return [json.loads(f) for (f,) in conn.execute(
            "SELECT fields FROM task_exec_events WHERE task_id=? "
            "AND event='work_intent_unbound' ORDER BY event_id", ("work-intent:" + op_id,))]


def _ids(client, op_id=OP_ID):
    return client.get(f"/work-intents/{op_id}").json()["task_ids"]


def test_unbind_one_of_two_roots_leaves_one(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-stale", status="failed")
    _bound(client, queue, "impl-live", "review-stale")

    response = _unbind(client, ["review-stale"])

    assert response.status_code == 200, response.text
    assert response.json()["task_ids"] == ["impl-live"]
    assert "external_operation_id" not in queue.get_task("review-stale").context
    assert queue.get_task("impl-live").context["external_operation_id"] == OP_ID


def test_unbind_stale_root_and_its_terminal_descendant(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-stale", status="completed", task_type="review")
    _task(queue, "test-review-stale", status="completed", prev="review-stale",
          task_type="test")
    _bound(client, queue, "impl-live", "review-stale", "test-review-stale")

    response = _unbind(client, ["review-stale", "test-review-stale"])

    assert response.status_code == 200, response.text
    assert response.json()["task_ids"] == ["impl-live"]


def test_audit_row_records_who_why_ids_before_after(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-stale", status="failed")
    _bound(client, queue, "impl-live", "review-stale")

    assert _unbind(client, ["review-stale"]).status_code == 200

    [event] = _events(queue)
    assert event["authority"] == "alfred"
    assert event["reason"] == "PR 6342 closed unmerged"
    assert event["task_ids"] == ["review-stale"]
    assert event["before"] == ["impl-live", "review-stale"]
    assert event["after"] == ["impl-live"]


def test_empty_result_refused_and_nothing_changes(crew):
    client, queue = crew
    _task(queue, "impl-a")
    _task(queue, "impl-b")
    _bound(client, queue, "impl-a", "impl-b")

    response = _unbind(client, ["impl-a", "impl-b"])

    assert response.status_code == 409
    assert _ids(client) == ["impl-a", "impl-b"]
    assert queue.get_task("impl-a").context["external_operation_id"] == OP_ID
    assert _events(queue) == []


def test_unknown_id_refused_without_partial_unbind(crew):
    client, queue = crew
    _task(queue, "impl-a")
    _task(queue, "impl-b")
    _task(queue, "impl-c")
    _bound(client, queue, "impl-a", "impl-b", "impl-c")

    response = _unbind(client, ["impl-b", "never-bound"])

    assert response.status_code == 409
    assert "never-bound" in response.json()["detail"]
    assert _ids(client) == ["impl-a", "impl-b", "impl-c"]
    assert _events(queue) == []


def test_live_descendant_still_bound_refused(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-root", status="completed", task_type="review")
    _task(queue, "fix-child", prev="review-root")
    _bound(client, queue, "impl-live", "review-root", "fix-child")

    response = _unbind(client, ["review-root"])

    assert response.status_code == 409
    assert "fix-child" in response.json()["detail"]
    assert _ids(client) == ["impl-live", "review-root", "fix-child"]
    assert _events(queue) == []


def test_terminal_descendant_still_bound_does_not_block(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-root", status="completed", task_type="review")
    _task(queue, "fix-child", status="failed", prev="review-root")
    _bound(client, queue, "impl-live", "review-root", "fix-child")

    response = _unbind(client, ["review-root"])

    assert response.status_code == 200, response.text
    assert response.json()["task_ids"] == ["impl-live", "fix-child"]


def test_rebind_moves_ids_atomically(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-stale", status="failed")
    _task(queue, "impl-other")
    _bound(client, queue, "impl-live", "review-stale")
    _bound(client, queue, "impl-other", op_id=OTHER)

    response = _unbind(client, ["review-stale"], rebind_to=OTHER)

    assert response.status_code == 200, response.text
    assert _ids(client) == ["impl-live"]
    assert _ids(client, OTHER) == ["impl-other", "review-stale"]
    assert queue.get_task("review-stale").context["external_operation_id"] == OTHER
    [event] = _events(queue)
    assert event["rebind_to"] == OTHER
    assert event["rebind_before"] == ["impl-other"]
    assert event["rebind_after"] == ["impl-other", "review-stale"]


def test_rebind_to_terminal_intent_rolls_back_the_unbind(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-stale", status="failed")
    _bound(client, queue, "impl-live", "review-stale")
    assert client.post("/work-intents/admit", json=_intent(OTHER)).status_code == 201
    assert client.post(f"/work-intents/{OTHER}/reject",
                       json={"reason": "r", "authority": "a"}).status_code == 200

    response = _unbind(client, ["review-stale"], rebind_to=OTHER)

    assert response.status_code == 409
    assert _ids(client) == ["impl-live", "review-stale"]
    assert _ids(client, OTHER) == []
    assert queue.get_task("review-stale").context["external_operation_id"] == OP_ID
    assert _events(queue) == []


def test_rebind_to_missing_intent_is_404(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-stale", status="failed")
    _bound(client, queue, "impl-live", "review-stale")

    assert _unbind(client, ["review-stale"], rebind_to="nope").status_code == 404
    assert _ids(client) == ["impl-live", "review-stale"]


@pytest.mark.parametrize("body", [
    {"task_ids": ["x"], "authority": "alfred"},
    {"task_ids": ["x"], "reason": "why"},
    {"task_ids": [], "reason": "why", "authority": "alfred"},
    {"task_ids": "x", "reason": "why", "authority": "alfred"},
])
def test_reason_authority_and_ids_required(crew, body):
    client, queue = crew
    _task(queue, "x")
    _task(queue, "y")
    _bound(client, queue, "x", "y")

    response = client.post(f"/work-intents/{OP_ID}/unbind", json=body)

    assert response.status_code == 422
    assert _ids(client) == ["x", "y"]


def test_unknown_intent_is_404(crew):
    client, _ = crew
    assert _unbind(client, ["x"], op_id="missing").status_code == 404


def test_unbind_requires_project_identity(tmp_path):
    db = str(tmp_path / "tasks.db")
    app = create_app(db, project="alfred", pane_map={},
                     watchdog_disabled=True, anomaly_disabled=True,
                     identity_required=True)
    with TestClient(app) as client:
        response = client.post(f"/work-intents/{OP_ID}/unbind",
                               json={"task_ids": ["x"], "reason": "r", "authority": "a"})
    assert response.status_code == 428
