"""#1415: an audited unbind removes stale roots from a work intent."""

import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from agent_crew.lineage_human_gate import (
    LineageHumanGateError, _intent_lineage, _project_rows,
)
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app


OP_ID = "alpha5599:8053961661"
OTHER = "alpha5599:other"


@pytest.fixture
def crew(tmp_path, monkeypatch):
    # A worker's env may carry AGENT_CREW_DISPATCHER=1: the live dispatcher
    # loop would then dequeue and fail pending fixtures before they bind.
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    db = str(tmp_path / "tasks.db")
    app = create_app(db, project="alfred", pane_map={},
                     watchdog_disabled=True, anomaly_disabled=True,
                     identity_required=False)
    with TestClient(app) as client:
        yield client, TaskQueue(db)


def _intent(op_id=OP_ID, **overrides):
    return {"external_operation_id": op_id, "project": "alfred",
            "repo": "owner/alfred", "issue": 44,
            "coordinator_identity": "alfred-owner",
            "coordinator_session": "session-1", "priority": 1,
            "risk_tier": 2, "execution_slo_s": 60, **overrides}


def _task(queue, task_id, *, prev=None, task_type="implement", **context):
    context = {"risk_tier": 2, "repo": "owner/alfred", "issue": 44, **context}
    if prev is not None:
        context["prev_task_id"] = prev
    queue.enqueue(TaskRequest(
        task_id=task_id, task_type=task_type, description="work",
        branch="agent/44", project="alfred", context=context))
    # Enqueue drops caller-supplied lineage keys other than prev_task_id;
    # server-side producers (auto-retry, fallback) write them directly.
    with sqlite3.connect(queue.db_path) as conn:
        (raw,) = conn.execute("SELECT context FROM tasks WHERE task_id=?",
                              (task_id,)).fetchone()
        conn.execute("UPDATE tasks SET context=? WHERE task_id=?",
                     (json.dumps({**json.loads(raw), **context}), task_id))


def _bound(client, queue, *task_ids, op_id=OP_ID, statuses=None, intent=None):
    """Admit ``op_id``, bind ``task_ids``, then apply ``statuses``.

    Bind refuses an inactive task, so statuses are applied after binding.
    """
    response = client.post("/work-intents/admit", json=intent or _intent(op_id))
    assert response.status_code == 201, response.text
    for task_id in task_ids:
        response = client.post(f"/work-intents/{op_id}/bind", json={"task_id": task_id})
        assert response.status_code == 200, response.text
    for task_id, status in (statuses or {}).items():
        _set(queue, task_id, status=status)


def _set(queue, task_id, **columns):
    with sqlite3.connect(queue.db_path) as conn:
        for column, value in columns.items():
            conn.execute(f"UPDATE tasks SET {column}=? WHERE task_id=?", (value, task_id))


def _reconcile(queue):
    conn = sqlite3.connect(queue.db_path)
    conn.row_factory = sqlite3.Row
    try:
        TaskQueue._terminalize_work_intent_on(conn, OP_ID, 1.0)
        conn.commit()
    finally:
        conn.close()


def _unbind(client, task_ids, op_id=OP_ID, **extra):
    body = {"task_ids": task_ids, "reason": "PR 6342 closed unmerged",
            "authority": "alfred", **extra}
    return client.post(f"/work-intents/{op_id}/unbind", json=body)


def _events(queue, op_id=OP_ID):
    with sqlite3.connect(queue.db_path) as conn:
        return [json.loads(f) for (f,) in conn.execute(
            "SELECT fields FROM task_exec_events WHERE task_id=? "
            "AND event='work_intent_unbound' ORDER BY event_id", ("work-intent:" + op_id,))]


def _ids(client, op_id=OP_ID):
    return client.get(f"/work-intents/{op_id}").json()["task_ids"]


def _unchanged(client, queue, ids, op_id=OP_ID):
    assert _ids(client, op_id) == ids
    for task_id in ids:
        assert queue.get_task(task_id).context["external_operation_id"] == op_id
    assert _events(queue, op_id) == []


def test_unbind_one_of_two_roots_leaves_one(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-stale")
    _bound(client, queue, "impl-live", "review-stale", statuses={"review-stale": "failed"})

    response = _unbind(client, ["review-stale"])

    assert response.status_code == 200, response.text
    assert response.json()["task_ids"] == ["impl-live"]
    assert "external_operation_id" not in queue.get_task("review-stale").context
    assert queue.get_task("impl-live").context["external_operation_id"] == OP_ID


def test_unbind_stale_root_and_its_terminal_descendant(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-stale", task_type="review")
    _task(queue, "test-review-stale", prev="review-stale", task_type="test")
    _bound(client, queue, "impl-live", "review-stale", "test-review-stale",
           statuses={"review-stale": "completed", "test-review-stale": "completed"})

    response = _unbind(client, ["review-stale", "test-review-stale"])

    assert response.status_code == 200, response.text
    assert response.json()["task_ids"] == ["impl-live"]


def test_audit_row_records_who_why_ids_before_after(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-stale")
    _bound(client, queue, "impl-live", "review-stale", statuses={"review-stale": "failed"})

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
    _unchanged(client, queue, ["impl-a", "impl-b"])


def test_unknown_id_refused_without_partial_unbind(crew):
    client, queue = crew
    for task_id in ("impl-a", "impl-b", "impl-c"):
        _task(queue, task_id)
    _bound(client, queue, "impl-a", "impl-b", "impl-c")

    response = _unbind(client, ["impl-b", "never-bound"])

    assert response.status_code == 409
    assert "never-bound" in response.json()["detail"]
    _unchanged(client, queue, ["impl-a", "impl-b", "impl-c"])


def test_live_descendant_still_bound_refused(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-root", task_type="review")
    _task(queue, "fix-child", prev="review-root")
    _bound(client, queue, "impl-live", "review-root", "fix-child",
           statuses={"review-root": "completed"})

    response = _unbind(client, ["review-root"])

    assert response.status_code == 409
    assert "fix-child" in response.json()["detail"]
    _unchanged(client, queue, ["impl-live", "review-root", "fix-child"])


@pytest.mark.parametrize("link", [
    "retry_of", "original_task_id", "fallback_of", "fallback_from_task_id",
    "parent_task_id", "lineage_root_task_id", "lineage_root_id", "root_task_id",
])
def test_live_descendant_through_any_lineage_link_refused(crew, link):
    # server._auto_retry_failed_task links a retry by original_task_id /
    # retry_of / lineage_root_task_id and sets no prev_task_id.
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "impl-root")
    _task(queue, "impl-retry", **{link: "impl-root"})
    _bound(client, queue, "impl-live", "impl-root", "impl-retry",
           statuses={"impl-root": "failed"})

    response = _unbind(client, ["impl-root"])

    assert response.status_code == 409, response.text
    assert "impl-retry" in response.json()["detail"]
    _unchanged(client, queue, ["impl-live", "impl-root", "impl-retry"])


def test_live_transitive_grandchild_refused(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "impl-root")
    _task(queue, "impl-retry", retry_of="impl-root")
    _task(queue, "review-retry", prev="impl-retry", task_type="review")
    _bound(client, queue, "impl-live", "impl-root", "review-retry",
           statuses={"impl-root": "failed"})
    # The middle task is terminal and unbound; its child is live and bound.
    _set(queue, "impl-retry", status="failed")

    response = _unbind(client, ["impl-root"])

    assert response.status_code == 409, response.text
    assert "review-retry" in response.json()["detail"]


def test_self_referencing_root_marker_is_not_a_descendant(crew):
    client, queue = crew
    _task(queue, "impl-live", lineage_root_task_id="impl-live")
    _task(queue, "impl-stale", lineage_root_task_id="impl-stale")
    _bound(client, queue, "impl-live", "impl-stale", statuses={"impl-stale": "failed"})

    response = _unbind(client, ["impl-stale"])

    assert response.status_code == 200, response.text
    assert response.json()["task_ids"] == ["impl-live"]


def test_terminal_descendant_still_bound_does_not_block(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-root", task_type="review")
    _task(queue, "fix-child", prev="review-root")
    _bound(client, queue, "impl-live", "review-root", "fix-child",
           statuses={"review-root": "completed", "fix-child": "failed"})

    response = _unbind(client, ["review-root"])

    assert response.status_code == 200, response.text
    assert response.json()["task_ids"] == ["impl-live", "fix-child"]


def test_unbind_reconciles_auto_blocked_intent(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-stale", task_type="review")
    _bound(client, queue, "impl-live", "review-stale")
    _set(queue, "impl-live", status="completed")
    _set(queue, "review-stale", status="failed")
    # Reconcile as an accepted result would: every active bound task has ended.
    _reconcile(queue)
    blocked = client.get(f"/work-intents/{OP_ID}").json()
    assert blocked["state"] == "BLOCKED"
    assert blocked["blocker"]["blocker_type"] == "bound_tasks_unsuccessful"

    assert _unbind(client, ["review-stale"]).status_code == 200

    intent = client.get(f"/work-intents/{OP_ID}").json()
    # impl-live completed but no test has run: back to BOUND, not SUCCESS.
    assert intent["state"] == "BOUND"
    assert intent["blocker"] is None
    assert intent["next_check_at"] is None


def test_unbind_reblocks_when_remaining_work_is_still_unsuccessful(crew):
    client, queue = crew
    _task(queue, "impl-dead")
    _task(queue, "review-stale", task_type="review")
    _bound(client, queue, "impl-dead", "review-stale",
           statuses={"impl-dead": "failed", "review-stale": "failed"})
    _reconcile(queue)
    assert client.get(f"/work-intents/{OP_ID}").json()["state"] == "BLOCKED"

    assert _unbind(client, ["review-stale"]).status_code == 200

    intent = client.get(f"/work-intents/{OP_ID}").json()
    assert intent["state"] == "BLOCKED"
    assert "review-stale" not in intent["blocker"]["reason"]
    assert "impl-dead" in intent["blocker"]["reason"]


def test_operator_block_is_not_reset(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-stale")
    _bound(client, queue, "impl-live", "review-stale", statuses={"review-stale": "failed"})
    blocker = {"blocker_type": "owner_hold", "reason": "hold", "unblock_action": "ask",
               "owner": "alfred", "next_check_at": 9_999_999_999}
    assert client.post(f"/work-intents/{OP_ID}/block", json=blocker).status_code == 200

    assert _unbind(client, ["review-stale"]).status_code == 200

    intent = client.get(f"/work-intents/{OP_ID}").json()
    assert intent["state"] == "BLOCKED"
    assert intent["blocker"]["blocker_type"] == "owner_hold"


def test_rebind_moves_ids_atomically(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-stale")
    _task(queue, "impl-other")
    _bound(client, queue, "impl-live", "review-stale", statuses={"review-stale": "failed"})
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
    _task(queue, "review-stale")
    _bound(client, queue, "impl-live", "review-stale", statuses={"review-stale": "failed"})
    assert client.post("/work-intents/admit", json=_intent(OTHER)).status_code == 201
    assert client.post(f"/work-intents/{OTHER}/reject",
                       json={"reason": "r", "authority": "a"}).status_code == 200

    response = _unbind(client, ["review-stale"], rebind_to=OTHER)

    assert response.status_code == 409
    _unchanged(client, queue, ["impl-live", "review-stale"])
    assert _ids(client, OTHER) == []


def test_rebind_to_missing_intent_is_404(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-stale")
    _bound(client, queue, "impl-live", "review-stale", statuses={"review-stale": "failed"})

    assert _unbind(client, ["review-stale"], rebind_to="nope").status_code == 404
    assert _ids(client) == ["impl-live", "review-stale"]


def test_rebind_to_self_refused(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-stale")
    _bound(client, queue, "impl-live", "review-stale")

    assert _unbind(client, ["review-stale"], rebind_to=OP_ID).status_code == 409
    _unchanged(client, queue, ["impl-live", "review-stale"])


@pytest.mark.parametrize("target, expected", [
    ({"issue": 45}, "issue differs"),
    ({"repo": "owner/other"}, "repo differs"),
    ({"risk_tier": 1}, "risk_tier"),
])
def test_rebind_refuses_ineligible_target(crew, target, expected):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-stale")
    _task(queue, "impl-other", **target)
    _bound(client, queue, "impl-live", "review-stale", statuses={"review-stale": "failed"})
    _bound(client, queue, "impl-other", op_id=OTHER, intent=_intent(OTHER, **target))

    response = _unbind(client, ["review-stale"], rebind_to=OTHER)

    assert response.status_code == 409, response.text
    assert expected in response.json()["detail"]
    _unchanged(client, queue, ["impl-live", "review-stale"])
    assert _ids(client, OTHER) == ["impl-other"]


def test_rebind_refuses_completed_test_predating_target(crew):
    # An older completed test moved onto a newer intent would close it as
    # SUCCESS without having run for it.
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "test-stale", task_type="test")
    _bound(client, queue, "impl-live", "test-stale", statuses={"test-stale": "completed"})
    _set(queue, "test-stale", created_at=1.0)
    _task(queue, "impl-other")
    _bound(client, queue, "impl-other", op_id=OTHER, statuses={"impl-other": "completed"})

    response = _unbind(client, ["test-stale"], rebind_to=OTHER)

    assert response.status_code == 409, response.text
    assert "causal provenance" in response.json()["detail"]
    _unchanged(client, queue, ["impl-live", "test-stale"])
    intent = client.get(f"/work-intents/{OTHER}").json()
    assert intent["task_ids"] == ["impl-other"]
    assert intent["state"] != "SUCCESS"


def test_rebind_refuses_task_bound_to_a_third_intent(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-split")
    _bound(client, queue, "impl-live", "review-split")
    _task(queue, "impl-other")
    _bound(client, queue, "impl-other", op_id=OTHER)
    with sqlite3.connect(queue.db_path) as conn:
        (raw,) = conn.execute("SELECT context FROM tasks WHERE task_id='review-split'").fetchone()
        context = {**json.loads(raw), "external_operation_id": "alpha5599:third"}
        conn.execute("UPDATE tasks SET context=? WHERE task_id='review-split'",
                     (json.dumps(context),))

    response = _unbind(client, ["review-split"], rebind_to=OTHER)

    assert response.status_code == 409, response.text
    assert "another work intent" in response.json()["detail"]
    assert _ids(client) == ["impl-live", "review-split"]
    assert _ids(client, OTHER) == ["impl-other"]


def test_rebind_refuses_missing_task_row(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-gone")
    _bound(client, queue, "impl-live", "review-gone")
    _task(queue, "impl-other")
    _bound(client, queue, "impl-other", op_id=OTHER)
    with sqlite3.connect(queue.db_path) as conn:
        conn.execute("PRAGMA foreign_keys=OFF")
        for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger' "
                                    "AND tbl_name='tasks'").fetchall():
            conn.execute(f'DROP TRIGGER "{name}"')
        conn.execute("DELETE FROM tasks WHERE task_id='review-gone'")

    response = _unbind(client, ["review-gone"], rebind_to=OTHER)

    assert response.status_code == 409, response.text
    assert "not found" in response.json()["detail"]
    assert _ids(client) == ["impl-live", "review-gone"]
    assert _ids(client, OTHER) == ["impl-other"]


def test_rebind_refuses_cross_project_target(crew):
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-stale")
    _bound(client, queue, "impl-live", "review-stale")
    # The server admits only its own project; another project's intent can
    # still sit in a shared db.
    queue.admit_work_intent(_intent(OTHER, project="beta"))

    response = _unbind(client, ["review-stale"], rebind_to=OTHER)

    assert response.status_code == 409, response.text
    _unchanged(client, queue, ["impl-live", "review-stale"])


@pytest.mark.parametrize("body", [
    {"task_ids": ["x"], "authority": "alfred"},
    {"task_ids": ["x"], "reason": "why"},
    {"task_ids": [], "reason": "why", "authority": "alfred"},
    {"task_ids": "x", "reason": "why", "authority": "alfred"},
    {"task_ids": ["x"], "reason": "   ", "authority": "alfred"},
    {"task_ids": ["x"], "reason": "why", "authority": " \t"},
    {"task_ids": ["x"], "reason": 7, "authority": "alfred"},
    {"task_ids": ["x"], "reason": ["why"], "authority": "alfred"},
    {"task_ids": ["x"], "reason": "why", "authority": {"who": "alfred"}},
    {"task_ids": ["x"], "reason": "why", "authority": "alfred", "rebind_to": "   "},
    {"task_ids": ["x"], "reason": "why", "authority": "alfred", "rebind_to": 5},
    {"task_ids": ["x"], "reason": "why", "authority": "alfred", "rebind_to": ""},
])
def test_reason_authority_rebind_and_ids_validated(crew, body):
    client, queue = crew
    _task(queue, "x")
    _task(queue, "y")
    _bound(client, queue, "x", "y")

    response = client.post(f"/work-intents/{OP_ID}/unbind", json=body)

    assert response.status_code == 422, response.text
    _unchanged(client, queue, ["x", "y"])


def test_unknown_intent_is_404(crew):
    client, _ = crew
    assert _unbind(client, ["x"], op_id="missing").status_code == 404


def test_unbind_requires_project_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    db = str(tmp_path / "tasks.db")
    app = create_app(db, project="alfred", pane_map={},
                     watchdog_disabled=True, anomaly_disabled=True,
                     identity_required=True)
    with TestClient(app) as client:
        response = client.post(f"/work-intents/{OP_ID}/unbind",
                               json={"task_ids": ["x"], "reason": "r", "authority": "a"})
    assert response.status_code == 428


def _gate(queue, task_id="impl-r1"):
    """Run the lineage gate's intent resolution for a candidate on OP_ID."""
    conn = sqlite3.connect(queue.db_path)
    conn.row_factory = sqlite3.Row
    try:
        context = {"external_operation_id": OP_ID, "repo": "owner/alfred", "issue": 44}
        return _intent_lineage(conn, _project_rows(conn, "alfred"), project="alfred",
                               context=context, task_id=task_id, pr=None)
    finally:
        conn.close()


def test_falsifier_gate_admits_after_stale_root_unbound(crew):
    """Issue #1415 falsifier: two roots refuse; after unbind the gate resolves one."""
    client, queue = crew
    _task(queue, "impl-live")
    _task(queue, "review-stale", task_type="review")
    _task(queue, "test-review-stale", prev="review-stale", task_type="test")
    _bound(client, queue, "impl-live", "review-stale", "test-review-stale",
           statuses={"review-stale": "completed", "test-review-stale": "completed"})

    with pytest.raises(LineageHumanGateError, match="work_intent_binding"):
        _gate(queue)

    assert _unbind(client, ["review-stale", "test-review-stale"]).status_code == 200

    assert _gate(queue)["lineage_root_task_id"] == "impl-live"
