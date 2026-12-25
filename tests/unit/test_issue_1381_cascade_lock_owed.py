"""#1381: a successor lost to a SQLite lock stays owed until it exists."""

import sqlite3

from fastapi.testclient import TestClient
import pytest

from agent_crew import pause
from agent_crew.pipeline import _record_successor_refused
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.unit.test_issue_816_cascade_lock import _cascade, _parent


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_DELIVERY", "off")
    monkeypatch.setattr(pause, "GLOBAL_PAUSE_FILE", str(tmp_path / "global-pause.json"))
    monkeypatch.setattr("agent_crew.github.pr_state", lambda *a, **k: "open")
    monkeypatch.setattr("agent_crew.github.pr_head_sha", lambda *a, **k: "a" * 40)
    monkeypatch.setattr("agent_crew.github.post_review_comment", lambda *a, **k: True)
    monkeypatch.setattr("agent_crew.github.post_pr_comment", lambda *a, **k: True)
    monkeypatch.setattr("agent_crew.notify.notify_telegram", lambda message: True)
    project_dir = tmp_path / "agent_crew"
    project_dir.mkdir()
    return TaskQueue(str(project_dir / "tasks.db"))


def _locked_cascade(queue, monkeypatch, stage):
    parent = _parent(queue, stage)
    assert queue.outbox_get(parent)["state"] == "applied"

    def locked(task, *args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as patch:
        patch.setattr(queue, "enqueue", locked)
        assert _cascade(queue, stage, parent, coordinator_notify_fn=lambda m: True) is None
    return parent, queue.get_task(parent).context["cascade_enqueue_failure"]


def _replay(queue):
    app = create_app(queue._db_path, project="agent_crew", pane_map={}, worktree_map={},
                     watchdog_disabled=True, anomaly_disabled=True, identity_required=False,
                     coordinator_notify_fn=lambda m: True)
    with TestClient(app) as client:  # startup also drains the outbox once
        return client.post("/admin/replay-suppressed").json()


def _others(queue, parent):
    return [task.task_id for task in queue.list_tasks() if task.task_id != parent]


@pytest.mark.parametrize("stage", ["review", "fix", "test"])
def test_locked_successor_is_created_once_after_lock_clears(env, monkeypatch, stage):
    queue = env
    parent, failure = _locked_cascade(queue, monkeypatch, stage)
    assert _others(queue, parent) == []
    assert queue.outbox_get(parent)["state"] == "pending"  # still owed

    _replay(queue)
    assert _others(queue, parent) == [failure["successor_task_id"]]
    assert queue.outbox_get(parent)["state"] == "applied"
    _replay(queue)
    assert _others(queue, parent) == [failure["successor_task_id"]]


def test_lock_still_held_on_replay_keeps_successor_owed(env, monkeypatch):
    queue = env
    parent, _ = _locked_cascade(queue, monkeypatch, "review")
    monkeypatch.setattr(TaskQueue, "enqueue", lambda self, task, *a, **k: (_ for _ in ()).throw(
        sqlite3.OperationalError("database is locked")))
    _replay(queue)
    assert _others(queue, parent) == []
    assert queue.outbox_get(parent)["state"] == "pending"


@pytest.mark.parametrize("stage", ["review", "fix", "test"])
def test_hand_created_successor_is_not_duplicated(env, monkeypatch, stage):
    queue = env
    parent, failure = _locked_cascade(queue, monkeypatch, stage)
    successor = failure["successor_task_id"]
    queue.enqueue(TaskRequest(task_id=successor, task_type="review", description="by hand",
                              branch="agent/816-cascade-lock", project="agent_crew"))
    calls = []
    real = TaskQueue.enqueue
    monkeypatch.setattr(TaskQueue, "enqueue",
                        lambda self, task, *a, **k: calls.append(task.task_id) or real(self, task, *a, **k))
    _replay(queue)
    assert calls == []
    assert _others(queue, parent) == [successor]
    assert queue.outbox_get(parent)["state"] == "applied"


def test_cancelled_parent_is_not_redriven(env, monkeypatch):
    queue = env
    parent, _ = _locked_cascade(queue, monkeypatch, "fix")
    conn = sqlite3.connect(queue._db_path)
    conn.execute("UPDATE tasks SET status='cancelled' WHERE task_id=?", (parent,))
    conn.commit()
    conn.close()
    _replay(queue)
    assert _others(queue, parent) == []
    assert queue.outbox_get(parent)["state"] == "expired"


def test_superseded_parent_is_not_redriven(env, monkeypatch):
    queue = env
    parent, _ = _locked_cascade(queue, monkeypatch, "test")
    queue.enqueue(TaskRequest(task_id="review-1381-newer", task_type="review",
                              description="newer head", branch="agent/816-cascade-lock",
                              project="agent_crew", context={"superseded_review": parent}))
    _replay(queue)
    assert _others(queue, parent) == ["review-1381-newer"]
    assert queue.outbox_get(parent)["state"] == "expired"


def test_locked_refusal_record_reopens_outbox(env, monkeypatch):
    queue = env
    parent = _parent(queue, "review")

    def locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as patch:
        patch.setattr(queue, "record_successor_refusal", locked)
        _record_successor_refused(queue, parent, "admission:test", "detail",
                                  coordinator_notify_fn=lambda m: True)
    assert queue.outbox_get(parent)["state"] == "pending"


def test_non_lock_failure_does_not_reopen(env, monkeypatch):
    queue = env
    parent = _parent(queue, "review")

    def broken(task, *args, **kwargs):
        raise sqlite3.OperationalError("no such table: tasks")

    with monkeypatch.context() as patch:
        patch.setattr(queue, "enqueue", broken)
        assert _cascade(queue, "review", parent, coordinator_notify_fn=lambda m: True) is None
    assert queue.outbox_get(parent)["state"] == "applied"
