"""GET /tasks limits rows in SQL while preserving the existing display order."""

import dataclasses
import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from agent_crew.queue import TaskQueue
from agent_crew.server import create_app


@pytest.fixture
def populated_queue(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    rows = (
        ("first", 3, "pending"),
        ("second", 1, "failed"),
        ("third", 2, "pending"),
        ("fourth", 1, "pending"),
        ("fifth", 4, "failed"),
    )
    with sqlite3.connect(queue._db_path) as conn:
        conn.executemany(
            "INSERT INTO tasks "
            "(task_id, task_type, description, priority, context, status, created_at, receipt_id) "
            "VALUES (?, 'implement', 'work', ?, '{}', ?, ?, ?)",
            # Deliberately reverse timestamps so "newest" must mean rowid,
            # while the final display order still uses priority/created_at.
            [(task_id, priority, status, float(len(rows) - index), f"receipt-{task_id}")
             for index, (task_id, priority, status) in enumerate(rows)],
        )
    return queue


def _client(queue):
    app = create_app(
        queue._db_path, project="demo", pane_map={}, worktree_map={},
        watchdog_disabled=True, anomaly_disabled=True,
    )
    return TestClient(app, headers={"X-Agent-Crew-Project": "demo"})


def test_limit_returns_newest_rows_in_existing_display_order(populated_queue):
    queue = populated_queue
    assert [task.task_id for task in queue.list_tasks()] == [
        "fourth", "second", "third", "first", "fifth",
    ]
    assert [task.task_id for task in queue.list_tasks(limit=3)] == [
        "fourth", "third", "fifth",
    ]
    with _client(queue) as client:
        response = client.get("/tasks", params={"limit": 3})
    assert response.status_code == 200
    assert [task["task_id"] for task in response.json()] == [
        "fourth", "third", "fifth",
    ]


def test_status_filter_applies_before_limit(populated_queue):
    queue = populated_queue
    assert [task.task_id for task in queue.list_tasks(status="pending", limit=2)] == [
        "fourth", "third",
    ]
    with _client(queue) as client:
        response = client.get("/tasks", params={"status": "pending", "limit": 2})
    assert response.status_code == 200
    assert [task["task_id"] for task in response.json()] == ["fourth", "third"]


def test_no_limit_keeps_the_full_response(populated_queue):
    queue = populated_queue
    expected = [dataclasses.asdict(task) for task in queue.list_tasks()]
    with _client(queue) as client:
        response = client.get("/tasks")
    assert response.status_code == 200
    assert response.json() == expected


@pytest.mark.parametrize("limit", ["0", "not-an-integer"])
def test_invalid_limit_is_rejected(populated_queue, limit):
    with _client(populated_queue) as client:
        response = client.get("/tasks", params={"limit": limit})
    assert response.status_code == 422


def test_limit_does_not_decode_older_rows(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    with sqlite3.connect(queue._db_path) as conn:
        conn.executemany(
            "INSERT INTO tasks "
            "(task_id, task_type, description, context, created_at, receipt_id) "
            "VALUES (?, 'implement', 'work', ?, ?, ?)",
            [("old", "not JSON", 1.0, "receipt-old"),
             ("new", "{}", 2.0, "receipt-new")],
        )
    assert [task.task_id for task in queue.list_tasks(limit=1)] == ["new"]


def test_large_task_history_is_bounded_only_for_http_lists(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    keys = dict(pr_number=42, issue=1236, prev_task_id="prev",
                lineage_root_task_id="root", implementer_agent="codex",
                agent_override="codex", agent="fallback", repo="org/repo")
    context = {**keys, "payload": "x" * (50 * 1024)}
    raw = json.dumps(context)
    count = 1024
    assert len(raw.encode()) * count >= 50 * 1024**2
    with sqlite3.connect(queue._db_path) as conn:
        conn.executemany(
            "INSERT INTO tasks "
            "(task_id, task_type, description, context, status, created_at, receipt_id) "
            "VALUES (?, 'implement', 'work', ?, 'completed', ?, ?)",
            ((f"t{i}", raw, count - i, f"receipt-{i}") for i in range(count)),
        )
    with _client(queue) as client:
        response = client.get("/tasks")
        assert response.status_code == 200
        assert len(response.content) < 1024**2
        rows = response.json()
        assert [row["task_id"] for row in rows] == [
            f"t{i}" for i in reversed(range(count - 200, count))
        ]
        assert rows[0]["context"] == {
            **keys, "_truncated": True, "_detail": "/tasks/t1023",
        }
        for params in ({"limit": 100000}, {"status": "completed", "limit": 100000}):
            assert len(client.get("/tasks", params=params).json()) == 500
        filtered = client.get("/tasks?status=completed")
        assert len(filtered.content) < 1024**2
        assert len(filtered.json()) == count
        assert filtered.json()[-1]["context"]["_detail"] == "/tasks/t0"
        assert client.get("/tasks/t0").json()["context"] == context
    assert queue.list_tasks(limit=1)[0].context == context


def test_list_context_budget_counts_utf8_and_bounds_poller_values(populated_queue):
    with sqlite3.connect(populated_queue._db_path) as conn:
        conn.execute("UPDATE tasks SET context=? WHERE task_id='fifth'",
                     (json.dumps({"repo": "界" * 4000, "issue": 1236}, ensure_ascii=False),))
    with _client(populated_queue) as client:
        context = client.get("/tasks?limit=1").json()[0]["context"]
    assert context == {"issue": 1236, "_truncated": True, "_detail": "/tasks/fifth"}
