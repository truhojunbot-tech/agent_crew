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


def test_old_active_and_review_evidence_survive_complete_status_reads(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    evidence = {"reviewed_sha": "a" * 40, "head_sha": "b" * 40,
                "cloud_shadow_session_id": "session", "pr_number": 42}
    context = json.dumps({**evidence, "payload": "x" * 9000})
    with sqlite3.connect(queue._db_path) as conn:
        conn.executemany(
            "INSERT INTO tasks (task_id, task_type, description, context, status, "
            "created_at, receipt_id) VALUES (?, 'review', ?, ?, ?, ?, ?)",
            [(status, "runtime swap", context, status, i, f"receipt-{status}")
             for i, status in enumerate(("pending", "in_progress", "completed"))]
            + [(f"new{i}", "work", "{}", "completed", 10 + i, f"receipt-{i}")
               for i in range(201)],
        )
        conn.execute("UPDATE tasks SET lease_expires_at=4102444800 WHERE status='in_progress'")
    with _client(queue) as client:
        recent = client.get("/tasks").json()
        assert len(recent) == 200 and all(t["task_id"].startswith("new") for t in recent)
        for status in ("pending", "in_progress", "completed"):
            task = client.get("/tasks", params={"status": status}).json()[0]
            assert task["task_id"] == status
            assert task["description"] == "runtime swap"
            assert task["context"].items() >= evidence.items()
            detail = client.get(task["context"]["_detail"]).json()
            assert detail["context"] == json.loads(context)
            if status == "in_progress":
                assert detail["execution"]["lease_expires_at"] == 4102444800


def test_heavy_result_fields_and_near_cap_context_have_fixed_list_budget(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    large = "x" * (50 * 1024)
    context = {"payload": "y" * 8100}
    with sqlite3.connect(queue._db_path) as conn:
        conn.executemany(
            "INSERT INTO tasks (task_id, task_type, description, summary, findings, "
            "error_info, context, status, verdict, created_at, receipt_id) "
            "VALUES (?, 'review', ?, ?, ?, ?, ?, 'completed', 'request_changes', ?, ?)",
            ((f"t{i}", large, large, json.dumps([large]), json.dumps({"error": large}),
              json.dumps(context), i, f"receipt-{i}") for i in range(200)),
        )
    with _client(queue) as client:
        for path in ("/tasks", "/tasks?status=completed"):
            response = client.get(path)
            assert len(response.content) <= 200 * (16 * 1024 + 1) + 1
            rows = response.json()
            assert len(rows) == 200
            row = rows[0]
            assert row["context"] == context
            assert row["verdict"] == "request_changes"
            assert set(row["_truncated_fields"]) == {"description", "summary", "findings", "error_info"}
            assert row["_detail"] == "/tasks/t0"
        detail = client.get(row["_detail"]).json()
    for task in (detail, dataclasses.asdict(queue.list_tasks()[0])):
        assert task["description"] == task["summary"] == large
        assert task["findings"] == [large]
        assert task["error_info"] == {"error": large}


def test_large_finding_preserves_other_previews(populated_queue):
    with sqlite3.connect(populated_queue._db_path) as conn:
        conn.execute("UPDATE tasks SET summary='needs changes', findings=? WHERE task_id='fifth'",
                     (json.dumps(["界" * 6000]),))
    with _client(populated_queue) as client:
        row = client.get("/tasks?limit=1").json()[0]
    assert row["_truncated_fields"] == ["findings"]
    assert row["summary"] == "needs changes"
    assert row["description"] == "work"


def test_unrepresentable_identity_fails_instead_of_returning_partial_list(populated_queue):
    with sqlite3.connect(populated_queue._db_path) as conn:
        conn.execute("UPDATE tasks SET branch=? WHERE task_id='first'", ("a" * 17000,))
    with _client(populated_queue) as client:
        assert client.get("/tasks?status=pending").status_code == 413
        assert client.get("/tasks/first").json()["branch"] == "a" * 17000
