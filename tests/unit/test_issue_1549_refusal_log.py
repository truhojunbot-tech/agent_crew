"""#1549: observe external refusals once at the HTTP boundary."""

import asyncio
import json
import sqlite3
import stat
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from agent_crew.lineage_human_gate import LineageHumanGateError
from agent_crew.queue import PausedError, TaskQueue
from agent_crew.server import create_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_REFUSAL_LOG", raising=False)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_CEA_MEMORY_CMD", f"python3 {tmp_path}/disabled.py")
    monkeypatch.setenv("AGENT_CREW_CEA_SNAPSHOT_PATH", str(tmp_path / "snapshot"))
    monkeypatch.setenv("AGENT_CREW_CEA_REGISTRY_PATH", str(tmp_path / "registry"))
    monkeypatch.setenv("AGENT_CREW_CEA_QUOTA_CACHE_DIR", str(tmp_path / "quota"))
    app = create_app(str(tmp_path / "tasks.db"), project="issue1549",
                     identity_required=True, pane_map={}, worktree_map={},
                     watchdog_disabled=True, anomaly_disabled=True,
                     coordinator_notify_fn=lambda _: pytest.fail("unexpected notice"))
    with TestClient(app, headers={"X-Agent-Crew-Project": "issue1549"}) as client:
        yield client


def task(**fields):
    return {"task_id": "impl-1549", "task_type": "implement", "description": "step 0",
            "branch": "agent/1549", "context": {"issue_number": 1549, "risk_tier": 2},
            "pr_number": 1093, **fields}


def records(tmp_path):
    return [json.loads(line) for file in (tmp_path / "admission_refusals").glob("*.jsonl")
            for line in file.read_bytes().splitlines()]


def test_lineage_refusal(client, tmp_path, monkeypatch):
    body = task()
    reason = "UNKNOWN_LINEAGE:work_intent_unresolved"
    error = LineageHumanGateError("review-impl-1092-cx-r0", reason)
    monkeypatch.setattr(TaskQueue, "enqueue", Mock(side_effect=error))
    response = client.post("/tasks", json=body)
    assert response.status_code == 409, response.text
    row, = records(tmp_path)
    assert row["request"] == body
    assert row["response"] == response.json()
    assert row["path"] == "/tasks" and row["status"] == 409
    assert row["error"] == error.code and row["reason"] == reason
    assert row["blocking_task_id"] == error.blocking_task_id
    assert (row["task_id"], row["issue"], row["pr_number"]) == ("impl-1549", 1549, 1093)
    day = datetime.fromisoformat(row["time"]).date()
    file = tmp_path / "admission_refusals" / f"{day}.jsonl"
    assert stat.S_IMODE(file.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(file.stat().st_mode) == 0o600


@pytest.mark.parametrize("body", [{"task_id": "incomplete"}, task(context={"unknown": True, "risk_tier": 2})])
def test_validation_refusal(client, tmp_path, body):
    response = client.post("/tasks", json=body)
    assert response.status_code == 422
    row, = records(tmp_path)
    assert row["request"] == body and row["response"] == response.json()
    assert row["status"] == 422


def test_locked_after_retries(client, tmp_path, monkeypatch):
    enqueue = Mock(side_effect=sqlite3.OperationalError("database is locked"))
    monkeypatch.setattr(TaskQueue, "enqueue", enqueue)
    response = client.post("/tasks", json=task())
    assert response.status_code == 503 and response.headers["Retry-After"].isdigit()
    assert enqueue.call_count > 1
    row, = records(tmp_path)
    assert row["status"] == 503 and row["reason"] == "database_locked"


def test_stop_suppression(client, tmp_path, monkeypatch):
    monkeypatch.setattr(TaskQueue, "enqueue", Mock(side_effect=PausedError("STOP")))
    response = client.post("/tasks", json=task())
    assert response.status_code == 200 and response.json()["suppressed_by_pause"]
    row, = records(tmp_path)
    assert row["status"] == 200 and row["response"] == response.json()


def test_owner_conflict(client, tmp_path, monkeypatch):
    parked = SimpleNamespace(status="needs_human", context={"owner_conflict": True})
    monkeypatch.setattr(TaskQueue, "enqueue", Mock(return_value="parked"))
    monkeypatch.setattr(TaskQueue, "get_task", Mock(return_value=parked))
    monkeypatch.setattr(TaskQueue, "task_receipt_id", Mock(return_value="receipt"))
    response = client.post("/tasks", json=task())
    assert response.status_code == 423
    row, = records(tmp_path)
    assert row["reason"] == "OWNER_CONFLICT" and row["task_id"] == "parked"
    assert row["response"] == response.json()


def test_admitted(client, tmp_path):
    response = client.post("/tasks", json=task())
    assert response.status_code == 201, response.text
    assert not (tmp_path / "admission_refusals").exists()


def test_write_failure_keeps_answer(client, tmp_path, caplog, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_REFUSAL_LOG", "0")
    original = client.post("/tasks", json={})
    assert not (tmp_path / "admission_refusals").exists()
    monkeypatch.delenv("AGENT_CREW_REFUSAL_LOG")
    (tmp_path / "admission_refusals").touch()  # Cannot create the directory.
    response = client.post("/tasks", json={})
    assert response.status_code == original.status_code == 422
    assert response.content == original.content
    assert len([r for r in caplog.records if r.levelname == "WARNING" and "refusal" in r.message]) == 1


def test_nested_token_redacted(client, tmp_path, monkeypatch):
    token = "ghp_" + "a" * 36
    monkeypatch.setattr(TaskQueue, "enqueue", Mock(side_effect=LineageHumanGateError(token, token)))
    body = task(description=token, context={"risk_tier": 2, "repo": [{"key": token}]})
    assert client.post("/tasks", json=body).status_code == 409
    row, = records(tmp_path)
    assert token not in json.dumps(row)
    assert row["request"]["context"]["repo"][0]["key"] == "[REDACTED]"
    assert row["response"]["detail"]["reason"] == "[REDACTED]"


def test_oversize_bodies(client, tmp_path, monkeypatch):
    description = '한"\\' * 30000
    monkeypatch.setattr(TaskQueue, "enqueue", Mock(side_effect=ValueError(description)))
    body = task(description=description)
    response = client.post("/tasks", json=body)
    assert response.status_code == 422
    row, = records(tmp_path)
    assert row["truncated"] is True
    assert row["request_original_bytes"] == len(response.request.content)
    assert row["response_original_bytes"] == len(response.content)
    assert row["request"]["context"] == body["context"]
    assert description.startswith(row["request"]["description"])
    for key, limit in (("request", 65536), ("response", 16384)):
        assert len(json.dumps(row[key], ensure_ascii=False, separators=(",", ":")).encode()) <= limit


def test_concurrent_refusals(client, tmp_path, monkeypatch):
    barrier = threading.Barrier(2)

    def refuse(self, task, **kwargs):
        barrier.wait(timeout=5)
        raise ValueError(task.task_id)

    monkeypatch.setattr(TaskQueue, "enqueue", refuse)
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(lambda i: client.post("/tasks", json=task(
            task_id=i, description=i * 50000)), ("a", "b")))
    assert [r.status_code for r in responses] == [422, 422]
    rows = sorted(records(tmp_path), key=lambda row: row["task_id"])
    assert [r["response"]["detail"] for r in rows] == ["a", "b"]
    assert [r["request"]["description"] for r in rows] == ["a" * 50000, "b" * 50000]


def test_other_routes_and_results(client, tmp_path):
    assert client.post("/tasks/other/result", json={}).status_code == 422
    assert client.get("/tasks").status_code == 200
    assert client.post("/work-intents/admit", json={"task": None}).status_code == 422
    assert records(tmp_path) == []


def test_write_off_event_loop(client, tmp_path, monkeypatch):
    from agent_crew import refusal_log

    append = refusal_log.RefusalLog._append
    calls = []

    def checked(*args):
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        calls.append(True)
        return append(*args)

    monkeypatch.setattr(refusal_log.RefusalLog, "_append", checked)
    assert client.post("/tasks", json={}).status_code == 422
    assert calls == [True] and len(records(tmp_path)) == 1


def test_work_intent_with_task(client, tmp_path):
    body = {"task": task(description="x" * 70000), "issue": 1092}
    response = client.post("/work-intents/admit", json=body)
    assert response.status_code == 422
    row, = records(tmp_path)
    assert row["path"] == "/work-intents/admit"
    assert row["issue"] == 1092 and row["task_id"] == "impl-1549"
    assert row["request"]["task"]["context"] == body["task"]["context"]
    assert row["truncated"] is True


def test_work_intent_lineage_refusal(client, tmp_path, monkeypatch):
    body = {"external_operation_id": "request", "project": "issue1549", "repo": "owner/repo",
            "issue": 1549, "coordinator_identity": "coordinator", "coordinator_session": "session",
            "priority": 3, "risk_tier": 2, "execution_slo_s": 10, "task": task()}
    error = LineageHumanGateError("old-review", "held")
    monkeypatch.setattr(TaskQueue, "admit_work_intent", Mock(side_effect=error))
    response = client.post("/work-intents/admit", json=body)
    assert response.status_code == 409
    row, = records(tmp_path)
    assert row["request"] == body and row["response"] == response.json()
    assert row["blocking_task_id"] == "old-review"


def test_retention_and_project_limit(client, tmp_path, caplog):
    folder = tmp_path / "admission_refusals"
    folder.mkdir()
    today = datetime.now(timezone.utc).date()
    old = folder / f"{today - timedelta(days=91)}.jsonl"
    kept = folder / f"{today - timedelta(days=90)}.jsonl"
    old.touch()
    with kept.open("wb") as file:
        file.truncate(50 * 1024 * 1024 - 1)
    for _ in range(2):
        assert client.post("/tasks", json={}).status_code == 422
    assert not old.exists() and kept.exists()
    assert sum(file.stat().st_size for file in folder.iterdir()) == 50 * 1024 * 1024 - 1
    assert len([r for r in caplog.records if "refusal" in r.message and "limit" in r.message]) == 1


def test_malformed_json(client, tmp_path):
    response = client.post("/tasks", content=b'{"missing":', headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    row, = records(tmp_path)
    assert row["request"] == '{"missing":' and row["response"] == response.json()


def test_server_error_response(client, tmp_path, monkeypatch):
    monkeypatch.setattr(TaskQueue, "enqueue", Mock(side_effect=RuntimeError("internal")))
    # The outer Starlette handler sends the answer before re-raising the exception.
    with pytest.raises(RuntimeError, match="internal"):
        client.post("/tasks", json=task())
    row, = records(tmp_path)
    assert row["status"] == 500 and row["response"] == "Internal Server Error"
