"""A crew server stores its own project's outcomes and shows refusals (#1504)."""
import datetime
import json
import sqlite3
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent_crew import memory_capture, memory_ingest
from agent_crew.context_identity import record_context_event
from agent_crew.mcp_server import build_mcp_server
from agent_crew.memory_capture import (backfill_task_outcomes, canonical_project,
                                       capture_merge_best_effort, capture_result_best_effort)
from agent_crew.memory_runtime import SQLiteMemoryStorage
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.dispatch_provenance import record_dispatch_provenance


@pytest.fixture
def memory_db(tmp_path, monkeypatch):
    path = tmp_path / "memory.db"
    SQLiteMemoryStorage(str(path))
    monkeypatch.setenv("AGENT_CREW_SHADOW_MEMORY_DB", str(path))
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "shadow")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.delenv("AGENT_CREW_MEMORY_PROJECTS_JSON", raising=False)
    return path


def _keys(path):
    with sqlite3.connect(path) as db:
        return {row[0] for row in db.execute("SELECT key FROM adr001_memory")}


def _add_review(db, task_id, project):
    """A finished review row, written directly: admission is not under test."""
    TaskQueue(db)
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO tasks(task_id,task_type,description,branch,context,status,"
            "created_at,project,summary,verdict,findings,pr_number,receipt_id) "
            "VALUES (?,'review','Review PR #7','b','{}','completed',1,?,'ok','approve','[]',7,'fixture')",
            (task_id, project))


RESULT = SimpleNamespace(status="completed", summary="ok", verdict="approve", pr_number=7)


def _app(tmp_path, project="athena"):
    return create_app(str(tmp_path / "tasks.db"), pane_map={}, project=project,
                      watchdog_disabled=True, anomaly_disabled=True, worktree_map={})


def test_only_the_own_name_is_added_to_the_catalog(monkeypatch):
    monkeypatch.delenv("AGENT_CREW_MEMORY_PROJECTS_JSON", raising=False)
    assert canonical_project("Athena", own_project="athena") == "athena"
    assert canonical_project("alpha-engine", own_project="alpha-engine") == "alpha_engine"
    for name, own in (("athena", ""), ("stranger", "athena"), ("", ""), ("", "athena"),
                      ("quota", "quota")):
        with pytest.raises(ValueError, match="unknown or ambiguous memory project"):
            canonical_project(name, own_project=own)


def test_own_name_is_accepted_next_to_a_configured_catalog(monkeypatch):
    monkeypatch.setenv("AGENT_CREW_MEMORY_PROJECTS_JSON", json.dumps(
        {"projects": ["demo"], "aliases": {}, "repo_disambiguation": {}}))
    assert canonical_project("athena", own_project="athena") == "athena"
    with pytest.raises(ValueError):
        canonical_project("alpha_engine", own_project="athena")


def test_athena_server_stores_its_own_result(tmp_path, memory_db):
    db = str(tmp_path / "tasks.db")
    with TestClient(_app(tmp_path)) as api:
        queue = TaskQueue(db)
        queue.enqueue(TaskRequest(task_id="own", task_type="review", description="review",
                                  project="athena", context={"pr_number": 7}))
        record_dispatch_provenance(queue, "own")
        response = api.post("/tasks/own/result", headers={"X-Agent-Crew-Project": "athena"},
                            json={"task_id": "own", "status": "failed", "summary": "broken"})
        assert response.status_code == 200, response.text
        health = api.get("/health").json()
    assert {"task:own:episodic", "task_outcome:athena:own"} <= _keys(memory_db)
    assert health["memory_capture"] == {"refused_24h": 0, "last_refusal_reason": None,
                                        "last_refusal_at": None, "truncated": False}


def test_foreign_name_is_refused_and_health_shows_it(tmp_path, memory_db):
    db = str(tmp_path / "tasks.db")
    _add_review(db, "foreign", "stranger")
    with TestClient(_app(tmp_path)) as api:
        assert api.get("/health").json()["memory_capture"]["refused_24h"] == 0
        capture_result_best_effort(db, "foreign", RESULT, own_project="athena")
        health = api.get("/health").json()["memory_capture"]
        assert api.get("/health").json()["memory_capture"] == health
    assert _keys(memory_db) == set()
    assert health["refused_24h"] == 1
    assert "unknown or ambiguous memory project: 'stranger'" in health["last_refusal_reason"]
    assert health["last_refusal_at"].endswith("Z")
    # The count comes from the event log, so it survives a server swap.
    with TestClient(_app(tmp_path)) as api:
        assert api.get("/health").json()["memory_capture"] == health


def test_mcp_passes_the_queue_project(tmp_path, memory_db):
    (tmp_path / "state.json").write_text(json.dumps({"project": "athena"}))
    db = str(tmp_path / "tasks.db")
    queue = TaskQueue(db)
    queue.enqueue(TaskRequest(task_id="mcp-own", task_type="discuss",
                              description="discussion", project="athena"))
    mcp = build_mcp_server(db)
    record_dispatch_provenance(queue, "mcp-own")
    response = mcp._tool_manager._tools["submit_result"].fn(
        task_id="mcp-own", status="needs_human", summary="needs owner")
    assert response["acknowledged"] is True
    assert "task:mcp-own:episodic" in _keys(memory_db)


def test_merge_refresh_accepts_own_and_records_a_refusal(tmp_path, memory_db):
    db = str(tmp_path / "tasks.db")
    _add_review(db, "own", "athena")
    _add_review(db, "foreign", "stranger")
    capture_merge_best_effort(db, "own", own_project="athena")
    capture_merge_best_effort(db, "foreign", own_project="athena")
    assert _keys(memory_db) == {"task_outcome:athena:own"}
    snapshot = memory_capture.CaptureRefusals(str(tmp_path / "context_events.jsonl")).snapshot()
    assert snapshot["refused_24h"] == 1
    assert "'stranger'" in snapshot["last_refusal_reason"]


def test_ingest_paths_accept_only_the_own_project(tmp_path, memory_db):
    db = str(tmp_path / "tasks.db")
    _add_review(db, "own", "athena")
    _add_review(db, "foreign", "stranger")
    storage = SQLiteMemoryStorage.existing(str(memory_db))
    assert backfill_task_outcomes(storage, [db]) == 0
    config = tmp_path / "ingest.json"
    config.write_text(json.dumps({"memory_db": str(memory_db), "task_dbs": [db]}))
    assert memory_ingest.run_configured_ingest(str(config), own_project="athena") == (1, 0)
    assert _keys(memory_db) == {"task_outcome:athena:own"}


def _refuse(path, hours_ago, reason):
    record_context_event(str(path), "shadow_memory_capture", outcome="rejected", reason=reason)
    lines = path.read_text().splitlines()
    event = json.loads(lines[-1])
    event["ts"] = (datetime.datetime.utcnow()
                   - datetime.timedelta(hours=hours_ago)).isoformat()
    path.write_text("\n".join([*lines[:-1], json.dumps(event)]) + "\n")


def test_refusal_window_ignores_old_stored_and_malformed_events(tmp_path):
    path = tmp_path / "events.jsonl"
    refusals = memory_capture.CaptureRefusals(str(path))
    assert refusals.snapshot()["refused_24h"] == 0  # No log yet.
    _refuse(path, 25, "old")
    _refuse(path, 2, "recent")
    record_context_event(str(path), "shadow_memory_capture", outcome="stored")
    with path.open("a") as log:
        log.write('{"shadow_memory_capture" "rejected"\n')
    assert refusals.snapshot()["refused_24h"] == 1
    # A partly written last line is read once it is complete.
    line = json.dumps({"event_type": "shadow_memory_capture", "outcome": "rejected",
                       "ts": datetime.datetime.utcnow().isoformat(), "reason": "late"})
    with path.open("a") as log:
        log.write(line[:40])
    assert refusals.snapshot()["last_refusal_reason"] == "recent"
    with path.open("a") as log:
        log.write(line[40:] + "\n")
    snapshot = refusals.snapshot()
    assert (snapshot["refused_24h"], snapshot["last_refusal_reason"]) == (2, "late")
    assert snapshot["truncated"] is False


def test_refusal_read_is_bounded_and_says_so(tmp_path):
    path = tmp_path / "events.jsonl"
    for index in range(20):
        _refuse(path, 1, f"r{index}")
    snapshot = memory_capture.CaptureRefusals(str(path), tail_bytes=1000).snapshot()
    assert 0 < snapshot["refused_24h"] < 20
    assert snapshot["last_refusal_reason"] == "r19"
    assert snapshot["truncated"] is True
    capped = memory_capture.CaptureRefusals(str(path), max_refusals=5).snapshot()
    assert (capped["refused_24h"], capped["truncated"]) == (5, True)
