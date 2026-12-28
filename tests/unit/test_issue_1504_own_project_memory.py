"""A crew server stores its own project's outcomes and shows refusals (#1504)."""
import json
import sqlite3
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent_crew import memory_capture, memory_ingest
from agent_crew.mcp_server import build_mcp_server
from agent_crew.memory_capture import (backfill_task_outcomes, canonical_project,
                                       capture_merge_best_effort, capture_result_best_effort,
                                       project_refusals)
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
    project_refusals.reset()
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


UNKNOWN = "unknown or ambiguous memory project"
STRANGER_REFUSED = {"refused_since_start": 1, "last_refusal_reason": f"{UNKNOWN}: 'stranger'"}
RESULT = SimpleNamespace(status="completed", summary="ok", verdict="approve", pr_number=7)


NONE_REFUSED = {"refused_since_start": 0, "last_refusal_reason": None}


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
    assert health["memory_capture"] == NONE_REFUSED


def test_foreign_name_is_refused_and_health_counts_it_until_restart(tmp_path, memory_db):
    db = str(tmp_path / "tasks.db")
    _add_review(db, "foreign", "stranger")
    _add_review(db, "own", "athena")
    with TestClient(_app(tmp_path)) as api:
        assert api.get("/health").json()["memory_capture"] == NONE_REFUSED
        capture_result_best_effort(db, "foreign", RESULT, own_project="athena")
        assert _keys(memory_db) == set()
        assert api.get("/health").json()["memory_capture"] == STRANGER_REFUSED
        capture_result_best_effort(db, "own", RESULT, own_project="athena")
        assert "task_outcome:athena:own" in _keys(memory_db)
        assert api.get("/health").json()["memory_capture"] == STRANGER_REFUSED
    with TestClient(_app(tmp_path)) as api:
        assert api.get("/health").json()["memory_capture"] == NONE_REFUSED


def test_refusal_event_warning_and_health_hold_no_repo_or_secret(tmp_path, memory_db, caplog,
                                                                 monkeypatch):
    monkeypatch.setattr(memory_capture, "_WARNED_UNKNOWN_PROJECTS", set())
    db, token = str(tmp_path / "tasks.db"), "ghp_" + "a1B2" * 9
    foreign = f"foreign-{token}"
    _add_review(db, foreign, "stranger")
    _add_review(db, "own", "athena")
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE tasks SET context=?",
                     (json.dumps({"repo": "https://user:hunter2@host.invalid/o/r"}),))
    storage = SQLiteMemoryStorage.existing(str(memory_db))
    with TestClient(_app(tmp_path)) as api:
        capture_result_best_effort(db, foreign, RESULT, own_project="athena")
        health = api.get("/health")
        capture_merge_best_effort(db, foreign, own_project="athena")
        assert backfill_task_outcomes(storage, [db], own_project="athena") == 1
        capture_result_best_effort(db, "own", RESULT, own_project="athena")
    log = (tmp_path / "context_events.jsonl").read_text()
    reason = f"{UNKNOWN}: 'stranger'"
    refused, stored = [event for event in map(json.loads, log.splitlines())
                       if event["event_type"] == "shadow_memory_capture"]
    assert (refused["outcome"], refused["reason"], refused["task_id"]) == (
        "rejected", reason, "foreign-[REDACTED]")
    assert stored["outcome"] == "stored"
    assert health.json()["memory_capture"] == STRANGER_REFUSED
    assert f"capture failed for foreign-[REDACTED]: {reason}" in caplog.text
    assert f"backfill skipped foreign-[REDACTED]: {reason}" in caplog.text
    assert "merge outcome capture failed for foreign-[REDACTED]" in caplog.text
    for text in (log, caplog.text, health.text):
        for private in ("hunter2", "host.invalid", token):
            assert private not in text
    assert {"task:own:episodic", "task_outcome:athena:own"} <= _keys(memory_db)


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
    assert project_refusals.snapshot() == STRANGER_REFUSED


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


def test_only_eligible_rows_are_counted_and_each_once(tmp_path, memory_db):
    db = str(tmp_path / "tasks.db")
    for task_id in ("foreign", "idle", "idle-child"):
        _add_review(db, task_id, "stranger")
    with sqlite3.connect(db) as conn:
        # Unmerged implement rows are never stored, so they are not refused.
        conn.execute("UPDATE tasks SET task_type='implement' WHERE task_id LIKE 'idle%'")
        conn.execute("UPDATE tasks SET context=? WHERE task_id!='idle'",
                     (json.dumps({"prev_task_id": "idle"}),))
    storage = SQLiteMemoryStorage.existing(str(memory_db))
    assert backfill_task_outcomes(storage, [db], own_project="athena") == 0
    assert project_refusals.snapshot() == STRANGER_REFUSED


def test_merged_row_is_still_refused_when_its_root_holds_the_pr(tmp_path, memory_db):
    db = str(tmp_path / "tasks.db")
    _add_review(db, "root", "stranger")
    _add_review(db, "child", "stranger")
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE tasks SET task_type='implement', pr_number=NULL, context=? "
                     "WHERE task_id='child'", (json.dumps({"prev_task_id": "root"}),))
        conn.execute("INSERT INTO external_op(op_key,state) VALUES ('merge:pr:7','done')")
    storage = SQLiteMemoryStorage.existing(str(memory_db))
    with pytest.raises(ValueError, match=UNKNOWN):
        memory_capture.capture_task_outcome_record(storage, db, "child", own_project="athena")
    assert project_refusals.snapshot() == STRANGER_REFUSED


@pytest.mark.parametrize("name", ["ghp_" + "a1B2" * 9, "AKIA" + "Q" * 16, "x" * 65, "a\nb"],
                         ids=["token", "access-key", "long", "newline"])
def test_health_reason_names_only_a_plain_project(memory_db, name):
    with pytest.raises(ValueError):
        canonical_project(name, repo="https://me:hunter2@host/r", own_project="athena")
    assert project_refusals.snapshot() == {"refused_since_start": 1,
                                           "last_refusal_reason": UNKNOWN}
