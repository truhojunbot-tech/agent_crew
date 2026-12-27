"""ADR row 1.5 capture remains evidence-only and project scoped."""
import json
import sqlite3
import hashlib
import threading

import pytest
from fastapi.testclient import TestClient

from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from agent_crew.mcp_server import build_mcp_server
from agent_crew.memory_capture import (
    canonical_project, capture_blackboard_result, capture_episode, capture_task_outcome,
    capture_result_best_effort,
)
from agent_crew.memory_runtime import (
    MemoryScope, SQLiteMemoryStorage, RuntimeMemoryProvider, MemoryRecord,
    capture_owner_statement, effective_owner_statements, reconstruct_context,
    shadow_sqlite_timeout_seconds,
)
from agent_crew.memory import MemoryRequest, shadow_retrieve
from scripts.migrate_memory_project_keys import migrate
import scripts.migrate_memory_project_keys as migration_module
from scripts.import_shadow_memory import import_file
from tests.dispatch_provenance import record_dispatch_provenance


def test_task_outcomes_write_canonical_evidence_without_promoting_procedure(tmp_path):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    rows = capture_task_outcome(storage, project="alpha-engine", repo="alpha_engine",
                                task_id="review-1", status="needs_human",
                                summary="needs correction", verdict="request_changes")
    assert {r.layer for r in rows} == {"episodic", "decision", "failure_pattern"}
    assert {r.scope.project for r in rows} == {"alpha_engine"}
    assert {r.layer for r in storage.retrieve(MemoryScope(project="alpha_engine", task_id="review-1"))} == {
        "episodic", "decision", "failure_pattern"}
    assert all(r.layer != "procedural" for r in rows)
    completed = capture_task_outcome(storage, project="agent_crew", repo="agent_crew",
                                     task_id="impl-1", status="completed", summary="done")
    assert {row.layer for row in completed} == {"episodic", "decision"}


def test_result_capture_fills_existing_task_scope_and_is_idempotent(tmp_path, monkeypatch):
    memory_db = tmp_path / "memory.db"
    SQLiteMemoryStorage(str(memory_db))
    monkeypatch.setenv("AGENT_CREW_SHADOW_MEMORY_DB", str(memory_db))
    task_db = str(tmp_path / "tasks.db")
    queue = TaskQueue(task_db)
    queue.enqueue(TaskRequest(task_id="scope-task", task_type="implement",
                              description="scope", project="agent_crew",
                              context={"issue": 423}))
    queue.record_attribution(task_id="scope-task", project="agent_crew", agent="codex",
                             worktree_path="/tmp/codex-worktree", provider_session_id="session-42",
                             context_generation=3)
    result = type("Result", (), {"status": "completed", "summary": "done",
                                   "verdict": None, "pr_number": None})()
    capture_result_best_effort(task_db, "scope-task", result)
    capture_result_best_effort(task_db, "scope-task", result)
    rows = SQLiteMemoryStorage(str(memory_db)).retrieve(MemoryScope(
        project="agent_crew", task_id="scope-task", issue="423",
        worktree="/tmp/codex-worktree", provider_session="session-42",
        context_generation=3))
    assert len(rows) == 2
    assert all(row.scope == MemoryScope(project="agent_crew", task_id="scope-task",
                                         issue="423", worktree="/tmp/codex-worktree",
                                         provider_session="session-42",
                                         context_generation=3) for row in rows)


def test_enriching_capture_scope_replaces_same_task_key(tmp_path):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    capture_task_outcome(storage, project="agent_crew", repo="", task_id="scope-task",
                         status="completed", summary="done")
    capture_task_outcome(storage, project="agent_crew", repo="", task_id="scope-task",
                         status="completed", summary="done", issue="423",
                         provider_session="known-session")
    with sqlite3.connect(storage.path) as db:
        rows = db.execute("SELECT scope FROM adr001_memory WHERE key LIKE 'task:scope-task:%' "
                          "AND superseded_by IS NULL").fetchall()
    assert len(rows) == 2
    assert all(json.loads(row[0])["provider_session"] == "known-session" for row in rows)


def test_scope_enrichment_preserves_version_lineage(tmp_path):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    capture_task_outcome(storage, project="agent_crew", repo="", task_id="scope-task",
                         status="failed", summary="first")
    capture_task_outcome(storage, project="agent_crew", repo="", task_id="scope-task",
                         status="failed", summary="corrected")
    capture_task_outcome(storage, project="agent_crew", repo="", task_id="scope-task",
                         status="failed", summary="corrected", issue="423")
    with sqlite3.connect(storage.path) as db:
        versions = db.execute("SELECT version FROM adr001_memory WHERE key LIKE 'task:scope-task:%' "
                              "AND superseded_by IS NULL").fetchall()
    assert len(versions) == 3
    assert {row[0] for row in versions} == {3}


def test_shadow_prune_deletes_one_batch_per_call_then_converges(tmp_path):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    scope = json.dumps({"project": "agent_crew"})
    with sqlite3.connect(storage.path) as db:
        db.executemany("INSERT INTO adr001_memory(layer,key,value,scope,version,created) VALUES (?,?,?,?,?,?)", (
            ("episodic", f"task:seed-{index}", "{}", scope, 1, float(index))
            for index in range(1020)))
    record = MemoryRecord("episodic", "task:new", {}, MemoryScope(project="agent_crew"))
    def count():
        with sqlite3.connect(storage.path) as db:
            return db.execute("SELECT count(*) FROM adr001_memory").fetchone()[0]

    storage.put_many_shadow([record])
    assert count() == 971  # 1021 rows before prune; only one 50-row batch deleted.
    for _ in range(3):
        storage.put_many_shadow([record])
    assert count() == 900


def test_shadow_prune_keeps_table_at_or_below_retention_size(tmp_path):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    scope = json.dumps({"project": "agent_crew"})
    with sqlite3.connect(storage.path) as db:
        db.executemany("INSERT INTO adr001_memory(layer,key,value,scope,version,created) VALUES (?,?,?,?,?,?)", (
            ("episodic", f"task:seed-{index}", "{}", scope, 1, float(index))
            for index in range(898)))
    storage.put_many_shadow([
        MemoryRecord("episodic", "task:new", {}, MemoryScope(project="agent_crew"))])
    with sqlite3.connect(storage.path) as db:
        assert db.execute("SELECT count(*) FROM adr001_memory").fetchone()[0] == 899


def test_shadow_sqlite_wait_is_bounded_by_capture_timeout(monkeypatch):
    monkeypatch.delenv("AGENT_CREW_SHADOW_MEMORY_TIMEOUT_SECONDS", raising=False)
    assert shadow_sqlite_timeout_seconds() == 0.25
    assert shadow_sqlite_timeout_seconds(capture=True) == 0.05
    monkeypatch.setenv("AGENT_CREW_SHADOW_MEMORY_TIMEOUT_SECONDS", "0.01")
    assert shadow_sqlite_timeout_seconds() == 0.01
    assert shadow_sqlite_timeout_seconds(capture=True) == 0.01
    monkeypatch.setenv("AGENT_CREW_SHADOW_MEMORY_TIMEOUT_SECONDS", "0.2")
    assert shadow_sqlite_timeout_seconds() == 0.2
    assert shadow_sqlite_timeout_seconds(capture=True) == 0.05
    monkeypatch.setenv("AGENT_CREW_SHADOW_MEMORY_TIMEOUT_SECONDS", "0.3")
    assert shadow_sqlite_timeout_seconds() == 0.3
    assert shadow_sqlite_timeout_seconds(capture=True) == 0.05


def test_raised_shadow_timeout_waits_for_locked_retrieval_db(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_SHADOW_MEMORY_TIMEOUT_SECONDS", "0.3")
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    scope = MemoryScope(project="agent_crew")
    storage.put_many_shadow([MemoryRecord("episodic", "task:locked", {}, scope)])
    holder = sqlite3.connect(storage.path, check_same_thread=False)
    holder.execute("BEGIN EXCLUSIVE")
    unlock = threading.Timer(0.12, holder.rollback)
    unlock.start()
    try:
        rows, _ = storage.retrieve_shadow(scope, {"episodic"}, 10)
    finally:
        unlock.join(timeout=1)
        holder.close()
    assert [row.key for row in rows] == ["task:locked"]


def test_result_capture_without_attribution_table_and_bad_issue(tmp_path, monkeypatch):
    memory_db = tmp_path / "memory.db"
    storage = SQLiteMemoryStorage(str(memory_db))
    monkeypatch.setenv("AGENT_CREW_SHADOW_MEMORY_DB", str(memory_db))
    task_db = str(tmp_path / "tasks.db")
    queue = TaskQueue(task_db)
    queue.enqueue(TaskRequest(task_id="legacy-task", task_type="discuss",
                              description="legacy", project="agent_crew",
                              context={"issue": [423]}))
    with sqlite3.connect(task_db) as db:
        db.execute("UPDATE tasks SET context=? WHERE task_id=?",
                   (json.dumps({"issue": [423]}), "legacy-task"))
        db.execute("DROP TABLE task_attribution")
    result = type("Result", (), {"status": "completed", "summary": "done",
                                   "verdict": None, "pr_number": None})()
    capture_result_best_effort(task_db, "legacy-task", result)
    rows = storage.retrieve(MemoryScope(project="agent_crew", task_id="legacy-task"))
    assert len(rows) == 2
    assert all(row.scope.issue == "" and row.scope.provider_session == ""
               for row in rows)


def test_shadow_scope_restricts_explicit_dimensions_and_fleet(tmp_path):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    capture_task_outcome(storage, project="agent_crew", repo="", task_id="scope-task",
                         status="completed", summary="done", issue="423",
                         worktree="/tmp/one", provider_session="session-one")
    layers = {"episodic", "decision"}
    def keys(scope):
        return {row.key for row in storage.retrieve_shadow(scope, layers, 10)[0]}
    assert keys(MemoryScope(project="agent_crew"))
    assert not keys(MemoryScope(project="agent_crew", task_id="other-task"))
    assert not keys(MemoryScope(project="agent_crew", issue="other-issue"))
    assert not keys(MemoryScope(project="agent_crew", worktree="/tmp/other"))
    assert not keys(MemoryScope(project="agent_crew", provider_session="session-two"))
    assert not keys(MemoryScope(fleet="named-fleet", project="agent_crew"))
    assert keys(MemoryScope(project="agent_crew", task_id="scope-task", issue="423",
                            worktree="/tmp/one", provider_session="session-one"))


def test_shadow_retrieves_fleet_failure_pattern_for_project_query(tmp_path):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    storage.put(MemoryRecord("failure_pattern", "wc1:x", {"text": "failure"},
                             MemoryScope(fleet="fleet")))
    storage.put(MemoryRecord("failure_pattern", "wc1:invalid", {"invalidated_at": 1},
                             MemoryScope(fleet="fleet")))
    storage.put(MemoryRecord("failure_pattern", "wc1:superseded", {"superseded_at": 1},
                             MemoryScope(fleet="fleet")))
    storage.put(MemoryRecord("decision", "wc1:other-layer", {},
                             MemoryScope(fleet="fleet")))
    storage.put(MemoryRecord("failure_pattern", "project-only", {},
                             MemoryScope(project="agent_crew")))
    rows, _ = storage.retrieve_shadow(
        MemoryScope(project="agent_crew"), {"failure_pattern"}, 10)
    assert {row.key for row in rows} == {"wc1:x", "project-only"}
    rows, dropped = storage.retrieve_shadow(
        MemoryScope(project="other_project"), {"failure_pattern"}, 1)
    assert [row.key for row in rows] == ["wc1:x"]
    assert dropped == 0
    rows, _ = storage.retrieve_shadow(
        MemoryScope(fleet="named-fleet", project="agent_crew"), {"failure_pattern"}, 10)
    assert [row.key for row in rows] == ["wc1:x"]
    result = shadow_retrieve(RuntimeMemoryProvider(storage), MemoryRequest(
        project="agent_crew", memory_types=("failure_pattern",), limit=10))
    assert [item.item_id for item in result.items] == ["project-only", "wc1:x"]


def test_shadow_reserves_project_and_fleet_failure_patterns_under_shared_limit(tmp_path):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    with sqlite3.connect(storage.path) as db:
        for number in range(15):
            db.execute("INSERT INTO adr001_memory(layer,key,value,scope,version,created) VALUES (?,?,?,?,?,?)",
                       ("decision", f"recent-{number}", "{}",
                        json.dumps({"project": "agent_crew"}), 1, 100 + number))
        db.execute("INSERT INTO adr001_memory(layer,key,value,scope,version,created) VALUES (?,?,?,?,?,?)",
                   ("failure_pattern", "project-failure", "{}",
                    json.dumps({"project": "agent_crew"}), 1, 2))
        db.execute("INSERT INTO adr001_memory(layer,key,value,scope,version,created) VALUES (?,?,?,?,?,?)",
                   ("failure_pattern", "fleet-failure", "{}",
                    json.dumps({"fleet": "fleet", "project": ""}), 1, 1))
    rows, _ = storage.retrieve_shadow(
        MemoryScope(project="agent_crew"), {"decision", "failure_pattern"}, 10)
    assert len(rows) == 10
    assert {"project-failure", "fleet-failure"} <= {row.key for row in rows}


def _query_storage(tmp_path):
    storage = SQLiteMemoryStorage(str(tmp_path / "query-memory.db"))
    scope = MemoryScope(project="agent_crew")
    for key, value, created in (
        ("task:matched", {"text": "solar battery"}, 1),
        ("task:partial", {"text": "solar"}, 2),
        ("task:unrelated", {"text": "notes"}, 3),
    ):
        storage.put(MemoryRecord("episodic", key, value, scope))
        with sqlite3.connect(storage.path) as db:
            db.execute("UPDATE adr001_memory SET created=? WHERE key=?", (created, key))
    return storage


def test_shadow_query_uses_same_ranker_as_regular_provider_branch(tmp_path):
    storage = _query_storage(tmp_path)

    class OtherStorage:
        def retrieve(self, scope, query="", exact_key="", *, layers=None):
            return storage.retrieve(scope, query=query, exact_key=exact_key, layers=layers)

    request = MemoryRequest(project="agent_crew", memory_types=("episodic",),
                            limit=2, retrieval_query="solar battery")
    regular = RuntimeMemoryProvider(OtherStorage()).retrieve(request)
    shadow = RuntimeMemoryProvider(storage).retrieve(request)
    assert [item.item_id for item in regular.items] == ["task:matched", "task:partial"]
    assert [item.item_id for item in shadow.items] == [item.item_id for item in regular.items]


def test_shadow_empty_query_retains_recent_first_order(tmp_path):
    storage = _query_storage(tmp_path)
    request = MemoryRequest(project="agent_crew", memory_types=("episodic",), limit=2)
    result = RuntimeMemoryProvider(storage).retrieve(request)
    assert [item.item_id for item in result.items] == ["task:unrelated", "task:partial"]


def test_shadow_query_does_not_return_foreign_or_projectless_rows(tmp_path):
    storage = _query_storage(tmp_path)
    storage.put(MemoryRecord("episodic", "task:foreign", {"text": "solar battery"},
                             MemoryScope(project="halla")))
    storage.put(MemoryRecord("episodic", "task:unscoped", {"text": "solar battery"},
                             MemoryScope()))
    request = MemoryRequest(project="agent_crew", memory_types=("episodic",),
                            limit=5, retrieval_query="solar battery")
    result = RuntimeMemoryProvider(storage).retrieve(request)
    assert [item.item_id for item in result.items] == [
        "task:matched", "task:partial", "task:unrelated"]
    assert result.dropped_cross_project == 1


def test_result_and_episode_missing_scope_fields_stay_empty(tmp_path, monkeypatch):
    memory_db = tmp_path / "memory.db"
    storage = SQLiteMemoryStorage(str(memory_db))
    monkeypatch.setenv("AGENT_CREW_SHADOW_MEMORY_DB", str(memory_db))
    task_db = str(tmp_path / "tasks.db")
    queue = TaskQueue(task_db)
    queue.enqueue(TaskRequest(task_id="bare-task", task_type="discuss",
                              description="bare", project="agent_crew"))
    result = type("Result", (), {"status": "completed", "summary": "done",
                                   "verdict": None, "pr_number": None})()
    capture_result_best_effort(task_db, "bare-task", result)
    task_rows = [row for row in storage.retrieve(MemoryScope(project="agent_crew",
                                                             task_id="bare-task"))
                 if row.key.startswith("task:bare-task:")]
    assert task_rows and all(row.scope == MemoryScope(project="agent_crew", task_id="bare-task")
                             for row in task_rows)
    episode_rows = capture_episode(storage, {"task_id": "episode-task", "outcome": "completed"},
                                   project="agent_crew")
    assert all(row.scope == MemoryScope(project="agent_crew", task_id="episode-task")
               for row in episode_rows)


def test_episode_uses_only_supplied_scope_metadata(tmp_path):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    rows = capture_episode(storage, {"task_id": "episode-task", "outcome": "completed",
                                     "issue": 398, "worktree": "/tmp/episode-wt",
                                     "provider_session": "known-session", "context_generation": 2},
                           project="agent_crew")
    assert all(row.scope == MemoryScope(project="agent_crew", task_id="episode-task",
                                         issue="398", worktree="/tmp/episode-wt",
                                         provider_session="known-session", context_generation=2)
               for row in rows)


def test_runtime_returns_new_layers_and_drops_projectless_decision(tmp_path):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    capture_task_outcome(storage, project="agent_crew", repo="agent_crew",
                         task_id="mine", status="failed", summary="failed")
    storage.put(MemoryRecord("decision", "broad", {}, MemoryScope()))
    result = shadow_retrieve(RuntimeMemoryProvider(storage), MemoryRequest(project="agent_crew"))
    assert {item.memory_type for item in result.items} == {
        "episodic", "decision", "failure_pattern"}
    assert "broad" not in {item.item_id for item in result.items}
    assert result.dropped_cross_project == 1


def test_runtime_drops_foreign_decision_from_provider():
    class UnscopedStorage:
        def retrieve(self, scope, query="", exact_key="", *, layers=None):
            return [MemoryRecord("decision", "foreign", {}, MemoryScope(project="halla")),
                    MemoryRecord("decision", "mine", {}, MemoryScope(project="agent_crew"))]
    result = shadow_retrieve(RuntimeMemoryProvider(UnscopedStorage()),
                             MemoryRequest(project="agent_crew"))
    assert [item.item_id for item in result.items] == ["mine"]
    assert result.dropped_cross_project == 1


def test_capture_retains_bounded_project_rows_and_read_is_limited(tmp_path):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    for number in range(320):
        capture_task_outcome(storage, project="agent_crew", repo="agent_crew",
                             task_id=f"task-{number}", status="failed", summary="failed")
    with sqlite3.connect(storage.path) as db:
        assert db.execute("SELECT count(*) FROM adr001_memory").fetchone()[0] <= 900
    result = RuntimeMemoryProvider(storage).retrieve(MemoryRequest(project="agent_crew", limit=10))
    assert len(result.items) == 10


def test_shadow_read_parses_only_bounded_rows_with_large_existing_db(tmp_path, monkeypatch):
    import agent_crew.memory_runtime as runtime
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    with sqlite3.connect(storage.path) as db:
        db.executemany("INSERT INTO adr001_memory(layer,key,value,scope,version,created) VALUES (?,?,?,?,?,?)", [
            ("decision", f"historical-{i}", "{}", json.dumps({"project": "agent_crew"}), 1, i)
            for i in range(2500)])
        db.commit()
    count = 0
    original = json.loads

    def counted(value, *args, **kwargs):
        nonlocal count
        count += 1
        return original(value, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(runtime.json, "loads", counted)
        result = RuntimeMemoryProvider(storage).retrieve(MemoryRequest(project="agent_crew", limit=10))
    assert len(result.items) == 10
    assert count <= 30


def test_live_read_excludes_captured_layers(tmp_path, monkeypatch):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    capture_task_outcome(storage, project="agent_crew", repo="agent_crew",
                         task_id="mine", status="failed", summary="failed")
    monkeypatch.setenv("AGENT_CREW_ADR001_MEMORY_ENABLED", "1")
    records = reconstruct_context(storage, "reviewer", "other",
                                  MemoryScope(project="agent_crew"))["records"]
    assert not {"episodic", "decision", "failure_pattern"}.intersection(
        record["layer"] for record in records)


def test_revised_outcome_replaces_first_capture(tmp_path):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    capture_task_outcome(storage, project="agent_crew", repo="agent_crew",
                         task_id="reused", status="failed", summary="first")
    scope = MemoryScope(project="agent_crew", task_id="reused")
    assert [r.layer for r in storage.retrieve_shadow(scope, {"failure_pattern"}, 10)[0]] == [
        "failure_pattern"]
    capture_task_outcome(storage, project="agent_crew", repo="agent_crew",
                         task_id="reused", status="completed", summary="corrected")
    with sqlite3.connect(storage.path) as db:
        retired = db.execute(
            "SELECT value,invalidated_at FROM adr001_memory WHERE layer='failure_pattern' "
            "AND key='task:reused:failure_pattern'").fetchone()
    assert retired is not None
    assert json.loads(retired[0])["status"] == "failed"
    assert "superseded_at" not in json.loads(retired[0])
    assert retired[1] > 0
    assert storage.retrieve_shadow(scope, {"failure_pattern"}, 10)[0] == []
    records = storage.retrieve(scope)
    assert {r.value["status"] for r in records} == {"completed"}
    assert {r.layer for r in records} == {"episodic", "decision"}


def test_completed_episode_supersedes_failed_pattern_without_deleting_it(tmp_path):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    capture_episode(storage, {"task_id": "episode-1", "outcome": "failed"},
                    project="agent_crew")
    capture_episode(storage, {"task_id": "episode-1", "outcome": "completed"},
                    project="agent_crew")
    with sqlite3.connect(storage.path) as db:
        retired = db.execute(
            "SELECT value,invalidated_at FROM adr001_memory WHERE layer='failure_pattern' "
            "AND key='episode:episode-1:failure_pattern'").fetchone()
    assert retired is not None
    assert "superseded_at" not in json.loads(retired[0])
    assert retired[1] > 0
    assert storage.retrieve_shadow(MemoryScope(project="agent_crew"),
                                   {"failure_pattern"}, 10)[0] == []


def test_timeout_is_captured_as_failure_evidence(tmp_path):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    rows = capture_task_outcome(storage, project="agent_crew", repo="agent_crew",
                                task_id="timeout", status="timed_out", summary="late")
    assert {row.layer for row in rows} == {"episodic", "decision", "failure_pattern"}


def test_blackboard_and_episode_import_map_project_and_reject_unknown(tmp_path):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    entry = {"id": "board-1", "from": "Quota", "type": "result",
             "link": "https://github.com/example/quota-core/issues/4", "topic": "quota",
             "status": "done", "result_link": "https://github.com/example/quota-core/pull/5"}
    assert capture_blackboard_result(storage, entry).scope.project == "quota-core"
    assert capture_episode(storage, {"task_id": "t-1", "outcome": "failed",
                                     "summary": "broken"}, project="alpha-engine")[0].scope.project == "alpha_engine"
    with pytest.raises(ValueError):
        capture_blackboard_result(storage, {**entry, "id": "bad", "from": "unknown"})
    with pytest.raises(ValueError):
        canonical_project("Quota")
    assert all(row.scope.project for row in storage.retrieve(MemoryScope(project="quota-core")))


def test_import_rejects_unknown_project_with_telemetry(tmp_path, capsys):
    db = tmp_path / "memory.db"
    SQLiteMemoryStorage(str(db))
    source = tmp_path / "blackboard.jsonl"
    source.write_text(json.dumps({"id": "bad", "from": "unknown", "type": "result",
                                  "link": "https://example.test/unknown/issues/1",
                                  "topic": "x", "status": "done", "result_link": "x"}) + "\n")
    assert import_file(db, source, kind="blackboard") == {
        "stored": 0, "rejected": 1, "dry_run": True}
    assert "shadow_memory_import_rejected" in capsys.readouterr().out
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT count(*) FROM adr001_memory").fetchone()[0] == 0


def test_import_defaults_to_dry_run(tmp_path):
    db = tmp_path / "memory.db"
    SQLiteMemoryStorage(str(db))
    source = tmp_path / "blackboard.jsonl"
    source.write_text(json.dumps({"id": "good", "from": "alpha-engine", "type": "result",
                                  "link": "https://example.test/alpha_engine/issues/1", "topic": "x",
                                  "status": "done", "result_link": "x"}) + "\n")
    assert import_file(db, source, kind="blackboard") == {
        "stored": 1, "rejected": 0, "dry_run": True}
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT count(*) FROM adr001_memory").fetchone()[0] == 0
    assert import_file(db, source, kind="blackboard", apply=True)["stored"] == 1


def test_capture_setup_failure_cannot_raise_after_commit(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_SHADOW_MEMORY_DB", str(tmp_path / "memory.db"))
    with monkeypatch.context() as patch:
        patch.setattr("agent_crew.memory_capture.Path.resolve",
                      lambda self: (_ for _ in ()).throw(OSError("resolve unavailable")))
        capture_result_best_effort(str(tmp_path / "tasks.db"), "task",
                                   type("Result", (), {"status": "failed"})())


def test_additional_known_projects_are_canonical():
    assert canonical_project("agent_council") == "agent_council"
    assert canonical_project("apify-forge") == "apify-forge"
    assert canonical_project("claude_autonomous_trader") == "claude_autonomous_trader"
    assert canonical_project("ht-8004") == "ht-8004"


def test_memory_project_catalog_can_replace_fleet_defaults(monkeypatch):
    monkeypatch.setenv("AGENT_CREW_MEMORY_PROJECTS_JSON", json.dumps({
        "projects": ["demo", "worker"],
        "aliases": {"my demo": "demo"},
        "repo_disambiguation": {"team": ["demo", "worker"]},
    }))
    assert canonical_project("my demo") == "demo"
    assert canonical_project("team", repo="https://github.com/example/worker.git") == "worker"
    with pytest.raises(ValueError):
        canonical_project("alpha_engine")


def test_memory_project_catalog_unset_keeps_fleet_defaults(monkeypatch):
    monkeypatch.delenv("AGENT_CREW_MEMORY_PROJECTS_JSON", raising=False)
    assert canonical_project("alpha-engine") == "alpha_engine"
    assert canonical_project("Quota", repo="https://github.com/example/quota-core.git") == "quota-core"


def test_memory_project_catalog_invalid_config_keeps_fleet_defaults(monkeypatch):
    monkeypatch.setenv("AGENT_CREW_MEMORY_PROJECTS_JSON", "not-json")
    assert canonical_project("alpha-engine") == "alpha_engine"


def test_migration_dry_run_apply_creates_backup_and_no_duplicate(tmp_path):
    path = tmp_path / "memory.db"
    SQLiteMemoryStorage(str(path))
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO adr001_memory(layer,key,value,scope,version,created) VALUES (?,?,?,?,?,?)", (
            "authoritative", "owner:alpha-engine:telegram:42:7", json.dumps({
                "kind": "owner_statement", "project": "alpha-engine"}),
            json.dumps({"project": "alpha-engine"}), 1, 1.0))
        db.commit()
    dry = migrate(path)
    assert dry["before"] == {"alpha-engine": 1}
    assert dry["after"] == {"alpha_engine": 1}
    assert dry["dry_run"] is True
    assert not (tmp_path / "memory.db.bak").exists()
    applied = migrate(path, apply=True)
    assert applied["backup"] == str(tmp_path / "memory.db.bak")
    with sqlite3.connect(path) as db:
        rows = db.execute("SELECT key,scope FROM adr001_memory").fetchall()
    assert len(rows) == 1
    assert rows[0][0] == "owner:alpha_engine:telegram:42:7"
    assert json.loads(rows[0][1])["project"] == "alpha_engine"
    with sqlite3.connect(tmp_path / "memory.db.bak") as db:
        assert db.execute("SELECT key FROM adr001_memory").fetchone()[0] == "owner:alpha-engine:telegram:42:7"


def test_migrated_owner_corrections_resolve_for_canonical_project(tmp_path):
    path = tmp_path / "memory.db"
    storage = SQLiteMemoryStorage(str(path))
    def proof(mid, text):
        return {"status": "VERIFIED", "message_id": mid, "user_id": "42",
                "chat_id": "42", "ts": "2026-09-27T00:00:00Z",
                "text_sha256": hashlib.sha256(text.encode()).hexdigest()}
    first = capture_owner_statement(storage, project="alpha-engine",
                                    target_project="alpha-engine", proof=proof("7", "old"),
                                    text="old", source_ref="session.jsonl")
    capture_owner_statement(storage, project="alpha-engine", target_project="alpha-engine",
                            proof=proof("8", "new"), text="new", source_ref="session.jsonl",
                            supersedes=[first.key])
    migrate(path, apply=True)
    rows = effective_owner_statements(storage, "alpha_engine")
    assert len(rows) == 1
    assert rows[0].key == "owner:alpha_engine:telegram:42:8"
    assert rows[0].value["supersedes"] == ["owner:alpha_engine:telegram:42:7"]


def test_refused_migration_removes_its_backup_so_retry_can_apply(tmp_path, monkeypatch):
    path = tmp_path / "memory.db"
    SQLiteMemoryStorage(str(path))
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO adr001_memory(layer,key,value,scope,version,created) VALUES (?,?,?,?,?,?)", (
            "authoritative", "owner:alpha-engine:telegram:42:7", "{}",
            json.dumps({"project": "alpha-engine"}), 1, 1.0))
        db.commit()
    original = migration_module.plan
    calls = 0

    def fail_second_plan(db):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("changed during backup")
        return original(db)

    with monkeypatch.context() as patch:
        patch.setattr(migration_module, "plan", fail_second_plan)
        with pytest.raises(RuntimeError):
            migrate(path, apply=True)
    assert not (tmp_path / "memory.db.bak").exists()
    assert migrate(path, apply=True)["dry_run"] is False


@pytest.mark.parametrize("configured,broken,status", [
    (False, False, "failed"), (True, False, "failed"),
    (True, True, "failed"), (True, False, "timed_out")])
def test_result_capture_is_gated_and_never_changes_result(
        tmp_path, monkeypatch, configured, broken, status, unused_tcp_port):
    memory_db = tmp_path / "memory.db"
    SQLiteMemoryStorage(str(memory_db))
    if configured:
        monkeypatch.setenv("AGENT_CREW_SHADOW_MEMORY_DB", str(memory_db))
    else:
        monkeypatch.delenv("AGENT_CREW_SHADOW_MEMORY_DB", raising=False)
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "shadow")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    if broken:
        def fail_capture(*args, **kwargs):
            raise RuntimeError("capture unavailable")
        monkeypatch.setattr("agent_crew.memory_capture.capture_task_outcome", fail_capture)
    db = str(tmp_path / "tasks.db")
    app = create_app(db, pane_map={}, port=unused_tcp_port, project="agent_crew",
                     watchdog_disabled=True, anomaly_disabled=True, worktree_map={})
    with TestClient(app) as api:
        queue = TaskQueue(db)
        queue.enqueue(TaskRequest(task_id="capture-test", task_type="discuss",
                                  description="discussion", project="agent_crew"))
        record_dispatch_provenance(queue, "capture-test")
        response = api.post(
            "/tasks/capture-test/result",
            json={"task_id": "capture-test", "status": status,
                  "summary": "observed failure"},
            headers={"X-Agent-Crew-Project": "agent_crew"})
        assert response.status_code == 200, response.text
        assert queue.get_task_status("capture-test") == status
    with sqlite3.connect(memory_db) as db_conn:
        count = db_conn.execute("SELECT count(*) FROM adr001_memory").fetchone()[0]
    assert count == (0 if broken or not configured else 3)
    if configured:
        events = [json.loads(line) for line in (tmp_path / "context_events.jsonl").read_text().splitlines()]
        captures = [event for event in events if event["event_type"] == "shadow_memory_capture"]
        assert captures[-1]["outcome"] == ("rejected" if broken else "stored")


def test_independent_capture_switch_returns_before_db_access(tmp_path, monkeypatch):
    memory_db = tmp_path / "memory.db"
    SQLiteMemoryStorage(str(memory_db))
    monkeypatch.setenv("AGENT_CREW_SHADOW_MEMORY_DB", str(memory_db))
    monkeypatch.setenv("AGENT_CREW_SHADOW_MEMORY_CAPTURE_ENABLED", "0")
    capture_result_best_effort(str(tmp_path / "missing-tasks.db"), "task",
                               type("Result", (), {"status": "failed"})())
    with sqlite3.connect(memory_db) as db:
        assert db.execute("SELECT count(*) FROM adr001_memory").fetchone()[0] == 0


def test_mcp_result_uses_same_capture_path(tmp_path, monkeypatch):
    memory_db = tmp_path / "memory.db"
    SQLiteMemoryStorage(str(memory_db))
    monkeypatch.setenv("AGENT_CREW_SHADOW_MEMORY_DB", str(memory_db))
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "shadow")
    db = str(tmp_path / "tasks.db")
    queue = TaskQueue(db)
    queue.enqueue(TaskRequest(task_id="mcp-capture", task_type="discuss",
                              description="discussion", project="agent_crew"))
    mcp = build_mcp_server(db)
    record_dispatch_provenance(queue, "mcp-capture")
    response = mcp._tool_manager._tools["submit_result"].fn(
        task_id="mcp-capture", status="needs_human", summary="needs owner")
    assert response["acknowledged"] is True
    assert queue.get_task_status("mcp-capture") == "needs_human"
    with sqlite3.connect(memory_db) as connection:
        assert connection.execute("SELECT count(*) FROM adr001_memory").fetchone()[0] == 3
