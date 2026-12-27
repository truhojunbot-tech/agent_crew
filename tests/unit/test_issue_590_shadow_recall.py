"""#590: lineage recall and bounded shadow-memory reads stay observational."""

import json
import sqlite3

import pytest

from agent_crew.memory import (FakeMemoryProvider, MemoryItem, MemoryRequest,
                               shadow_retrieve_bounded)
from agent_crew.memory_capture import (capture_result_best_effort, capture_task_outcome,
                                       task_lineage)
from agent_crew.memory_runtime import (MemoryRecord, MemoryScope, RuntimeMemoryProvider,
                                       SQLiteMemoryStorage)
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import _lineage_recall_observation
from tests.unit.test_issue_322_memory_provider import _dispatch_snapshot


def _task(task_id, *, prev="", pr=590):
    return TaskRequest(
        task_id=task_id, task_type="implement", description=task_id,
        branch="feature/590", project="agent_crew", pr_number=pr,
        context={"prev_task_id": prev, "pr_number": pr} if prev else {"pr_number": pr},
    )


def test_fix_retrieves_review_and_implement_predecessors(tmp_path, monkeypatch):
    db_path = str(tmp_path / "tasks.db")
    memory_path = str(tmp_path / "memory.db")
    storage = SQLiteMemoryStorage(memory_path)
    monkeypatch.setenv("AGENT_CREW_SHADOW_MEMORY_DB", memory_path)
    q = TaskQueue(db_path)
    for task in (_task("impl-root"), _task("review-root", prev="impl-root"),
                 _task("fix-root", prev="review-root")):
        q.enqueue(task)
        if task.task_id != "fix-root":
            with sqlite3.connect(db_path) as db:
                db.execute("UPDATE tasks SET status='completed' WHERE task_id=?", (task.task_id,))
    for task_id in ("impl-root", "review-root"):
        capture_result_best_effort(db_path, task_id, TaskResult(
            task_id=task_id, status="completed", summary=f"result {task_id}"))

    predecessors, pr_number = task_lineage(db_path, "fix-root")
    assert predecessors == ("review-root", "impl-root")
    assert pr_number == 590
    records = storage.retrieve_shadow(
        scope=MemoryScope(project="agent_crew", task_id="fix-root"),
        layers={"decision"}, limit=10, predecessor_task_ids=predecessors,
    )[0]
    assert [record.value["task_id"] for record in records[:2]] == list(predecessors)
    assert all(record.value["pr_number"] == 590 for record in records[:2])
    assert records[0].value["predecessor_task_ids"] == ["impl-root"]
    result = RuntimeMemoryProvider(storage).retrieve(MemoryRequest(
        project="agent_crew", task_id="fix-root", predecessor_task_ids=predecessors))
    assert _lineage_recall_observation(storage, db_path, "agent_crew", predecessors) is True


def test_same_pr_predecessor_is_required_without_prev_link(tmp_path):
    db_path = str(tmp_path / "tasks.db")
    q = TaskQueue(db_path)
    q.enqueue(_task("earlier"))
    with sqlite3.connect(db_path) as db:
        db.execute("UPDATE tasks SET status='completed' WHERE task_id='earlier'")
    q.enqueue(_task("later"))
    assert task_lineage(db_path, "later") == (("earlier",), 590)


def test_lineage_read_and_index_migration_tolerate_malformed_context(tmp_path):
    db_path = str(tmp_path / "tasks.db")
    TaskQueue(db_path)
    # Model a database created by the first #590 index revision.
    with sqlite3.connect(db_path) as db:
        db.execute("DROP INDEX idx_tasks_project_pr_context_valid")
        db.execute("CREATE INDEX idx_tasks_project_pr_context ON tasks(project, "
                   "COALESCE(pr_number,json_extract(context,'$.pr_number')))")
    TaskQueue(db_path)
    with sqlite3.connect(db_path) as db:
        names = {row[1] for row in db.execute("PRAGMA index_list(tasks)")}
        assert "idx_tasks_project_pr_context" not in names
        assert "idx_tasks_project_pr_context_valid" in names
        # Leave malformed legacy data in place before TaskQueue rebuilds its index.
        db.execute("DROP INDEX idx_tasks_project_pr_context_valid")
        db.execute(
            "INSERT INTO tasks (task_id,task_type,description,project,context,"
            "pr_number,status,created_at,receipt_id) VALUES "
            "('prior','implement','prior','agent_crew','not JSON',590,'completed',1,'r-prior')")
        db.execute(
            "INSERT INTO tasks (task_id,task_type,description,project,context,"
            "pr_number,status,created_at,receipt_id) VALUES "
            "('broken-unrelated','implement','broken','agent_crew','not JSON',"
            "NULL,'completed',1.5,'r-broken')")
        db.execute(
            "INSERT INTO tasks (task_id,task_type,description,project,context,"
            "pr_number,created_at,receipt_id) VALUES "
            "('current','implement','current','agent_crew',"
            "'{\"prev_task_id\":\"prior\"}',590,2,'r-current')")
    TaskQueue(db_path)
    with sqlite3.connect(db_path) as db:
        plan = db.execute(
            "EXPLAIN QUERY PLAN SELECT task_id FROM tasks WHERE project=? "
            "AND COALESCE(pr_number,CASE WHEN json_valid(context) "
            "THEN json_extract(context,'$.pr_number') END)=? AND rowid<?",
            ("agent_crew", 590, 2),
        ).fetchall()
        assert any("idx_tasks_project_pr_context_valid" in row[3] for row in plan)
    assert task_lineage(db_path, "current") == (("prior",), 590)


def test_keyed_lineage_read_keeps_project_boundary(tmp_path):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    db_path = str(tmp_path / "tasks.db")
    q = TaskQueue(db_path)
    q.enqueue(_task("prior"))
    storage.put(MemoryRecord(
        "decision", "task:prior:decision", {"task_id": "prior"},
        MemoryScope(project="other-project", task_id="prior")))
    result = RuntimeMemoryProvider(storage).retrieve(MemoryRequest(
        project="agent_crew", task_id="current", predecessor_task_ids=("prior",)))
    assert result.items == ()
    assert _lineage_recall_observation(storage, db_path, "agent_crew", ("prior",)) is False


def test_shared_store_recalls_same_pr_without_local_task_row(tmp_path):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    capture_task_outcome(storage, project="agent_crew", repo="agent_crew",
                         task_id="other-instance", status="completed",
                         summary="prior result", pr_number=590)
    capture_task_outcome(storage, project="halla", repo="halla",
                         task_id="foreign", status="completed",
                         summary="foreign result", pr_number=590)
    result = RuntimeMemoryProvider(storage).retrieve(MemoryRequest(
        project="agent_crew", task_id="current", pr_number=590))
    assert "task:other-instance:decision" in {item.item_id for item in result.items}
    assert "task:foreign:decision" not in {item.item_id for item in result.items}


def test_required_context_recalled_is_one_zero_or_null(tmp_path):
    q = TaskQueue(str(tmp_path / "tasks.db"))
    for task_id in ("impl-root", "review-root"):
        q.enqueue(_task(task_id))
        with sqlite3.connect(q.db_path) as db:
            db.execute("UPDATE tasks SET status='completed' WHERE task_id=?", (task_id,))
    q.enqueue(_task("fix-root"))
    q.record_attribution("fix-root", project="agent_crew")
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    storage.put(MemoryRecord("decision", "task:review-root:decision", {},
                             MemoryScope(project="agent_crew", task_id="review-root")))
    for expected in (0, 1):
        if expected:
            storage.put(MemoryRecord("decision", "task:impl-root:decision", {},
                                     MemoryScope(project="agent_crew", task_id="impl-root")))
        q.record_required_context_recalled(
            "fix-root", _lineage_recall_observation(
                storage, q.db_path, "agent_crew", ("review-root", "impl-root")))
        with sqlite3.connect(q.db_path) as db:
            assert db.execute("SELECT required_context_recalled FROM task_attribution "
                              "WHERE task_id='fix-root'").fetchone()[0] == expected
    q.record_required_context_recalled(
        "fix-root", _lineage_recall_observation(storage, q.db_path, "agent_crew", ()))
    with sqlite3.connect(q.db_path) as db:
        assert db.execute("SELECT required_context_recalled FROM task_attribution "
                          "WHERE task_id='fix-root'").fetchone()[0] is None


def test_dispatch_persists_shadow_lineage_observation(tmp_path, monkeypatch,
                                                       unused_tcp_port):
    import agent_crew.server as server
    monkeypatch.setattr(server, "task_lineage", lambda _db, _task, **_kw: (("prior",), None))
    provider = FakeMemoryProvider([MemoryItem(
        "task:prior:decision", "project-a", "decision", "prior-source")])
    case = tmp_path / "dispatch"
    _dispatch_snapshot(case, monkeypatch, provider, unused_tcp_port=unused_tcp_port)
    with sqlite3.connect(case / "tasks.db") as db:
        assert db.execute("SELECT required_context_recalled FROM task_attribution "
                          "WHERE task_id='shadow-322'").fetchone()[0] is None


@pytest.mark.parametrize("decision_present, expected", [(True, 1), (False, 0)])
def test_dispatch_persists_exact_lineage_recall(tmp_path, monkeypatch,
                                                unused_tcp_port, decision_present,
                                                expected):
    import agent_crew.server as server

    monkeypatch.setattr(server, "task_lineage", lambda _db, _task, **_kw: (("prior",), None))
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    if decision_present:
        storage.put(MemoryRecord(
            "decision", "task:prior:decision", {"task_id": "prior"},
            MemoryScope(project="project-a", task_id="prior")))
    _prompt, context, shadow, _seconds = _dispatch_snapshot(
        tmp_path / "dispatch", monkeypatch, RuntimeMemoryProvider(storage),
        unused_tcp_port=unused_tcp_port)
    # #716: the exact lineage observation is still made at dispatch, but a
    # decision that merely exists is telemetry, never proof the worker got it.
    # Recall stays unknown (NULL) until credit_result binds the accepted
    # result's nonce to the delivered bytes (tests/unit/test_root_a_contracts.py).
    assert [event["lineage_decision_exists"] for event in shadow] == [bool(expected)]
    assert context["memory_delivery"]["required_keys"] == ["task:prior:decision"]
    with sqlite3.connect(tmp_path / "dispatch" / "tasks.db") as db:
        assert db.execute("SELECT required_context_recalled FROM task_attribution "
                          "WHERE task_id='shadow-322'").fetchone()[0] is None


def test_indexed_read_only_shadow_retrieval_during_capture_write(tmp_path):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    with sqlite3.connect(storage.path) as db:
        db.executemany("INSERT INTO adr001_memory(layer,key,value,scope,version,created) VALUES (?,?,?,?,?,?)", [
            ("decision", f"task:older-{i}:decision", "{}",
             json.dumps({"project": "agent_crew", "task_id": f"older-{i}"}), 1, i)
            for i in range(2500)
        ])
        db.commit()
        plan = db.execute("EXPLAIN QUERY PLAN SELECT key FROM adr001_memory "
                          "WHERE COALESCE(json_extract(scope,'$.project'),'')=? "
                          "ORDER BY created DESC LIMIT 10", ("agent_crew",)).fetchall()
        assert any("idx_adr001_shadow_project_created" in row[3] for row in plan)
    writer = sqlite3.connect(storage.path)
    try:
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("UPDATE adr001_memory SET value='{}' WHERE key='task:older-1:decision'")
        result = shadow_retrieve_bounded(RuntimeMemoryProvider(storage),
                                         MemoryRequest(project="agent_crew"), 0.05)
        assert result.state == "results"
    finally:
        writer.rollback()
        writer.close()
