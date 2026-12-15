"""Task outcomes are reusable ADR-001 evidence, including after a backfill."""
import json
import sqlite3

from agent_crew.memory_capture import (backfill_task_outcomes, capture_task_outcome_record,
                                       capture_result_best_effort, capture_merge_best_effort)
from agent_crew.memory_runtime import MemoryScope, SQLiteMemoryStorage
from scripts.backfill_task_outcomes import count_available_refs


def task_db_at(path):
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE tasks (task_id TEXT PRIMARY KEY, task_type TEXT, "
                   "description TEXT, branch TEXT, context TEXT, status TEXT, "
                   "created_at REAL, project TEXT, summary TEXT, verdict TEXT, "
                   "findings TEXT, pr_number INTEGER)")


def test_review_outcome_contains_findings_and_root_identity(tmp_path):
    task_db = tmp_path / "tasks.db"
    task_db_at(task_db)
    with sqlite3.connect(task_db) as db:
        db.execute("INSERT INTO tasks(task_id,task_type,description,branch,context,status,created_at,project,summary,verdict,findings,pr_number) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                   ("impl-1", "implement", "Issue 42", "b", '{"issue":42}', "completed", 1,
                    "agent_crew", "Implemented", None, None, 7))
        db.execute("INSERT INTO tasks(task_id,task_type,description,branch,context,status,created_at,project,summary,verdict,findings,pr_number) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                   ("review-1", "review", "Review PR #7", "b", '{"prev_task_id":"impl-1","pr_number":7,"pr_title":"Fix guard"}',
                    "completed", 2, "agent_crew", "Found a gap", "request_changes",
                    '[{"severity":"HIGH","description":"missing guard"}]', 7))
    memory = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    record = capture_task_outcome_record(memory, str(task_db), "review-1")
    assert record.key == "task_outcome:agent_crew:review-1"
    assert record.value["kind"] == "task_outcome"
    assert record.value["lineage_root_task_id"] == "impl-1"
    assert record.value["issue"] == "42"
    assert record.value["findings"][0]["description"] == "missing guard"
    assert record.value["pr_number"] == 7
    assert record.value["pr_title"] == "Fix guard"
    assert record.scope == MemoryScope(project="agent_crew")
    assert memory.retrieve(MemoryScope(project="agent_crew", task_id="later"), exact_key=record.key)


def test_backfill_is_idempotent_and_requires_terminal_evidence(tmp_path):
    task_db = tmp_path / "tasks.db"
    task_db_at(task_db)
    with sqlite3.connect(task_db) as db:
        db.executemany("INSERT INTO tasks(task_id,task_type,description,branch,context,status,created_at,project,summary,verdict,findings,pr_number) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", [
            ("review-1", "review", "Review PR #7", "b", '{"issue":42}', "completed", 1, "agent_crew", "approved", "approve", "[]", 7),
            ("pending-1", "review", "Review PR #8", "b", '{}', "pending", 2, "agent_crew", None, None, None, 8),
        ])
    memory = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    assert backfill_task_outcomes(memory, [str(task_db)]) == 1
    with sqlite3.connect(memory.path) as db:
        first = db.execute("SELECT key,value,version FROM adr001_memory WHERE key LIKE 'task_outcome:%'").fetchall()
    assert backfill_task_outcomes(memory, [str(task_db)]) == 0
    with sqlite3.connect(memory.path) as db:
        second = db.execute("SELECT key,value,version FROM adr001_memory WHERE key LIKE 'task_outcome:%'").fetchall()
    assert first == second


def test_ref_audit_uses_project_and_source_identity(tmp_path):
    memory = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    from agent_crew.memory_runtime import MemoryRecord
    memory.put_many_shadow([MemoryRecord("episodic", "task_outcome:agent_crew:review-1",
        {"kind": "task_outcome", "project": "agent_crew", "task_id": "review-1",
         "issue": "42", "pr_number": 7}, MemoryScope(project="agent_crew"))])
    eval_set = tmp_path / "eval.json"
    eval_set.write_text(json.dumps({"task_cases": [
        {"case_id": "yes", "project": "agent_crew", "expected": [
            {"source_kind": "issue_or_pr", "ref": "agent_crew PR #7 (merged)"}]},
        {"case_id": "wrong-project", "project": "other", "expected": [
            {"source_kind": "issue_or_pr", "ref": "other PR #7 (merged)"}]},
        {"case_id": "finding", "project": "agent_crew", "expected": [
            {"source_kind": "lineage_finding", "ref": "review-1 (PR #7 review)"}]},
    ]}))
    hits, total, missing = count_available_refs(memory.path, str(eval_set))
    assert (hits, total) == (2, 3)
    assert missing[0][0] == "wrong-project"


def test_live_review_capture_refreshes_after_merge(tmp_path, monkeypatch):
    task_db = tmp_path / "tasks.db"
    task_db_at(task_db)
    with sqlite3.connect(task_db) as db:
        db.execute("CREATE TABLE external_op (op_key TEXT PRIMARY KEY, state TEXT)")
        db.execute("INSERT INTO tasks(task_id,task_type,description,branch,context,status,created_at,project,summary,verdict,findings,pr_number) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                   ("review-1", "review", "Review PR #7", "b", '{"issue":42}', "completed", 1,
                    "agent_crew", "approved", "approve", "[]", 7))
    memory = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    monkeypatch.setenv("AGENT_CREW_SHADOW_MEMORY_DB", memory.path)
    result = type("Result", (), {"status": "completed", "summary": "approved",
                                   "verdict": "approve", "pr_number": 7})()
    capture_result_best_effort(str(task_db), "review-1", result)
    key = "task_outcome:agent_crew:review-1"
    assert memory.retrieve(MemoryScope(project="agent_crew"), exact_key=key)[0].value["merge_state"] == ""
    with sqlite3.connect(task_db) as db:
        db.execute("INSERT INTO external_op VALUES (?,?)", ("merge:pr:7", "done"))
    capture_merge_best_effort(str(task_db), "review-1")
    rows = memory.retrieve(MemoryScope(project="agent_crew"), exact_key=key)
    assert len(rows) == 1
    assert rows[0].value["merge_state"] == "merged"
    assert backfill_task_outcomes(memory, [str(task_db)]) == 0
    with sqlite3.connect(memory.path) as db:
        history = db.execute("SELECT value,superseded_by FROM adr001_memory "
                             "WHERE key LIKE ? ORDER BY version", (key + "%",)).fetchall()
    assert len(history) == 2
    assert json.loads(history[0][0])["merge_state"] == ""
    assert history[0][1] is not None


def test_repo_scoped_lineage_and_backfill(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_MEMORY_PROJECTS_JSON", raising=False)
    tasks = tmp_path / "tasks.db"
    task_db_at(tasks)
    memory = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    with sqlite3.connect(tasks) as db:
        for task, project, repo, parent in [
            ("impl-root", "quota", "quota-core", ""),
            ("review-core", "quota", "quota-core", "impl-root"),
            ("review-ops", "quota", "quota-ops", "impl-root"),
            ("review-unknown", "quota", "", "impl-root"),
            ("review-athena", "athena", "athena", ""),
        ]:
            context = {"repo": repo, "prev_task_id": parent}
            if task == "impl-root":
                context["issue"] = 64
            db.execute("INSERT INTO tasks(task_id,task_type,context,status,project,summary,pr_number) "
                       "VALUES (?,?,?,?,?,?,?)", (task, task.split("-")[0], json.dumps(context),
                       "completed", project, "lineageprobe 한글", 7))
    assert backfill_task_outcomes(memory, [str(tasks)]) == 3
    assert backfill_task_outcomes(memory, [str(tasks)]) == 0
    for project, task, issue in [("quota-core", "review-core", "64"),
                                 ("quota-ops", "review-ops", ""),
                                 ("athena", "review-athena", "")]:
        result = memory.retrieve_layer_ranked(MemoryScope(project=project), "episodic",
                                              "lineageprobe", 5, 8192)
        assert result["status"] == "AVAILABLE"
        row, = result["rows"]
        assert row.value["task_id"] == task
        assert row.value["issue"] == issue
        assert "lineageprobe 한글" in row.value["text"]


def test_eval_ref_normalization_and_active_head(tmp_path):
    from agent_crew.memory_runtime import MemoryRecord
    memory = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    memory.put_many_shadow([MemoryRecord("episodic", "task_outcome:quota-core:review-1",
        {"kind": "task_outcome", "project": "quota-core", "pr_number": 7},
        MemoryScope(project="quota-core"))])
    path = tmp_path / "eval.json"
    path.write_text(json.dumps({"task_cases": [
        {"case_id": ref, "project": "quota", "repo": "org/quota-core",
         "expected": [{"source_kind": "issue_or_pr", "ref": ref}]}
        for ref in ["PR #7 merged", "quota_core PR #7", "quota-ops PR #7", "other PR #7",
                    "https://github.com/org/quota-core/pull/7"]]}))
    assert count_available_refs(memory.path, str(path))[:2] == (3, 5)
    with sqlite3.connect(memory.path) as db:
        memory._ensure_revision_columns(db)
        db.execute("UPDATE adr001_memory SET invalidated_at=1")
    assert count_available_refs(memory.path, str(path))[:2] == (0, 5)


def test_ranked_outcome_audit_separates_missing_query_and_miss(tmp_path):
    from agent_crew.memory_runtime import MemoryRecord
    from scripts.backfill_task_outcomes import ranked_outcome_audit
    memory = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    memory.put_many_shadow([MemoryRecord("episodic", "task_outcome:agent_crew:review-a",
        {"kind": "task_outcome", "project": "agent_crew", "pr_number": 7, "text": "testprobe"},
        MemoryScope(project="agent_crew"))])
    path = tmp_path / "eval.json"
    path.write_text(json.dumps({"task_cases": [
        {"case_id": i, "project": "agent-crew", "query": query,
         "expected": [{"source_kind": "issue_or_pr", "ref": "PR #7"}]}
        for i, query in enumerate(["testprobe", "unrelatedprobe", None])]}))
    assert count_available_refs(memory.path, str(path))[:2] == (3, 3)
    assert next(ranked_outcome_audit(memory.path, str(path))) == (0, "UNKNOWN(no FTS)")
    with sqlite3.connect(memory.path) as db:
        db.execute("CREATE VIRTUAL TABLE adr001_fts USING fts5(layer,key,body)")
        db.execute("INSERT INTO adr001_fts(rowid,layer,key,body) "
                   "SELECT rowid,layer,key,value FROM adr001_memory")
    assert list(ranked_outcome_audit(memory.path, str(path))) == [
        (0, "HIT"), (1, "MISS"), (2, "UNKNOWN(no query)")]
