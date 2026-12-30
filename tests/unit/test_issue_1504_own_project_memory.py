"""A crew server stores its own project's outcomes and shows refusals (#1504)."""
import ast
import inspect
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
    # An inherited ingest schedule would make TestClient startup ingest into
    # the configured store and count its refusals here (review of a707fbed).
    monkeypatch.delenv("AGENT_CREW_MEMORY_INGEST_CONFIG", raising=False)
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


VALID_URL = "https://user:hunter2@host.invalid/o/r"
# urlparse raises for both, and its message quotes the whole first netloc.
FULLWIDTH_URL = "https://user:hunter2@host.invalid\uff0fo/quota-ops"
BRACKET_URL = "https://user:hunter2@[host.invalid/o/quota-ops"


@pytest.mark.parametrize("project, repo", [
    ("stranger", VALID_URL), ("stranger", FULLWIDTH_URL), ("quota", VALID_URL),
    ("quota", FULLWIDTH_URL), ("quota", BRACKET_URL)])
@pytest.mark.parametrize("path", ["result", "merge", "backfill"])
def test_refused_capture_shows_no_repo_or_secret(tmp_path, memory_db, caplog, monkeypatch,
                                                 path, project, repo):
    monkeypatch.setattr(memory_capture, "_WARNED_UNKNOWN_PROJECTS", set())
    db, token = str(tmp_path / "tasks.db"), "ghp_" + "a1B2" * 9
    foreign = f"foreign-{token}"
    _add_review(db, foreign, project)
    _add_review(db, "own", "athena")
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE tasks SET context=?", (json.dumps({"repo": repo}),))
    storage = SQLiteMemoryStorage.existing(str(memory_db))
    with TestClient(_app(tmp_path)) as api:
        if path == "result":
            capture_result_best_effort(db, foreign, RESULT, own_project="athena")
            warning = "shadow memory capture failed"
        elif path == "merge":
            capture_merge_best_effort(db, foreign, own_project="athena")
            warning = "shadow merge outcome capture failed"
        else:
            assert backfill_task_outcomes(storage, [db], own_project="athena") == 1
            warning = "task outcome backfill skipped"
        health = api.get("/health")
        capture_result_best_effort(db, "own", RESULT, own_project="athena")
    assert health.json()["memory_capture"] == {
        "refused_since_start": 1, "last_refusal_reason": f"{UNKNOWN}: {project!r}"}
    assert [record.getMessage() for record in caplog.records
            if record.name == memory_capture.logger.name] == [
        f"{warning} for foreign-[REDACTED]: {UNKNOWN}"]
    log = (tmp_path / "context_events.jsonl").read_text()
    events = [event for event in map(json.loads, log.splitlines())
              if event["event_type"] == "shadow_memory_capture"]
    assert events[-1]["outcome"] == "stored"
    assert [(event["outcome"], event["reason"], event["task_id"]) for event in events[:-1]] == (
        [("rejected", UNKNOWN, "foreign-[REDACTED]")] if path == "result" else [])
    for text in (log, caplog.text, health.text):
        for private in ("hunter2", "host.invalid", token, "Traceback"):
            assert private not in text
    assert {"task:own:episodic", "task_outcome:athena:own"} <= _keys(memory_db)


def test_unparsable_repo_is_a_plain_refusal_and_valid_quota_repo_resolves(memory_db):
    with pytest.raises(memory_capture.ProjectRefused) as refused:
        canonical_project("quota", repo=FULLWIDTH_URL)
    assert refused.value.__cause__ is refused.value.__context__ is None
    assert project_refusals.snapshot()["refused_since_start"] == 1
    assert canonical_project("quota", repo="https://user:hunter2@host.invalid/o/quota-ops.git") == (
        "quota-ops")
    assert canonical_project("athena", repo=FULLWIDTH_URL, own_project="athena") == "athena"
    assert project_refusals.snapshot()["refused_since_start"] == 1


def test_other_failures_log_only_the_exception_class(tmp_path, memory_db, caplog, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError(f"cannot reach {VALID_URL}")
    monkeypatch.setattr(memory_capture, "capture_task_outcome_record", fail)
    monkeypatch.setattr(memory_capture, "record_context_event", fail)
    monkeypatch.setenv("AGENT_CREW_MEMORY_PROJECTS_JSON", json.dumps(
        {"projects": ["demo"], "aliases": {}, VALID_URL: 1}))
    db = str(tmp_path / "tasks.db")
    _add_review(db, "own", "athena")
    capture_result_best_effort(db, "own", RESULT, own_project="athena")
    capture_merge_best_effort(db, "own", own_project="athena")
    assert [record.getMessage() for record in caplog.records
            if record.name == memory_capture.logger.name] == [
        "invalid AGENT_CREW_MEMORY_PROJECTS_JSON; using defaults: KeyError",
        "shadow memory capture failed for own: RuntimeError",
        "shadow memory capture telemetry failed for own: RuntimeError",
        "shadow merge outcome capture failed for own: RuntimeError"]
    assert "hunter2" not in caplog.text and "Traceback" not in caplog.text


def _unsafe_output_calls(source):
    """Log and event calls that could publish exception, traceback or repo text."""
    tree = ast.parse(source)
    caught = {node.name for node in ast.walk(tree)
              if isinstance(node, ast.ExceptHandler) and node.name} | {"exc"}

    def is_safe(node):
        # _failure(exc, ...) and type(exc).__name__ are the only uses of an exception.
        return (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_failure"
                or isinstance(node, ast.Attribute) and node.attr == "__name__"
                and isinstance(node.value, ast.Call)
                and getattr(node.value.func, "id", "") == "type")

    def names(node):
        if is_safe(node):
            return
        if isinstance(node, ast.Name):
            yield node.id
        for child in ast.iter_child_nodes(node):
            yield from names(child)

    unsafe = []
    projection = next((node for node in tree.body if isinstance(node, ast.FunctionDef)
                       and node.name == "_warn_failure"), None)
    allowed = set(ast.walk(projection)) if projection else set()
    for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
        owner = getattr(getattr(call.func, "value", None), "id", "")
        name = getattr(call.func, "attr", getattr(call.func, "id", ""))
        is_log = owner in {"logger", "logging", "traceback"} and name != "getLogger"
        if not is_log and name not in {"record_context_event", "_warn_failure", "print"}:
            continue
        values = [*call.args, *(keyword.value for keyword in call.keywords)]
        if name == "_warn_failure":
            # The label is a constant; the exception and task id are projected.
            bad = not isinstance(call.args[0], ast.Constant)
        else:
            used = {used for value in values for used in names(value)}
            bad = (is_log and (call not in allowed or name != "warning")
                   or name == "print"
                   or any(keyword.arg in {"exc_info", "stack_info"} for keyword in call.keywords)
                   or bool(used & (caught | {"repo", "context"})))
        if bad:
            unsafe.append(ast.unparse(call))
    # Exception text must not reach an output through a variable either.
    for node in ast.walk(tree):
        text = (node.args if isinstance(node, ast.Call)
                and getattr(node.func, "id", "") in {"str", "repr", "format"}
                else [node.value] if isinstance(node, (ast.FormattedValue, ast.Attribute))
                and getattr(node, "attr", "args") == "args" else [])
        if any(isinstance(value, ast.Name) and value.id in caught for value in text):
            unsafe.append(ast.unparse(node))
    return unsafe


def test_module_has_one_failure_projection():
    source = inspect.getsource(memory_capture)
    assert "_warn_failure(" in source and "record_context_event(" in source
    assert _unsafe_output_calls(source) == []


@pytest.mark.parametrize("call", [
    "logger.exception('failed')", "logger.warning('failed', exc_info=True)",
    "logger.warning('failed: %s', exc)", "logger.warning('failed: %s', str(exc))",
    "logger.error('failed for %s', repo)", "_warn_failure(f'failed {exc}', exc)",
    "record_context_event(path, 'x', reason=str(exc))",
    "record_context_event(path, 'x', reason=f'{exc}')",
    "record_context_event(path, 'x', reason=repo)",
    "text = str(exc)", "text = f'{exc}'", "text = exc.args"])
def test_source_check_finds_each_unsafe_form(call):
    source = f"try:\n    work()\nexcept Exception as exc:\n    {call}\n"
    assert _unsafe_output_calls(source)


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
