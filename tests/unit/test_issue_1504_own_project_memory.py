"""A crew server stores its own project's outcomes and shows refusals (#1504)."""
import asyncio
import datetime
import json
import sqlite3
import subprocess
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent_crew import memory_capture, memory_ingest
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


UNKNOWN = "unknown or ambiguous memory project"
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


def _event(hours_ago=0.0, name="p", **fields):
    """One log line of a refused capture of project ``name``."""
    at = datetime.datetime.utcnow() - datetime.timedelta(hours=hours_ago)
    return json.dumps({"event_type": "shadow_memory_capture", "ts": at.isoformat(),
                       "outcome": "rejected", "error_type": "ValueError",
                       "reason": f"{UNKNOWN}: '{name}' (repo='')", **fields}) + "\n"


def _seen(refusals):
    """(count, project named in the last reason, truncated)"""
    snapshot = refusals.snapshot()
    reason = snapshot["last_refusal_reason"]
    return (snapshot["refused_24h"], reason and reason.removeprefix(f"{UNKNOWN}: ").strip("'"),
            snapshot["truncated"])


@pytest.fixture
def log(tmp_path):
    return tmp_path / "context_events.jsonl"


def _reader(log, **limits):
    return memory_capture.CaptureRefusals(str(log), **limits)


@pytest.mark.parametrize("order", [(25, 2, 1), (1, 2, 25), (2, 25, 1), (1, 25, 2)])
def test_window_and_last_refusal_follow_timestamps_not_log_order(log, order):
    live = _reader(log)
    assert _seen(live) == (0, None, False)  # No log yet.
    for hours in order:
        with log.open("a") as out:
            out.write(_event(hours, f"h{hours}"))
            out.write(_event(0, "kept", outcome="stored"))
        live.snapshot()
    assert _seen(live) == _seen(_reader(log)) == (2, "h1", False)


def test_future_refusal_is_not_counted_and_not_called_complete(log):
    log.write_text(_event(2, "recent") + _event(-1, "future") + _event(25, "old"))
    assert _seen(_reader(log)) == (1, "recent", True)


def test_timezone_is_converted(log):
    now = datetime.datetime.now(datetime.timezone.utc)
    east = datetime.timezone(datetime.timedelta(hours=9))
    log.write_text(
        _event(name="east", ts=(now - datetime.timedelta(hours=1)).astimezone(east).isoformat())
        + _event(name="zulu", ts=(now - datetime.timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")))
    assert _seen(_reader(log)) == (2, "east", False)


@pytest.mark.parametrize("line", [
    '{"shadow_memory_capture" "rejected"\n', _event(ts="yesterday"), _event(ts=None),
    _event(ts=5), '["shadow_memory_capture"]\n',
    '{"event_type": "shadow_memory_capture", "outcome": "rejected"}\n'])
def test_undatable_refusal_makes_the_count_a_lower_bound(log, line):
    log.write_text(_event(2, "recent") + line)
    assert _seen(_reader(log)) == (1, "recent", True)


@pytest.mark.parametrize("replacement", ["equal", "larger", "smaller"])
@pytest.mark.parametrize("in_place", [True, False])
def test_replaced_log_is_read_again_and_never_double_counted(log, replacement, in_place):
    log.write_text(_event(3, "aaa") + _event(2, "bbb"))
    refusals = _reader(log)
    assert _seen(refusals) == (2, "bbb", False)
    new = {"equal": _event(3, "aaa") + _event(2, "ccc"),
           "larger": _event(4, "x") + _event(3, "y") + _event(2, "ccc"),
           "smaller": _event(2, "ccc")}[replacement]
    if in_place:
        log.write_text(new)
    else:
        other = log.with_suffix(".new")
        other.write_text(new)
        other.replace(log)
    count = new.count("\n")
    assert _seen(refusals) == (count, "ccc", True)
    assert _seen(refusals) == (count, "ccc", True)


def test_removed_log_drops_old_refusals_and_says_so(log):
    log.write_text(_event(1, "a"))
    refusals = _reader(log)
    refusals.snapshot()
    log.unlink()
    assert _seen(refusals) == (0, None, True)


def test_gap_expires_with_the_window(log):
    log.write_text(_event(1, "a") + _event(ts="bad"))
    refusals = _reader(log)
    assert _seen(refusals) == (1, "a", True)
    refusals._gap_until -= datetime.timedelta(hours=25)
    assert _seen(refusals) == (1, "a", False)


def test_partly_written_line_is_read_once_complete(log):
    log.write_text(_event(2, "recent"))
    refusals = _reader(log)
    line = _event(0, "late")
    with log.open("a") as out:
        out.write(line[:40])
    assert _seen(refusals) == (1, "recent", True)  # Unread bytes are not "none".
    with log.open("a") as out:
        out.write(line[40:])
    assert _seen(refusals) == (2, "late", False)


def test_bounded_read_catches_up_without_losing_a_line(log):
    recent, old = _event(1, "recent"), _event(30, "old")
    log.write_text(old + recent + old + old)
    # The budget ends exactly at a line boundary after the first line.
    refusals = _reader(log, scan_bytes=len(old))
    assert _seen(refusals) == (0, None, True)
    assert _seen(refusals) == (1, "recent", True)
    refusals.snapshot()
    assert _seen(refusals) == (1, "recent", False) == _seen(_reader(log))


def test_overlong_line_is_not_loaded_whole(log):
    log.write_text(_event(1, "a") + _event(1, "x" * 5000) + _event(2, "b"))
    assert _seen(_reader(log, max_line_bytes=1000)) == (2, "a", True)


def test_only_the_newest_refusals_are_held(log):
    log.write_text("".join(_event(hours, f"h{hours}") for hours in range(1, 21)))
    assert _seen(_reader(log, max_refusals=5)) == (5, "h1", True)
    log.write_text("".join(_event(hours, f"h{hours}") for hours in (*range(30, 50), 2)))
    assert _seen(_reader(log, max_refusals=5)) == (1, "h2", False)


TOKEN = "ghp_" + "a1B2" * 9


@pytest.mark.parametrize(("reason", "error_type", "shown"), [
    (f"{UNKNOWN}: '{TOKEN}' (repo='')", "ValueError", UNKNOWN),
    (f"{UNKNOWN}: 'x' (repo='https://u:{TOKEN}@h/r')", "ValueError", f"{UNKNOWN}: 'x'"),
    (f"{UNKNOWN}: '{TOKEN[:20]}", "ValueError", UNKNOWN),  # Cut by the old writer.
    (f"cannot open {TOKEN[:30]}", "OperationalError", "OperationalError"),
    ("database is locked", "OperationalError", "database is locked"),
    (f"READ_ONLY_STORE: {TOKEN}", "MemoryStoreReadOnly", "READ_ONLY_STORE"),
    ("z" * 100_000, "ValueError", "ValueError"),
    ({"secret": TOKEN}, "ValueError", "ValueError"),
    (None, TOKEN, "unspecified"),
    (["a"], {"b": 1}, "unspecified"),
], ids=lambda _value: "")
def test_logged_reason_is_reduced_before_health_shows_it(tmp_path, log, memory_db, reason,
                                                         error_type, shown):
    log.write_text(_event(1, reason=reason, error_type=error_type))
    with TestClient(_app(tmp_path)) as api:
        response = api.get("/health")
    assert response.json()["memory_capture"]["last_refusal_reason"] == shown
    assert TOKEN[:20] not in response.text


def test_new_refusals_are_written_redacted(tmp_path, log, memory_db):
    db = str(tmp_path / "tasks.db")
    _add_review(db, "r", f"{TOKEN}")
    _add_review(db, "u", "stranger")
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE tasks SET context=? WHERE task_id='u'",
                     (json.dumps({"repo": "https://me:hunter2@host/r"}),))
    capture_result_best_effort(db, "r", RESULT, own_project="athena")
    capture_result_best_effort(db, "u", RESULT, own_project="athena")
    assert TOKEN not in log.read_text() and "hunter2" not in log.read_text()
    assert _seen(_reader(log)) == (2, "stranger", False)


def _ingest(route, config, log):
    if route == "postmerge":
        worker = memory_ingest.launch_postmerge_ingest(
            config, own_project="athena", events_path=str(log))
        worker.join(20)
        assert not worker.is_alive()
        return

    async def one_tick():
        ticked = asyncio.Event()
        real_sleep = asyncio.sleep

        async def sleep(_interval):
            ticked.set()
            await real_sleep(3600)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(memory_ingest.asyncio, "sleep", sleep)
            task = asyncio.create_task(memory_ingest.periodic_ingest(
                config, 60, own_project="athena", events_path=str(log)))
            await asyncio.wait_for(ticked.wait(), 20)
            task.cancel()

    asyncio.run(one_tick())


@pytest.fixture
def ingest_config(tmp_path, memory_db):
    config = tmp_path / "ingest.json"
    config.write_text(json.dumps(
        {"memory_db": str(memory_db), "task_dbs": [str(tmp_path / "tasks.db")]}))
    return str(config)


@pytest.mark.parametrize("route", ["scheduled", "postmerge"])
def test_ingest_refusals_are_counted_once_per_row(tmp_path, log, memory_db, ingest_config, route):
    db = str(tmp_path / "tasks.db")
    _add_review(db, "own", "athena")
    _add_review(db, "foreign-1", "stranger")
    _add_review(db, "foreign-2", "stranger")
    # Not eligible: unmerged implement rows, also with a predecessor to compare.
    _add_review(db, "idle", "stranger")
    _add_review(db, "idle-child", "stranger")
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE tasks SET task_type='implement' WHERE task_id LIKE 'idle%'")
        conn.execute("UPDATE tasks SET context=? WHERE task_id='idle-child'",
                     (json.dumps({"prev_task_id": "idle"}),))
    refusals = _reader(log)
    _ingest(route, ingest_config, log)
    assert _keys(memory_db) == {"task_outcome:athena:own"}
    assert _seen(refusals) == (2, "stranger", False)
    # Later ticks on either route refuse the same rows again: still two.
    _ingest("scheduled", ingest_config, log)
    _ingest("postmerge", ingest_config, log)
    assert _seen(refusals) == (2, "stranger", False) == _seen(_reader(log))
    assert len(log.read_text().splitlines()) == 3  # One line per tick, not per row.
    _add_review(db, "foreign-3", "stranger")
    _ingest(route, ingest_config, log)
    assert _seen(refusals) == (3, "stranger", False)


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


@pytest.mark.parametrize("route", ["scheduled", "postmerge"])
def test_ingest_without_refusals_writes_no_event(tmp_path, log, memory_db, ingest_config, route):
    _add_review(str(tmp_path / "tasks.db"), "own", "athena")
    _ingest(route, ingest_config, log)
    _ingest(route, ingest_config, log)  # Unchanged rows.
    assert not log.exists()


@pytest.mark.parametrize("route", ["scheduled", "postmerge"])
def test_failed_ingest_write_is_a_refusal_and_stays_isolated(tmp_path, log, memory_db,
                                                             ingest_config, monkeypatch, route):
    other = tmp_path / "other" / "tasks.db"
    other.parent.mkdir()
    _add_review(str(tmp_path / "tasks.db"), "own", "athena")
    _add_review(str(other), "second", "alfred")
    config = json.loads(open(ingest_config).read())
    config["task_dbs"].append(str(other))
    open(ingest_config, "w").write(json.dumps(config))
    real = SQLiteMemoryStorage.put_many_shadow

    def put(self, records, **kwargs):
        if records[0].scope.project == "athena":
            raise sqlite3.OperationalError("database is locked")
        return real(self, records, **kwargs)

    monkeypatch.setattr(SQLiteMemoryStorage, "put_many_shadow", put)
    _ingest(route, ingest_config, log)
    assert _keys(memory_db) == {"task_outcome:alfred:second"}
    snapshot = _reader(log).snapshot()
    assert (snapshot["refused_24h"], snapshot["last_refusal_reason"]) == (1, "database is locked")


def test_ingest_telemetry_failure_does_not_stop_ingest(tmp_path, memory_db, ingest_config):
    db = str(tmp_path / "tasks.db")
    _add_review(db, "foreign", "stranger")
    _add_review(db, "own", "athena")
    assert memory_ingest.run_configured_ingest(
        ingest_config, own_project="athena", events_path=str(tmp_path / "no" / "log")) == (1, 0)


def test_refused_repository_is_counted_but_a_git_failure_is_not(tmp_path, log, memory_db):
    repo = tmp_path / "stranger"
    repo.mkdir()
    for command in (["init", "-q"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit",
                                    "-q", "--allow-empty", "-m", "x"]):
        subprocess.run(["git", "-C", str(repo), *command], check=True)
    config = tmp_path / "ingest.json"
    config.write_text(json.dumps({"memory_db": str(memory_db), "repos": {
        "o/stranger": str(repo), "o/missing": str(tmp_path / "missing")}}))
    for _ in range(2):
        memory_ingest.run_configured_ingest(str(config), own_project="athena",
                                            events_path=str(log))
    assert _seen(_reader(log)) == (1, "stranger", False)


def test_ingest_reasons_are_bounded(log):
    with memory_capture.IngestRefusals(str(log), "db") as refusals:
        for index in range(100):
            refusals.add(ValueError(f"{UNKNOWN}: 'p{index}' (repo='')"))
    assert len(log.read_text().splitlines()) == refusals.MAX_REASONS + 1
    assert _reader(log).snapshot()["refused_24h"] == 100
