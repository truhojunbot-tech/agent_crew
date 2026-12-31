"""A crew CLI may write only when its queue schema matches the server."""

import io
import json
import sqlite3
from unittest.mock import patch

import click
import pytest
from click.testing import CliRunner

from agent_crew import cli, cli_source
from agent_crew.protocol import TaskRequest
from agent_crew.queue import QUEUE_SCHEMA_VERSION, TaskQueue

SERVER_SHA = "b" * 40


def _project(tmp_path):
    project_dir = tmp_path / "sample"
    project_dir.mkdir()
    db = project_dir / "tasks.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE legacy_marker (id INTEGER)")
    state = {"project": "sample", "port": 19995, "db": str(db),
             "session": "sample", "agents": [], "pane_ids": []}
    (project_dir / "state.json").write_text(json.dumps(state))
    return db, state


def _triggers(db):
    with sqlite3.connect(db) as conn:
        return [row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger'")]


def _health(monkeypatch, commit, schema_version):
    monkeypatch.setattr("urllib.request.urlopen", lambda url, timeout: io.BytesIO(
        json.dumps({"project": "sample", "schema_version": schema_version,
                    "build": {"commit": commit}}).encode()))


def test_newer_server_schema_refuses_before_schema_migration(tmp_path, monkeypatch):
    db, _ = _project(tmp_path)
    _health(monkeypatch, SERVER_SHA, QUEUE_SCHEMA_VERSION + 1)

    with patch("agent_crew.cli._port_listening", return_value=True):
        result = CliRunner().invoke(cli.crew, [
            "run", "implement a change", "--project", "sample", "--base", str(tmp_path)])

    assert result.exit_code != 0
    assert str(QUEUE_SCHEMA_VERSION + 1) in result.output
    assert str(QUEUE_SCHEMA_VERSION) in result.output
    assert "HTTP API" in result.output
    assert _triggers(db) == []


def test_different_build_same_schema_allows_writable_queue(tmp_path, monkeypatch):
    db, _ = _project(tmp_path)
    _health(monkeypatch, SERVER_SHA, QUEUE_SCHEMA_VERSION)

    cli._writable_queue(str(db))

    assert _triggers(db)


def test_missing_server_schema_refuses_before_schema_migration(tmp_path, monkeypatch):
    db, _ = _project(tmp_path)
    _health(monkeypatch, SERVER_SHA, None)

    with pytest.raises(click.ClickException, match="server schema unknown"):
        cli._writable_queue(str(db))
    assert _triggers(db) == []


def test_unreachable_server_keeps_writable_queue_behavior(tmp_path, monkeypatch):
    from urllib.error import URLError

    db, _ = _project(tmp_path)
    monkeypatch.setattr("urllib.request.urlopen",
                        lambda url, timeout: (_ for _ in ()).throw(URLError("down")))

    cli._writable_queue(str(db))

    assert _triggers(db)


def test_malformed_health_keeps_legacy_queue_behavior(tmp_path, monkeypatch):
    db, _ = _project(tmp_path)
    monkeypatch.setattr("urllib.request.urlopen",
                        lambda url, timeout: io.BytesIO(b"not-json"))

    cli._writable_queue(str(db))

    assert _triggers(db)


def test_corrupt_state_port_keeps_legacy_queue_behavior(tmp_path):
    db, state = _project(tmp_path)
    state["port"] = "bogus"
    (db.parent / "state.json").write_text(json.dumps(state))

    cli._writable_queue(str(db))

    assert _triggers(db)


def test_status_remains_read_only_on_schema_mismatch(tmp_path, monkeypatch):
    db, _ = _project(tmp_path)
    _health(monkeypatch, SERVER_SHA, QUEUE_SCHEMA_VERSION + 1)
    monkeypatch.setattr(cli, "_fetch_tasks_by_status", lambda port, status: [])

    result = CliRunner().invoke(cli.crew, ["status", "sample", "--base", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert "Project: sample" in result.output
    assert _triggers(db) == []


def test_expire_dry_run_remains_read_only_on_schema_mismatch(tmp_path, monkeypatch):
    db, _ = _project(tmp_path)
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE tasks (task_id TEXT, task_type TEXT, "
                     "status TEXT, last_activity_at REAL)")
    _health(monkeypatch, SERVER_SHA, QUEUE_SCHEMA_VERSION + 1)

    result = CliRunner().invoke(cli.crew, [
        "task", "expire-stale", "--project", "sample", "--base", str(tmp_path),
        "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "No stale tasks found" in result.output
    assert _triggers(db) == []


def test_conflicting_project_cannot_bypass_the_db_schema_guard(tmp_path, monkeypatch):
    db, state = _project(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    (other / "state.json").write_text(json.dumps({
        **state, "project": "other", "db": str(other / "tasks.db"), "port": 19996,
    }))
    _health(monkeypatch, SERVER_SHA, QUEUE_SCHEMA_VERSION + 1)
    with patch("agent_crew.queue.TaskQueue") as queue:
        with pytest.raises(click.ClickException, match="other"):
            cli._writable_queue(str(db), base=str(tmp_path), project="other")
        queue.assert_not_called()


@pytest.mark.parametrize("command", [
    "task cancel pending",
    "task expire-stale",
    "task expire-stale --dry-run",
    "run job --timeout 0 --risk-tier 1",
    "discuss topic --nowait --risk-tier 1",
    "triage --repo org/repo",
    "triage --repo org/repo --watch --max-cycles 1",
    "claims",
    "poll --repo org/repo --cycles 1",
    "enqueue implement job --risk-tier 1",
    "enqueue review follow-up --prev-task-id pending --pr 940 --reviewed-sha " + "a" * 40,
])
@pytest.mark.parametrize("selectors", ["matching", "conflicting", "standalone"])
def test_explicit_db_selectors(tmp_path, monkeypatch, command, selectors):
    """Check both launcher routing and direct Click writers with real SQLite files."""
    base = tmp_path / "projects"
    owner = base / "sample"
    owner.mkdir(parents=True)
    registered = owner / "tasks.db"
    (owner / "state.json").write_text(json.dumps({"project": "sample", "db": str(registered)}))
    db = registered if selectors == "matching" else tmp_path / "tasks.db"
    args = [*command.split(), "--base", str(base), "--db", str(db)]
    if selectors != "standalone":
        args += ["--project", "sample"]

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("agent_crew.triage.run", lambda *a, **kw: None)
    monkeypatch.setattr("agent_crew.watch.GhCli.list_issues", lambda self, repo: [])
    if selectors == "conflicting":
        with pytest.raises(cli_source.SourceRefused, match="conflicts with --db"):
            cli_source._target(args)
        result = CliRunner().invoke(cli.crew, args)
        assert result.exit_code == 1 and "outside project" in result.output, result.output
        assert not db.exists() and not registered.exists()
        return

    expected = ("sample", owner, registered) if selectors == "matching" else None
    assert cli_source._target(args) == expected
    # Seed a task for adoption, cancellation or parent lookup, and a schema for dry run.
    if command.startswith(("run ", "task ")) or "--prev-task-id" in args:
        queue = TaskQueue(str(db))
        queue.enqueue(TaskRequest("pending", "implement", "job", branch="main",
                                  project=queue.project_identity, context={"risk_tier": 1}))
    result = CliRunner().invoke(cli.crew, args)
    assert result.exit_code == 0, (result.output, result.exception)
    assert db.is_file()


def test_enqueue_refuses_before_reading_foreign_parent(tmp_path):
    db, _ = _project(tmp_path)
    TaskQueue(str(db)).enqueue(TaskRequest("p1", "implement", "parent",
                                           project="sample", context={"risk_tier": 1}))
    with patch("sqlite3.connect", wraps=sqlite3.connect) as connect:
        result = CliRunner().invoke(cli.crew, [
            "enqueue", "implement", "child", "--prev-task-id", "p1",
            "--base", str(tmp_path), "--project", "other", "--db", str(db)])
    assert result.exit_code == 1 and "outside project" in result.output, result.output
    connect.assert_not_called()


def test_enqueue_parent_lookup_does_not_create_missing_standalone_db(tmp_path):
    db = tmp_path / "missing.db"
    result = CliRunner().invoke(cli.crew, [
        "enqueue", "implement", "child", "--prev-task-id", "p1", "--db", str(db)])
    assert not db.exists()
    assert result.exit_code == 1 and "p1" in result.output, result.output
